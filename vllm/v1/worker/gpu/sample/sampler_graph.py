# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sampler's tail as one CUDA graph per batch size (mgbc fork).

From the sampled hidden states to the sampled token ids -- lm_head, the grammar
bitmask, temperature, top-k, top-p, the draw, and the bookkeeping after it -- is a
dozen small kernels that cost the engine thread about a millisecond of Python and
launches a step, in series with the GPU. Captured, a step replays one graph. Only the
plain path is captured: every request samples with its own temperature, top-k (at most
``KEEP``) and top-p and nothing else touches the logits; any other step takes the
eager path. The grammar bitmask comes straight from the scheduler's pinned array, so
the copy to the GPU is inside the graph.

With async scheduling the host runs up to ``max_concurrent_batches`` steps ahead of
the GPU, so the per-row inputs go through a ring of pinned buffers one deeper than
that, and the outputs are copied out of the graph's buffers before the next replay.

``VLLM_SAMPLER_CUDAGRAPH=0`` turns it off; ``VLLM_SAMPLER_CUDAGRAPH_CHECK=1`` checks
every graph's first step against the eager path.
"""

import bisect
import os
import random

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1 import structured_output
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.input_batch import _get_num_sampled_and_rejected_kernel
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SAMPLER_GRAPH_KEEP

logger = init_logger(__name__)

_BLOCK = 8192
# Rows of the per-step int32 parameters: top_k, the request's slot (-1 pads a row),
# its prefill length, and its row of the grammar bitmask (-1: no grammar).
_TOP_K, _SLOT, _PREFILL_LEN, _MASK_ROW = range(4)


@triton.jit
def _mask_kernel(
    logits_ptr, rows_ptr, bitmask_ptr, words, vocab_size, BLOCK: tl.constexpr
):
    """Disallow, in place, what a row's grammar bitmask rules out (int32 words, bit t is
    token t). A row whose entry in ``rows`` is negative keeps everything."""
    row = tl.program_id(0).to(tl.int64)
    brow = tl.load(rows_ptr + row)
    if brow >= 0:
        blk = tl.program_id(1)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        m = offs < vocab_size
        word_offs = (blk * BLOCK) // 32 + tl.arange(0, BLOCK // 32)
        packed = tl.load(
            bitmask_ptr + brow.to(tl.int64) * words + word_offs,
            mask=word_offs < words,
            other=0,
        )
        allowed = ((packed[:, None] >> tl.arange(0, 32)[None, :]) & 1).reshape(
            BLOCK
        ) == 1
        x = tl.load(logits_ptr + row * vocab_size + offs, mask=m, other=0.0)
        x = tl.where(allowed, x, float("-inf"))
        tl.store(logits_ptr + row * vocab_size + offs, x, mask=m)


class SamplerGraph:
    """Captured for the batch sizes in ``sizes``; a step of n requests replays the
    graph for the smallest size that holds n, with or without a grammar."""

    def __init__(self, runner):
        self.runner = runner
        cap = min(runner.max_num_reqs, 256)
        self.sizes = sorted(
            set(range(1, 9)) | set(range(8, 65, 8)) | set(range(64, cap + 1, 16))
        )
        self.vocab_size = runner.vocab_size
        self.words = (self.vocab_size + 31) // 32
        self.keep = SAMPLER_GRAPH_KEEP
        self.graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self.captured = False
        self.check = os.environ.get("VLLM_SAMPLER_CUDAGRAPH_CHECK") == "1"
        self.checked: set[tuple[int, bool]] = set()
        self.turn = 0

    def _conditions(self) -> dict[str, bool]:
        """What has to hold for the graph to stand in for the eager path."""
        runner, sampler = self.runner, self.runner.sampler
        return {
            "VLLM_SAMPLER_CUDAGRAPH": os.environ.get("VLLM_SAMPLER_CUDAGRAPH", "1")
            == "1",
            "CUDA": current_platform.is_cuda(),
            "the stock sampler": type(sampler) in (Sampler, GPUWatermarkSampler),
            "FlashInfer sampling": bool(sampler.use_flashinfer),
            "no NaN count": not sampler.compute_nans,
            "no trace replay": sampler.trace_replay_state is None,
            "no rejection sampler": runner.rejection_sampler is None,
            "no batch sharding": runner.batch_sharder is None,
            "no pipeline parallelism": runner.pp_handler is None,
            "no pcp manager": runner.pcp_manager is None,
            "no speculator": runner.speculator is None,
            "no aux output connector": runner.aux_output_connector is None,
            "model CUDA graphs": runner.cudagraph_manager is not None,
        }

    def capture(self) -> None:
        """Capture every (size, grammar) graph; the log says what keeps the graph from
        being captured (another sampler, speculative decoding, ...)."""
        off = [name for name, ok in self._conditions().items() if not ok]
        if off:
            logger.info("Sampler CUDA graph off: %s.", ", ".join(off))
            return
        bitmask = structured_output.pinned_grammar_bitmask(self.runner.vllm_config)
        assert bitmask.shape[1] == self.words
        self.bitmask_src = bitmask
        self.bitmask_ptr = bitmask.data_ptr()
        runner, device = self.runner, self.runner.device
        n = self.sizes[-1]

        # The host writes a step's rows through numpy views of one ring slot's pinned
        # memory and copies them to the graph's buffers before the replay.
        self.depth = getattr(runner.vllm_config, "max_concurrent_batches", 1) + 1
        self.f_pin = [
            torch.zeros((2, n), dtype=torch.float32, pin_memory=True)
            for _ in range(self.depth)
        ]
        self.i_pin = [
            torch.zeros((4, n), dtype=torch.int32, pin_memory=True)
            for _ in range(self.depth)
        ]
        self.f_np = [t.numpy() for t in self.f_pin]
        self.i_np = [t.numpy() for t in self.i_pin]
        self.pad = np.array([self.keep, -1, 0, -1], dtype=np.int32)

        # What the graphs read and write: fixed addresses.
        self.f = torch.ones((2, n), dtype=torch.float32, device=device)
        self.i = torch.full((4, n), -1, dtype=torch.int32, device=device)
        self.i[_TOP_K] = self.keep
        self.bitmask = torch.zeros((n, self.words), dtype=torch.int32, device=device)
        self.hidden = torch.zeros(
            (n, runner.model_config.get_hidden_size()),
            dtype=runner.dtype,
            device=device,
        )
        self.sampled = torch.zeros((n, 1), dtype=torch.int64, device=device)
        self.num_sampled = torch.ones((n,), dtype=torch.int32, device=device)
        self.num_rejected = torch.zeros((n,), dtype=torch.int32, device=device)
        self.cu = torch.arange(n + 1, dtype=torch.int32, device=device)
        self.cols = torch.arange(self.keep, device=device)
        self.seed = torch.tensor(
            [random.getrandbits(63)], dtype=torch.int64, device=device
        )
        self.offset = torch.zeros((1,), dtype=torch.int64, device=device)
        self.seq_lens = runner.input_buffers.seq_lens
        self.query_start_loc = runner.input_buffers.query_start_loc
        # One capture stream: a pool's free blocks belong to a stream, and graphs
        # captured on different streams reuse nothing of each other.
        self.copy_stream = torch.cuda.Stream()
        self.capture_stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()

        from flashinfer.sampling import top_p_sampling_from_probs
        from flashinfer.topk import top_k

        a0 = torch.cuda.memory_allocated()
        # Eager once, on a side stream, to compile the kernels. The sizes are then
        # captured largest first: the smaller graphs split the largest one's blocks.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._step(self.sizes[-1], True, top_k, top_p_sampling_from_probs)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for b in reversed(self.sizes):
            for grammar in (True, False):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, pool=self.pool, stream=self.capture_stream
                ):
                    out = self._step(b, grammar, top_k, top_p_sampling_from_probs)
                self.graphs[b, grammar] = graph
                if self.check:
                    setattr(self, f"_out_{b}_{grammar}", out)
        torch.cuda.synchronize()
        self.captured = True
        logger.info(
            "Sampler CUDA graphs captured: %d batch sizes up to %d rows, %.2f GiB.",
            len(self.sizes),
            self.sizes[-1],
            (torch.cuda.memory_allocated() - a0) / (1 << 30),
        )

    def _step(self, b: int, grammar: bool, top_k, top_p_sampling_from_probs):
        """One step of b rows: the lm_head, the grammar mask, the top-k candidates with
        the temperature, the top-p draw, and the bookkeeping."""
        runner = self.runner
        stream = torch.cuda.current_stream()
        if grammar:
            self.copy_stream.wait_stream(stream)
            with torch.cuda.stream(self.copy_stream):
                self.bitmask[:b].copy_(self.bitmask_src[:b], non_blocking=True)
            stream.wait_stream(self.copy_stream)

        logits = runner.model_state.compute_sample_logits(self.hidden[:b])
        if runner.masked_token_ids is not None:
            logits.index_fill_(-1, runner.masked_token_ids, float("-inf"))
        if grammar:
            _mask_kernel[(b, triton.cdiv(self.vocab_size, _BLOCK))](
                logits,
                self.i[_MASK_ROW, :b],
                self.bitmask,
                self.words,
                self.vocab_size,
                BLOCK=_BLOCK,
            )
        values, idx = top_k(logits, self.keep, sorted=True, deterministic=True)
        values = (values.float() / self.f[0, :b, None]).masked_fill(
            self.cols[None, :] >= self.i[_TOP_K, :b, None], float("-inf")
        )
        local = top_p_sampling_from_probs(
            torch.softmax(values, dim=-1),
            self.f[1, :b],
            deterministic=True,
            seed=self.seed,
            offset=self.offset,
        )
        self.offset.add_(1)
        self.sampled[:b, 0].copy_(
            idx.gather(1, local.to(torch.int64).view(-1, 1)).view(-1)
        )

        self.num_sampled[:b].fill_(1)
        # prefill_len is a UvaBackedTensor: its device view moves between steps, so
        # the kernel reads the per-row copy instead, with the row as its own index.
        _get_num_sampled_and_rejected_kernel[(b,)](
            self.num_sampled[:b],
            self.num_rejected[:b],
            self.seq_lens[:b],
            self.cu[: b + 1],
            self.cu[:b],
            self.i[_PREFILL_LEN, :b],
        )
        # With query_start_loc, the bookkeeping also advances num_computed_tokens by
        # what the step scheduled, which the next step's seq_lens are built from.
        runner.postprocess_sampled(
            self.i[_SLOT, :b],
            self.sampled[:b],
            self.num_sampled[:b],
            self.num_rejected[:b],
            self.query_start_loc[: b + 1],
        )
        return values, idx

    def run(self, hidden_states, logits_indices, input_batch, grammar_output):
        """The step's sampler output through the graph, or None when the step goes the
        eager way."""
        if not self.captured:
            return None
        n = input_batch.num_reqs
        i = bisect.bisect_left(self.sizes, n)
        if i == len(self.sizes):
            return None
        b = self.sizes[i]
        runner, sampler = self.runner, self.runner.sampler
        states = sampler.sampling_states
        slots = input_batch.idx_mapping_np
        watermarking = getattr(sampler, "watermarking", None)
        if (
            not sampler.plain[slots].all()
            or sampler.get_logprobs_dims(slots) is not None
            or (watermarking is not None and watermarking.np[slots].any())
        ):
            return None
        if (
            input_batch.seq_lens.data_ptr() != self.seq_lens.data_ptr()
            or input_batch.query_start_loc.data_ptr() != self.query_start_loc.data_ptr()
        ):
            return None
        if grammar_output is None:
            grammar, req_ids = False, ()
        else:
            req_ids = grammar_output.structured_output_request_ids
            grammar = len(req_ids) > 0
            if grammar:
                bitmask = grammar_output.grammar_bitmask
                if (
                    bitmask.ctypes.data != self.bitmask_ptr
                    or bitmask.shape[1] != self.words
                ):
                    return None

        # This step's ring slot: rows [0, n) are the batch's, [n, b) pad.
        s = self.turn % self.depth
        self.turn += 1
        f, ints = self.f_np[s], self.i_np[s]
        np.take(states.temperature.np, slots, out=f[0, :n])
        np.take(states.top_p.np, slots, out=f[1, :n])
        np.take(states.top_k.np, slots, out=ints[_TOP_K, :n])
        np.take(runner.req_states.prefill_len.np, slots, out=ints[_PREFILL_LEN, :n])
        ints[_SLOT, :n] = slots
        ints[_MASK_ROW, :n] = -1
        if grammar:
            # Row i of the batch reads row j of the scheduler's bitmask, or nothing.
            position = {req_id: j for j, req_id in enumerate(req_ids)}
            req_ids_batch = input_batch.req_ids
            for i in range(n):
                ints[_MASK_ROW, i] = position.get(req_ids_batch[i], -1)
        if n < b:
            f[:, n:b] = 1.0
            ints[:, n:b] = self.pad[:, None]
        self.f[:, :b].copy_(self.f_pin[s][:, :b], non_blocking=True)
        self.i[:, :b].copy_(self.i_pin[s][:, :b], non_blocking=True)
        torch.index_select(hidden_states, 0, logits_indices, out=self.hidden[:n])
        self.graphs[b, grammar].replay()
        # Fresh tensors: the next replay overwrites the graph's buffers before this
        # step's copy to the host has necessarily run.
        sampled = self.sampled[:n].clone()
        num_sampled = self.num_sampled[:n].clone()
        num_rejected = self.num_rejected[:n].clone()
        if self.check and (b, grammar) not in self.checked:
            self._check(
                b, grammar, hidden_states, logits_indices, input_batch, grammar_output
            )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    def _check(
        self, b, grammar, hidden_states, logits_indices, input_batch, grammar_output
    ):
        """The graph's kept values against the eager path on the same rows: lm_head,
        grammar, temperature."""
        runner, sampler = self.runner, self.runner.sampler
        self.checked.add((b, grammar))
        values, idx = getattr(self, f"_out_{b}_{grammar}")
        logits = runner.model_state.compute_sample_logits(hidden_states[logits_indices])
        if runner.masked_token_ids is not None:
            logits.index_fill_(-1, runner.masked_token_ids, float("-inf"))
        if grammar:
            runner.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )
        slots = input_batch.idx_mapping_np
        ref = sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            slots,
            input_batch.positions[logits_indices],
            input_batch.input_ids[logits_indices],
            input_batch.expanded_local_pos,
            input_batch.seq_lens_cpu_upper_bound.numpy(),
            skip_top_k_top_p=True,
        )
        n = input_batch.num_reqs
        k = int(sampler.sampling_states.top_k.np[slots].max())
        kept = torch.gather(ref, 1, idx[:n, :k].long())
        got = values[:n, :k]
        # A prefill chunk that is not the last one samples nothing, and its
        # hidden states may be NaN.
        finite = torch.isfinite(kept).all(-1)
        ok = torch.allclose(kept[finite], got[finite], rtol=1e-5, atol=1e-3) and bool(
            (kept[finite, 0] == ref.max(dim=-1).values[finite]).all()
        )
        torch.cuda.synchronize()
        if not ok:
            rows = finite & (~((kept - got).abs() <= 1e-3 + 1e-5 * got.abs()).all(-1))
            r = int(torch.nonzero(rows)[0])
            logger.info(
                "graph idx %s values %s / eager at them %s / eager top %s",
                idx[r, :k].tolist(),
                [round(v, 3) for v in values[r, :k].tolist()],
                [round(v, 3) for v in kept[r].tolist()],
                torch.topk(ref[r], k).indices.tolist(),
            )
            raise RuntimeError(
                "the sampler's CUDA graph differs from the eager path "
                f"(rows {n}, grammar {grammar}, bad rows {int(rows.sum())})"
            )
        logger.info(
            "Sampler CUDA graph checked against the eager path: rows %d, grammar %s.",
            n,
            grammar,
        )
