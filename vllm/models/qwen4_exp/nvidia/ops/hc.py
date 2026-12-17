# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


# Benchmarked on the full PDL chain (not isolated kernels), so the crossover
# includes the early-trigger overlap.
SM100_DOWN_MIN_M = 9


def hc_down_silu_sm100_supported(
    w_down: torch.Tensor, rank: int, hc_count: int
) -> bool:
    return (
        hasattr(torch.ops._C, "qwen4_exp_hc_down_silu")
        and current_platform.is_device_capability_family(100)
        and hc_count == 4
        and rank == 320
        and w_down.dtype == torch.bfloat16
        and w_down.ndim == 2
        and w_down.shape[0] >= rank + hc_count
        and w_down.shape[1] == 4 * 2560
    )


def hc_down_silu_sm100(
    xn: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused down+inject GEMM + SiLU on SM100 (tcgen05), H=10240, rank=320.

    SiLU reads the fp32 accumulator: results differ from the unfused path
    at bf16 noise level. `w_down` must be a static weight: it is loaded
    before the PDL wait, so no in-flight earlier kernel may write it.
    """
    M = xn.shape[0]
    lowrank = xn.new_empty(M, 320)
    inj_out = xn.new_empty(M, 4)
    torch.ops._C.qwen4_exp_hc_down_silu(lowrank, inj_out, xn, w_down)
    return lowrank, inj_out


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_silu_splitk_kernel(
    xn_ptr,
    w_ptr,
    part_ptr,
    num_tokens,
    stride_xn,
    stride_w,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
) -> None:
    # out[m, n] = sum_k xn[m, k] * w[n, k] in fp32. A program owns an N tile of one K
    # slice and writes it to part[slice, m, n]; the epilogue sums the slices in order.
    rows = tl.arange(0, BLOCK_M)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k0 = tl.program_id(1) * (K // SPLIT_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kk in range(k0, k0 + K // SPLIT_K, BLOCK_K):
        k = kk + tl.arange(0, BLOCK_K)
        a = tl.load(
            xn_ptr + rows[:, None] * stride_xn + k[None, :],
            rows[:, None] < num_tokens,
            other=0,
        )
        b = tl.load(
            w_ptr + cols[:, None] * stride_w + k[None, :],
            cols[:, None] < N,
            other=0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        part_ptr
        + tl.program_id(1) * num_tokens * N
        + rows[:, None] * N
        + cols[None, :],
        acc,
        (rows[:, None] < num_tokens) & (cols[None, :] < N),
    )


@triton.jit
def _hc_down_silu_epilogue_kernel(
    part_ptr,
    out_ptr,
    size,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    # SiLU reads the fp32 sum of the slices, as the fused CuTe kernel's does.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < size
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + s * size + offs, mask, other=0)
    col = offs % N
    x = acc / HC
    y = tl.where(col < RANK, x * tl.sigmoid(x), acc)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask)


# (N tile, K tile, K slices, warps, stages) of the split-K down projection: the fastest
# of a sweep on an RTX 5090 at M = 48, 7.4 us against the fused CuTe kernel's 13.8. That
# one is tuned for SM100 and reads its 4.3 MiB at 380 GB/s here.
HC_DOWN_SPLITK = (32, 128, 16, 4, 3)
# Up to this many tokens both beat the other paths on SM12x (RTX 5090, M = 48: down 7.4
# against 13.8 us, up 5.4 against 7.0).
SM12X_MAX_M = 64


def hc_down_silu_splitk_supported(w_down: torch.Tensor, rank: int, hc: int) -> bool:
    return (
        w_down.dtype == torch.bfloat16
        and w_down.ndim == 2
        and w_down.shape[0] >= rank + hc
        and w_down.shape[1] % (HC_DOWN_SPLITK[1] * HC_DOWN_SPLITK[2]) == 0
    )


def hc_down_silu_splitk(
    x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused HC down projection + SiLU for SM12x at decode sizes (see the kernel)."""
    num_tokens, k = x.shape
    n = rank + hc
    block_n, block_k, split_k, warps, stages = HC_DOWN_SPLITK
    part = torch.empty((split_k, num_tokens, n), dtype=torch.float32, device=x.device)
    _hc_down_silu_splitk_kernel[(triton.cdiv(n, block_n), split_k)](
        x,
        weight[:n],
        part,
        num_tokens,
        x.stride(0),
        weight.stride(0),
        N=n,
        K=k,
        BLOCK_M=max(16, triton.next_power_of_2(num_tokens)),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        num_warps=warps,
        num_stages=stages,
    )
    output = torch.empty((num_tokens, n), dtype=torch.bfloat16, device=x.device)
    _hc_down_silu_epilogue_kernel[(triton.cdiv(num_tokens * n, 1024),)](
        part, output, num_tokens * n, N=n, RANK=rank, HC=hc, SPLIT_K=split_k, BLOCK=1024
    )
    return output[:, :rank], output[:, rank:]


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_up_gate_mix_triton_kernel(
    lowrank,
    weight,
    xn,
    output,
    num_tokens,
    stride_lowrank_m: tl.constexpr,
    stride_lowrank_k: tl.constexpr,
    stride_weight_n: tl.constexpr,
    stride_weight_k: tl.constexpr,
    stride_xn_m: tl.constexpr,
    stride_xn_n: tl.constexpr,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each output tile needs matching features from all four HC streams.
    HC: tl.constexpr = 4
    GROUP_M: tl.constexpr = 8
    tile = tl.program_id(0)
    num_m = tl.cdiv(num_tokens, BLOCK_M)
    num_h: tl.constexpr = HIDDEN // (BLOCK_N // HC)
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
    gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(RANK // BLOCK_K):
        offset = block * BLOCK_K + k
        a = tl.load(
            lowrank
            + rows[:, None] * stride_lowrank_m
            + offset[None, :] * stride_lowrank_k,
            rows[:, None] < num_tokens,
            other=0,
        )
        w = tl.load(
            weight
            + gate_cols[:, None] * stride_weight_n
            + offset[None, :] * stride_weight_k,
        )
        acc = tl.dot(a, tl.trans(w), acc)

    # Match F.linear's rounded output and the original stream accumulation order.
    gate = tl.sigmoid(acc.to(output.dtype.element_ty).to(tl.float32))
    x = tl.load(
        xn + rows[:, None] * stride_xn_m + gate_cols[None, :] * stride_xn_n,
        rows[:, None] < num_tokens,
        other=0,
    ).to(tl.float32)
    gate = tl.permute(tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    x = tl.permute(tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    x_even, x_odd = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)
    x0, x2 = tl.split(x_even)
    x1, x3 = tl.split(x_odd)
    mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) / HC
    out_cols = tile_h * (BLOCK_N // HC) + tl.arange(0, BLOCK_N // HC)
    tl.store(
        output + rows[:, None] * HIDDEN + out_cols[None, :],
        mixed,
        rows[:, None] < num_tokens,
    )


def hc_up_gate_mix_small_m_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """`hc_up_gate_mix_small_m`: warp MMAs over 32-wide K tiles, 16 hidden
    columns per CTA. Kept here so the check does not import CuTe DSL."""
    width, rank = w_up.shape
    return (
        current_platform.has_device_capability(80)
        and hc_count == 4
        and w_up.dtype in (torch.bfloat16, torch.float16)
        and rank % 32 == 0
        and width % 64 == 0
    )


def hc_up_gate_mix_tcgen05_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    return (
        current_platform.is_device_capability_family(100)
        and hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix")
        and hc_count == 4
        and w_up.dtype == torch.bfloat16
        and tuple(w_up.shape) == (4 * 2560, 320)
    )


def hc_up_gate_mix_tcgen05(
    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """tcgen05 up projection + gate mix for four streams, H=2560, K=320.

    The gate stays in FP32. `w_up` must be a static weight: it is loaded
    before the PDL wait.
    """
    out = xn.new_empty(xn.shape[0], xn.shape[1] // 4)
    torch.ops._C.qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up)
    return out


def hc_up_gate_mix_triton_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """32-wide K tiles and 32 hidden columns per stream per tile."""
    width, rank = w_up.shape
    return (
        hc_count == 4
        and w_up.dtype in (torch.bfloat16, torch.float16)
        and rank % 32 == 0
        and width % 128 == 0
    )


def hc_up_gate_mix_triton(
    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """Triton up projection + gate mix for four streams.

    Rounds the gate to the input dtype before the sigmoid, as F.linear does.
    """
    hidden = xn.shape[1] // 4
    rank = lowrank.shape[1]
    num_tokens = xn.shape[0]
    out = xn.new_empty(num_tokens, hidden)
    block_m, block_k = 64, 32
    if num_tokens <= SM12X_MAX_M:
        # One M block: narrower N tiles put more programs on the card (128 against 64 on
        # an RTX 5090: 5.4 against 6.5 us at M = 48).
        block_n, warps, stages = 64, 8, 3
    else:
        block_n, warps, stages = 128, 4, 4
    grid = (triton.cdiv(num_tokens, block_m) * (xn.shape[1] // block_n),)
    _hc_up_gate_mix_triton_kernel[grid](
        lowrank,
        w_up,
        xn,
        out,
        num_tokens,
        *lowrank.stride(),
        *w_up.stride(),
        *xn.stride(),
        hidden,
        rank,
        block_m,
        block_n,
        block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32)[None, :] * inj[:, None]
    out = res.to(tl.float32) + block.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        # Early at every M on purpose: neutral at large M, faster at small M.
        tl.extra.cuda.gdc_launch_dependents()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(
        block_ptr + row * stride_block + offs_inner,
        mask_inner,
        other=0.0,
    )
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if inj_ptr is None:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if inj_ptr is not None:
        # Loading the weight earlier helps decode but keeps the tile live across
        # the reduction and regresses larger batches, so defer it to the norm.
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    # Eight warps above the decode sizes on SM12x: 14.9 against 17.1 us at M = 909 on an
    # RTX 5090 for the same result (hc_bench.py); at M <= 64 it makes no difference.
    num_warps = (
        8
        if N > SM12X_MAX_M and current_platform.is_device_capability_family(120)
        else 4
    )
    _hc_combine_norm_kernel[(N * hc_count,)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=num_warps,
    )
    return out, y


__all__ = [
    "SM12X_MAX_M",
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu_sm100",
    "hc_down_silu_sm100_supported",
    "hc_down_silu_splitk",
    "hc_down_silu_splitk_supported",
    "hc_gate_mix",
    "hc_silu",
]
