# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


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
    row = pid // NUM_GROUPS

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


def _grouped_gemma_rmsnorm(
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

    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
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

    row = tl.program_id(0)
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


def _hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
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


@triton.jit
def _hc_gate_mix_gathered_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_rank,
    stride_y,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    R3: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """_hc_gate_mix_kernel reading the gate as all-gathered by 4 ranks.

    Rank r's [stream, HC_DIM // 4] block of row `row` is at
    g + r * stride_rank + row * stride_g; logical rank j is physical rank
    R<j>. Same arithmetic as the logical-layout kernel.
    """
    COLS: tl.constexpr = HC_DIM // 4
    row = tl.program_id(0)
    offs_inner = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM
    j = offs_inner // COLS
    rank = tl.where(j == 0, R0, tl.where(j == 1, R1, tl.where(j == 2, R2, R3)))
    base = rank.to(tl.int64) * stride_rank + row * stride_g + offs_inner % COLS
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        g = tl.load(g_ptr + base + stream * COLS, mask, other=0.0)
        x = tl.load(
            x_ptr + row * stride_x + stream * HC_DIM + offs_inner, mask, other=0.0
        )
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def hc_gate_mix_gathered(
    x: torch.Tensor, gathered: torch.Tensor, order: tuple[int, ...]
) -> torch.Tensor:
    """hc_gate_mix(x, gate, 4) where gate is the all-gather of the per-rank
    [rows, stream * HC_DIM // 4] gate blocks, either along rows (rank-major
    [4 * rows, HC_DIM]) or columns ([rows, 4 * HC_DIM]); no permute copy."""
    N, DIM = x.shape
    hc_count = len(order)
    assert hc_count == 4 and x.stride(1) == 1 and gathered.stride(1) == 1
    HC_DIM = DIM // hc_count
    if gathered.shape == (hc_count * N, HC_DIM):
        stride_g, stride_rank = gathered.stride(0), N * gathered.stride(0)
    else:
        assert gathered.shape == x.shape
        stride_g, stride_rank = gathered.stride(0), HC_DIM
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_gathered_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gathered,
        out,
        x.stride(0),
        stride_g,
        stride_rank,
        out.stride(0),
        *order,
        HC_DIM,
        hc_count,
        BLOCK_SIZE,
    )
    return out


@triton.jit
def _hc_gate_mix_local_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    col0,
    COLS: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Columns [col0, col0 + COLS) of _hc_gate_mix_kernel from this rank's
    gate shard g[row] = [stream, COLS]. Same arithmetic per element."""
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        g = tl.load(g_ptr + row * stride_g + stream * COLS + offs, mask, other=0.0)
        x = tl.load(
            x_ptr + row * stride_x + stream * HC_DIM + col0 + offs, mask, other=0.0
        )
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC
    tl.store(y_ptr + row * stride_y + offs, acc, mask)


@triton.jit(do_not_specialize_on_alignment=["rows"])
def _hc_assemble_kernel(
    src_ptr,
    dst_ptr,
    rows,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    R3: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """dst[row, j * COLS + c] = src[R<j> * rows + row, c] (rank-major gather
    to logical column order)."""
    row = tl.program_id(0)
    j = tl.program_id(1)
    rank = tl.where(j == 0, R0, tl.where(j == 1, R1, tl.where(j == 2, R2, R3)))
    for start in tl.static_range(0, COLS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < COLS
        value = tl.load(src_ptr + (rank.to(tl.int64) * rows + row) * COLS + offs, mask)
        tl.store(dst_ptr + row.to(tl.int64) * 4 * COLS + j * COLS + offs, value, mask)


def hc_gate_mix_local(
    x: torch.Tensor, local_gate: torch.Tensor, logical_rank: int, hc_count: int
) -> torch.Tensor:
    """This rank's [rows, HC_DIM // ranks] slice of hc_gate_mix(x, gate)."""
    N, DIM = x.shape
    HC_DIM = DIM // hc_count
    COLS = local_gate.shape[1] // hc_count
    assert x.stride(1) == 1 and local_gate.stride(1) == 1
    out = x.new_empty(N, COLS)
    BLOCK_SIZE = 256
    _hc_gate_mix_local_kernel[(N, triton.cdiv(COLS, BLOCK_SIZE))](
        x,
        local_gate,
        out,
        x.stride(0),
        local_gate.stride(0),
        out.stride(0),
        logical_rank * COLS,
        COLS,
        HC_DIM,
        hc_count,
        BLOCK_SIZE,
    )
    return out


def hc_assemble_ranks(gathered: torch.Tensor, order: tuple[int, ...]) -> torch.Tensor:
    """[ranks * rows, cols] rank-major gather -> [rows, ranks * cols] in
    logical rank order."""
    ranks = len(order)
    assert ranks == 4 and gathered.is_contiguous()
    rows, cols = gathered.shape[0] // ranks, gathered.shape[1]
    out = gathered.new_empty(rows, ranks * cols)
    _hc_assemble_kernel[(rows, ranks)](
        gathered,
        out,
        rows,
        *order,
        cols,
        256,
    )
    return out


@triton.jit
def _hc_packet_silu_kernel(
    src_ptr,
    lora_ptr,
    inj_ptr,
    stride_row,
    stride_rank,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    R3: tl.constexpr,
    WIDTH: tl.constexpr,
    LORA: tl.constexpr,
    INJ: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """From a rank-major packet gather src[rank * rows + row, WIDTH]:
    lora[row, j * LORA + c] = silu(src[R<j>, c] / HC) (as _hc_silu_kernel) and
    inj[row, :] = src[R3, LORA:LORA + INJ] (logical rank 3)."""
    row = tl.program_id(0)
    j = tl.program_id(1)
    rank = tl.where(j == 0, R0, tl.where(j == 1, R1, tl.where(j == 2, R2, R3)))
    offs = tl.arange(0, BLOCK)
    base = src_ptr + rank.to(tl.int64) * stride_rank + row * stride_row
    x = tl.load(base + offs, offs < LORA).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    tl.store(lora_ptr + row.to(tl.int64) * 4 * LORA + j * LORA + offs, y, offs < LORA)
    if j == 3:
        inj = tl.load(base + LORA + offs, offs < INJ)
        tl.store(inj_ptr + row.to(tl.int64) * INJ + offs, inj, offs < INJ)


def hc_packet_silu(
    gathered: torch.Tensor,
    order: tuple[int, ...],
    hc_count: int,
    lora_width: int = 80,
    inj_width: int = 4,
    rank_columns: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(hc_silu(lora), injection) from the row-gathered HC down packet."""
    ranks = len(order)
    assert ranks == 4 and gathered.is_contiguous()
    if rank_columns:
        assert gathered.shape[1] % ranks == 0
        rows, width = gathered.shape[0], gathered.shape[1] // ranks
        stride_row, stride_rank = gathered.stride(0), width
    else:
        assert gathered.shape[0] % ranks == 0
        rows, width = gathered.shape[0] // ranks, gathered.shape[1]
        stride_row, stride_rank = gathered.stride(0), rows * gathered.stride(0)
    assert width >= lora_width + inj_width
    lora = gathered.new_empty(rows, ranks * lora_width)
    inj = gathered.new_empty(rows, inj_width)
    _hc_packet_silu_kernel[(rows, ranks)](
        gathered,
        lora,
        inj,
        stride_row,
        stride_rank,
        *order,
        width,
        lora_width,
        inj_width,
        hc_count,
        triton.next_power_of_2(lora_width),
    )
    return lora, inj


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

    row = tl.program_id(0)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences. Clamp to finite FP16 range (#643).
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * inj[:, None]
    out = tl.clamp(out, -65504.0, 65504.0)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def _hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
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
    PREFETCH_WEIGHT: tl.constexpr = False,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0)
    stream = tl.program_id(1)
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

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    if PREFETCH_WEIGHT:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out_f = res.to(tl.float32) + block.to(tl.float32) * inj
    if out_ptr.dtype.element_ty == tl.float16:
        out_f = tl.clamp(out_f, -65504.0, 65504.0)
    out = out_f.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    # Keep the two-axis reduction: flattening the padded tile is ~40% slower
    # at decode sizes.
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # Decode can hide this load behind combine/reduction. Keep prefill's
    # deferred load: the longer live range regresses larger batches.
    if not PREFETCH_WEIGHT:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    if (
        N >= 32
        and hc_count == 4
        and hc_dim in (2048, 2560)
        and residual.dtype == torch.float16
        and block_output.dtype == torch.float16
        and injection_logits.dtype == torch.float16
        and norm_weight.dtype == torch.float16
        and residual.is_contiguous()
        and block_output.is_contiguous()
        and injection_logits.is_contiguous()
        and current_platform.is_device_capability(70)
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if has_sm70_flashnext_prefill_ops() and hasattr(
            torch.ops.vllm_sm70_fn_prefill, "hc_combine_norm_h2048"
        ):
            torch.ops.vllm_sm70_fn_prefill.hc_combine_norm_h2048(
                out,
                y,
                residual,
                block_output,
                injection_logits,
                norm_weight,
                float(eps),
            )
            return out, y
    # The M=1 SM70 path is register-bound with the generic 512-wide tile.
    # A 1024-wide tile keeps identical reduction/rounding results and is
    # measurably faster on V100; retain the generic tile for larger batches.
    sm70_decode = N == 1 and current_platform.is_device_capability(70)
    BLOCK_SIZE = 1024 if sm70_decode else 512
    _hc_combine_norm_kernel[(N, hc_count)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
        PREFETCH_WEIGHT=(
            current_platform.is_device_capability(70)
            and N in (1, 5, 10, 20, 40)
            and hc_dim in (2048, 2560)
            and hc_count == 4
            and residual.dtype == torch.float16
        ),
        num_warps=4,
    )
    return out, y


def _same_shape_fake(x: torch.Tensor, *args) -> torch.Tensor:
    return x.new_empty(x.shape)


def _hc_gate_mix_fake(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del gate
    return x.new_empty((x.shape[0], x.shape[1] // hc_count))


def _hc_combine_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection_logits, hc_count
    return residual.new_empty(residual.shape)


def _hc_combine_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection_logits, norm_weight, eps, hc_count
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="qwen4_exp_grouped_gemma_rmsnorm",
    op_func=_grouped_gemma_rmsnorm,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_silu",
    op_func=_hc_silu,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_gate_mix",
    op_func=_hc_gate_mix,
    fake_impl=_hc_gate_mix_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_combine",
    op_func=_hc_combine,
    fake_impl=_hc_combine_fake,
)
direct_register_custom_op(
    op_name="qwen4_exp_hc_combine_norm",
    op_func=_hc_combine_norm,
    fake_impl=_hc_combine_norm_fake,
)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_grouped_gemma_rmsnorm(x, weight, eps, num_groups)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_silu(x, hc_count)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_hc_combine(
        residual, block_output, injection_logits, hc_count
    )


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.qwen4_exp_hc_combine_norm(
        residual,
        block_output,
        injection_logits,
        norm_weight,
        eps,
        hc_count,
    )


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_assemble_ranks",
    "hc_gate_mix_gathered",
    "hc_gate_mix_local",
    "hc_packet_silu",
    "hc_silu",
]
