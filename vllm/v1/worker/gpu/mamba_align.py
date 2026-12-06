# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 GPU state migration for hybrid Mamba ``align`` prefix caching.

This is the narrow Model Runner V2 portion of upstream vLLM PR #42406.  It is
kept separate from :mod:`vllm.v1.worker.mamba_utils` because that module also
owns this tree's V1 DDTree state-selection compatibility path.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

# Temporal states are much larger than conv states. Splitting their byte range
# keeps block-boundary copies from serializing on one CTA at small batch sizes.
_TEMPORAL_TILES = 16


@triton.jit
def _copy_mamba_state_to_block_id(
    state_idx,
    block_table_row,
    src_col,
    dst_block_id,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_REPLAY: tl.constexpr = False,
):
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx).to(tl.int64)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx).to(tl.int64)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table += block_table_row * block_table_stride_req

    dst_addr = state_base_addr + dst_block_id.to(tl.int64) * state_block_stride
    is_conv_state = conv_width > 0

    if is_conv_state:
        # Conv states are small and may be shifted left within the same block.
        # One CTA owns the copy so a block-local barrier can make each chunk
        # memmove-safe before lower addresses overwrite overlapping input.
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table + src_col).to(tl.int64)
        token_bytes = state_inner_size * state_elem_size
        src_addr = (
            state_base_addr
            + src_block_id * state_block_stride
            + token_bias.to(tl.int64) * token_bytes
        )
        copy_size = (conv_width - token_bias).to(tl.int64) * token_bytes
        tile_start = copy_size * 0
        tile_end = copy_size
        is_left_overlap = (dst_addr < src_addr) & (dst_addr + copy_size > src_addr)
    else:
        # Temporal state chooses the accepted speculative column.
        if TEMPORAL_REPLAY:
            src_block_id = tl.load(block_table + src_col).to(tl.int64)
            if src_block_id == dst_block_id:
                return
        else:
            src_block_id = tl.load(block_table + src_col + token_bias).to(tl.int64)
        src_addr = state_base_addr + src_block_id * state_block_stride
        copy_size = state_inner_size * state_elem_size
        bytes_per_tile = (copy_size + TEMPORAL_TILES - 1) // TEMPORAL_TILES
        tile_start = tile_idx.to(tl.int64) * bytes_per_tile
        tile_end = tl.minimum(tile_start + bytes_per_tile, copy_size)
        is_left_overlap = False

    offsets = tl.arange(0, COPY_BLOCK_SIZE)
    for chunk_start in range(tile_start, tile_end, COPY_BLOCK_SIZE):
        byte_offsets = chunk_start + offsets
        mask = byte_offsets < tile_end
        src = (src_addr + byte_offsets).to(tl.pointer_type(tl.uint8))
        dst = (dst_addr + byte_offsets).to(tl.pointer_type(tl.uint8))
        data = tl.load(src, mask=mask)
        if is_left_overlap:
            tl.debug_barrier()
        tl.store(dst, data, mask=mask)


@triton.jit
def _copy_mamba_state_block(
    state_idx,
    block_table_row,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_REPLAY: tl.constexpr = False,
):
    """Copy one SD-layout conv or temporal state using V1 align semantics.

    With TEMPORAL_REPLAY the temporal state has no speculative columns: the
    source column holds the committed state, and the verifier replays the
    accepted tokens itself.
    """
    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table += block_table_row * block_table_stride_req
    dst_block_id = tl.load(block_table + dst_col).to(tl.int64)
    _copy_mamba_state_to_block_id(
        state_idx,
        block_table_row,
        src_col,
        dst_block_id,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        TEMPORAL_TILES,
        TEMPORAL_REPLAY,
    )


@triton.jit
def preprocess_mamba_align_fused_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    token_bias_ptr,
    num_reqs,
    BLOCK_SIZE: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    batch_num_accepted_out_ptr=None,
    num_reqs_padded=0,
):
    """Advance running state columns and emit any required pre-copy inputs."""
    rows = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = rows < num_reqs
    req_indices = tl.load(idx_mapping_ptr + rows, mask=mask, other=0)

    state_idx = tl.load(state_idx_ptr + req_indices, mask=mask, other=-1)
    num_computed = tl.load(num_computed_tokens_ptr + req_indices, mask=mask, other=0)
    # A new request is seeded here, after the resolved MambaSpec is available.
    # cache_config.block_size can be smaller than the actual Mamba block when
    # an FP16 DFlash cache shares the hybrid page pool, so add_request cannot
    # derive the state column from the global cache block size.
    seeded_state_idx = (num_computed + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    state_idx = tl.where(state_idx == -2, seeded_state_idx, state_idx)
    num_accepted = tl.load(num_accepted_tokens_ptr + req_indices, mask=mask, other=1)
    token_bias = tl.maximum(num_accepted - 1, 0)
    tl.store(src_col_ptr + req_indices, state_idx, mask=mask)
    tl.store(token_bias_ptr + req_indices, token_bias, mask=mask)

    query_start = tl.load(query_start_loc_ptr + rows, mask=mask, other=0)
    query_end = tl.load(query_start_loc_ptr + rows + 1, mask=mask, other=0)
    computed_after = num_computed + query_end - query_start
    new_state_idx = (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    tl.store(state_idx_ptr + req_indices, new_state_idx, mask=mask)
    crossed_boundary = (state_idx >= 0) & (state_idx != new_state_idx)
    # Ordinary one-token decode reads the canonical recurrent state. After a
    # speculative step, materialize the accepted slot there even if the request
    # stays in the same Mamba block; the non-spec kernels cannot select it.
    single_token_tail = (query_end - query_start == 1) & (token_bias > 0)
    reset_accepted = crossed_boundary | single_token_tail
    tl.store(
        num_accepted_tokens_ptr + req_indices,
        1,
        mask=mask & reset_accepted,
    )
    if batch_num_accepted_out_ptr is not None:
        out_mask = rows < num_reqs_padded
        post_accepted = tl.where(mask & ~reset_accepted, num_accepted, 1)
        tl.store(batch_num_accepted_out_ptr + rows, post_accepted, mask=out_mask)


@triton.jit
def _precopy_mamba_align_kernel(
    state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_REPLAY: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(state_idx_ptr + req_idx)
    token_bias = tl.load(token_bias_ptr + req_idx)
    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    single_token_tail = query_end - query_start == 1 and token_bias > 0
    if src_col < 0 or (src_col == dst_col and not single_token_tail):
        return
    _copy_mamba_state_block(
        state_idx,
        req_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        TEMPORAL_TILES,
        TEMPORAL_REPLAY,
    )


@triton.jit
def _postprocess_mamba_align_kernel(
    num_accepted_snapshot_ptr,
    num_accepted_out_ptr,
    state_idx_ptr,
    new_num_computed_tokens_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    idx_mapping_ptr,
    decode_ckpt_slots_ptr,
    spec_verified_ptr,
    num_reqs,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    COPY_BLOCK_SIZE: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_REPLAY: tl.constexpr,
    HAS_DECODE_CKPT: tl.constexpr = False,
    DECODE_CKPT_MAX_REQS: tl.constexpr = 0,
):
    batch_idx = tl.program_id(0)
    state_meta_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return

    num_accepted = tl.load(num_accepted_snapshot_ptr + req_idx)
    src_col = tl.load(state_idx_ptr + req_idx)
    new_num_computed = tl.load(new_num_computed_tokens_ptr + req_idx)
    num_tokens_running_state = new_num_computed - num_accepted + 1
    aligned_new_computed = (new_num_computed // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
    if aligned_new_computed >= num_tokens_running_state:
        token_bias = aligned_new_computed - num_tokens_running_state
        dst_col = aligned_new_computed // MAMBA_BLOCK_SIZE - 1
        if src_col == dst_col and state_meta_idx == 0 and tile_idx == 0:
            tl.store(num_accepted_out_ptr + req_idx, 1)
        skip_full = src_col == dst_col and token_bias == 0
        # Constexpr guard first: the load only exists in replay specializations.
        if TEMPORAL_REPLAY:
            skip_full = skip_full | (
                tl.load(state_conv_widths_ptr + state_meta_idx) == 0
            )
        if not skip_full:
            _copy_mamba_state_block(
                state_meta_idx,
                req_idx,
                src_col,
                dst_col,
                token_bias,
                block_table_ptrs_ptr,
                block_table_stride_req,
                state_base_addrs_ptr,
                state_block_strides_ptr,
                state_elem_sizes_ptr,
                state_inner_sizes_ptr,
                state_conv_widths_ptr,
                state_group_indices_ptr,
                tile_idx,
                COPY_BLOCK_SIZE,
                TEMPORAL_TILES,
                TEMPORAL_REPLAY,
            )

    if HAS_DECODE_CKPT:
        aligned_64 = (new_num_computed // 64) * 64
        if (
            aligned_64 >= num_tokens_running_state
            and aligned_64 > 0
            and aligned_64 % MAMBA_BLOCK_SIZE != 0
            and num_accepted < 64
            and src_col >= 0
        ):
            parity = (aligned_64 // 64) & 1
            group_idx = tl.load(state_group_indices_ptr + state_meta_idx).to(tl.int64)
            ckpt_dst_id = tl.load(
                decode_ckpt_slots_ptr
                + (group_idx * DECODE_CKPT_MAX_REQS + req_idx) * 2
                + parity
            ).to(tl.int64)
            if ckpt_dst_id >= 0:
                bias_64 = aligned_64 - num_tokens_running_state
                skip_ckpt = False
                if TEMPORAL_REPLAY:
                    was_spec = tl.load(spec_verified_ptr + req_idx) != 0
                    if was_spec:
                        skip_ckpt = tl.load(state_conv_widths_ptr + state_meta_idx) == 0
                if not skip_ckpt:
                    _copy_mamba_state_to_block_id(
                        state_meta_idx,
                        req_idx,
                        src_col,
                        ckpt_dst_id,
                        bias_64,
                        block_table_ptrs_ptr,
                        block_table_stride_req,
                        state_base_addrs_ptr,
                        state_block_strides_ptr,
                        state_elem_sizes_ptr,
                        state_inner_sizes_ptr,
                        state_conv_widths_ptr,
                        state_group_indices_ptr,
                        tile_idx,
                        COPY_BLOCK_SIZE,
                        TEMPORAL_TILES,
                        TEMPORAL_REPLAY,
                    )


def run_mamba_align_precopy(
    ctx: MambaSpecDecodeGPUContext,
    num_reqs: int,
    state_idx: torch.Tensor,
    src_col: torch.Tensor,
    token_bias: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    if num_reqs == 0 or not ctx.is_initialized:
        return
    grid = (num_reqs, ctx.num_states, _TEMPORAL_TILES)
    temporal_replay = bool(getattr(ctx, "temporal_replay", False))
    _precopy_mamba_align_kernel[grid](
        state_idx,
        src_col,
        token_bias,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        idx_mapping,
        query_start_loc,
        num_reqs,
        COPY_BLOCK_SIZE=1024,
        TEMPORAL_TILES=_TEMPORAL_TILES,
        TEMPORAL_REPLAY=temporal_replay,
    )


def run_mamba_align_postprocess(
    ctx: MambaSpecDecodeGPUContext,
    num_reqs: int,
    num_accepted_tokens: torch.Tensor,
    state_idx: torch.Tensor,
    new_num_computed_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    decode_ckpt_slots: torch.Tensor | None = None,
    spec_verified: torch.Tensor | None = None,
) -> None:
    if num_reqs == 0 or not ctx.is_initialized:
        return
    # Snapshot the decision array because one program may reset a request's
    # output count while programs copying other state tensors still read it.
    snapshot = ctx.num_accepted_tokens_out
    snapshot.copy_(num_accepted_tokens)
    temporal_replay = bool(getattr(ctx, "temporal_replay", False))
    has_decode_ckpt = (
        decode_ckpt_slots is not None
        and ctx.block_size >= 128
        and (not temporal_replay or spec_verified is not None)
    )
    grid = (num_reqs, ctx.num_states, _TEMPORAL_TILES)
    _postprocess_mamba_align_kernel[grid](
        snapshot,
        num_accepted_tokens,
        state_idx,
        new_num_computed_tokens,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        idx_mapping,
        decode_ckpt_slots if has_decode_ckpt else state_idx,
        spec_verified if (has_decode_ckpt and spec_verified is not None) else state_idx,
        num_reqs,
        MAMBA_BLOCK_SIZE=ctx.block_size,
        COPY_BLOCK_SIZE=1024,
        TEMPORAL_TILES=_TEMPORAL_TILES,
        TEMPORAL_REPLAY=temporal_replay,
        HAS_DECODE_CKPT=has_decode_ckpt,
        DECODE_CKPT_MAX_REQS=(
            decode_ckpt_slots.shape[1] if decode_ckpt_slots is not None else 0
        ),
    )
