# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged side-cache ownership and metadata for Qwen4Exp QSA.

Each QSA layer keeps a fixed circular buffer of raw index keys (the
compressor state) and one compressed key. MRoPE models pack exact three-axis
positions beside the raw keys; text models derive group positions from
logical positions. The compressor state uses one block per request, while
the compressed owner uses ``MLAAttentionSpec.compress_ratio`` so its block
table follows the main KV-cache lifecycle. Their physical tensor storage is
shared by the generic cache-layout planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import ClassVar

import torch
from torch import nn

from vllm.config import CacheConfig, VllmConfig
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    KVCacheSpec,
    MLAAttentionSpec,
)


def canonical_qsa_rope_positions(positions: torch.Tensor) -> torch.Tensor:
    """Return exact per-token positions as ``[tokens, 1, 3]`` int64 rows."""

    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    elif positions.ndim != 2 or positions.shape[0] not in (1, 3):
        raise ValueError("QSA RoPE positions must be [tokens] or [1|3, tokens]")
    if positions.shape[0] == 1:
        positions = positions.expand(3, -1)
    return positions.transpose(0, 1).unsqueeze(1).to(torch.int64)


def _logical_positions(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if num_tokens == 0:
        return seq_lens.new_empty((0,), dtype=torch.int64)
    arange = torch.arange(num_tokens, device=query_start_loc.device)
    requests = token_to_req[:num_tokens].long()
    query_lens = torch.diff(query_start_loc)
    within_query = arange - query_start_loc.index_select(0, requests)
    return (
        seq_lens.index_select(0, requests).long()
        - query_lens.index_select(0, requests).long()
        + within_query.long()
    )


def _outside_device_query(
    query_start_loc: torch.Tensor,
    token_to_req: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Tokens that the device query offsets do not give to their request.

    A graph that replays fewer live requests than it captured keeps its host
    view of the batch; the padding rows are then only visible on the device,
    as queries that start and end at the live token count.
    """
    tokens = torch.arange(num_tokens, device=query_start_loc.device)
    num_reqs = query_start_loc.shape[0] - 1
    if num_reqs <= 0:
        return torch.ones_like(tokens, dtype=torch.bool)
    requests = token_to_req[:num_tokens].to(
        device=query_start_loc.device, dtype=torch.long
    )
    requests = requests.clamp(0, num_reqs - 1)
    return (tokens < query_start_loc.index_select(0, requests)) | (
        tokens >= query_start_loc.index_select(0, requests + 1)
    )


def _logical_to_physical_qsa_slots(
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    if block_size <= 0:
        raise ValueError("QSA cache block size must be positive")
    if block_table.ndim != 2:
        raise ValueError("QSA block table must be two-dimensional")
    if request_indices.shape != logical_positions.shape:
        request_indices = torch.broadcast_to(request_indices, logical_positions.shape)

    requests = request_indices.to(device=block_table.device, dtype=torch.long)
    positions = logical_positions.to(device=block_table.device, dtype=torch.long)
    valid = (requests >= 0) & (requests < block_table.shape[0]) & (positions >= 0)
    logical_blocks = torch.div(
        positions.clamp_min(0), block_size, rounding_mode="floor"
    )
    valid &= logical_blocks < block_table.shape[1]
    safe_requests = requests.clamp(0, max(block_table.shape[0] - 1, 0))
    safe_blocks = logical_blocks.clamp(0, max(block_table.shape[1] - 1, 0))
    if not all(block_table.shape):
        return torch.full_like(positions, PAD_SLOT_ID)
    physical_blocks = block_table[safe_requests, safe_blocks].long()
    valid &= physical_blocks >= 0
    slots = physical_blocks * block_size + positions.remainder(block_size)
    return torch.where(valid, slots, PAD_SLOT_ID)


def circular_qsa_slot_mapping(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    compressor_state_size: int,
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map each request to its fixed physical block as a circular token ring."""

    if compressor_state_size <= 0:
        raise ValueError("QSA circular buffer size must be positive")
    if block_table.ndim != 2:
        raise ValueError("QSA block table must be two-dimensional")

    requests = token_to_req.to(device=block_table.device, dtype=torch.long)
    positions = logical_positions.to(device=block_table.device, dtype=torch.long)
    if not all(block_table.shape):
        slots = torch.full_like(positions, PAD_SLOT_ID)
    else:
        valid = (requests >= 0) & (requests < block_table.shape[0]) & (positions >= 0)
        safe_requests = requests.clamp(0, block_table.shape[0] - 1)
        physical_blocks = block_table[safe_requests, 0].long()
        valid &= physical_blocks >= 0
        slots = physical_blocks * compressor_state_size + positions.remainder(
            compressor_state_size
        )
        slots = torch.where(valid, slots, PAD_SLOT_ID)

    if query_start_loc is not None:
        if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
            raise ValueError("QSA query starts must contain a terminal offset")
        query_start_loc = query_start_loc.to(block_table.device)
        num_requests = query_start_loc.shape[0] - 1
        safe_requests = requests.clamp(0, num_requests - 1)
        request_ends = query_start_loc.index_select(0, safe_requests + 1)
        rows = torch.arange(slots.numel(), device=slots.device)
        keep = (
            (requests >= 0)
            & (requests < num_requests)
            & (rows + compressor_state_size >= request_ends)
        )
        slots = torch.where(keep, slots, PAD_SLOT_ID)

    slots = slots.to(torch.int64)
    if out is not None:
        out.fill_(PAD_SLOT_ID)
        out[: slots.numel()].copy_(slots)
        return out[: slots.numel()]
    return slots


def compressed_qsa_slot_mapping(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    storage_block_size: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build boundary-only slots for an ``MLAAttentionSpec`` QSA cache."""

    if storage_block_size <= 0 or compress_ratio <= 0:
        raise ValueError("QSA block size and compression ratio must be positive")
    compressed_positions = torch.div(
        logical_positions.clamp_min(0), compress_ratio, rounding_mode="floor"
    )
    slots = _logical_to_physical_qsa_slots(
        block_table,
        token_to_req,
        compressed_positions,
        storage_block_size,
    )
    valid = (logical_positions >= 0) & (
        (logical_positions + 1).remainder(compress_ratio) == 0
    )
    slots = torch.where(valid, slots, PAD_SLOT_ID).to(torch.int64)
    if out is not None:
        out.fill_(PAD_SLOT_ID)
        out[: slots.numel()].copy_(slots)
        return out[: slots.numel()]
    return slots


@cache
def _metadata_launch_pdl() -> bool:
    return current_platform.is_arch_support_pdl()


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_mapped_tokens",
        "num_tokens",
        "max_num_work",
        "num_search_steps",
        "work_search_steps",
        "bt_rows",
    ]
)
def _build_qsa_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    raw_block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    slot_mapping_ptr,
    k_work_metadata_ptr,
    block_table_stride_0: tl.constexpr,
    block_table_stride_1: tl.constexpr,
    raw_block_table_stride_0: tl.constexpr,
    raw_block_table_stride_1: tl.constexpr,
    num_reqs,
    num_mapped_tokens,
    num_tokens,
    max_num_work,
    num_search_steps,
    work_search_steps,
    bt_rows,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    num_block_table_columns: tl.constexpr,
    BT_EXPANSION: tl.constexpr,
    IGNORE_COMMON_SLOT_MASK: tl.constexpr,
    MAP_PLAIN_SLOT: tl.constexpr,
    launch_pdl: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
    REQUEST_SCAN_SIZE: tl.constexpr,
    WORK_BLOCK_SIZE: tl.constexpr,
    BT_BLOCK_SIZE: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)

    # Fuse canonical block-table downsampling into the metadata kernel so we
    # avoid a separate torch.div launch before QSA metadata construction.
    if BT_EXPANSION > 1 and num_block_table_columns > 0:
        bt_total = bt_rows * num_block_table_columns
        bt_idx = pid * BT_BLOCK_SIZE + tl.arange(0, BT_BLOCK_SIZE)
        bt_mask = bt_idx < bt_total
        if pid * BT_BLOCK_SIZE < bt_total:
            bt_row = bt_idx // num_block_table_columns
            bt_col = bt_idx % num_block_table_columns
            raw_val = tl.load(
                raw_block_table_ptr
                + bt_row * raw_block_table_stride_0
                + (bt_col * BT_EXPANSION) * raw_block_table_stride_1,
                mask=bt_mask,
                other=0,
            )
            canon_val = tl.where(
                raw_val >= 0,
                raw_val // BT_EXPANSION,
                (raw_val - BT_EXPANSION + 1) // BT_EXPANSION,
            )
            tl.store(
                block_table_ptr
                + bt_row * block_table_stride_0
                + bt_col * block_table_stride_1,
                canon_val,
                mask=bt_mask,
            )

    if pid * TOKEN_BLOCK_SIZE < num_tokens:
        token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
        store_mask = token_idx < num_tokens
        mapped = token_idx < num_mapped_tokens
        search_token_idx = tl.minimum(token_idx, num_mapped_tokens - 1)
        request_idx = tl.zeros((TOKEN_BLOCK_SIZE,), tl.int32)
        # Find the last query start at or before each token. The dynamic loop
        # avoids compiling a kernel variant for every ceil(log2(num_reqs)).
        for step in tl.range(0, num_search_steps):
            candidate = request_idx + (1 << (num_search_steps - step - 1))
            valid_candidate = candidate < num_reqs
            candidate_start = tl.load(
                query_start_loc_ptr + candidate,
                mask=valid_candidate,
                other=num_mapped_tokens + 1,
            )
            advance = valid_candidate & (candidate_start <= search_token_idx)
            request_idx = tl.where(advance, candidate, request_idx)
        query_start = tl.load(query_start_loc_ptr + request_idx, mask=mapped, other=0)
        query_end = tl.load(query_start_loc_ptr + request_idx + 1, mask=mapped, other=0)
        seq_len = tl.load(seq_lens_ptr + request_idx, mask=mapped, other=0)
        logical_position = seq_len - (query_end - query_start) + token_idx - query_start
        logical_position = tl.where(mapped, logical_position, -1)
        tl.store(
            token_to_req_ptr + token_idx,
            tl.where(mapped, request_idx, 0),
            mask=store_mask,
        )
        tl.store(
            logical_positions_ptr + token_idx,
            logical_position,
            mask=store_mask,
        )

        # circular_buffer_size is constexpr, so each builder instance compiles
        # out the other QSA cache owner's slot-mapping rule.
        if circular_buffer_size > 0:
            valid = (
                mapped
                & (logical_position >= 0)
                & (token_idx + circular_buffer_size >= query_end)
                & (num_block_table_columns > 0)
            )
            physical_block = tl.load(
                block_table_ptr + request_idx * block_table_stride_0,
                mask=valid,
                other=-1,
            )
            valid &= physical_block >= 0
            slot = physical_block * circular_buffer_size + (
                logical_position % circular_buffer_size
            )
        elif MAP_PLAIN_SLOT:
            logical_block = tl.maximum(logical_position, 0) // storage_block_size
            # num_mapped_tokens is a host count. A graph replays the count of
            # its capture, so with fewer live requests it still covers the
            # padding rows; only the device offsets show their empty queries
            # (query_end <= token_idx). Such a row must not own a slot: its
            # block-table row is whatever the last request there left behind.
            valid = (
                mapped
                & (token_idx < query_end)
                & (logical_position >= 0)
                & (logical_block < num_block_table_columns)
            )
            physical_block = tl.load(
                block_table_ptr
                + request_idx * block_table_stride_0
                + logical_block * block_table_stride_1,
                mask=valid,
                other=-1,
            )
            valid &= physical_block >= 0
            slot = physical_block * storage_block_size + (
                logical_position % storage_block_size
            )
        elif compress_ratio != 1:
            compressed_position = tl.maximum(logical_position, 0) // compress_ratio
            logical_block = compressed_position // storage_block_size
            valid = (
                mapped
                & (logical_position >= 0)
                & ((logical_position + 1) % compress_ratio == 0)
                & (logical_block < num_block_table_columns)
            )
            if BT_EXPANSION > 1:
                raw_physical_block = tl.load(
                    raw_block_table_ptr
                    + request_idx * raw_block_table_stride_0
                    + (logical_block * BT_EXPANSION) * raw_block_table_stride_1,
                    mask=valid,
                    other=-1,
                )
                physical_block = tl.where(
                    raw_physical_block >= 0,
                    raw_physical_block // BT_EXPANSION,
                    (raw_physical_block - BT_EXPANSION + 1) // BT_EXPANSION,
                )
            else:
                physical_block = tl.load(
                    block_table_ptr
                    + request_idx * block_table_stride_0
                    + logical_block * block_table_stride_1,
                    mask=valid,
                    other=-1,
                )
            valid &= physical_block >= 0
            if not IGNORE_COMMON_SLOT_MASK:
                valid &= (
                    tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1)
                    >= 0
                )
            slot = physical_block * storage_block_size + (
                compressed_position % storage_block_size
            )
        if (circular_buffer_size > 0) or (compress_ratio != 1) or MAP_PLAIN_SLOT:
            tl.store(
                slot_mapping_ptr + token_idx,
                tl.where(valid, slot, -1),
                mask=store_mask,
            )
    work_tile_start = pid * WORK_BLOCK_SIZE
    has_work_tile = work_tile_start < max_num_work
    if k_work_metadata_ptr is not None and has_work_tile:
        # Every work CTA builds the request prefix in registers. Recomputing this
        # small vector lets CTAs write disjoint work tiles without a grid barrier.
        requests = tl.arange(0, REQUEST_SCAN_SIZE)
        valid_request = requests < num_reqs
        request_query_start = tl.load(
            query_start_loc_ptr + requests, mask=valid_request, other=0
        )
        request_query_end = tl.load(
            query_start_loc_ptr + requests + 1, mask=valid_request, other=0
        )
        request_seq_len = tl.load(seq_lens_ptr + requests, mask=valid_request, other=0)
        request_query_len = request_query_end - request_query_start
        chunk_start = request_seq_len - request_query_len
        num_groups = request_seq_len // compress_ratio - chunk_start // compress_ratio
        # Nonempty requests need one item even without a completed compression
        # group because work item zero also commits the current raw-K suffix.
        work_counts = tl.where(request_query_len > 0, tl.maximum(num_groups, 1), 0)
        work_ends = tl.cumsum(tl.where(valid_request, work_counts, 0), axis=0)
        total_work = tl.sum(tl.where(valid_request, work_counts, 0), axis=0)
        work_offsets = tl.arange(0, WORK_BLOCK_SIZE)
        work = work_tile_start + work_offsets
        in_bounds = work < max_num_work
        active = in_bounds & (work < total_work)
        request = tl.zeros((WORK_BLOCK_SIZE,), dtype=tl.int32)
        # Request zero starts at zero for every active work item. Descending
        # steps find the last request starting at or before this item.
        for step_idx in tl.range(0, work_search_steps):
            step = 1 << (work_search_steps - step_idx - 1)
            candidate = request + step
            valid_candidate = candidate < num_reqs
            candidate_start = tl.gather(work_ends, candidate - 1, 0)
            advance = active & valid_candidate & (candidate_start <= work)
            request = tl.where(advance, candidate, request)

        if launch_pdl:
            # Let the dependent grid start launch setup while these CTAs finish
            # stores; its gdc_wait still orders access to the completed metadata.
            tl.extra.cuda.gdc_launch_dependents()

        owner_work_start = tl.gather(work_ends, tl.maximum(request - 1, 0), 0)
        owner_work_start = tl.where(request == 0, 0, owner_work_start)
        work_in_request = work - owner_work_start
        tl.store(
            k_work_metadata_ptr + work * 2,
            tl.where(active, request, -1),
            mask=in_bounds,
        )
        tl.store(
            k_work_metadata_ptr + work * 2 + 1,
            tl.where(active, work_in_request, -1),
            mask=in_bounds,
        )

    else:
        if launch_pdl:
            # A dependent grid launches only after every CTA has signaled.
            tl.extra.cuda.gdc_launch_dependents()


def build_qsa_metadata_triton(
    common_attn_metadata: CommonAttentionMetadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    ignore_common_slot_mask: bool = False,
    map_plain_slot: bool = False,
    block_table_override: torch.Tensor | None = None,
    raw_block_table: torch.Tensor | None = None,
    bt_expansion: int = 1,
    request_scan_size: int | None = None,
    launch_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build QSA side-cache and optional pre-indexer work metadata."""
    num_tokens = common_attn_metadata.num_actual_tokens
    # Graph padding can extend query offsets beyond the token metadata views.
    qsl_cpu = common_attn_metadata.query_start_loc_cpu
    qsl_last = int(qsl_cpu.numpy()[-1]) if not qsl_cpu.is_cuda else int(qsl_cpu[-1])
    num_mapped_tokens = qsl_last if qsl_last < num_tokens else num_tokens
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    slot_mapping = slot_mapping_buffer[:num_tokens]
    num_reqs = common_attn_metadata.query_start_loc.shape[0] - 1
    assert num_reqs > 0

    if k_work_metadata_buffer is not None:
        if request_scan_size is None:
            if request_capacity is None:
                request_capacity = num_reqs
            assert request_capacity >= num_reqs
            # Pad for tl.arange while keeping the scan width stable across live batches.
            request_scan_size = 1 << (request_capacity - 1).bit_length()
        max_num_work = k_work_metadata_buffer.shape[0]
    else:
        request_scan_size = 1
        max_num_work = 0

    if num_tokens == 0 and k_work_metadata_buffer is None and bt_expansion <= 1:
        return token_to_req, logical_positions, slot_mapping

    block_table = (
        common_attn_metadata.block_table_tensor
        if block_table_override is None
        else block_table_override
    )
    raw_bt = block_table if raw_block_table is None else raw_block_table
    bt_rows = block_table.shape[0] if bt_expansion > 1 else 0
    num_bt_blocks = cdiv(bt_rows * block_table.shape[1], 256) if bt_expansion > 1 else 0
    num_search_steps = (num_reqs - 1).bit_length()
    work_search_steps = num_search_steps
    # The same grid covers token tiles, work tiles, and optional block-table
    # canonicalization tiles.
    num_token_blocks = cdiv(num_tokens, 128)
    num_work_blocks = (
        cdiv(max_num_work, 256) if k_work_metadata_buffer is not None else 0
    )
    grid_blocks = max(num_token_blocks, num_work_blocks, num_bt_blocks, 1)
    _build_qsa_metadata_kernel[(grid_blocks,)](
        common_attn_metadata.query_start_loc,
        common_attn_metadata.seq_lens,
        common_attn_metadata.slot_mapping,
        block_table,
        raw_bt,
        token_to_req,
        logical_positions,
        slot_mapping,
        k_work_metadata_buffer,
        block_table.stride(0),
        block_table.stride(1),
        raw_bt.stride(0),
        raw_bt.stride(1),
        num_reqs,
        num_mapped_tokens,
        num_tokens,
        max_num_work,
        num_search_steps,
        work_search_steps,
        bt_rows,
        storage_block_size,
        compress_ratio,
        circular_buffer_size,
        block_table.shape[1],
        BT_EXPANSION=bt_expansion,
        IGNORE_COMMON_SLOT_MASK=ignore_common_slot_mask,
        MAP_PLAIN_SLOT=map_plain_slot,
        launch_pdl=_metadata_launch_pdl() if launch_pdl is None else launch_pdl,
        TOKEN_BLOCK_SIZE=128,
        REQUEST_SCAN_SIZE=request_scan_size,
        WORK_BLOCK_SIZE=256,
        BT_BLOCK_SIZE=256,
        num_warps=4,
    )
    if circular_buffer_size == 0 and compress_ratio == 1 and not map_plain_slot:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    return token_to_req, logical_positions, slot_mapping


def _build_qsa_metadata_torch(
    common_attn_metadata: CommonAttentionMetadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    ignore_common_slot_mask: bool = False,
    map_plain_slot: bool = False,
    block_table_override: torch.Tensor | None = None,
    raw_block_table: torch.Tensor | None = None,
    bt_expansion: int = 1,
    request_scan_size: int | None = None,
    launch_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del request_capacity, request_scan_size, launch_pdl
    block_table = (
        common_attn_metadata.block_table_tensor
        if block_table_override is None
        else block_table_override
    )
    if bt_expansion > 1 and raw_block_table is not None:
        torch.div(
            raw_block_table[:, ::bt_expansion],
            bt_expansion,
            rounding_mode="floor",
            out=block_table,
        )
    num_tokens = common_attn_metadata.num_actual_tokens
    # Graph padding can extend query offsets beyond the token metadata views.
    num_mapped_tokens = min(
        int(common_attn_metadata.query_start_loc_cpu[-1]), num_tokens
    )
    logical_positions = logical_positions_buffer[:num_tokens]

    token_to_req = common_attn_metadata.token_to_req_indices(token_to_req_buffer)[
        :num_tokens
    ]
    logical_positions[:num_mapped_tokens].copy_(
        _logical_positions(
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            token_to_req[:num_mapped_tokens],
            num_mapped_tokens,
        )
    )
    if num_mapped_tokens < num_tokens:
        logical_positions[num_mapped_tokens:].fill_(-1)
    if circular_buffer_size > 0:
        slot_mapping = circular_qsa_slot_mapping(
            block_table,
            token_to_req,
            logical_positions,
            circular_buffer_size,
            query_start_loc=common_attn_metadata.query_start_loc,
            out=slot_mapping_buffer,
        )
    elif map_plain_slot:
        slot_mapping = slot_mapping_buffer[:num_tokens]
        slot_mapping.copy_(
            _logical_to_physical_qsa_slots(
                block_table,
                token_to_req,
                logical_positions,
                storage_block_size,
            )
        )
        # As in the kernel: the host count above can cover rows that the
        # device offsets leave as graph padding, and those own no slot.
        slot_mapping.masked_fill_(
            _outside_device_query(
                common_attn_metadata.query_start_loc, token_to_req, num_tokens
            ).to(slot_mapping.device),
            PAD_SLOT_ID,
        )
    elif compress_ratio == 1:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    else:
        slot_mapping = compressed_qsa_slot_mapping(
            block_table,
            token_to_req,
            logical_positions,
            storage_block_size,
            compress_ratio,
            slot_mapping_buffer,
        )
        if not ignore_common_slot_mask:
            slot_mapping.masked_fill_(
                common_attn_metadata.slot_mapping[:num_tokens] < 0, -1
            )
    if k_work_metadata_buffer is not None:
        query_lens = (
            common_attn_metadata.query_start_loc[1:]
            - common_attn_metadata.query_start_loc[:-1]
        )
        chunk_starts = common_attn_metadata.seq_lens - query_lens
        num_work_per_request = (
            common_attn_metadata.seq_lens // compress_ratio
            - chunk_starts // compress_ratio
        )
        num_work_per_request = torch.where(
            query_lens > 0, num_work_per_request.clamp_min(1), 0
        )
        k_start_loc = torch.empty(
            query_lens.shape[0] + 1,
            dtype=torch.int32,
            device=query_lens.device,
        )
        k_start_loc[0] = 0
        torch.cumsum(num_work_per_request, 0, out=k_start_loc[1:])
        work = torch.arange(
            k_work_metadata_buffer.shape[0],
            device=k_work_metadata_buffer.device,
        )
        requests = torch.searchsorted(k_start_loc[1:], work, right=True)
        active = work < k_start_loc[-1]
        work_in_request = (
            work - k_start_loc[requests.clamp_max(query_lens.shape[0] - 1)]
        )
        k_work_metadata_buffer[:, 0].copy_(
            torch.where(active, requests, -1).to(torch.int32)
        )
        k_work_metadata_buffer[:, 1].copy_(
            torch.where(active, work_in_request, -1).to(torch.int32)
        )
    return token_to_req, logical_positions, slot_mapping


# Resolve the fallback outside the per-step metadata hot path.
build_qsa_metadata = (
    build_qsa_metadata_triton if HAS_TRITON else _build_qsa_metadata_torch
)


def _host_max_seq_len(common_attn_metadata) -> int | None:
    """Host upper bound of the step's sequence lengths, or None.

    Some runners report max_model_len as max_seq_len; the per-request host
    upper bound is the tight one when it is available.
    """
    bound = common_attn_metadata.seq_lens_cpu_upper_bound
    if bound is None:
        return None
    n = bound.numel()
    if n == 0:
        return None
    if n == 1:
        return int(bound.item())
    if n <= 32 and not bound.is_cuda:
        return int(max(bound.tolist()))
    return int(bound.max())


@dataclass
class QSAForwardMetadata(AttentionMetadata):
    """Common per-forward metadata for one QSA side cache."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    k_work_metadata: torch.Tensor
    num_actual_tokens: int
    storage_block_size: int
    compress_ratio: int
    # Host copy of query_start_loc. It lets QSA selection split a mixed batch
    # by request without a device synchronization.
    query_start_loc_cpu: torch.Tensor | None = None
    # Host upper bound of seq_lens (bounds prefill scoring without a sync).
    max_seq_len: int | None = None
    # Per-request host upper bounds of seq_lens for multi-request splits.
    seq_lens_cpu_upper_bound: torch.Tensor | None = None


class QSAMetadataBuilder(AttentionMetadataBuilder[QSAForwardMetadata]):
    """Build QSA metadata from vLLM's cache-group-specific common metadata."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    requires_block_table_width: ClassVar[bool] = True
    uses_physical_block_table: ClassVar[bool] = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.is_circular_buffer = isinstance(kv_cache_spec, CircularBufferSpec)
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.has_sharded_main_owner = any(
            "mtp" not in name.split(".") for name in layer_names
        )
        # Under DCP the replicated MTP draft shares the target's KV cache
        # group, so a draft-only builder (the eager draft steps build one) gets
        # the same rank-local block table and ownership-masked slot map as the
        # target. It must convert pages and ignore the ownership mask exactly
        # like a selector with a sharded main owner.
        self.reads_sharded_group = self.has_sharded_main_owner or (
            self.dcp_world_size > 1
            and bool(layer_names)
            and all("mtp" in name.split(".") for name in layer_names)
        )
        if isinstance(kv_cache_spec, MLAAttentionSpec):
            self.compress_ratio = kv_cache_spec.compress_ratio
        else:
            self.compress_ratio = 1
        self.storage_block_size = kv_cache_spec.storage_block_size
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.token_to_req_buffer = torch.empty(
            max_tokens, dtype=torch.int32, device=device
        )
        self.slot_mapping_buffer = torch.empty(
            max_tokens, dtype=torch.int64, device=device
        )
        self.logical_positions_buffer = torch.empty(
            max_tokens, dtype=torch.int64, device=device
        )
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self.request_capacity = max_requests
        if isinstance(kv_cache_spec, MLAAttentionSpec) and self.compress_ratio != 1:
            self.block_table_buffer = torch.empty(
                (max_requests, block_table_width),
                dtype=torch.int32,
                device=device,
            )
        else:
            self.block_table_buffer = torch.empty(
                (0, 0), dtype=torch.int32, device=device
            )
        self._has_block_table_buffer = bool(self.block_table_buffer.numel())
        self._build_k_work = not self.is_circular_buffer and self.compress_ratio != 1
        self._circular_buffer_size = (
            self.kv_cache_spec.block_size if self.is_circular_buffer else 0
        )
        self._request_scan_size = (
            1 << (max_requests - 1).bit_length()
            if self._build_k_work and max_requests > 0
            else 1
        )
        self._launch_pdl = _metadata_launch_pdl()
        self._cached_bt_expansion_key: tuple[int, bool, bool, int] | None = None
        self._cached_bt_expansion: int = 1
        if self._build_k_work:
            max_k_work = (
                max_tokens + (self.compress_ratio - 1) * max_requests
            ) // self.compress_ratio
            self.k_work_metadata_buffer = torch.empty(
                max_k_work, 2, dtype=torch.int32, device=device
            )
        else:
            self.k_work_metadata_buffer = torch.empty(
                0, 2, dtype=torch.int32, device=device
            )

    def _resolve_canonical_block_table(
        self, block_table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Resolve canonical block-table view and virtual expansion factor."""
        if not self._has_block_table_buffer:
            return block_table, block_table, 1
        # A mixed target/draft KV group can expose scheduler-level physical
        # IDs directly, even when a layer's own kernel block is narrower.
        # The buffer was sized for the maximum number of physical pages.
        bt_buf = self.block_table_buffer
        if block_table.shape[1] <= bt_buf.shape[1]:
            return block_table, block_table, 1
        kernel_block_size = getattr(
            self, "kernel_block_size", self.kv_cache_spec.block_size
        )
        exp_key = (
            kernel_block_size,
            bool(self.kv_cache_spec.dcp_sharded),
            bool(self.reads_sharded_group),
            self.dcp_world_size,
        )
        if self._cached_bt_expansion_key == exp_key:
            expansion = self._cached_bt_expansion
        else:
            group_block_size = self.kv_cache_spec.block_size
            # The common block table enumerates the kernel blocks this rank owns.
            # When the group's main K/V is DCP-sharded those entries count local
            # tokens, while a QSA side page declares the global span it covers
            # (see qsa_dcp_block_geometry). Convert that span back to local tokens
            # before deriving the virtual expansion. This applies to a replicated
            # selector sharing a sharded main owner's table just as much as to a
            # sharded page: both read the same local table. The replicated MTP
            # draft keeps its QSA caches replicated but reads that same table.
            table_counts_local_tokens = (
                self.kv_cache_spec.dcp_sharded or self.reads_sharded_group
            )
            if table_counts_local_tokens and self.dcp_world_size > 1:
                if group_block_size % self.dcp_world_size:
                    raise RuntimeError("QSA replicated page must cover whole DCP group")
                group_block_size //= self.dcp_world_size
            if group_block_size % kernel_block_size:
                raise RuntimeError(
                    "QSA scheduler block size must be divisible by the KV-group "
                    "kernel block size"
                )
            expansion = group_block_size // kernel_block_size
            self._cached_bt_expansion_key = exp_key
            self._cached_bt_expansion = expansion
        if expansion == 1:
            return block_table, block_table, 1
        rows = block_table.shape[0]
        # The final physical page can be only partly represented when the
        # maximum sequence length is not a multiple of the virtual expansion.
        # Its first kernel entry still names the physical QSA page.
        columns = (block_table.shape[1] + expansion - 1) // expansion
        if rows > bt_buf.shape[0] or columns > bt_buf.shape[1]:
            raise RuntimeError("QSA canonical block-table buffer is too small")
        canonical = bt_buf[:rows, :columns]
        return canonical, block_table, expansion

    def _canonical_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        """Return physical QSA page IDs in a pointer-stable buffer.

        A hybrid KV group exposes one common block table in units of its
        smallest attention kernel block. For example, a 784-token scheduler
        block with a 16-token main-attention kernel appears as 49 consecutive
        entries whose values are ``physical_block * 49 + sub_block``. QSA's
        compressed cache stores that same scheduler block as one physical
        98-row page, so it must consume one canonical page ID rather than the
        expanded main-attention entries.
        """
        canonical, raw_block_table, expansion = self._resolve_canonical_block_table(
            block_table
        )
        if expansion > 1:
            torch.div(
                raw_block_table[:, ::expansion],
                expansion,
                rounding_mode="floor",
                out=canonical,
            )
        return canonical

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> QSAForwardMetadata:
        del common_prefix_len, fast_build
        num_tokens = common_attn_metadata.num_actual_tokens
        block_table, raw_block_table, bt_expansion = (
            self._resolve_canonical_block_table(common_attn_metadata.block_table_tensor)
        )
        build_k_work = self._build_k_work
        k_work_metadata = self.k_work_metadata_buffer
        request_capacity = None
        if build_k_work:
            num_requests = common_attn_metadata.query_start_loc.shape[0] - 1
            request_capacity = self.request_capacity
            max_num_work = (
                num_tokens + (self.compress_ratio - 1) * num_requests
            ) // self.compress_ratio
            k_work_metadata = self.k_work_metadata_buffer[:max_num_work]
        ignore_mask = (
            build_k_work and self.reads_sharded_group and self.dcp_world_size > 1
        )
        if (
            build_qsa_metadata is build_qsa_metadata_triton
            and common_attn_metadata.query_start_loc.is_cuda
        ):
            token_to_req, logical_positions, slot_mapping = build_qsa_metadata_triton(
                common_attn_metadata,
                self.token_to_req_buffer,
                self.logical_positions_buffer,
                self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=self._circular_buffer_size,
                k_work_metadata_buffer=k_work_metadata if build_k_work else None,
                request_capacity=request_capacity,
                ignore_common_slot_mask=ignore_mask,
                block_table_override=block_table,
                raw_block_table=raw_block_table if bt_expansion > 1 else None,
                bt_expansion=bt_expansion,
                request_scan_size=self._request_scan_size if build_k_work else None,
                launch_pdl=self._launch_pdl,
            )
        else:
            if bt_expansion > 1:
                torch.div(
                    raw_block_table[:, ::bt_expansion],
                    bt_expansion,
                    rounding_mode="floor",
                    out=block_table,
                )
            meta_for_build = (
                common_attn_metadata
                if block_table is common_attn_metadata.block_table_tensor
                else common_attn_metadata.replace(block_table_tensor=block_table)
            )
            token_to_req, logical_positions, slot_mapping = build_qsa_metadata(
                meta_for_build,
                self.token_to_req_buffer,
                self.logical_positions_buffer,
                self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=self._circular_buffer_size,
                k_work_metadata_buffer=k_work_metadata if build_k_work else None,
                request_capacity=request_capacity,
                # The common slot map follows sharded main K/V ownership. A
                # replicated selector, including the draft's, still writes every
                # selected group boundary.
                ignore_common_slot_mask=ignore_mask,
            )
        if common_attn_metadata.is_dummy_batch and (
            self.is_circular_buffer or self.compress_ratio != 1
        ):
            slot_mapping.fill_(PAD_SLOT_ID)
        return QSAForwardMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc=common_attn_metadata.query_start_loc,
            token_to_req=token_to_req,
            logical_positions=logical_positions,
            k_work_metadata=k_work_metadata,
            num_actual_tokens=num_tokens,
            storage_block_size=self.storage_block_size,
            compress_ratio=self.compress_ratio,
            query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu,
            max_seq_len=_host_max_seq_len(common_attn_metadata),
            seq_lens_cpu_upper_bound=common_attn_metadata.seq_lens_cpu_upper_bound,
        )


class QSAStateBackend(AttentionBackend):
    """Key-only dummy backend for out-of-band QSA side-cache operations."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "int8",
        "int8_per_token_head",
    ]

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_EXP_QSA_STATE"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError(
            "QSA state caches run out-of-band and have no attention impl"
        )

    @staticmethod
    def get_builder_cls() -> type[QSAMetadataBuilder]:
        return QSAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        if num_kv_heads != 1:
            raise ValueError("QSA side caches require exactly one KV head")
        return (num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3, 4)
        return (0, 1, 2, 3)


def qsa_dcp_block_geometry(
    vllm_config: VllmConfig, prefix: str
) -> tuple[int, int, bool]:
    """Return local main slots, replicated side span, and main DCP ownership.

    A cache block spans ``block_size`` global tokens at every DCP size, so the
    prefix-cache and recurrent-state granularity match DCP1. The target main
    K/V is sharded: each rank holds ``block_size // dcp`` slots of it, and the
    allocator packs ``dcp`` such layers into one physical page, the page a
    recurrent state needs. The standalone MTP drafter keeps its entire QSA cache
    replicated, and every selector covers the full span on each rank.
    """
    block_size = vllm_config.cache_config.block_size
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    if dcp not in (1, 2):
        raise NotImplementedError("Qwen4Exp QSA supports DCP1 or DCP2")
    if block_size % dcp:
        raise ValueError(
            f"Qwen4Exp QSA block size {block_size} must divide over DCP {dcp}"
        )
    is_draft = "mtp" in prefix.split(".")
    return (
        block_size if is_draft else block_size // dcp,
        block_size,
        not is_draft,
    )


class _QSAStateCache(nn.Module, AttentionLayerBase):
    supports_dcp = False

    def __init__(
        self,
        *,
        head_size: int,
        dtype: torch.dtype,
        cache_config: CacheConfig,
        prefix: str,
        vllm_config: VllmConfig,
        compress_ratio: int = 1,
    ) -> None:
        super().__init__()
        if head_size <= 0:
            raise ValueError("QSA cache head size must be positive")
        if compress_ratio <= 0:
            raise ValueError("QSA compression ratio must be positive")
        if cache_config.block_size % compress_ratio:
            raise ValueError(
                "QSA cache block size must be divisible by the compression ratio"
            )
        self.head_size = head_size
        self.dtype = dtype
        self.cache_config = cache_config
        self.prefix = prefix
        self.compress_ratio = compress_ratio
        self.kv_cache = torch.tensor([])

        static_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

    def forward(self) -> None: ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return QSAStateBackend


class QSAKeyStateCache(_QSAStateCache):
    """Raw 16-bit key, optionally followed by exact int64 MRoPE positions."""

    _BF16_PER_INT64 = 4
    _NUM_ROPE_AXES = 3

    def __init__(self, *, cache_rope_positions: bool = False, **kwargs) -> None:
        key_head_size = int(kwargs.pop("head_size"))
        self.key_head_size = key_head_size
        self.cache_rope_positions = bool(cache_rope_positions)
        self.rope_position_offset = (
            (key_head_size + self._BF16_PER_INT64 - 1) // self._BF16_PER_INT64
        ) * self._BF16_PER_INT64
        storage_head_size = key_head_size
        if self.cache_rope_positions:
            storage_head_size = self.rope_position_offset + (
                self._NUM_ROPE_AXES * self._BF16_PER_INT64
            )
        super().__init__(head_size=storage_head_size, **kwargs)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if kv_cache.ndim != 4 or kv_cache.shape[2] != 1:
            raise ValueError("QSA raw cache must be [blocks, block_size, 1, width]")
        if kv_cache.dtype != self.dtype or kv_cache.shape[3] != self.head_size:
            raise ValueError("QSA raw cache does not match its packed cache spec")
        super().bind_kv_cache(kv_cache)
        self.key_cache = kv_cache[..., : self.key_head_size]
        if self.cache_rope_positions:
            position_tail = kv_cache[..., self.rope_position_offset :]
            self.rope_position_cache = position_tail.view(torch.int64)
        else:
            self.rope_position_cache = None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # Hold the open group's committed keys plus every row a speculative
        # step stores before acceptance is known, rounded up to whole groups so
        # the ring divides the attention block size (it joins the LCM that sets
        # the scheduler block size). Anything narrower lets a rejected draft row
        # overwrite a committed key the next step needs to close the group.
        span = self.compress_ratio + vllm_config.num_speculative_tokens
        capacity = self.compress_ratio * cdiv(span, self.compress_ratio)
        while (
            capacity < self.cache_config.block_size
            and self.cache_config.block_size % capacity != 0
        ):
            capacity += self.compress_ratio
        assert self.cache_config.block_size % capacity == 0, (
            f"QSA ring capacity {capacity} must divide the attention block "
            f"size {self.cache_config.block_size}"
        )
        return CircularBufferSpec(
            block_size=capacity,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
            dcp_sharded=False,
        )


class QSACompressedKeyCache(_QSAStateCache):
    """Normalized, group-first-RoPE 16-bit key per complete group."""

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        _, side_block_size, _ = qsa_dcp_block_geometry(vllm_config, self.prefix)
        policy = vllm_config.kernel_config
        return MLAAttentionSpec(
            block_size=side_block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=self.dtype,
            compress_ratio=self.compress_ratio,
            dcp_sharded=False,
            host_backed=bool(
                policy.qsa_host_indexer_history
                and policy.qsa_host_kv_active
                and not policy.qsa_host_kv_device_reference
            ),
        )


__all__ = [
    "QSACompressedKeyCache",
    "QSAForwardMetadata",
    "QSAKeyStateCache",
    "QSAMetadataBuilder",
    "QSAStateBackend",
    "canonical_qsa_rope_positions",
    "circular_qsa_slot_mapping",
    "compressed_qsa_slot_mapping",
]
