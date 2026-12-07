# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import functools
import math
import os
from itertools import pairwise

import regex as re
import torch

from vllm.config.sm70_sparse import sparse_policy
from vllm.logger import init_logger
from vllm.models.deepseek_v4.common.ops.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast as fp8_e4m3fn_bits_to_fp32,
)
from vllm.models.qwen4_exp.nvidia.ops.host_kv_reader import load_host_kv
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.attention.ops.sm70_workspaces import retain_for_capture, workspace_cache

logger = init_logger(__name__)

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024
_SM70_QSA_TOPK_LIBRARY = os.getenv("VLLM_SM70_QSA_TOPK_LIBRARY")
if _SM70_QSA_TOPK_LIBRARY is not None:
    torch.ops.load_library(_SM70_QSA_TOPK_LIBRARY)
    _topk_version = getattr(
        torch.ops._C_qsa_sm70, "decode_specialization_version", None
    )
    if _topk_version is not None:
        logger.info(
            "SM70 QSA source-overlay decode specialization version %d.", _topk_version()
        )

if hasattr(torch.ops._C_qsa_sm70, "qsa_lexicographic_topk"):

    @torch.library.register_fake("_C_qsa_sm70::qsa_lexicographic_topk")
    def _qsa_lexicographic_topk_sidecar_fake(
        logits: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        topk: int,
    ) -> None:
        del logits, lengths, output, topk
        return None


# Query heads per row of the native page4 routes (the Flash-Next TP4 rank);
# ranks with a multiple of it run as several such rows.
_SM70_QSA_PAGE4_HEADS = 6
_SM70_QSA_XQA_PAGE4_PARTITION = 1024
_SM70_QSA_XQA_PAGE4_PAGES = 513
_SM70_QSA_XQA_PAGE4_MARKER = 1 << 30
_SM70_QSA_GROUPED_PAGE4_QUERIES = 8
# DCP-local attention: the grouped route costs a near-constant 1-2 ms up to
# about 512 rows on V100 and overtakes the Triton LSE route at 128-256 rows.
_SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS = 256
_SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES = (
    _SM70_QSA_XQA_PAGE4_PAGES * _SM70_QSA_GROUPED_PAGE4_QUERIES + 56
)
_SM70_QSA_XQA_PAGE4_WORKSPACES: dict[
    tuple[int, int, int, int, int, bool],
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_SM70_QSA_GROUPED_PAGE4_WORKSPACES: dict[
    tuple[int, int],
    tuple[
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = {}
_SM70_QSA_GROUPED_PAGE4_ABI_CACHE: tuple[object, int] | None = None


def _qsa_grouped_page4_abi_version(flash_attn_v100_cuda) -> int:
    """Return the grouped-page4 ABI without probing it on the hot path.

    New Flash-V100 builds expose an explicit version. Wheels predating that
    capability query are recognized conservatively from pybind's generated
    signature: ABI v1 has arguments 0..8, while ABI v2 has arguments 0..11.
    An unknown binding is treated as unsupported instead of risking a server
    crash on the first large prefill.
    """
    global _SM70_QSA_GROUPED_PAGE4_ABI_CACHE
    cached = _SM70_QSA_GROUPED_PAGE4_ABI_CACHE
    if cached is not None and cached[0] is flash_attn_v100_cuda:
        return cached[1]

    version = 0
    capability = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_abi_version", None)
    if callable(capability):
        try:
            version = int(capability())
        except (RuntimeError, TypeError, ValueError):
            version = 0
    else:
        binding = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_fwd", None)
        doc = getattr(binding, "__doc__", "") or ""
        argument_ids = [int(match) for match in re.findall(r"\barg(\d+):", doc)]
        if argument_ids:
            highest_argument = max(argument_ids)
            if highest_argument >= 11:
                version = 2
            elif highest_argument >= 8:
                version = 1

    _SM70_QSA_GROUPED_PAGE4_ABI_CACHE = (flash_attn_v100_cuda, version)
    return version


def _qsa_grouped_page4_supported(
    flash_attn_v100_cuda,
    kv_cache_dtype: str,
) -> bool:
    forward = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_fwd", None)
    planner = getattr(flash_attn_v100_cuda, "grouped_sparse_page4_plan_fwd", None)
    if not callable(forward) or not callable(planner):
        return False
    abi_version = _qsa_grouped_page4_abi_version(flash_attn_v100_cuda)
    return abi_version >= 2 or (
        abi_version == 1 and kv_cache_dtype in ("auto", "float16")
    )


@functools.cache
def _flash_v100_page4_device_supported(device_index: int) -> bool:
    """Whether the Flash-V100 build runs the page4 routes on this device."""
    # Per-process scope: in a mixed pipeline the affected device is often not
    # the first local rank, which the default scope would leave silent.
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        logger.warning_once(
            "SM70 QSA page4 routes are unavailable because Flash-V100 could "
            "not be imported; using Triton sparse attention.",
            scope="process",
        )
        return False
    supported = getattr(
        flash_attn_v100_cuda, "grouped_sparse_page4_device_supported", None
    )
    if callable(supported) and supported(device_index):
        return True
    logger.warning_once(
        "SM70 QSA page4 routes are unavailable on CUDA device %d: the "
        "Flash-V100 build has no kernel image or too little shared memory for "
        "it (build with TORCH_CUDA_ARCH_LIST including this architecture); "
        "using Triton sparse attention.",
        device_index,
        scope="process",
    )
    return False


@triton.jit
def _e4m3_codes_to_fp16(codes):
    """Decode E4M3 indexer codes to FP16 without hardware FP8 support."""
    raw = codes.to(tl.int32)
    sign = (raw >> 7) & 1
    mag = raw & 0x7F
    exp = mag >> 3
    mant = mag & 0x7
    normal = tl.math.exp2((exp - 7).to(tl.float32)) * (
        1.0 + mant.to(tl.float32) * 0.125
    )
    value = tl.where(exp == 0, mant.to(tl.float32) * 0.001953125, normal)
    value = tl.where(mag == 0x7F, 0.0, value)
    value = tl.where(sign == 1, -value, value)
    return value.to(tl.float16)


@triton.jit(do_not_specialize=["num_requests"])
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    MAX_N: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    ORDERED_HEAD_SUM: tl.constexpr = False,
    FP8_CACHE: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, MAX_N)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    # Top-k is bounded by visible_blocks, so columns beyond it need no value.
    if tile_start * BLOCK_N >= visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(num_columns, BLOCK_N))

    # Pad the small head axis to a tensor-core-compatible N dimension.
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None] * stride_q_dim,
        mask=(heads[None, :] < NUM_HEADS) & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        key_offsets = (
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim
        )
        key_mask = page_valid[:, None] & (dims[None, :] < HEAD_DIM)
        if FP8_CACHE:
            keys = _e4m3_codes_to_fp16(
                tl.load(
                    key_offsets,
                    mask=key_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            )
        else:
            keys = tl.load(
                key_offsets,
                mask=key_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(heads[None, :] < NUM_HEADS, tl.maximum(scores, 0.0), 0.0)
        if ORDERED_HEAD_SUM:
            # The SM70 64-column reference sums the four live heads from
            # left to right. A narrower tile otherwise changes that tree.
            # Benchmark-only: exact but slower; runtime keeps the default.
            tl.static_assert(NUM_HEADS == 4)
            h0 = tl.gather(scores, tl.full((BLOCK_N, 1), 0, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h1 = tl.gather(scores, tl.full((BLOCK_N, 1), 1, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h2 = tl.gather(scores, tl.full((BLOCK_N, 1), 2, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            h3 = tl.gather(scores, tl.full((BLOCK_N, 1), 3, tl.int32), 1).reshape(
                (BLOCK_N,)
            )
            score = ((h0 + h1) + h2) + h3
        else:
            score = tl.sum(scores, axis=1)
        score = score / score_divisor
        tl.store(
            logits_ptr + row * stride_logits_row + columns,
            tl.where(page_valid, score, -float("inf")),
            mask=live & (columns < num_columns),
        )


@triton.jit
def _qsa_visible_blocks_kernel(
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    rows,
    num_requests,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    request = tl.load(token_to_req_ptr + row, mask=row < rows, other=-1)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row, mask=row < rows, other=-1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(row < rows) & valid_request,
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    tl.store(
        visible_blocks_ptr + row,
        tl.where(valid_request, tl.maximum(visible, 0), 0),
        mask=row < rows,
    )


@triton.jit
def _qsa_gather_single_request_keys_kernel(
    cache_ptr,
    page_table_ptr,
    keys_ptr,
    valid_ptr,
    stride_cache_page,
    stride_cache_token,
    stride_cache_dim,
    stride_table_page,
    stride_keys_row,
    columns,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    column = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    logical_page = column // PAGE_SIZE
    page_offset = column % PAGE_SIZE
    physical_page = tl.load(
        page_table_ptr + logical_page * stride_table_page,
        mask=(column < columns) & (logical_page < PAGE_TABLE_WIDTH),
        other=-1,
    )
    valid = (column < columns) & (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)
    key = tl.load(
        cache_ptr
        + safe_page * stride_cache_page
        + page_offset * stride_cache_token
        + dims * stride_cache_dim,
        mask=valid & (dims < HEAD_DIM),
        other=0.0,
    )
    tl.store(
        keys_ptr + column * stride_keys_row + dims,
        key,
        mask=(column < columns) & (dims < HEAD_DIM),
    )
    tl.store(valid_ptr + column, valid, mask=column < columns)


@triton.jit
def _qsa_relu_headsum_visible_kernel(
    score_ptr,
    visible_ptr,
    key_valid_ptr,
    logits_ptr,
    stride_score_row,
    stride_score_column,
    stride_logits_row,
    width,
    column_start,
    score_divisor,
    NUM_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    absolute_columns = column_start + columns
    visible = tl.load(visible_ptr + row)
    key_valid = tl.load(
        key_valid_ptr + absolute_columns,
        mask=columns < width,
        other=0,
    ).to(tl.int1)
    live = (columns < width) & (absolute_columns < visible) & key_valid
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for head in range(NUM_HEADS):
        values = tl.load(
            score_ptr
            + (row * NUM_HEADS + head) * stride_score_row
            + columns * stride_score_column,
            mask=columns < width,
            other=0.0,
        ).to(tl.float32)
        score += tl.maximum(values, 0.0)
    tl.store(
        logits_ptr + row * stride_logits_row + absolute_columns,
        tl.where(live, score / score_divisor, -float("inf")),
        mask=columns < width,
    )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    FOLDED8: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    if FOLDED8:
        h_step = rows >> 3
        seg = row // h_step
        seg_off = row - seg * h_step
        folded_seg = tl.where(seg < 4, seg * 2, (7 - seg) * 2 + 1)
        src_row = folded_seg * h_step + seg_off
    else:
        src_row = row
    block = tl.load(
        block_indices_ptr
        + src_row * stride_blocks_row
        + safe_rank * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_xqa_page4_table_kernel(
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    encoded_pages_ptr,
    xqa_sequence_lengths_ptr,
    stride_indices_row,
    stride_table_req,
    stride_encoded_row,
    rows,
    num_cache_blocks,
    num_requests,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    COMPLETE_PAGES: tl.constexpr,
    OUTPUT_PAGES: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    PHYSICAL_PAGE_STRIDE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slots = tl.arange(0, BLOCK_PAGES)
    request = tl.load(token_to_req_ptr + row)
    request_is_valid = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=request_is_valid,
        other=0,
    )
    # Padded graph rows use position -1. Clamp malformed or stale positions to
    # the request's live sequence so they cannot expose a synthetic tail page.
    visible_tokens = tl.minimum(
        tl.maximum(query_position + 1, 0),
        sequence_length,
    )
    complete_pages = tl.minimum(
        tl.minimum(visible_tokens // 4, sequence_length // 4),
        COMPLETE_PAGES,
    )
    tail_count = visible_tokens - (visible_tokens // 4) * 4
    is_complete = slots < complete_pages
    selected_token = tl.load(
        indices_ptr + row * stride_indices_row + slots * 4,
        mask=(row < rows) & is_complete,
        other=-1,
    )
    tail_token = (visible_tokens // 4) * 4
    selected_tail_token = tl.load(
        indices_ptr + row * stride_indices_row + complete_pages * 4,
        mask=(row < rows) & (tail_count > 0),
        other=-1,
    )
    tail_is_valid = (
        (tail_count > 0)
        & (selected_tail_token == tail_token)
        & (selected_tail_token < sequence_length)
    )
    is_tail = (slots == complete_pages) & tail_is_valid
    logical_token = tl.where(is_tail, selected_tail_token, selected_token)
    safe_token = tl.maximum(logical_token, 0)
    logical_page = safe_token // PAGE_SIZE
    page_offset = safe_token - logical_page * PAGE_SIZE
    valid = (
        (row < rows)
        & request_is_valid
        & (logical_token >= 0)
        & (logical_token < sequence_length)
        & (logical_page < PAGE_TABLE_WIDTH)
        & (is_complete | is_tail)
    )
    physical_page = tl.load(
        block_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
    physical_microblock = (
        tl.maximum(physical_page, 0) * PHYSICAL_PAGE_STRIDE + page_offset // 4
    )
    # Sort by logical token, not allocator-dependent physical page ID. Keep
    # the partial causal page after all complete pages and invalid slots last.
    logical_key = safe_token.to(tl.int64) << 31
    encoded = tl.where(
        valid & is_complete,
        logical_key | physical_microblock.to(tl.int64),
        tl.where(
            valid & is_tail,
            (1 << 62) | logical_key | physical_microblock.to(tl.int64),
            9223372036854775807,
        ),
    )
    tl.store(
        encoded_pages_ptr + row * stride_encoded_row + slots,
        encoded,
        mask=(row < rows) & (slots < OUTPUT_PAGES),
    )
    tl.store(
        xqa_sequence_lengths_ptr + row,
        complete_pages * 4 + tl.where(tail_is_valid, tail_count, 0),
        mask=row < rows,
    )


@triton.jit
def _qsa_resolve_physical_indices_kernel(
    indices_ptr,
    table_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_indices_row,
    stride_table_req,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    token = tl.load(
        indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1
    )
    safe_token = tl.maximum(token, 0)
    page = safe_token // PAGE_SIZE
    valid = (
        (columns < TOPK)
        & (request >= 0)
        & (request < num_requests)
        & (token >= 0)
        & (page < PAGE_TABLE_WIDTH)
    )
    physical = tl.load(
        table_ptr + safe_request * stride_table_req + page, mask=valid, other=-1
    )
    valid &= (physical >= 0) & (physical < num_cache_blocks)
    # Keep logical order, duplicates and invalid slots. Never sort by page.
    slot = physical.to(tl.int64) * PAGE_SIZE + safe_token % PAGE_SIZE
    tl.store(
        output_ptr + row * TOPK + columns,
        tl.where(valid, slot, -1),
        mask=columns < TOPK,
    )


@triton.jit(do_not_specialize=["num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    final_lse_ptr,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    k_scale,
    v_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_E4M3: tl.constexpr,
    RESOLVED_INDICES: tl.constexpr = False,
    HOST_INDICES=None,
    HOST_VALID_COUNTS=None,
    HOST_CACHE: tl.constexpr = False,
    HISTORY_SCALES=None,
    HISTORY_POSITIONS=None,
    HISTORY_LENGTHS=None,
    DEVICE_HISTORY: tl.constexpr = False,
    HISTORY_E4M3: tl.constexpr = False,
    HISTORY_INT8: tl.constexpr = False,
    HOT_SCALES=None,
    HOST_CACHE_E4M3: tl.constexpr = False,
    HOST_CACHE_INT8: tl.constexpr = False,
    KV_INT8_PTH: tl.constexpr = False,
    K_SCALES=None,
    V_SCALES=None,
    stride_ks_block: tl.int64 = 0,
    stride_ks_token: tl.int64 = 0,
    stride_ks_head: tl.int64 = 0,
    stride_vs_block: tl.int64 = 0,
    stride_vs_token: tl.int64 = 0,
    stride_vs_head: tl.int64 = 0,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    qk_scale_log2 = softmax_scale_log2
    if KV_E4M3:
        # Keep the exactly decoded E4M3 values in the dot inputs and apply the
        # scalar K dequantization factor once to the accumulated QK scores.
        qk_scale_log2 *= k_scale

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    loop_start = split_tile_start
    loop_end = split_tile_end
    if HOST_CACHE:
        selected_count = tl.load(HOST_VALID_COUNTS + row)
        # The selector compacts the open group's causal tail immediately after
        # the selected complete blocks, including at attention tile boundaries.
        # Keep the original split assignment and only skip empty suffix tiles.
        loop_end = tl.minimum(split_tile_end, tl.cdiv(selected_count, BLOCK_N))
    elif DEVICE_HISTORY:
        position = tl.load(HISTORY_POSITIONS + row)
        length = tl.load(
            HISTORY_LENGTHS + safe_request,
            (request >= 0) & (request < num_requests),
            other=0,
        )
        # Match the protected reader's compact page4 selection and open tail.
        # Computing this scalar in the attention CTA removes page ownership
        # resolution without changing the split/tile arithmetic.
        visible = tl.maximum(tl.minimum(position + 1, length), 0)
        selected_count = tl.minimum(visible, TOPK)
        loop_end = tl.minimum(split_tile_end, tl.cdiv(selected_count, BLOCK_N))
    for tile in range(loop_start, loop_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0)
        if DEVICE_HISTORY:
            valid &= (logical_token <= position) & (logical_token < length)
        if RESOLVED_INDICES:
            physical_page = logical_page
        else:
            valid &= logical_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if HOST_CACHE:
            hot_tokens = tl.load(
                HOST_INDICES + row * TOPK + columns, columns < TOPK, other=-2
            )
            valid &= hot_tokens >= -1
        if HOST_CACHE:
            keys, values = load_host_kv(
                k_cache_ptr,
                v_cache_ptr,
                hot_tokens,
                row,
                columns,
                valid,
                dim_offsets,
                tl.cdiv(TOPK, 4) * 4,
                HEAD_DIM,
                HotScales=HOT_SCALES,
                HOT_FP8=HOST_CACHE_E4M3 or HOST_CACHE_INT8,
                HOT_INT8=HOST_CACHE_INT8,
            )
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        if DEVICE_HISTORY and (HISTORY_E4M3 or HISTORY_INT8):
            slot = safe_page * PAGE_SIZE + page_offset
            key_scales = tl.load(HISTORY_SCALES + slot * 2, valid, other=1.0)
            value_scales = tl.load(HISTORY_SCALES + slot * 2 + 1, valid, other=1.0)
            if HISTORY_INT8:
                keys = (keys.to(tl.int8).to(tl.float32) * key_scales[None, :]).to(
                    query.dtype
                )
                values = (values.to(tl.int8).to(tl.float32) * value_scales[:, None]).to(
                    query.dtype
                )
            else:
                keys = (fp8_e4m3fn_bits_to_fp32(keys) * key_scales[None, :]).to(
                    query.dtype
                )
                values = (fp8_e4m3fn_bits_to_fp32(values) * value_scales[:, None]).to(
                    query.dtype
                )
        if KV_INT8_PTH:
            key_scales = tl.load(
                K_SCALES
                + safe_page * stride_ks_block
                + page_offset * stride_ks_token
                + kv_head * stride_ks_head,
                mask=valid,
                other=1.0,
            )
            value_scales = tl.load(
                V_SCALES
                + safe_page * stride_vs_block
                + page_offset * stride_vs_token
                + kv_head * stride_vs_head,
                mask=valid,
                other=1.0,
            )
            keys = (keys.to(tl.int8).to(tl.float32) * key_scales[None, :]).to(
                query.dtype
            )
            values = (values.to(tl.int8).to(tl.float32) * value_scales[:, None]).to(
                query.dtype
            )
        if KV_E4M3:
            keys = fp8_e4m3fn_bits_to_fp32(keys).to(query.dtype)
            values = fp8_e4m3fn_bits_to_fp32(values).to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= qk_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if final_lse_ptr is not None:
            lse = tl.where(
                has_values,
                max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
                -float("inf"),
            )
            tl.store(
                final_lse_ptr + row * NUM_QUERY_HEADS + first_head + head_offsets,
                lse,
                mask=head_offsets < GROUP_SIZE,
            )
        if KV_E4M3:
            # V dequantization is linear, so apply its scalar after the
            # normalized FP32 accumulation instead of to every loaded value.
            normalized_output *= v_scale
        if output_gate_ptr is not None:
            # Preserve the compiled path's rounded attention output before
            # evaluating the sigmoid gate and final product in FP32.
            normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
            output_gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(
                output_gate
            )
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    final_lse_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    v_scale,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    KV_E4M3: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    if final_lse_ptr is not None:
        merged_lse = tl.where(
            has_values,
            lse_max + tl.math.log2(tl.maximum(denominator, 1.0e-20)),
            -float("inf"),
        )
        tl.store(final_lse_ptr + row * NUM_QUERY_HEADS + head, merged_lse)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    if KV_E4M3:
        # Apply the V scale once after combining all independently normalized
        # splits. Scaling partials earlier would repeat this work per split.
        merged *= v_scale
    if output_gate_ptr is not None:
        merged = merged.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + head * stride_output_gate_head
            + dim_offsets
        ).to(tl.float32)
        merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _qsa_output_gate_kernel(
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    HEAD_DIM: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim_offsets = tl.arange(0, HEAD_DIM)
    output = tl.load(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets
    ).to(tl.float32)
    gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        output * tl.sigmoid(gate),
    )


def _qsa_output_gate(output: torch.Tensor, output_gate: torch.Tensor) -> None:
    _qsa_output_gate_kernel[(output.shape[0], output.shape[1])](
        output,
        output_gate,
        output.stride(0),
        output.stride(1),
        output_gate.stride(0),
        output_gate.stride(1),
        HEAD_DIM=output.shape[2],
        num_warps=4,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
    shared_key_scoring: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache."""

    _validate_mqa(q)
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires CUDA and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")
    # An E4M3 indexer cache has no hardware FP8 dot on SM70; decode in-kernel.
    fp8_cache = k_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    if fp8_cache:
        k_cache = k_cache.view(torch.uint8)

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    if shared_key_scoring and 0 < columns <= capacity and q.shape[0]:
        from .qsa_shared_key import maybe_shared_key_scores

        result = maybe_shared_key_scores(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            columns,
            score_divisor,
        )
        if result is not None:
            return result
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    sm70_single_token = q.shape[0] == 1 and current_platform.is_device_capability(70)
    # On V100 the GB300 decode tile leaves the 128-d scorer badly
    # under-occupied. A 32-column, two-warp tile preserves the selected QSA
    # blocks while exposing enough independent CTAs for the single-row path.
    BLOCK_N = 32 if sm70_single_token else 64
    BLOCK_D = max(16, triton.next_power_of_2(q.shape[2]))
    MAX_N = max(16, triton.next_power_of_2(q.shape[1]))
    # Tuned on GB300: larger row batches provide enough parallelism to reuse Q.
    tiles_per_program = 1 if q.shape[0] <= 32 else 8

    def _launch_qsa_mqa_paged() -> None:
        _qsa_mqa_paged_kernel[
            (q.shape[0], triton.cdiv(columns, BLOCK_N * tiles_per_program))
        ](
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(0),
            page_table.stride(1),
            logits.stride(0),
            q.shape[0],
            columns,
            k_cache.shape[0],
            page_table.shape[0],
            float(score_divisor),
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            MAX_N=MAX_N,
            COMPRESS_RATIO=compress_ratio,
            num_warps=2,
            FP8_CACHE=fp8_cache,
        )

    try:
        _launch_qsa_mqa_paged()
    except RuntimeError as exc:
        if (
            not torch.cuda.is_current_stream_capturing()
            and "out of memory" in str(exc).lower()
        ):
            torch.accelerator.synchronize(q.device)
            torch.accelerator.empty_cache()
            _launch_qsa_mqa_paged()
        else:
            raise
    return logits, visible_blocks


def _qsa_indexer_cublas_shape_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
) -> bool:
    """Whether the exact Qwen3.8/Qwen4 single-request index shape can use cuBLAS."""

    return (
        q.dtype == torch.float16
        and k_cache.dtype in (torch.float16, torch.uint8, torch.float8_e4m3fn)
        and q.ndim == 3
        and q.shape[1:] == (4, 128)
        and k_cache.ndim == 4
        and k_cache.shape[2:] == (1, 128)
        and page_table.ndim == 2
        and page_table.shape[0] == 1
    )


def _use_sm70_qsa_indexer_cublas(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    bounded_columns: int = 0,
    total_rows: int | None = None,
) -> bool:
    min_rows = sparse_policy().value("qsa_cublas_min_rows")
    if bounded_columns >= 4096:
        min_rows = min(min_rows, 128)
    effective_rows = int(q.shape[0]) if total_rows is None else int(total_rows)
    return (
        sparse_policy().value("qsa_indexer_cublas")
        and current_platform.is_device_capability_family(70)
        and effective_rows >= min_rows
        and _qsa_indexer_cublas_shape_supported(q, k_cache, page_table)
    )


def _qsa_indexer_cublas_work_supported(rows: int, columns: int) -> bool:
    return rows * columns >= sparse_policy().value("qsa_cublas_min_score_elements")


def _use_sm70_qsa_lexicographic_topk(topk: int) -> bool:
    """Use the exact, deterministic selector for Volta and Turing QSA."""

    return topk == 512 and current_platform.is_device_capability_family(70)


def _sm70_qsa_lexicographic_topk_op():
    """Prefer an opt-in source-validation fragment over the wheel op."""

    sidecar = torch.ops._C_qsa_sm70
    if hasattr(sidecar, "qsa_lexicographic_topk"):
        return sidecar.qsa_lexicographic_topk
    return torch.ops._C.qsa_lexicographic_topk


def _qsa_visible_blocks(
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    rows = query_positions.shape[0]
    visible = torch.empty(rows, dtype=torch.int32, device=query_positions.device)
    if rows:
        _qsa_visible_blocks_kernel[(rows,)](
            token_to_req,
            query_positions,
            sequence_lengths,
            visible,
            rows,
            sequence_lengths.shape[0],
            COMPRESS_RATIO=compress_ratio,
            num_warps=1,
        )
    return visible


def _qsa_gather_single_request_keys(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    columns: int,
    indexer_k_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.empty(
        (columns, k_cache.shape[3]), dtype=torch.float16, device=k_cache.device
    )
    valid = torch.empty(columns, dtype=torch.uint8, device=k_cache.device)
    if columns:
        if k_cache.dtype in (torch.uint8, torch.float8_e4m3fn):
            from .qsa_shared_key import load_operator

            load_operator()
            torch.ops.vllm_sm70_qsa_indexer.gather_fp8_indexer_keys_sm70(
                k_cache.view(torch.uint8),
                page_table[0],
                keys,
                valid,
                float(indexer_k_scale),
            )
            return keys, valid
        _qsa_gather_single_request_keys_kernel[(columns,)](
            k_cache,
            page_table[0],
            keys,
            valid,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(3),
            page_table.stride(1),
            keys.stride(0),
            columns,
            k_cache.shape[0],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            HEAD_DIM=k_cache.shape[3],
            BLOCK_D=triton.next_power_of_2(k_cache.shape[3]),
            num_warps=4,
        )
    return keys, valid


def _qsa_mqa_cublas(
    q: torch.Tensor,
    keys: torch.Tensor,
    key_valid: torch.Tensor,
    visible: torch.Tensor,
    row_max_visible_bound: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score one request with Volta Tensor Cores and causal upper-triangle pruning."""

    rows, num_heads, head_dim = q.shape
    columns = keys.shape[0]
    if row_max_visible_bound is not None and row_max_visible_bound < columns:
        columns = max(4, ((row_max_visible_bound + 3) // 4) * 4)
        columns = min(columns, keys.shape[0])
    logits = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    if not rows or not columns:
        return logits, visible

    q2 = q.reshape(rows * num_heads, head_dim)
    bytes_per_column = max(1, q2.shape[0] * torch.float32.itemsize)
    tile_columns = max(
        256,
        min(
            columns,
            (sparse_policy().value("qsa_score_tile_mb") * 1024 * 1024)
            // bytes_per_column,
        ),
    )
    tile_columns = max(256, tile_columns // 256 * 256)
    for column_start in range(0, columns, tile_columns):
        column_stop = min(column_start + tile_columns, columns)
        width = column_stop - column_start
        # FP16 inputs, FP32 accumulation/output. This still selects Volta HMMA
        # through cuBLAS while avoiding an FP16 round trip before top-k.
        scores = torch.mm(
            q2,
            keys[column_start:column_stop].t(),
            out_dtype=torch.float32,
        )
        _qsa_relu_headsum_visible_kernel[(rows, triton.cdiv(width, 256))](
            scores,
            visible,
            key_valid,
            logits,
            scores.stride(0),
            scores.stride(1),
            logits.stride(0),
            width,
            column_start,
            math.sqrt(head_dim),
            NUM_HEADS=num_heads,
            BLOCK_N=256,
            num_warps=4,
        )
        # The next cuBLAS tile must not retain this tile's score allocation.
        del scores
    return logits, visible


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    *,
    folded8: bool = False,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""

    if not block_indices.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA expansion requires Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expand_qsa_indices_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        FOLDED8=bool(folded8),
        num_warps=4,
    )
    return out


def _qsa_indexer_request_segments(
    query_start_loc: list[int],
    min_rows: int,
) -> list[tuple[int, int, int | None]]:
    """Split a batch's rows into single-request runs and multi-request runs.

    Returns ``(start, end, request)`` row ranges in order. A request with at
    least ``min_rows`` rows gets its own range with its index; consecutive
    smaller requests share one range with ``request=None``.
    """

    segments: list[tuple[int, int, int | None]] = []
    for request, (start, end) in enumerate(pairwise(query_start_loc)):
        if end <= start:
            continue
        if end - start >= min_rows:
            segments.append((start, end, request))
        elif segments and segments[-1][2] is None and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end, None)
        else:
            segments.append((start, end, None))
    return segments


_FP16_INDEXER_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _fp16_indexer_cache_subset(
    k_cache: torch.Tensor, page_table: torch.Tensor, columns: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP16 copy of the indexer-cache pages a fused scorer reads.

    The fused shared-key kernels index ``cache[page_table[req, blk]]`` for
    columns below ``columns``, so only the first ``ceil(columns / page_size)``
    blocks of each request row are needed. Gathering those pages and remapping
    the table keeps the copy proportional to the live window instead of the
    whole cache, and every shape stays static so the route remains CUDA-graph
    capturable.
    """
    page_size = int(k_cache.shape[1])
    blocks_needed = min(
        int(page_table.shape[1]), (columns + page_size - 1) // page_size
    )
    if blocks_needed <= 0:
        return k_cache, page_table
    ids = page_table[:, :blocks_needed].reshape(-1)
    n_pages = int(ids.numel())
    key = (page_table.device, n_pages, page_size, int(k_cache.shape[3]))
    cached = _FP16_INDEXER_SCRATCH.get(key)
    if cached is None:
        # One buffer per shape, reused by every layer and every step: the
        # fused kernel consumes the copy immediately, and a per-call
        # allocation would add a graph-pool copy per attention layer.
        subset = torch.empty(
            (n_pages, page_size, int(k_cache.shape[2]), int(k_cache.shape[3])),
            dtype=torch.float16,
            device=k_cache.device,
        )
        remapped = torch.arange(n_pages, device=page_table.device, dtype=torch.int32)
        cached = (subset, remapped)
        _FP16_INDEXER_SCRATCH[key] = cached
    subset, remapped = cached
    # index_select is not implemented for every float8 storage view, so gather
    # through the uint8 bytes, reinterpret and convert into the cached buffer.
    gathered = k_cache.view(torch.uint8).index_select(0, ids).view(k_cache.dtype)
    subset.copy_(gathered)
    return subset, remapped.view_as(page_table[:, :blocks_needed])


def _qsa_select_by_request(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    shared_key_scoring: bool = False,
    max_seq_len: int | None = None,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    tp_group=None,
    indexer_k_scale: float = 1.0,
) -> bool:
    """Select a multi-request batch one long request at a time.

    The cuBLAS indexer serves only one request's page table. Without this, a
    prefill that shares its step with decode rows or another prefill falls
    back to the paged Triton scorer, whose cost grows with the context length.
    Each request with enough rows is selected on its own, exactly as when it
    runs alone; the remaining short requests keep the batched fallback. The
    row split comes from the host copy of ``query_start_loc``, so no device
    synchronization is added. Returns False when the batch is left unchanged.
    """

    rows = q.shape[0]
    if (
        page_table.shape[0] < 2
        or torch.cuda.is_current_stream_capturing()
        or not sparse_policy().value("qsa_indexer_cublas")
        or not current_platform.is_device_capability_family(70)
        or not _qsa_indexer_cublas_shape_supported(q, k_cache, page_table[:1])
    ):
        return False
    query_start_loc = query_start_loc_cpu.tolist()
    # CUDA-graph padding can add rows past the mapped requests; leave such
    # batches (decode graphs) on the batched path.
    if query_start_loc[0] != 0 or query_start_loc[-1] != rows:
        return False
    segments = _qsa_indexer_request_segments(
        query_start_loc,
        min(
            sparse_policy().value("qsa_cublas_min_rows"),
            128 if (max_seq_len or 0) >= 16384 else 512,
        ),
    )
    if all(request is None for _, _, request in segments):
        return False
    num_reqs = len(query_start_loc) - 1
    seq_lens_upper: list[int] | None = None
    if (
        seq_lens_cpu_upper_bound is not None
        and not seq_lens_cpu_upper_bound.is_cuda
        and seq_lens_cpu_upper_bound.numel() >= num_reqs
    ):
        seq_lens_upper = [int(v) for v in seq_lens_cpu_upper_bound[:num_reqs].tolist()]
    for start, end, request in segments:
        if request is None:
            seg_max_seq_len = max_seq_len
            if seq_lens_upper is not None:
                req_bounds = [
                    seq_lens_upper[r]
                    for r, (rs, re_) in enumerate(pairwise(query_start_loc))
                    if re_ > rs and rs >= start and re_ <= end
                ]
                if req_bounds:
                    seg_max_seq_len = max(req_bounds)
            qsa_select_paged_tokens(
                q[start:end],
                k_cache,
                page_table,
                token_to_req[start:end],
                query_positions[start:end],
                sequence_lengths,
                token_topk,
                compress_ratio,
                out[start:end],
                shared_key_scoring=shared_key_scoring,
                max_seq_len=seg_max_seq_len,
                indexer_k_scale=indexer_k_scale,
            )
        else:
            req_max_seq_len = (
                seq_lens_upper[request]
                if seq_lens_upper is not None and request < len(seq_lens_upper)
                else max_seq_len
            )
            qsa_select_paged_tokens(
                q[start:end],
                k_cache,
                page_table[request : request + 1],
                torch.zeros_like(token_to_req[start:end]),
                query_positions[start:end],
                sequence_lengths[request : request + 1],
                token_topk,
                compress_ratio,
                out[start:end],
                shared_key_scoring=shared_key_scoring,
                max_seq_len=req_max_seq_len,
                tp_group=tp_group,
                indexer_k_scale=indexer_k_scale,
            )
    return True


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    query_start_loc_cpu: torch.Tensor | None = None,
    shared_key_scoring: bool = False,
    max_seq_len: int | None = None,
    tp_group=None,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    q_already_folded8: bool = False,
    indexer_k_scale: float = 1.0,
) -> torch.Tensor:
    """Score, select, and expand QSA indices without host synchronization.

    ``max_seq_len``: host upper bound of ``sequence_lengths`` (the scheduler's
    value); it bounds both cuBLAS and eager paged scoring columns without
    reading the device.
    """

    rows = q.shape[0] * 4 if q_already_folded8 else q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out
    if (
        not q_already_folded8
        and query_start_loc_cpu is not None
        and _qsa_select_by_request(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            token_topk,
            compress_ratio,
            out,
            query_start_loc_cpu,
            shared_key_scoring=shared_key_scoring,
            max_seq_len=max_seq_len,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            tp_group=tp_group,
            indexer_k_scale=indexer_k_scale,
        )
    ):
        return out

    capacity_columns = page_table.shape[1] * k_cache.shape[1]
    block_topk = token_topk // compress_ratio
    bounded_columns = capacity_columns
    if max_seq_len is not None and not torch.cuda.is_current_stream_capturing():
        live_bound = max(block_topk, triton.cdiv(max_seq_len, compress_ratio))
        bounded_columns = min(capacity_columns, triton.cdiv(live_bound, 4) * 4)
    score_columns = bounded_columns
    contiguous_keys: torch.Tensor | None = None
    key_valid: torch.Tensor | None = None
    all_visible: torch.Tensor | None = None
    # A query folded by the fused prefill projection (single request, TP4,
    # chunks over 2048 tokens) holds only this rank's two row eighths, so it
    # must take the cuBLAS TP4 folded partition below. Declining here leaves a
    # quarter-height q against full-height rows and crashes top-k (#1652).
    if q_already_folded8 or _use_sm70_qsa_indexer_cublas(
        q, k_cache, page_table, bounded_columns, total_rows=rows
    ):
        all_visible = _qsa_visible_blocks(
            token_to_req[:rows],
            query_positions[:rows],
            sequence_lengths,
            compress_ratio,
        )
        # cuBLAS has a rectangular host-side launch shape, unlike the paged
        # Triton kernel's device-side early exit. Bound it to this chunk's live
        # prefix so early-context prefill does not multiply the unused 140K
        # model-capacity tail. Round up to 4 columns so FP32 logits rows stay
        # 16-byte float4-aligned for SM70 lexicographic top-k at odd lengths.
        live_blocks = (
            triton.cdiv(max_seq_len, compress_ratio)
            if max_seq_len is not None
            else int(all_visible.max().item())
        )
        cublas_columns = min(
            capacity_columns, triton.cdiv(max(block_topk, live_blocks), 4) * 4
        )
        if q_already_folded8 or _qsa_indexer_cublas_work_supported(
            rows, cublas_columns
        ):
            score_columns = cublas_columns
            logger.info_once(
                "Using SM70 QSA indexer prefill cuBLAS path "
                "(single-request FP16, rows=%d, score_tile_mib=%d).",
                rows,
                sparse_policy().value("qsa_score_tile_mb"),
            )
            # Gather this request's paged MQA keys once, then reuse them across
            # every bounded logits chunk below. Generic, short-work and
            # multi-request batches keep the paged Triton fallback.
            contiguous_keys, key_valid = _qsa_gather_single_request_keys(
                k_cache, page_table, score_columns, indexer_k_scale=indexer_k_scale
            )
        else:
            score_columns = bounded_columns
            all_visible = None
    # Only the model adapter may qualify replicated queries/cache for TP.
    # Keep small work, mixed requests, other topologies and graph capture on
    # the existing selector. Cache writes have already completed on every rank.
    tp_step = 0
    tp_folded8 = False
    tp_folded4 = False
    if (
        tp_group is not None
        and tp_group.world_size in (2, 4)
        and 320 <= rows <= 16384
        and q.shape[1:] == (4, 128)
        and token_topk == 2048
        and compress_ratio == 4
        and contiguous_keys is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        step = triton.cdiv(rows, tp_group.world_size)
        smallest_partition = rows - (tp_group.world_size - 1) * step
        tp_min_rows = (
            80
            if score_columns >= 4096
            else min(256, sparse_policy().value("qsa_cublas_min_rows"))
        )
        if q_already_folded8 or (
            smallest_partition >= tp_min_rows
            and (
                _qsa_indexer_cublas_work_supported(smallest_partition, score_columns)
                or (
                    score_columns >= 4096
                    and smallest_partition * score_columns >= 524288
                )
            )
        ):
            tp_step = step
            assert all_visible is not None
            if tp_group.world_size == 4 and (rows & 7) == 0 and rows >= 2048:
                tp_folded8 = True
                h_step = rows >> 3
                rk = tp_group.rank_in_group
                s0 = slice(rk * h_step, (rk + 1) * h_step)
                s1 = slice((7 - rk) * h_step, (8 - rk) * h_step)
                if not q_already_folded8:
                    q = torch.cat((q[s0], q[s1]), dim=0)
                all_visible = torch.cat((all_visible[s0], all_visible[s1]), dim=0)
                rows = 2 * h_step
            elif tp_group.world_size == 2 and (rows & 3) == 0 and rows >= 2048:
                # Folded-4 balances causal triangle work 50/50 across both TP2 ranks.
                tp_folded4 = True
                h_step = rows >> 2
                rk = tp_group.rank_in_group
                s0 = slice(rk * h_step, (rk + 1) * h_step)
                s1 = slice((3 - rk) * h_step, (4 - rk) * h_step)
                q = torch.cat((q[s0], q[s1]), dim=0)
                all_visible = torch.cat((all_visible[s0], all_visible[s1]), dim=0)
                rows = 2 * h_step
            else:
                first = tp_group.rank_in_group * step
                last = min(first + step, rows)
                q = q[first:last]
                all_visible = all_visible[first:last]
                rows = last - first
            logger.info_once(
                "Using SM70 QSA TP%d prefill row partition with block-index AllGather.",
                tp_group.world_size,
            )
    # Bound the per-chunk logits by the configured score tile on both the
    # cuBLAS and paged paths. Startup profiling skips attention, so this
    # transient is not in the KV budget; the default 64 MiB tile preserves the
    # existing 128 MiB limit.
    logits_bytes = min(
        _LOGITS_WORKSPACE_BYTES,
        2 * sparse_policy().value("qsa_score_tile_mb") * 1024**2,
    )
    rows_per_chunk = max(1, logits_bytes // max(score_columns * 4, 1))
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (tp_step or chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    exact_topk = _use_sm70_qsa_lexicographic_topk(block_topk)
    topk_workspace = (
        None
        if exact_topk
        else torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device)
    )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        blocks = (
            blocks_buffer[row_slice]
            if tp_step
            else blocks_buffer[: row_end - row_start]
        )
        fused_done = False
        if (
            contiguous_keys is None
            and exact_topk
            and block_topk == 512
            and shared_key_scoring
            and 0 < score_columns <= capacity_columns
            and row_end > row_start
        ):
            from .qsa_shared_key import maybe_shared_key_topk

            # The fused scorer reads an FP16 indexer cache. With FP8 storage
            # (the promoted configuration) materialize the pages it actually
            # reads, compacted so the table stays fixed-shape and capture-safe.
            # Only the ranking matters here, so the FP8 dequant scale is
            # irrelevant: a uniform positive scale preserves the top-k order.
            fused_cache = k_cache
            fused_table = page_table
            if k_cache.dtype != torch.float16:
                fused_cache, fused_table = _fp16_indexer_cache_subset(
                    k_cache, page_table, score_columns
                )
            fused_done = maybe_shared_key_topk(
                q[row_slice],
                fused_cache,
                fused_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                score_columns,
                math.sqrt(q.shape[2]),
                blocks,
            )
        if not fused_done:
            if contiguous_keys is not None and key_valid is not None:
                assert all_visible is not None
                # Host-sync-free causal upper-triangle bound for single-request prefill:
                # row_end in an unfolded monotonically ordered chunk cannot see past
                # score_columns - (rows - row_end) // compress_ratio!
                row_vis_bound = (
                    score_columns - max(0, (rows - row_end) // compress_ratio)
                    if (not tp_folded8 and not tp_folded4)
                    else None
                )
                logits, visible_blocks = _qsa_mqa_cublas(
                    q[row_slice],
                    contiguous_keys,
                    key_valid,
                    all_visible[row_slice],
                    row_max_visible_bound=row_vis_bound,
                )
            else:
                logits, visible_blocks = qsa_mqa_paged(
                    q[row_slice],
                    k_cache,
                    page_table,
                    token_to_req[row_slice],
                    query_positions[row_slice],
                    sequence_lengths,
                    compress_ratio,
                    num_columns=score_columns,
                    shared_key_scoring=shared_key_scoring,
                )
            use_cooperative_topk = (
                blocks.shape[0] <= 32
                and logits.stride(0) % 4 == 0
                and current_platform.has_device_capability(90)
                and not current_platform.is_device_capability_family(120)
            )
            if exact_topk:
                logger.info_once(
                    "Using exact SM70 QSA lexicographic top-k "
                    "(score descending, block index ascending)."
                )
                if (
                    sparse_policy().qsa_decode_partition_topk
                    and 3 <= q.shape[0] <= 12
                    and page_table.shape[0] == 1
                    and score_columns >= 32768
                ):
                    from .qsa_partition_topk import qsa_partition_topk

                    qsa_partition_topk(logits, visible_blocks, blocks)
                    logger.info_once("Using exact SM70 QSA partitioned decode Top-K.")
                elif (
                    sparse_policy().value("qsa_mtp_topk") and 2 <= blocks.shape[0] <= 64
                ):
                    torch.ops._C.qsa_lexicographic_topk(
                        logits, visible_blocks, blocks, block_topk, True
                    )
                    logger.info_once("Using exact SM70 MTP batch QSA selector.")
                else:
                    _sm70_qsa_lexicographic_topk_op()(
                        logits, visible_blocks, blocks, block_topk
                    )
            else:
                topk_op = (
                    torch.ops._C.cooperative_topk
                    if use_cooperative_topk
                    else torch.ops._C.persistent_topk
                )
                topk_op(
                    logits,
                    visible_blocks,
                    blocks,
                    topk_workspace,
                    block_topk,
                    score_columns,
                )
            # Each rank has consumed this tile, including in the TP row partition.
            del logits, visible_blocks
        if not tp_step:
            expand_qsa_block_indices_cuda(
                blocks,
                query_positions[row_slice],
                sequence_lengths,
                token_to_req[row_slice],
                compress_ratio,
                token_topk,
                out[row_slice],
            )
    if tp_step:
        # Gather the compressed block IDs, not the four-times wider expanded
        # token matrix. Padding is confined to the last rank and discarded.
        blocks_buffer[rows:].fill_(-1)
        from vllm.runtime_resources import current_runtime_resources

        resources = current_runtime_resources()
        peer_owner = resources.get("hc_prefill_peer") if resources is not None else None
        if (
            peer_owner is not None
            and peer_owner.group is tp_group
            and peer_owner.can_allgather_ag(blocks_buffer)
        ):
            gathered_blocks = torch.empty(
                (out.shape[0], block_topk),
                dtype=torch.int32,
                device=blocks_buffer.device,
            )
            peer_owner.allgather_ag_into(gathered_blocks, blocks_buffer)
        else:
            gathered_blocks = tp_group.all_gather(blocks_buffer, dim=0)[: out.shape[0]]
        if tp_folded4:
            # Gathered layout is [blk0, blk3, blk1, blk2]; restore [0, 1, 2, 3].
            h_step = out.shape[0] >> 2
            gathered_blocks = torch.cat(
                (
                    gathered_blocks[:h_step],
                    gathered_blocks[2 * h_step : 4 * h_step],
                    gathered_blocks[h_step : 2 * h_step],
                ),
                dim=0,
            )
        expand_qsa_block_indices_cuda(
            gathered_blocks,
            query_positions,
            sequence_lengths,
            token_to_req,
            compress_ratio,
            token_topk,
            out,
            folded8=tp_folded8,
        )
    return out


def _qsa_xqa_page4_shape_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
    allow_packed_pages: bool = False,
    allow_pad_heads: bool = False,
) -> bool:
    # DCP-sharded caches interleave the pages of several layers, so a layer's
    # page stride is a multiple of its own page. Page4 microblock addressing
    # only needs that stride in whole microblocks.
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_cache.shape[2] <= 0
        or k_cache.shape[1] < 4
        or k_cache.shape[0] == 0
    ):
        return False
    page_numel = k_cache.shape[1] * k_cache.stride(1)
    page_stride_supported = k_cache.stride(0) in (page_numel, 2 * page_numel) or (
        allow_packed_pages
        and k_cache.stride(0) >= 2 * page_numel
        and k_cache.stride(0) % (4 * 256) == 0
    )
    heads_supported = (
        q.shape[1] > 0 and q.shape[1] % k_cache.shape[2] == 0
        if allow_pad_heads
        else (
            q.shape[1] % _SM70_QSA_PAGE4_HEADS == 0
            and q.shape[1] % (_SM70_QSA_PAGE4_HEADS * k_cache.shape[2]) == 0
        )
    )
    return (
        query_positions is not None
        and sequence_lengths is not None
        and q.dtype == torch.float16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.float16, torch.uint8)
        and q.device
        == k_cache.device
        == v_cache.device
        == logical_indices.device
        == block_table.device
        == token_to_req.device
        == query_positions.device
        == sequence_lengths.device
        and q.ndim == 3
        and heads_supported
        and q.shape[2] == 256
        and q.stride(2) == 1
        and k_cache.ndim == 4
        and v_cache.shape == k_cache.shape
        and k_cache.shape[3] == 256
        and k_cache.shape[1] % 4 == 0
        and k_cache.stride(3) == v_cache.stride(3) == 1
        and (k_cache.shape[2] == 1 or k_cache.stride(2) == v_cache.stride(2) == 256)
        and k_cache.stride(1) == v_cache.stride(1) == k_cache.shape[2] * 256
        and k_cache.stride(0) == v_cache.stride(0)
        and page_stride_supported
        and logical_indices.shape == (q.shape[0], 2051)
        and logical_indices.dtype == torch.int32
        and logical_indices.stride(1) == 1
        and block_table.ndim == 2
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and token_to_req.shape == (q.shape[0],)
        and token_to_req.dtype == torch.int32
        and token_to_req.stride(0) == 1
        and query_positions.shape == (q.shape[0],)
        and query_positions.dtype == torch.int64
        and query_positions.stride(0) == 1
        and sequence_lengths.shape == (block_table.shape[0],)
        and sequence_lengths.dtype == torch.int32
        and sequence_lengths.stride(0) == 1
        and k_cache.shape[0] * _qsa_xqa_page4_page_stride(k_cache)
        < _SM70_QSA_XQA_PAGE4_MARKER
    )


def _qsa_xqa_page4_page_stride(k_cache: torch.Tensor) -> int:
    """Four-token microblock IDs per cache block, counted in token-row strides."""
    return k_cache.stride(0) // (4 * k_cache.stride(1))


def _use_sm70_qsa_xqa_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
) -> bool:
    allow_pad_heads = (
        q.ndim == 3
        and q.shape[0] >= 16
        and not torch.cuda.is_current_stream_capturing()
    )
    kv_heads = k_cache.shape[2] if k_cache.ndim == 4 and k_cache.shape[2] > 0 else 1
    group_heads = q.shape[1] // kv_heads if q.ndim == 3 else 0
    padded_group = (
        (group_heads + _SM70_QSA_PAGE4_HEADS - 1) // _SM70_QSA_PAGE4_HEADS
    ) * _SM70_QSA_PAGE4_HEADS
    page4_rows = (
        q.shape[0] * (padded_group // _SM70_QSA_PAGE4_HEADS) * kv_heads
        if q.ndim == 3
        else 0
    )
    return (
        sparse_policy().value("qsa_xqa_page4")
        and current_platform.is_device_capability_family(70)
        and _flash_v100_page4_device_supported(q.device.index)
        and (
            page4_rows >= sparse_policy().value("qsa_xqa_page4_min_rows")
            or (k_cache.dtype == torch.uint8 and page4_rows > 16)
        )
        and _qsa_xqa_page4_shape_supported(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            allow_pad_heads=allow_pad_heads,
        )
    )


def _qsa_xqa_page4_block_table(
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    num_cache_blocks: int,
    page_size: int,
    physical_page_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if physical_page_stride is None:
        physical_page_stride = page_size // 4
    rows = logical_indices.shape[0]
    encoded_pages = torch.empty(
        (rows, _SM70_QSA_XQA_PAGE4_PAGES),
        dtype=torch.int64,
        device=logical_indices.device,
    )
    xqa_sequence_lengths = torch.empty(
        (rows,), dtype=torch.int32, device=logical_indices.device
    )
    _qsa_xqa_page4_table_kernel[(rows,)](
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        encoded_pages,
        xqa_sequence_lengths,
        logical_indices.stride(0),
        block_table.stride(0),
        encoded_pages.stride(0),
        rows,
        num_cache_blocks,
        block_table.shape[0],
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        COMPLETE_PAGES=2048 // 4,
        OUTPUT_PAGES=_SM70_QSA_XQA_PAGE4_PAGES,
        BLOCK_PAGES=1024,
        PHYSICAL_PAGE_STRIDE=physical_page_stride,
        num_warps=4,
    )
    sorted_pages = torch.sort(encoded_pages, dim=1).values
    physical_pages = torch.bitwise_and(
        sorted_pages,
        _SM70_QSA_XQA_PAGE4_MARKER - 1,
    ).to(torch.int32)
    return physical_pages, xqa_sequence_lengths


def _qsa_xqa_page4_workspace(
    q: torch.Tensor,
    num_partitions: int,
    kv_cache_dtype: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device_index = q.device.index if q.device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    e4m3_output = kv_cache_dtype == "fp8_e4m3"
    key = (
        device_index,
        stream_id,
        q.shape[1],
        q.shape[2],
        num_partitions,
        e4m3_output,
    )
    cache = workspace_cache("qsa_xqa_page4", _SM70_QSA_XQA_PAGE4_WORKSPACES)
    workspace = cache.get(key)
    rows = q.shape[0]
    if workspace is None or workspace[0] < rows:
        capacity = 1 << (rows - 1).bit_length()
        temporary_output = torch.empty(
            (capacity, q.shape[1], num_partitions, q.shape[2]),
            dtype=torch.float32 if e4m3_output else torch.float16,
            device=q.device,
        )
        max_logits = torch.empty(
            (capacity, q.shape[1], num_partitions),
            dtype=torch.float32,
            device=q.device,
        )
        exp_sums = torch.empty_like(max_logits)
        # torch.tensor([...], device=cuda) does a host->device copy, which is
        # illegal during CUDA graph capture. The workspace cache is keyed by the
        # active stream, so an E4M3 >16-row verify batch captured on the graph's
        # side stream rebuilds here; torch.full fills on-device (scalar kernel
        # arg, no host copy) and stays capture-safe.
        active_num_partitions = torch.full(
            (1,), num_partitions, dtype=torch.int32, device=q.device
        )
        workspace = (
            capacity,
            temporary_output,
            max_logits,
            exp_sums,
            active_num_partitions,
        )
        cache[key] = workspace
    retain_for_capture(cache, workspace, q)
    _, temporary_output, max_logits, exp_sums, active_num_partitions = workspace
    return (
        temporary_output[:rows],
        max_logits[:rows],
        exp_sums[:rows],
        active_num_partitions,
    )


def _qsa_grouped_page4_workspace(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES
    device_index = q.device.index if q.device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    key = (device_index, stream_id)
    cache = workspace_cache("qsa_grouped_page4", _SM70_QSA_GROUPED_PAGE4_WORKSPACES)
    workspace = cache.get(key)
    if workspace is None or workspace[0] < groups:
        capacity = 1 << (groups - 1).bit_length()
        grouped_pages = torch.empty(
            (capacity, _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES),
            dtype=torch.int32,
            device=q.device,
        )
        token_masks = torch.empty(
            (capacity, _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES),
            dtype=torch.uint32,
            device=q.device,
        )
        grouped_sequence_lengths = torch.empty(
            (capacity,), dtype=torch.int32, device=q.device
        )
        lse = torch.empty(
            (capacity * _SM70_QSA_GROUPED_PAGE4_QUERIES, q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )
        workspace = (
            capacity,
            grouped_pages,
            token_masks,
            grouped_sequence_lengths,
            lse,
        )
        cache[key] = workspace
    retain_for_capture(cache, workspace, q)
    _, grouped_pages, token_masks, grouped_sequence_lengths, lse = workspace
    return (
        grouped_pages[:groups],
        token_masks[:groups],
        grouped_sequence_lengths[:groups],
        lse[: q.shape[0]],
    )


def _qsa_xqa_page4_physical_kv(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # A cache with several KV heads arrives here as one head's slice: its token
    # rows are num_kv_heads * head_size apart, not head_size.
    token_stride = k_cache.stride(1)
    microblock_stride = 4 * token_stride
    if (
        token_stride == q.shape[2]
        and k_cache.stride(0) == k_cache.shape[1] * token_stride
    ):
        microblocks_per_cache_block = k_cache.shape[1] // 4
        physical_k_cache = k_cache.view(
            k_cache.shape[0] * microblocks_per_cache_block,
            4,
            1,
            q.shape[2],
        )
        physical_v_cache = v_cache.view_as(physical_k_cache)
    else:
        # The local FlashAttention ABI interleaves K and V inside every
        # physical cache block. The virtual page IDs carry that doubled block
        # stride, while this narrow view exposes a four-token page stride.
        physical_shape = (k_cache.shape[0], 4, 1, q.shape[2])
        physical_strides = (
            microblock_stride,
            token_stride,
            q.shape[2],
            1,
        )
        physical_k_cache = k_cache.as_strided(physical_shape, physical_strides)
        physical_v_cache = v_cache.as_strided(physical_shape, physical_strides)
    return physical_k_cache, physical_v_cache


def _qsa_grouped_page4_forward(
    flash_attn_v100_cuda,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    grouped_pages: torch.Tensor,
    token_masks: torch.Tensor,
    grouped_sequence_lengths: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
) -> None:
    forward_args = (
        q,
        k_cache,
        v_cache,
        out,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        lse,
        softmax_scale,
    )
    abi_version = _qsa_grouped_page4_abi_version(flash_attn_v100_cuda)
    if abi_version >= 2:
        flash_attn_v100_cuda.grouped_sparse_page4_fwd(
            *forward_args,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        return

    # ABI v1 only supports the original FP16 K/V contract. The route
    # eligibility check rejects quantized K/V before the planner runs.
    assert abi_version == 1 and kv_cache_dtype in ("auto", "float16")
    flash_attn_v100_cuda.grouped_sparse_page4_fwd(*forward_args)


def _qsa_grouped_page4_plan(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    flash_attn_v100_cuda,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan grouped page4 microblocks; the plan does not depend on Q's values."""
    grouped_pages, token_masks, grouped_sequence_lengths, lse = (
        _qsa_grouped_page4_workspace(q)
    )
    physical_page_stride = _qsa_xqa_page4_page_stride(k_cache)
    flash_attn_v100_cuda.grouped_sparse_page4_plan_fwd(
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        k_cache.shape[1],
        physical_page_stride,
        k_cache.shape[0],
    )
    if sparse_policy().value("qsa_grouped_pad_fix"):
        # W12: the planner pads each category to a multiple of 8 with
        # (physical microblock 0 = null block, mask 0) and counts the
        # padding in seq_len. The forward loads page 0's K/V for those
        # padded rows, sets P=0, but 0 * NaN survives the P@V MMA when page
        # 0 holds fp16 GDN state that decodes to E4M3 NaN (W8). Repoint
        # every mask==0 (padding) entry at this group's first real
        # microblock (column 0; real entries always carry a nonzero mask).
        # torch.where + copy_ has no host sync -> CUDA-graph capturable.
        grouped_pages.copy_(
            torch.where(token_masks == 0, grouped_pages[:, :1], grouped_pages)
        )
    return grouped_pages, token_masks, grouped_sequence_lengths, lse


def _qsa_sparse_paged_attention_sm70_grouped_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    flash_attn_v100_cuda,
) -> torch.Tensor:
    grouped_pages, token_masks, grouped_sequence_lengths, lse = _qsa_grouped_page4_plan(
        q,
        k_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        flash_attn_v100_cuda,
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(q, k_cache, v_cache)
    _qsa_grouped_page4_forward(
        flash_attn_v100_cuda,
        q,
        physical_k_cache,
        physical_v_cache,
        out,
        grouped_pages,
        token_masks,
        grouped_sequence_lengths,
        lse,
        q.shape[2] ** -0.5,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    logger.info_once(
        "Using SM70 grouped QSA Flash-V100 page4 prefill route (rows=%d, groups=%d).",
        q.shape[0],
        q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES,
        scope="process",
    )
    return out


def qsa_dcp_grouped_page4_config_reason(
    *,
    sharded: bool,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    selection_width: int,
    max_rows: int,
) -> str | None:
    """Explain static admission; tensor layout remains a runtime guard."""
    if not sharded:
        return "cache_not_dcp_sharded"
    if not current_platform.is_device_capability(70):
        return "requires_sm70"
    if not sparse_policy().qsa_dcp_grouped_page4:
        return "enable_kernel_config.sm70_sparse.qsa_dcp_grouped_page4"
    if not (
        sparse_policy().value("qsa_xqa_page4")
        and sparse_policy().value("qsa_grouped_page4")
    ):
        return "disabled_by_configuration"
    if dtype != torch.float16 or kv_cache_dtype not in (
        "auto",
        "float16",
        "fp8",
        "fp8_e4m3",
    ):
        return "requires_fp16_queries_and_fp16_or_e4m3_cache"
    if query_heads <= 0 or query_heads % 6 or kv_heads != 1 or head_dim != 256:
        return "requires_six_head_groups_one_kv_head_and_dim256"
    if selection_width != 2051:
        return "requires_grouped_page4_selection_width2051"
    if max_rows < _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS:
        return "prefill_budget_below_grouped_route_threshold"
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        return "grouped_page4_operator_missing"
    cache = "fp8_e4m3" if kv_cache_dtype in ("fp8", "fp8_e4m3") else "auto"
    if not _qsa_grouped_page4_supported(flash_attn_v100_cuda, cache):
        return "grouped_page4_operator_or_cache_abi_missing"
    return None


def qsa_dcp_sparse_paged_attention_sm70_grouped_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    local_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
) -> int:
    """Run the leading rows of a QSA DCP batch through the grouped page4 route.

    ``q`` holds the gathered heads of every DCP rank and ``local_indices`` this
    rank's compacted selection at the full 2051-column width. The grouped
    kernels take six heads, so every six-head slice reuses one plan. Localized
    IDs are causal by construction but are not ordered against positions in
    the local token space, so every query position and sequence length is set
    to the local capacity and the planner reads every column.

    Writes FP32 ``out`` and base-2 ``lse`` (-inf for rows without a local
    token), as the Triton route does. Returns the number of rows written: a
    multiple of eight, or 0 when the route does not apply. The caller runs the
    remaining rows through ``qsa_sparse_paged_attention``.
    """
    if (
        q.ndim != 3
        or q.shape[1] <= 0
        or not q.is_cuda
        or k_cache.ndim != 4
        or v_cache.ndim != 4
        or block_table.ndim != 2
        or block_table.numel() == 0
        or kv_cache_dtype not in ("auto", "float16", "fp8", "fp8_e4m3")
    ):
        return 0
    heads = 6
    group = _SM70_QSA_GROUPED_PAGE4_QUERIES
    rows = q.shape[0] // group * group
    if not (
        sparse_policy().qsa_dcp_grouped_page4
        and sparse_policy().value("qsa_xqa_page4")
        and sparse_policy().value("qsa_grouped_page4")
        and rows >= _SM70_QSA_DCP_GROUPED_PAGE4_MIN_ROWS
        and q.ndim == 3
        and q.shape[1] % heads == 0
        and out.shape == q.shape
        and out.dtype == torch.float32
        and lse.shape == q.shape[:2]
        and lse.dtype == torch.float32
        and out.device == lse.device == q.device
        # The planner rejects strided metadata; fall back instead.
        and local_indices.is_contiguous()
        and block_table.is_contiguous()
    ):
        return 0
    device_index = q.device.index
    if device_index is None:
        return 0
    capability = current_platform.get_device_capability(device_index)
    if capability is None or capability.to_int() != 70:
        return 0
    if not _flash_v100_page4_device_supported(device_index):
        return 0
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        return 0
    kv_cache_dtype = "fp8_e4m3" if kv_cache_dtype in ("fp8", "fp8_e4m3") else "auto"
    if not _qsa_grouped_page4_supported(flash_attn_v100_cuda, kv_cache_dtype):
        return 0
    capacity = block_table.shape[1] * k_cache.shape[1]
    query_positions = torch.full(
        (rows,), capacity - 1, dtype=torch.int64, device=q.device
    )
    sequence_lengths = torch.full(
        (block_table.shape[0],), capacity, dtype=torch.int32, device=q.device
    )
    q_slice = q[:rows, :heads]
    if not _qsa_xqa_page4_shape_supported(
        q_slice,
        k_cache,
        v_cache,
        local_indices[:rows],
        block_table,
        token_to_req[:rows],
        query_positions,
        sequence_lengths,
        allow_packed_pages=True,
    ):
        return 0

    grouped_pages, token_masks, grouped_sequence_lengths, slice_lse = (
        _qsa_grouped_page4_plan(
            q_slice,
            k_cache,
            local_indices[:rows],
            block_table,
            token_to_req[:rows],
            query_positions,
            sequence_lengths,
            flash_attn_v100_cuda,
        )
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(
        q_slice, k_cache, v_cache
    )
    slice_out = torch.empty(q_slice.shape, dtype=torch.float16, device=q.device)
    for head in range(0, q.shape[1], heads):
        _qsa_grouped_page4_forward(
            flash_attn_v100_cuda,
            q[:rows, head : head + heads].contiguous(),
            physical_k_cache,
            physical_v_cache,
            slice_out,
            grouped_pages,
            token_masks,
            grouped_sequence_lengths,
            slice_lse,
            q.shape[2] ** -0.5,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        out[:rows, head : head + heads].copy_(slice_out)
        # The kernel writes natural-log LSE and -1e30 for rows without keys.
        lse[:rows, head : head + heads].copy_(
            (slice_lse * math.log2(math.e)).masked_fill_(
                slice_lse <= -1.0e29, -math.inf
            )
        )
    logger.info_once(
        "Using SM70 grouped QSA Flash-V100 page4 route for DCP-local attention "
        "(rows=%d, heads=%d).",
        rows,
        q.shape[1],
    )
    return rows


def _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    flash_attn_v100_cuda,
) -> torch.Tensor:
    virtual_block_table, xqa_sequence_lengths = _qsa_xqa_page4_block_table(
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        k_cache.shape[0],
        k_cache.shape[1],
        _qsa_xqa_page4_page_stride(k_cache),
    )
    # Generic E4M3 G6 XQA supports P256 for virtual page4 caches. Its P1024
    # specialization is restricted to the page1568 layout.
    partition_size = (
        256 if kv_cache_dtype == "fp8_e4m3" else _SM70_QSA_XQA_PAGE4_PARTITION
    )
    num_partitions = math.ceil(logical_indices.shape[1] / partition_size)
    temporary_output, max_logits, exp_sums, active_num_partitions = (
        _qsa_xqa_page4_workspace(q, num_partitions, kv_cache_dtype)
    )
    physical_k_cache, physical_v_cache = _qsa_xqa_page4_physical_kv(q, k_cache, v_cache)
    flash_attn_v100_cuda.decode_paged_xqa_fwd(
        q,
        physical_k_cache,
        physical_v_cache,
        out,
        virtual_block_table,
        xqa_sequence_lengths,
        temporary_output,
        max_logits,
        exp_sums,
        active_num_partitions,
        q.shape[2] ** -0.5,
        partition_size,
        num_partitions,
        kv_cache_dtype,
        k_scale,
        v_scale,
        -1,
        -1,
        0,
    )
    logger.info_once(
        "Using SM70 QSA Flash-V100 XQA page4 prefill route (rows=%d, partitions=%d).",
        q.shape[0],
        num_partitions,
        scope="process",
    )
    return out


_SM70_QSA_NATIVE_G4G8_WORKSPACES: dict[
    tuple[int, int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _qsa_native_g4g8_plan_workspace(
    num_groups: int,
    device: torch.device,
    *,
    q_group: int = 8,
    max_pages: int = _SM70_QSA_GROUPED_PAGE4_OUTPUT_PAGES,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = int(device.index) if device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    mask_dtype = torch.int64 if q_group == 16 else torch.uint32
    key = (dev_idx, stream_id, q_group)
    needed_elems = num_groups * max_pages
    ent = _SM70_QSA_NATIVE_G4G8_WORKSPACES.get(key)
    if ent is None or ent[0] < num_groups or ent[1].numel() < needed_elems:
        cap_groups = max(
            1 << (num_groups - 1).bit_length(),
            ent[0] if ent is not None else 0,
        )
        cap_elems = max(
            cap_groups * max_pages,
            ent[1].numel() if ent is not None else 0,
        )
        pages = torch.empty((cap_elems,), dtype=torch.int32, device=device)
        masks = torch.empty((cap_elems,), dtype=mask_dtype, device=device)
        lens = torch.empty((cap_groups,), dtype=torch.int32, device=device)
        ent = (cap_groups, pages, masks, lens)
        _SM70_QSA_NATIVE_G4G8_WORKSPACES[key] = ent
    return (
        ent[1][:needed_elems].view(num_groups, max_pages),
        ent[2][:needed_elems].view(num_groups, max_pages),
        ent[3][:num_groups],
    )


def _qsa_sparse_paged_attention_sm70_xqa_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: float,
    v_scale: float,
    max_seq_len: int | None = None,
) -> torch.Tensor | None:
    kv_heads = k_cache.shape[2]
    group_heads = q.shape[1] // kv_heads if kv_heads > 0 else 0
    if (
        group_heads in (4, 8)
        and q.shape[1] == kv_heads * group_heads
        and q.shape[0] >= _SM70_QSA_GROUPED_PAGE4_QUERIES
        and q.shape[2] == 256
        and q.dtype == k_cache.dtype == v_cache.dtype == out.dtype == torch.float16
        and kv_cache_dtype in ("auto", "float16")
        and k_cache.shape[1] % 4 == 0
        and q.is_contiguous()
        and out.is_contiguous()
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if has_sm70_flashnext_prefill_ops() and hasattr(
            torch.ops.vllm_sm70_fn_prefill, "qsa_sparse_page4_fwd_d256_sm70"
        ):
            has_fast_plan = hasattr(
                torch.ops.vllm_sm70_fn_prefill, "qsa_sparse_page4_plan_sm70"
            )
            use_q16 = has_fast_plan and group_heads == 4 and q.shape[0] >= 16
            q_group = 16 if use_q16 else _SM70_QSA_GROUPED_PAGE4_QUERIES
            grouped_rows = (q.shape[0] // q_group) * q_group
            num_groups = grouped_rows // q_group
            pages_per_blk = k_cache.shape[1] // 4
            if has_fast_plan:
                max_ctx_tokens = (
                    int(max_seq_len)
                    if max_seq_len is not None and max_seq_len > 0
                    else int(block_table.shape[1]) * int(k_cache.shape[1])
                )
                use_small_hash = bool(use_q16 and max_ctx_tokens <= 14336)
                out_pages = 4096 if (not use_q16 or use_small_hash) else 8192
                pages, masks, g_lens = _qsa_native_g4g8_plan_workspace(
                    num_groups, q.device, q_group=q_group, max_pages=out_pages
                )
                torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
                    logical_indices[:grouped_rows],
                    block_table,
                    token_to_req[:grouped_rows],
                    query_positions[:grouped_rows],
                    sequence_lengths,
                    pages,
                    masks,
                    g_lens,
                    int(k_cache.shape[1]),
                    int(pages_per_blk),
                    int(k_cache.shape[0]),
                    int(q_group),
                    use_small_hash,
                )
                torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_sm70(
                    out[:grouped_rows],
                    q[:grouped_rows],
                    k_cache,
                    v_cache,
                    pages,
                    masks,
                    g_lens,
                    float(q.shape[2] ** -0.5),
                )
                logger.info_once(
                    "Using native SM70 HMMA D=256 QSA sparse page4 prefill "
                    "(rows=%d, kv_heads=%d, G=%d, Q_GROUP=%d, fast_plan=True).",
                    grouped_rows,
                    kv_heads,
                    group_heads,
                    q_group,
                    scope="process",
                )
                if grouped_rows == q.shape[0]:
                    return out
                rem = _qsa_sparse_paged_attention_sm70_xqa_page4(
                    q[grouped_rows:].contiguous(),
                    k_cache,
                    v_cache,
                    logical_indices[grouped_rows:],
                    block_table,
                    token_to_req[grouped_rows:],
                    query_positions[grouped_rows:],
                    sequence_lengths,
                    out[grouped_rows:],
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                )
                if rem is not None:
                    return out
            try:
                from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
            except ImportError:
                flash_attn_v100_cuda = None
            if flash_attn_v100_cuda is not None and hasattr(
                flash_attn_v100_cuda, "grouped_sparse_page4_plan_fwd"
            ):
                grouped_rows = (
                    q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES
                ) * _SM70_QSA_GROUPED_PAGE4_QUERIES
                num_groups = grouped_rows // _SM70_QSA_GROUPED_PAGE4_QUERIES
                pages, masks, g_lens = _qsa_native_g4g8_plan_workspace(
                    num_groups, q.device
                )
                flash_attn_v100_cuda.grouped_sparse_page4_plan_fwd(
                    logical_indices[:grouped_rows],
                    block_table,
                    token_to_req[:grouped_rows],
                    query_positions[:grouped_rows],
                    sequence_lengths,
                    pages,
                    masks,
                    g_lens,
                    k_cache.shape[1],
                    pages_per_blk,
                    k_cache.shape[0],
                )
                torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_sm70(
                    out[:grouped_rows],
                    q[:grouped_rows],
                    k_cache,
                    v_cache,
                    pages,
                    masks,
                    g_lens,
                    float(q.shape[2] ** -0.5),
                )
                logger.info_once(
                    "Using native SM70 HMMA D=256 QSA sparse page4 prefill "
                    "(rows=%d, kv_heads=%d, G=%d).",
                    grouped_rows,
                    kv_heads,
                    group_heads,
                    scope="process",
                )
                if grouped_rows == q.shape[0]:
                    return out
                rem = _qsa_sparse_paged_attention_sm70_xqa_page4(
                    q[grouped_rows:].contiguous(),
                    k_cache,
                    v_cache,
                    logical_indices[grouped_rows:],
                    block_table,
                    token_to_req[grouped_rows:],
                    query_positions[grouped_rows:],
                    sequence_lengths,
                    out[grouped_rows:],
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                )
                return out if rem is not None else None
    if kv_heads > 1:
        # A rank with several KV heads (e.g. a TP1 stage: 24 query heads, 2 KV
        # heads) runs each KV head's block of query heads against that head's
        # slice of the cache; the native routes take one KV head per call.
        group_heads = q.shape[1] // kv_heads
        for kv_head in range(kv_heads):
            heads = slice(kv_head * group_heads, (kv_head + 1) * group_heads)
            group_out = torch.empty(
                (q.shape[0], group_heads, q.shape[2]),
                dtype=out.dtype,
                device=out.device,
            )
            if (
                _qsa_sparse_paged_attention_sm70_xqa_page4(
                    q[:, heads].contiguous(),
                    k_cache[:, :, kv_head : kv_head + 1],
                    v_cache[:, :, kv_head : kv_head + 1],
                    logical_indices,
                    block_table,
                    token_to_req,
                    query_positions,
                    sequence_lengths,
                    group_out,
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                )
                is None
            ):
                return None
            out[:, heads].copy_(group_out)
        return out
    if q.shape[1] % _SM70_QSA_PAGE4_HEADS != 0:
        # Native Flash-V100 page4 kernels pack 6 query heads per KV head (e.g.
        # Qwen3.8). For G=4 (TP4) or G=8 (TP2/TP1), zero-pad Q to the next
        # multiple of 6 (6 or 12) and slice back; all heads share the same KV
        # reads so padding adds zero KV traffic and unlocks HMMA speed.
        orig_heads = q.shape[1]
        padded_heads = (
            (orig_heads + _SM70_QSA_PAGE4_HEADS - 1) // _SM70_QSA_PAGE4_HEADS
        ) * _SM70_QSA_PAGE4_HEADS
        q_pad = torch.zeros(
            (q.shape[0], padded_heads, q.shape[2]), dtype=q.dtype, device=q.device
        )
        q_pad[:, :orig_heads, :].copy_(q)
        out_pad = torch.empty_like(q_pad)
        res = _qsa_sparse_paged_attention_sm70_xqa_page4(
            q_pad,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            out_pad,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        if res is None:
            return None
        out.copy_(out_pad[:, :orig_heads, :])
        return out
    head_rows = q.shape[1] // _SM70_QSA_PAGE4_HEADS
    if head_rows > 1:
        if not out.is_contiguous():
            return None
        # All query heads of a QSA row share one latent KV head and one
        # selection. A rank with 6*R heads therefore runs as R consecutive
        # 6-head pseudo-rows that repeat the row's selection, position and
        # request: a grouped tile of 8 pseudo-rows is 8/R rows x 6*R heads and
        # loads the union of only 8/R selections.
        rows = q.shape[0] * head_rows
        shape = (rows, _SM70_QSA_PAGE4_HEADS, q.shape[2])
        if (
            _qsa_sparse_paged_attention_sm70_xqa_page4(
                q.reshape(shape),
                k_cache,
                v_cache,
                logical_indices.repeat_interleave(head_rows, dim=0),
                block_table,
                token_to_req.repeat_interleave(head_rows, dim=0),
                query_positions.repeat_interleave(head_rows, dim=0),
                sequence_lengths,
                out.view(shape),
                kv_cache_dtype,
                k_scale,
                v_scale,
            )
            is None
        ):
            return None
        return out
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except ImportError:
        logger.warning_once(
            "SM70 QSA page4 XQA route is unavailable because Flash-V100 "
            "could not be imported; using Triton sparse attention."
        )
        return None
    if not hasattr(flash_attn_v100_cuda, "decode_paged_xqa_fwd"):
        logger.warning_once(
            "SM70 QSA page4 XQA route is unavailable in this Flash-V100 build; "
            "using Triton sparse attention."
        )
        return None

    grouped_enabled = sparse_policy().value(
        "qsa_grouped_page4"
    ) and _qsa_grouped_page4_supported(flash_attn_v100_cuda, kv_cache_dtype)
    if grouped_enabled:
        grouped_rows = (
            q.shape[0] // _SM70_QSA_GROUPED_PAGE4_QUERIES
        ) * _SM70_QSA_GROUPED_PAGE4_QUERIES
        if grouped_rows:
            _qsa_sparse_paged_attention_sm70_grouped_page4(
                q[:grouped_rows],
                k_cache,
                v_cache,
                logical_indices[:grouped_rows],
                block_table,
                token_to_req[:grouped_rows],
                query_positions[:grouped_rows],
                sequence_lengths,
                out[:grouped_rows],
                kv_cache_dtype,
                k_scale,
                v_scale,
                flash_attn_v100_cuda,
            )
        if grouped_rows == q.shape[0]:
            return out

        logger.info_once(
            "Splitting a non-grouped page4 batch across grouped/XQA routes "
            "(rows=%d, grouped_rows=%d, kv_cache_dtype=%s).",
            q.shape[0],
            grouped_rows,
            kv_cache_dtype,
        )
        _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
            q[grouped_rows:],
            k_cache,
            v_cache,
            logical_indices[grouped_rows:],
            block_table,
            token_to_req[grouped_rows:],
            query_positions[grouped_rows:],
            sequence_lengths,
            out[grouped_rows:],
            kv_cache_dtype,
            k_scale,
            v_scale,
            flash_attn_v100_cuda,
        )
        return out

    if kv_cache_dtype == "fp8_e4m3" and q.shape[0] > 16:
        # The generic E4M3 XQA kernel accepts at most 16 query rows. Scheduler
        # iterations can mix a large prefill (or catch-up chunk) with decode
        # rows. If an older Flash-V100 build lacks the quantized grouped ABI,
        # retain correctness by slicing the work into supported XQA batches.
        # This avoids both an invalid B>16 launch and the larger Triton split-K
        # fallback workspace.
        logger.info_once(
            "Splitting an E4M3 page4 batch across supported XQA launches "
            "because this Flash-V100 build lacks the quantized grouped ABI "
            "(rows=%d).",
            q.shape[0],
        )
        for row_start in range(0, q.shape[0], 16):
            row_end = min(row_start + 16, q.shape[0])
            _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
                q[row_start:row_end],
                k_cache,
                v_cache,
                logical_indices[row_start:row_end],
                block_table,
                token_to_req[row_start:row_end],
                query_positions[row_start:row_end],
                sequence_lengths,
                out[row_start:row_end],
                kv_cache_dtype,
                k_scale,
                v_scale,
                flash_attn_v100_cuda,
            )
        return out

    return _qsa_sparse_paged_attention_sm70_xqa_page4_batch(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        out,
        kv_cache_dtype,
        k_scale,
        v_scale,
        flash_attn_v100_cuda,
    )


def _use_sm70_qsa_resolved_indices(q, k_cache, indices, kv_cache_dtype):
    """Admit only the measured checkpoint-FP16 M1 TP4 cache geometry."""
    return bool(
        current_platform.is_device_capability(70)
        and q.shape == (1, 6, 256)
        and q.dtype == k_cache.dtype == torch.float16
        and k_cache.shape[1:] == (400, 1, 256)
        and k_cache.shape[0] * 400 < 2**31
        and indices.shape == (1, 2051)
        and indices.dtype == torch.int32
        and kv_cache_dtype in ("auto", "float16")
    )


def qsa_e4m3_capability_reason(dtype: torch.dtype) -> str | None:
    """Software E4M3 decode uses the tensor-core dtype of the query."""
    if not current_platform.is_cuda() or not current_platform.has_device_capability(70):
        return "requires CUDA tensor cores with compute capability at least 7.0"
    if dtype == torch.float16:
        return None
    if dtype == torch.bfloat16 and current_platform.has_device_capability(80):
        return None
    return "requires FP16 activations, or native BF16 tensor cores"


_SM70_QSA_GPU_INT8_OP = None
_SM70_QSA_GPU_INT8_PROBED = False
_SM70_QSA_GPU_INT8_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_SM70_QSA_GPU_FP16_OP = None
_SM70_QSA_GPU_FP16_PROBED = False
_SM70_QSA_GPU_FP16_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_SM70_QSA_SPARSE_M8_OP = None
_SM70_QSA_SPARSE_M8_PROBED = False
_SM70_QSA_SPARSE_M8_SPLITS = 40
_SM70_QSA_SPARSE_M8_MAX_REQS = 8
_SM70_QSA_SPARSE_M8_CTA_BUDGET = 160
_SM70_QSA_SPARSE_M8_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sm70_qsa_sparse_m8_op():
    global _SM70_QSA_SPARSE_M8_OP, _SM70_QSA_SPARSE_M8_PROBED
    if _SM70_QSA_SPARSE_M8_PROBED:
        return _SM70_QSA_SPARSE_M8_OP
    _SM70_QSA_SPARSE_M8_PROBED = True
    if not current_platform.is_device_capability(70):
        return None
    try:
        import importlib

        importlib.import_module("vllm._sm70_qsa_device_C")
        ns = getattr(torch.ops, "vllm_sm70_qsa_device", None)
        op = getattr(ns, "run_sparse_m8_w8", None)
        if op is not None:
            try:

                @torch.library.register_fake("vllm_sm70_qsa_device::run_sparse_m8_w8")
                def _fake_sparse_m8_w8(
                    q,
                    k_cache,
                    v_cache,
                    u_blocks,
                    u_mask,
                    u_count,
                    block_table,
                    positions,
                    lengths,
                    out,
                    gate,
                    ws_o,
                    ws_ml,
                    splits=40,
                ):
                    return None
            except Exception:
                pass
        _SM70_QSA_SPARSE_M8_OP = op
    except Exception:
        _SM70_QSA_SPARSE_M8_OP = None
    return _SM70_QSA_SPARSE_M8_OP


def sm70_qsa_sparse_m8_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
) -> bool:
    if _get_sm70_qsa_sparse_m8_op() is None:
        return False
    nreq = int(block_table.shape[0]) if block_table.ndim == 2 else 0
    m_rows = int(q.shape[0]) if q.ndim == 3 else 0
    return bool(
        q.is_cuda
        and q.ndim == 3
        and 1 <= nreq <= _SM70_QSA_SPARSE_M8_MAX_REQS
        and m_rows >= nreq
        and (m_rows % nreq) == 0
        and 1 <= (m_rows // nreq) <= 8
        and 1 <= q.shape[1] <= 32
        and q.shape[2] == 256
        and q.dtype == torch.float16
        and q.stride(2) == 1
        and k_cache.ndim == 4
        and v_cache.shape == k_cache.shape
        and k_cache.shape[2] == 1
        and k_cache.shape[3] == 256
        and k_cache.dtype == torch.float16
        and v_cache.dtype == torch.float16
        and k_cache.shape[1] % 4 == 0
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and k_cache.data_ptr() % 16 == 0
        and v_cache.data_ptr() % 16 == 0
        and k_cache.stride(0) % 8 == 0
        and k_cache.stride(1) % 8 == 0
        and v_cache.stride(0) % 8 == 0
        and v_cache.stride(1) % 8 == 0
        and block_table.ndim == 2
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and query_positions is not None
        and query_positions.numel() >= m_rows
        and sequence_lengths is not None
        and sequence_lengths.numel() >= nreq
    )


def qsa_sparse_m8_w8_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    u_blocks: torch.Tensor,
    u_mask: torch.Tensor,
    u_count: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor | None = None,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    k_global_scale: float = 1.0,
    v_global_scale: float = 1.0,
) -> bool:
    if (
        k_scale_cache is not None
        and v_scale_cache is not None
        and k_cache.dtype == torch.uint8
        and k_cache.shape[-1] == 128
    ):
        import importlib

        importlib.import_module("vllm._sm70_qsa_device_C")
        nv4_op = getattr(torch.ops.vllm_sm70_qsa_device, "run_sparse_m8_w8_nvfp4", None)
        if nv4_op is None:
            return False
        b_reqs = int(block_table.shape[0])
        hq = int(q.shape[1])
        splits = 40
        ws_key = (
            q.device,
            b_reqs,
            hq,
            splits,
            int(torch.cuda.current_stream(q.device).cuda_stream),
        )
        cache = workspace_cache("qsa_sparse_m8_nvfp4", _SM70_QSA_GPU_FP16_WORKSPACES)
        ws = cache.get(ws_key)
        if ws is None:
            ws = (
                torch.empty(
                    b_reqs * hq * 8 * splits * 256, dtype=torch.float16, device=q.device
                ),
                torch.empty(
                    b_reqs * hq * 8 * splits * 2, dtype=torch.float32, device=q.device
                ),
            )
            cache[ws_key] = ws
        retain_for_capture(cache, ws, q)
        nv4_op(
            q,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            u_blocks,
            u_mask,
            u_count,
            block_table,
            query_positions,
            sequence_lengths,
            out,
            output_gate,
            ws[0],
            ws[1],
            float(k_global_scale),
            float(v_global_scale),
            splits,
        )
        return True
    op = _get_sm70_qsa_sparse_m8_op()
    if op is None or not sm70_qsa_sparse_m8_supported(
        q, k_cache, v_cache, block_table, query_positions, sequence_lengths
    ):
        return False
    if out.shape != q.shape or out.dtype != torch.float16 or out.stride(2) != 1:
        return False
    output_gate_view = (
        None
        if output_gate is None
        else (output_gate if output_gate.shape == q.shape else output_gate.view_as(q))
    )
    if output_gate_view is not None and (
        output_gate_view.dtype != torch.float16 or output_gate_view.stride(2) != 1
    ):
        return False
    pos = (
        query_positions
        if query_positions.dtype in (torch.int64, torch.int32)
        and query_positions.is_contiguous()
        else query_positions.to(torch.int64).contiguous()
    )
    lens = (
        sequence_lengths
        if sequence_lengths.dtype == torch.int32 and sequence_lengths.is_contiguous()
        else sequence_lengths.to(torch.int32).contiguous()
    )
    nreq = int(block_table.shape[0])
    hq = int(q.shape[1])
    total_groups = nreq * hq
    splits = min(
        _SM70_QSA_SPARSE_M8_SPLITS,
        max(1, _SM70_QSA_SPARSE_M8_CTA_BUDGET // total_groups),
    )
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    m8_ws_key = (q.device, total_groups, splits, stream_id)
    cache = workspace_cache("qsa_sparse_m8", _SM70_QSA_SPARSE_M8_WORKSPACES)
    ws = cache.get(m8_ws_key)
    if ws is None:
        ws = (
            torch.empty(
                total_groups * splits * 8 * 256,
                dtype=torch.float16,
                device=q.device,
            ),
            torch.empty(
                total_groups * 8 * splits * 2,
                dtype=torch.float32,
                device=q.device,
            ),
        )
        cache[m8_ws_key] = ws
    retain_for_capture(cache, ws, q)
    ws_o, ws_ml = ws
    op(
        q,
        k_cache,
        v_cache,
        u_blocks,
        u_mask,
        u_count,
        block_table,
        pos,
        lens,
        out,
        output_gate_view,
        ws_o,
        ws_ml,
        splits,
    )
    logger.info_once(
        "Using SM70 QSA shared-KV all-heads Tensor-Core sparse attention "
        "(M=%d, B=%d, HQ=%d, splits=%d).",
        q.shape[0],
        nreq,
        hq,
        splits,
    )
    return True


def _get_sm70_qsa_gpu_kv_fp16_op():
    global _SM70_QSA_GPU_FP16_OP, _SM70_QSA_GPU_FP16_PROBED
    if _SM70_QSA_GPU_FP16_PROBED:
        return _SM70_QSA_GPU_FP16_OP
    _SM70_QSA_GPU_FP16_PROBED = True
    if not current_platform.is_device_capability(70):
        return None
    try:
        import importlib

        importlib.import_module("vllm._sm70_qsa_device_C")
        ns = getattr(torch.ops, "vllm_sm70_qsa_device", None)
        _SM70_QSA_GPU_FP16_OP = getattr(ns, "run_gpu_kv_fp16", None)
    except Exception:
        _SM70_QSA_GPU_FP16_OP = None
    return _SM70_QSA_GPU_FP16_OP


def _try_sm70_qsa_gpu_kv_fp16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
    out: torch.Tensor,
    output_gate: torch.Tensor | None,
    lse: torch.Tensor | None,
) -> bool:
    op = _get_sm70_qsa_gpu_kv_fp16_op()
    if op is None:
        return False
    m_rows = q.shape[0]
    if (
        not (1 <= m_rows <= 64)
        or q.dtype != torch.float16
        or q.shape[2] != 256
        or q.shape[1] % 4 != 0
        or k_cache.shape[2] != 1
        or k_cache.dtype != torch.float16
        or v_cache.dtype != torch.float16
        or q.data_ptr() % 16 != 0
        or q.stride(0) % 8 != 0
        or q.stride(1) % 8 != 0
        or k_cache.data_ptr() % 16 != 0
        or v_cache.data_ptr() % 16 != 0
        or k_cache.stride(0) % 8 != 0
        or k_cache.stride(1) % 8 != 0
        or v_cache.stride(0) % 8 != 0
        or v_cache.stride(1) % 8 != 0
    ):
        return False
    pos = None
    if query_positions is not None:
        pos = (
            query_positions
            if query_positions.dtype == torch.int64 and query_positions.is_contiguous()
            else query_positions.to(torch.int64).contiguous()
        )
    lens = None
    if sequence_lengths is not None:
        lens = (
            sequence_lengths
            if sequence_lengths.dtype == torch.int32
            and sequence_lengths.is_contiguous()
            else sequence_lengths.to(torch.int32).contiguous()
        )
    req = token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous()
    width = logical_indices.shape[1]
    total_tiles = (width + 63) // 64
    head_step = 8 if q.shape[1] % 8 == 0 else 4
    max_splits = 64 if m_rows <= 16 else (32 if m_rows <= 32 else 16)
    splits = min(total_tiles, max_splits)
    max_m_ws = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 64)
    stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
    ws_key = (q.device, head_step, max_m_ws, splits, stream_id)
    cache = workspace_cache("qsa_gpu_fp16", _SM70_QSA_GPU_FP16_WORKSPACES)
    ws = cache.get(ws_key)
    if ws is None:
        ws = (
            torch.empty(
                max_m_ws * head_step * splits * 256,
                dtype=torch.float32,
                device=q.device,
            ),
            torch.empty(
                max_m_ws * head_step * splits * 2,
                dtype=torch.float32,
                device=q.device,
            ),
        )
        cache[ws_key] = ws
    retain_for_capture(cache, ws, q)
    partial_buf, state_buf = ws
    op(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        req,
        pos,
        lens,
        out,
        output_gate,
        lse,
        partial_buf,
        state_buf,
    )
    return True


def _get_sm70_qsa_gpu_kv_int8_op():
    global _SM70_QSA_GPU_INT8_OP, _SM70_QSA_GPU_INT8_PROBED
    if _SM70_QSA_GPU_INT8_PROBED:
        return _SM70_QSA_GPU_INT8_OP
    _SM70_QSA_GPU_INT8_PROBED = True
    if not current_platform.is_device_capability(70):
        return None
    try:
        import importlib

        importlib.import_module("vllm._sm70_qsa_device_C")
        ns = getattr(torch.ops, "vllm_sm70_qsa_device", None)
        _SM70_QSA_GPU_INT8_OP = getattr(ns, "run_gpu_kv_int8", None)
    except Exception:
        _SM70_QSA_GPU_INT8_OP = None
    return _SM70_QSA_GPU_INT8_OP


def _try_sm70_qsa_gpu_kv_int8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor | None,
    v_scale_cache: torch.Tensor | None,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor | None,
    sequence_lengths: torch.Tensor | None,
    out: torch.Tensor,
    output_gate: torch.Tensor | None,
    lse: torch.Tensor | None,
) -> bool:
    op = _get_sm70_qsa_gpu_kv_int8_op()
    if op is None:
        return False
    if (
        k_scale_cache is None
        or v_scale_cache is None
        or q.dtype != torch.float16
        or q.shape[2] != 256
        or (q.shape[1] % 6 != 0 and q.shape[1] % 4 != 0)
        or k_cache.shape[2] != 1
        or k_cache.dtype != torch.int8
        or v_cache.dtype != torch.int8
        or k_scale_cache.dtype != torch.float32
        or v_scale_cache.dtype != torch.float32
        or q.data_ptr() % 16 != 0
        or q.stride(0) % 8 != 0
        or q.stride(1) % 8 != 0
        or k_cache.data_ptr() % 8 != 0
        or v_cache.data_ptr() % 8 != 0
        or k_cache.stride(0) % 8 != 0
        or k_cache.stride(1) % 8 != 0
        or v_cache.stride(0) % 8 != 0
        or v_cache.stride(1) % 8 != 0
    ):
        return False
    pos = None
    if query_positions is not None:
        pos = (
            query_positions
            if query_positions.dtype == torch.int64 and query_positions.is_contiguous()
            else query_positions.to(torch.int64).contiguous()
        )
    lens = None
    if sequence_lengths is not None:
        lens = (
            sequence_lengths
            if sequence_lengths.dtype == torch.int32
            and sequence_lengths.is_contiguous()
            else sequence_lengths.to(torch.int32).contiguous()
        )
    req = token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous()
    m_rows = q.shape[0]
    width = logical_indices.shape[1]
    splits = (width + 63) // 64
    partial_buf = state_buf = None
    if m_rows <= 32 and splits <= 64:
        head_step = 8 if q.shape[1] % 8 == 0 else (6 if q.shape[1] % 6 == 0 else 4)
        stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
        ws_key = (q.device, head_step, splits, stream_id)
        cache = workspace_cache("qsa_gpu_int8", _SM70_QSA_GPU_INT8_WORKSPACES)
        ws = cache.get(ws_key)
        if ws is None:
            ws = (
                torch.empty(
                    32 * head_step * splits * 256,
                    dtype=torch.float32,
                    device=q.device,
                ),
                torch.empty(
                    32 * head_step * splits * 2,
                    dtype=torch.float32,
                    device=q.device,
                ),
            )
            cache[ws_key] = ws
        retain_for_capture(cache, ws, q)
        partial_buf, state_buf = ws
    op(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        logical_indices,
        block_table,
        req,
        pos,
        lens,
        out,
        output_gate,
        lse,
        partial_buf,
        state_buf,
    )
    return True


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    lse: torch.Tensor | None = None,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Run sparse GQA, optionally returning base-2 LSE for a cross-rank merge.

    LSE callers may supply FP32 output to avoid rounding each rank's partial
    result. Apply output gating after the cross-rank merge, not per rank.
    """

    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires CUDA and Triton")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    expected_k_dim = 128 if kv_cache_dtype == "nvfp4" else q.shape[2]
    if k_cache.shape[3] != expected_k_dim or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA sparse attention requires FP16 or BF16 queries")
    kv_e4m3 = kv_cache_dtype in ("fp8", "fp8_e4m3")
    kv_int8_pth = kv_cache_dtype in ("int8", "int8_per_token_head")
    kv_nvfp4 = kv_cache_dtype == "nvfp4"
    if kv_nvfp4:
        if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
            raise ValueError("QSA NVFP4 planar K/V data must use uint8 storage")
        if k_scale_cache is None or v_scale_cache is None:
            raise ValueError("QSA NVFP4 planar K/V caches require group scale views")
        if k_cache.shape[3] != 128 or k_scale_cache.shape[3] != 16:
            raise ValueError("QSA NVFP4 planar K/V requires 128B data + 16B scale")
    elif kv_e4m3:
        if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
            raise ValueError("QSA E4M3 K/V caches must use uint8 storage")
        if not math.isfinite(k_scale) or not math.isfinite(v_scale):
            raise ValueError("QSA E4M3 K/V scales must be finite")
        if k_scale <= 0.0 or v_scale <= 0.0:
            raise ValueError("QSA E4M3 K/V scales must be positive")
    elif kv_int8_pth:
        if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
            raise ValueError("QSA INT8 K/V caches must use int8 storage")
        if k_scale_cache is None or v_scale_cache is None:
            raise ValueError("QSA INT8 per-token-head K/V caches require scale views")
    else:
        if kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise ValueError(f"Unsupported QSA K/V cache dtype: {kv_cache_dtype}")
        if q.dtype != k_cache.dtype or q.dtype != v_cache.dtype:
            raise ValueError("QSA unquantized K/V caches must match query dtype")
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    allowed_output_dtypes = (q.dtype, torch.float32) if lse is not None else (q.dtype,)
    assert out.dtype in allowed_output_dtypes and out.device == q.device
    assert out.stride(2) == 1
    if lse is not None:
        if (
            lse.shape != q.shape[:2]
            or lse.dtype != torch.float32
            or lse.device != q.device
            or not lse.is_contiguous()
        ):
            raise ValueError("QSA LSE requires contiguous FP32 [rows, heads] output")
        if output_gate is not None:
            raise ValueError(
                "QSA DCP must apply its gate after merging partial outputs"
            )
    output_gate_view = (
        None
        if output_gate is None
        else (output_gate if output_gate.shape == q.shape else output_gate.view_as(q))
    )
    if output_gate_view is not None:
        if output_gate_view.dtype != q.dtype or output_gate_view.device != q.device:
            raise ValueError("QSA output gate must match the query dtype and device")
        if output_gate_view.stride(2) != 1:
            raise ValueError("QSA output gate must be contiguous in head dimension")
    if not q.shape[0]:
        return out

    if (
        kv_nvfp4
        and lse is None
        and query_positions is not None
        and sequence_lengths is not None
        and q.dtype == torch.float16
        and out.dtype == torch.float16
        and q.shape[2] == 256
    ):
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        kv_heads = k_cache.shape[2]
        group_heads = q.shape[1] // kv_heads
        if (
            group_heads in (4, 8)
            and has_sm70_flashnext_prefill_ops()
            and hasattr(
                torch.ops.vllm_sm70_fn_prefill, "qsa_sparse_page4_fwd_d256_nvfp4_sm70"
            )
            and hasattr(torch.ops.vllm_sm70_fn_prefill, "qsa_sparse_page4_plan_sm70")
        ):
            q_group = 16 if group_heads == 4 else 8
            m_orig = q.shape[0]
            pad_m = ((m_orig + q_group - 1) // q_group) * q_group
            q_in = (
                q
                if pad_m == m_orig
                else torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad_m - m_orig))
            )
            idx_in = (
                logical_indices
                if pad_m == m_orig
                else torch.nn.functional.pad(
                    logical_indices, (0, 0, 0, pad_m - m_orig), value=-1
                )
            )
            req_in = (
                token_to_req
                if pad_m == m_orig
                else torch.nn.functional.pad(token_to_req, (0, pad_m - m_orig), value=0)
            )
            pos_in = (
                query_positions
                if pad_m == m_orig
                else torch.nn.functional.pad(
                    query_positions, (0, pad_m - m_orig), value=0
                )
            )
            out_buf = out if pad_m == m_orig else torch.empty_like(q_in)
            num_groups = pad_m // q_group
            pages_per_blk = k_cache.shape[1] // 4
            max_ctx_tokens = (
                int(max_seq_len)
                if max_seq_len is not None and max_seq_len > 0
                else int(block_table.shape[1]) * int(k_cache.shape[1])
            )
            use_small_hash = bool(q_group == 16 and max_ctx_tokens <= 14336)
            out_pages = 4096 if (q_group == 8 or use_small_hash) else 8192
            pages, masks, g_lens = _qsa_native_g4g8_plan_workspace(
                num_groups, q.device, q_group=q_group, max_pages=out_pages
            )
            torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
                idx_in,
                block_table,
                req_in,
                pos_in,
                sequence_lengths,
                pages,
                masks,
                g_lens,
                int(k_cache.shape[1]),
                int(pages_per_blk),
                int(k_cache.shape[0]),
                int(q_group),
                use_small_hash,
            )
            assert k_scale_cache is not None and v_scale_cache is not None
            torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_nvfp4_sm70(
                out_buf,
                q_in,
                k_cache,
                v_cache,
                k_scale_cache,
                v_scale_cache,
                pages,
                masks,
                g_lens,
                float(k_scale),
                float(v_scale),
                float(q.shape[2] ** -0.5),
            )
            if pad_m != m_orig:
                out.copy_(out_buf[:m_orig])
            if output_gate_view is not None:
                _qsa_output_gate(out, output_gate_view)
            return out

    if kv_int8_pth and _try_sm70_qsa_gpu_kv_int8(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        out,
        output_gate_view,
        lse,
    ):
        return out

    if (
        not kv_e4m3
        and not kv_int8_pth
        and _try_sm70_qsa_gpu_kv_fp16(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            out,
            output_gate_view,
            lse,
        )
    ):
        return out

    if lse is None and _use_sm70_qsa_xqa_page4(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
    ):
        assert query_positions is not None and sequence_lengths is not None
        xqa_output = _qsa_sparse_paged_attention_sm70_xqa_page4(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            out,
            "fp8_e4m3" if kv_e4m3 else "auto",
            k_scale,
            v_scale,
            max_seq_len=max_seq_len,
        )
        if xqa_output is not None:
            if output_gate_view is not None:
                _qsa_output_gate(xqa_output, output_gate_view)
            return xqa_output

    resolved_indices = _use_sm70_qsa_resolved_indices(
        q, k_cache, logical_indices, kv_cache_dtype
    )
    if resolved_indices:
        physical_indices = torch.empty_like(logical_indices)
        _qsa_resolve_physical_indices_kernel[(1, triton.cdiv(2051, 256))](
            logical_indices,
            block_table,
            token_to_req,
            physical_indices,
            logical_indices.stride(0),
            block_table.stride(0),
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=2051,
            PAGE_SIZE=400,
            PAGE_TABLE_WIDTH=block_table.shape[1],
            BLOCK=256,
            num_warps=4,
        )
        logical_indices = physical_indices

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    block_n, target_splits, partial_warps = _qsa_sparse_launch_profile(
        base_programs,
        block_m,
        not current_platform.has_device_capability(80),
    )

    if _use_sm70_qsa_two_warp_partial(q.shape[0], group_size, head_dim):
        # Exact Qwen4Exp TP4 decode family. Two warps preserve the existing
        # split/merge arithmetic and cut the partial-kernel time on V100.
        partial_warps = 2

    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        lse,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0) if output_gate_view is not None else 0,
        output_gate_view.stride(1) if output_gate_view is not None else 0,
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        k_scale,
        v_scale,
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KV_E4M3=kv_e4m3,
        RESOLVED_INDICES=resolved_indices,
        KV_INT8_PTH=kv_int8_pth,
        K_SCALES=k_scale_cache,
        V_SCALES=v_scale_cache,
        stride_ks_block=k_scale_cache.stride(0) if k_scale_cache is not None else 0,
        stride_ks_token=k_scale_cache.stride(1) if k_scale_cache is not None else 0,
        stride_ks_head=k_scale_cache.stride(2) if k_scale_cache is not None else 0,
        stride_vs_block=v_scale_cache.stride(0) if v_scale_cache is not None else 0,
        stride_vs_token=v_scale_cache.stride(1) if v_scale_cache is not None else 0,
        stride_vs_head=v_scale_cache.stride(2) if v_scale_cache is not None else 0,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        lse,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0) if output_gate_view is not None else 0,
        output_gate_view.stride(1) if output_gate_view is not None else 0,
        q.shape[0],
        v_scale,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        KV_E4M3=kv_e4m3,
        num_warps=2,
        num_stages=1,
    )
    return out


def _qsa_sparse_launch_profile(
    base_programs: int,
    block_m: int,
    is_pre_ampere: bool,
) -> tuple[int, int, int]:
    """Return BLOCK_N, target splits, and warps for sparse QSA."""
    small_profile_limit = 8 if block_m <= 8 else 4

    # Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4 attention shapes.
    # Narrow tiles favor decode; wide tiles improve throughput for prefill.
    if base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
    if is_pre_ampere and block_n == 64:
        # Pre-Ampere: the 64-column tile at D=256 does not fit Turing's
        # 64 KiB shared-memory limit (Triton OutOfResources -- the kernel
        # cannot launch on SM75 at all), and two warps serialize the D=256
        # tensor-core work on V100. A 16-column tile with four warps
        # launches on both and measured 1.16-2.6x faster than the best
        # previously runnable profile across the 64..2048-row prefill
        # regimes (V100-PCIE-32GB and Quadro RTX 8000, see #441).
        partial_warps = 4
        block_n = 16
    return block_n, target_splits, partial_warps


def _use_sm70_qsa_two_warp_partial(
    num_query_tokens: int,
    group_size: int,
    head_dim: int,
) -> bool:
    """Gate the bitwise small-batch SM70 sparse-QSA launch policy."""
    return bool(
        0 < num_query_tokens <= 16
        and group_size in (4, 6)
        and head_dim == 256
        and current_platform.is_device_capability(70)
    )


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""

    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""

    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_m8_w8_attention",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "sm70_qsa_sparse_m8_supported",
]
