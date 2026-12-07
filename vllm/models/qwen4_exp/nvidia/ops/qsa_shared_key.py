# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capability-gated shared-key scoring and fused Top-512 for QSA decode."""

import importlib
from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.ops.sm70_workspaces import retain_for_capture, workspace_cache

logger = init_logger(__name__)

_HIST_BINS = 512
_TOPK = 512
_MAX_TIE_CAP = 8192
_MAX_ROWS = 64
_L2_UMASK_WORDS = 16384
_MAX_UNION_BLOCKS = 4224
_MAX_UNION_REQS = 8
_STANDALONE_TOPK_WS: dict[torch.device, tuple[torch.Tensor, ...]] = {}
_STANDALONE_UNION_WS: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def _fused_topk_workspace(device: torch.device) -> tuple[torch.Tensor, ...]:
    cache = workspace_cache("sm70_qsa_indexer_topk", _STANDALONE_TOPK_WS)
    ws = cache.get(device)
    if ws is None:
        ws = (
            torch.zeros((_MAX_ROWS, _HIST_BINS), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _TOPK), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _MAX_TIE_CAP), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _MAX_TIE_CAP), dtype=torch.int32, device=device),
            torch.zeros((_MAX_ROWS, 8), dtype=torch.int32, device=device),
        )
        cache[device] = ws
    retain_for_capture(cache, ws, ws[0])
    return ws


def _fused_topk_union_workspace(device: torch.device) -> tuple[torch.Tensor, ...]:
    cache = workspace_cache("sm70_qsa_indexer_topk_union", _STANDALONE_UNION_WS)
    ws = cache.get(device)
    if ws is None:
        ws = (
            torch.zeros(
                (_MAX_UNION_REQS * _L2_UMASK_WORDS,),
                dtype=torch.int32,
                device=device,
            ),
            torch.empty(
                (_MAX_UNION_REQS, _MAX_UNION_BLOCKS),
                dtype=torch.int32,
                device=device,
            ),
            torch.empty(
                (_MAX_UNION_REQS, _MAX_UNION_BLOCKS),
                dtype=torch.uint8,
                device=device,
            ),
            torch.empty((_MAX_UNION_REQS,), dtype=torch.int32, device=device),
            torch.zeros((_MAX_UNION_REQS,), dtype=torch.int32, device=device),
            torch.empty((_MAX_ROWS, _TOPK), dtype=torch.int32, device=device),
        )
        cache[device] = ws
    retain_for_capture(cache, ws, ws[0])
    return ws


@lru_cache(maxsize=1)
def load_operator():
    try:
        importlib.import_module("vllm._sm70_qsa_indexer_C")
    except ImportError:
        return False

    @torch.library.register_fake("vllm_sm70_qsa_indexer::run")
    def fake(
        scores,
        visible,
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        divisor,
        compress,
    ):
        return None

    if hasattr(torch.ops.vllm_sm70_qsa_indexer, "run_topk"):

        @torch.library.register_fake("vllm_sm70_qsa_indexer::run_topk")
        def fake_topk(
            output,
            scores,
            visible,
            ws_hist,
            ws_greater,
            ws_tie_keys,
            ws_tie_idx,
            ws_meta,
            q,
            cache,
            table,
            requests,
            positions,
            lengths,
            divisor,
            compress,
        ):
            return None

    if hasattr(torch.ops.vllm_sm70_qsa_indexer, "run_topk_union"):

        @torch.library.register_fake("vllm_sm70_qsa_indexer::run_topk_union")
        def fake_topk_union(
            output,
            scores,
            visible,
            ws_hist,
            ws_greater,
            ws_tie_keys,
            ws_tie_idx,
            ws_meta,
            ws_umask,
            u_blocks,
            u_mask,
            u_count,
            ws_union_meta,
            q,
            cache,
            table,
            requests,
            positions,
            lengths,
            divisor,
            compress,
        ):
            return None

    if hasattr(torch.ops.vllm_sm70_qsa_indexer, "pre_indexer_and_prep"):

        @torch.library.register_fake("vllm_sm70_qsa_indexer::pre_indexer_and_prep")
        def fake_pre_indexer_and_prep(
            qkv,
            prep_cos_sin_cache,
            prep_q_norm_weight,
            prep_k_norm_weight,
            prep_eps,
            prep_query_out,
            main_key_cache,
            main_value_cache,
            main_slot_mapping,
            idx_q,
            idx_k,
            positions,
            idx_cos_sin_cache,
            idx_q_norm_weight,
            idx_k_norm_weight,
            idx_eps,
            idx_q_out,
            state_cache,
            state_slots,
            state_block_table,
            query_start_loc,
            logical_positions,
            compressed_cache,
            compressed_slots,
            k_work_metadata,
            compress_ratio,
            mrope_h,
            mrope_w,
            is_k_mrope,
            cache_has_rope_pos,
            skip_idx_q,
        ):
            return None

    return True


def shared_key_reason(
    q, cache, table, requests, positions, lengths, *, min_rows: int = 2
):
    if not current_platform.is_device_capability(70):
        return "requires_SM70"
    if q.dtype != torch.float16 or cache.dtype != torch.float16:
        return "requires_FP16_query_and_indexer_cache"
    if not (min_rows <= q.shape[0] <= _MAX_ROWS and q.shape[1:] == (4, 128)):
        return f"requires_M{min_rows}_{_MAX_ROWS}_H4_D128"
    if not all(x.dtype == torch.int32 for x in (table, requests, lengths)):
        return "requires_int32_request_metadata"
    if positions.dtype not in (torch.int32, torch.int64):
        return "requires_integer_positions"
    if not all(x.is_contiguous() for x in (requests, positions, lengths)):
        return "noncontiguous_row_metadata"
    if not load_operator():
        return "native_extension_unavailable"
    return None


def maybe_shared_key_scores(
    q, cache, table, requests, positions, lengths, compress, columns, divisor
):
    reason = shared_key_reason(q, cache, table, requests, positions, lengths)
    if reason is not None:
        logger.info_once("SM70 QSA shared-key scorer fallback: %s.", reason)
        return None
    scores = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    torch.ops.vllm_sm70_qsa_indexer.run(
        scores,
        visible,
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        float(divisor),
        compress,
    )
    logger.info_once("Using SM70 QSA shared-key indexer for M=%d.", q.shape[0])
    return scores, visible


def maybe_shared_key_topk(
    q,
    cache,
    table,
    requests,
    positions,
    lengths,
    compress,
    columns,
    divisor,
    out_blocks,
) -> bool:
    if (
        out_blocks.ndim != 2
        or out_blocks.shape != (q.shape[0], _TOPK)
        or out_blocks.dtype != torch.int32
        or not out_blocks.is_contiguous()
    ):
        return False
    reason = shared_key_reason(
        q, cache, table, requests, positions, lengths, min_rows=1
    )
    if reason is not None:
        return False
    if not hasattr(torch.ops.vllm_sm70_qsa_indexer, "run_topk"):
        return False
    ws_hist, ws_greater, ws_tie_keys, ws_tie_idx, ws_meta = _fused_topk_workspace(
        q.device
    )
    scores = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    torch.ops.vllm_sm70_qsa_indexer.run_topk(
        out_blocks,
        scores,
        visible,
        ws_hist,
        ws_greater,
        ws_tie_keys,
        ws_tie_idx,
        ws_meta,
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        float(divisor),
        compress,
    )
    logger.info_once(
        "Using SM70 QSA fused histogram + multi-CTA exact Top-512 for M=%d.",
        q.shape[0],
    )
    return True


def maybe_shared_key_topk_union(
    q,
    cache,
    table,
    requests,
    positions,
    lengths,
    compress,
    columns,
    divisor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    nreq = int(table.shape[0]) if table.ndim == 2 else 0
    m = int(q.shape[0]) if q.ndim == 3 else 0
    if (
        compress != 4
        or columns <= 0
        or not (1 <= nreq <= _MAX_UNION_REQS)
        or m < nreq
        or (m % nreq) != 0
        or (m // nreq) > 8
    ):
        return None
    reason = shared_key_reason(
        q, cache, table, requests, positions, lengths, min_rows=1
    )
    if reason is not None:
        return None
    if not hasattr(torch.ops.vllm_sm70_qsa_indexer, "run_topk_union"):
        return None
    ws_hist, ws_greater, ws_tie_keys, ws_tie_idx, ws_meta = _fused_topk_workspace(
        q.device
    )
    (
        ws_umask,
        u_blocks,
        u_mask,
        u_count,
        ws_union_meta,
        scratch_out,
    ) = _fused_topk_union_workspace(q.device)
    u_blocks_req = u_blocks[:nreq]
    u_mask_req = u_mask[:nreq]
    u_count_req = u_count[:nreq]
    scores = torch.empty((m, columns), dtype=torch.float32, device=q.device)
    visible = torch.empty(2 * m, dtype=torch.int32, device=q.device)
    torch.ops.vllm_sm70_qsa_indexer.run_topk_union(
        scratch_out[:m],
        scores,
        visible,
        ws_hist,
        ws_greater,
        ws_tie_keys,
        ws_tie_idx,
        ws_meta,
        ws_umask,
        u_blocks_req,
        u_mask_req,
        u_count_req,
        ws_union_meta,
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        float(divisor),
        compress,
    )
    logger.info_once(
        "Using SM70 QSA direct L2-bitmask block-union Top-512 for M=%d (B=%d).",
        m,
        nreq,
    )
    return u_blocks_req, u_mask_req, u_count_req


def pre_indexer_and_prep_supported(
    num_tokens: int,
    main_num_heads: int,
    main_head_dim: int,
    idx_num_heads: int,
    idx_head_dim: int,
    qkv: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    prep_cos_sin_cache: torch.Tensor,
    idx_cos_sin_cache: torch.Tensor,
    prep_q_norm_weight: torch.Tensor,
    prep_k_norm_weight: torch.Tensor,
    idx_q_norm_weight: torch.Tensor,
    idx_k_norm_weight: torch.Tensor,
    main_key_cache: torch.Tensor,
    main_value_cache: torch.Tensor,
    state_cache: torch.Tensor,
    compressed_cache: torch.Tensor,
    positions: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    k_work_metadata: torch.Tensor,
) -> bool:
    return bool(
        current_platform.is_device_capability(70)
        and load_operator()
        and hasattr(torch.ops.vllm_sm70_qsa_indexer, "pre_indexer_and_prep")
        and 0 < num_tokens <= 64
        and 1 <= main_num_heads <= 7
        and main_head_dim == 256
        and 1 <= idx_num_heads <= 8
        and idx_head_dim == 128
        and qkv.dtype == torch.float16
        and qkv.ndim == 2
        and qkv.stride(1) == 1
        and qkv.stride(0) % 8 == 0
        and idx_q.dtype == torch.float16
        and idx_q.ndim == 2
        and idx_q.shape == (num_tokens, idx_num_heads * 128)
        and idx_q.stride(1) == 1
        and idx_k.dtype == torch.float16
        and idx_k.ndim == 2
        and idx_k.shape == (num_tokens, 128)
        and idx_k.stride(1) == 1
        and prep_q_norm_weight.dtype == torch.float16
        and prep_k_norm_weight.dtype == torch.float16
        and idx_q_norm_weight.dtype == torch.float16
        and idx_k_norm_weight.dtype == torch.float16
        and prep_q_norm_weight.is_contiguous()
        and prep_k_norm_weight.is_contiguous()
        and idx_q_norm_weight.is_contiguous()
        and idx_k_norm_weight.is_contiguous()
        and prep_cos_sin_cache.is_contiguous()
        and idx_cos_sin_cache.is_contiguous()
        and prep_cos_sin_cache.dtype in (torch.float16, torch.float32)
        and idx_cos_sin_cache.dtype in (torch.float16, torch.float32)
        and prep_cos_sin_cache.shape[1] % 16 == 0
        and prep_cos_sin_cache.shape[1] <= 256
        and idx_cos_sin_cache.shape[1] == 64
        and main_key_cache.dtype == torch.float16
        and main_value_cache.dtype == torch.float16
        and main_key_cache.ndim == 4
        and main_key_cache.shape[2] == 1
        and main_key_cache.stride(0) % 8 == 0
        and main_key_cache.stride(1) % 8 == 0
        and main_value_cache.stride(0) % 8 == 0
        and main_value_cache.stride(1) % 8 == 0
        and state_cache.dtype == torch.float16
        and compressed_cache.dtype == torch.float16
        and positions.dtype in (torch.int32, torch.int64)
        and main_slot_mapping.dtype in (torch.int32, torch.int64)
        and k_work_metadata.is_contiguous()
    )


def pre_indexer_and_prep(
    qkv: torch.Tensor,
    prep_cos_sin_cache: torch.Tensor,
    prep_q_norm_weight: torch.Tensor,
    prep_k_norm_weight: torch.Tensor,
    prep_eps: float,
    prep_query_out: torch.Tensor,
    main_key_cache: torch.Tensor,
    main_value_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    positions: torch.Tensor,
    idx_cos_sin_cache: torch.Tensor,
    idx_q_norm_weight: torch.Tensor,
    idx_k_norm_weight: torch.Tensor,
    idx_eps: float,
    idx_q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    *,
    compress_ratio: int,
    mrope_section: tuple[int, int, int] | None,
    rope_pos_offset: int | None,
    skip_idx_q: bool = False,
) -> None:
    section = mrope_section if mrope_section is not None else (0, 0, 0)
    torch.ops.vllm_sm70_qsa_indexer.pre_indexer_and_prep(
        qkv,
        prep_cos_sin_cache,
        prep_q_norm_weight,
        prep_k_norm_weight,
        float(prep_eps),
        prep_query_out,
        main_key_cache,
        main_value_cache,
        main_slot_mapping,
        idx_q,
        idx_k,
        positions,
        idx_cos_sin_cache,
        idx_q_norm_weight,
        idx_k_norm_weight,
        float(idx_eps),
        idx_q_out,
        state_cache,
        state_slots,
        state_block_table,
        query_start_loc,
        logical_positions,
        compressed_cache,
        compressed_slots,
        k_work_metadata,
        int(compress_ratio),
        int(section[1]),
        int(section[2]),
        bool(mrope_section),
        rope_pos_offset is not None,
        bool(skip_idx_q),
    )
