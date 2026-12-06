# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense causal QSA decode attention for contexts within the indexer budget."""

import contextlib

import torch

with contextlib.suppress(Exception):
    import vllm._C  # noqa: F401

DENSE_HEAD_SIZE = 256
DENSE_SPLITS = 16
DENSE_WARPS = 16
DENSE_ROWS = 32

if hasattr(torch.ops._C, "qsa_dense_pre_indexer_and_prep_sm70_out"):

    @torch.library.register_fake("_C::qsa_dense_pre_indexer_and_prep_sm70_out")
    def _qsa_dense_pre_indexer_and_prep_sm70_out_fake(
        qkv: torch.Tensor,
        prep_cos_sin_cache: torch.Tensor,
        prep_q_norm_weight: torch.Tensor,
        prep_k_norm_weight: torch.Tensor,
        prep_eps: float,
        prep_query_out: torch.Tensor,
        main_key_cache: torch.Tensor,
        main_value_cache: torch.Tensor,
        main_slot_mapping: torch.Tensor,
        idx_k: torch.Tensor,
        positions: torch.Tensor,
        idx_cos_sin_cache: torch.Tensor,
        idx_k_norm_weight: torch.Tensor,
        idx_eps: float,
        state_cache: torch.Tensor,
        state_slots: torch.Tensor,
        state_block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        logical_positions: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_slots: torch.Tensor,
        k_work_metadata: torch.Tensor,
        compress_ratio: int,
        mrope_h: int,
        mrope_w: int,
        is_k_mrope: bool,
        cache_has_rope_pos: bool,
    ) -> None:
        return None


def qsa_dense_pre_indexer_and_prep_supported(
    num_tokens: int,
    main_num_heads: int,
    main_head_dim: int,
    idx_head_dim: int,
    qkv: torch.Tensor,
    idx_k: torch.Tensor,
    prep_cos_sin_cache: torch.Tensor,
    idx_cos_sin_cache: torch.Tensor,
    prep_q_norm_weight: torch.Tensor,
    prep_k_norm_weight: torch.Tensor,
    idx_k_norm_weight: torch.Tensor,
    k_work_metadata: torch.Tensor,
) -> bool:
    return (
        hasattr(torch.ops._C, "qsa_dense_pre_indexer_and_prep_sm70_out")
        and 0 < num_tokens <= 64
        and 1 <= main_num_heads <= 7
        and main_head_dim == DENSE_HEAD_SIZE
        and idx_head_dim == 128
        and qkv.dtype == torch.float16
        and idx_k.dtype == torch.float16
        and prep_q_norm_weight.dtype == torch.float16
        and prep_k_norm_weight.dtype == torch.float16
        and idx_k_norm_weight.dtype == torch.float16
        and prep_q_norm_weight.is_contiguous()
        and prep_k_norm_weight.is_contiguous()
        and idx_k_norm_weight.is_contiguous()
        and prep_cos_sin_cache.is_contiguous()
        and idx_cos_sin_cache.is_contiguous()
        and prep_cos_sin_cache.dtype in (torch.float16, torch.float32)
        and idx_cos_sin_cache.dtype in (torch.float16, torch.float32)
        and k_work_metadata.is_contiguous()
    )


def qsa_dense_pre_indexer_and_prep(
    qkv: torch.Tensor,
    prep_cos_sin_cache: torch.Tensor,
    prep_q_norm_weight: torch.Tensor,
    prep_k_norm_weight: torch.Tensor,
    prep_eps: float,
    prep_query_out: torch.Tensor,
    main_key_cache: torch.Tensor,
    main_value_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    idx_k: torch.Tensor,
    positions: torch.Tensor,
    idx_cos_sin_cache: torch.Tensor,
    idx_k_norm_weight: torch.Tensor,
    idx_eps: float,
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
) -> None:
    section = mrope_section if mrope_section is not None else (0, 0, 0)
    torch.ops._C.qsa_dense_pre_indexer_and_prep_sm70_out(
        qkv,
        prep_cos_sin_cache,
        prep_q_norm_weight,
        prep_k_norm_weight,
        float(prep_eps),
        prep_query_out,
        main_key_cache,
        main_value_cache,
        main_slot_mapping,
        idx_k,
        positions,
        idx_cos_sin_cache,
        idx_k_norm_weight,
        float(idx_eps),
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
    )


def qsa_dense_supported(
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    cache_dtype: torch.dtype,
    num_requests: int,
) -> bool:
    """Shape admission; requests may hold at most ``max_query_len`` tokens."""
    if not hasattr(torch.ops._C, "qsa_dense_decode_sm70_out"):
        return False
    if (
        cache_dtype != torch.float16
        or head_size != DENSE_HEAD_SIZE
        or num_heads % num_kv_heads
        or num_requests <= 0
    ):
        return False
    return (num_heads // num_kv_heads) * max_query_len <= DENSE_ROWS


def qsa_dense_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    num_requests: int,
) -> None:
    kv_heads = key_cache.shape[2]
    workspace_o = torch.empty(
        num_requests * kv_heads * DENSE_SPLITS * DENSE_ROWS * DENSE_HEAD_SIZE,
        dtype=torch.float32,
        device=query.device,
    )
    workspace_ml = torch.empty(
        num_requests * kv_heads * DENSE_SPLITS * DENSE_ROWS * 2,
        dtype=torch.float32,
        device=query.device,
    )
    bt = (
        block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
    )
    t2r = (
        token_to_req
        if token_to_req.dtype == torch.int32
        else token_to_req.to(torch.int32)
    )
    pos = (
        positions
        if positions.dtype in (torch.int32, torch.int64)
        else positions.to(torch.int32)
    )
    torch.ops._C.qsa_dense_decode_sm70_out(
        output,
        query,
        key_cache,
        value_cache,
        bt,
        t2r,
        pos,
        output_gate,
        workspace_o,
        workspace_ml,
        num_requests,
        DENSE_SPLITS,
        DENSE_WARPS,
    )
