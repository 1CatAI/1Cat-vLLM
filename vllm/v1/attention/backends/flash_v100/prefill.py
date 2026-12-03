# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill execution with owned policy, operators and workspace."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger, log_once_seen, set_log_once_state
from vllm.v1.attention.backends.flash_v100 import config as _config
from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill
from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
from vllm.v1.attention.backends.flash_v100 import masks as _masks
from vllm.v1.attention.backends.flash_v100 import prefill_candidates as _sequence
from vllm.v1.attention.backends.flash_v100 import routing as _routing
from vllm.v1.attention.backends.flash_v100 import workspace as _workspace
from vllm.v1.attention.backends.flash_v100.plan import diagnostics as _debug
from vllm.v1.attention.backends.flash_v100.plan import events as _events
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionMetadata,
)
from vllm.v1.attention.kv_codecs import (
    FP8_E4M3,
    FP8_E5M2,
    FP16,
    INT8_PER_TOKEN_HEAD,
    per_token_head_scales_for_kv_views,
)
from vllm.v1.attention.ops.sm70_grouped import (
    MAX_GROUPS_PER_CALL,
    grouped_e4m3_fp32_groups_allowed,
)

PrefillConfig = _sequence.PrefillConfig

logger = init_logger("vllm.v1.attention.backends.flash_attn_v100")


def _flash_v100_prefill(
    self: PrefillExecutor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: TritonAttentionMetadata,
    output: torch.Tensor,
) -> torch.Tensor:
    """Prefill path for no-prefix case (query_len == seq_len per sequence)."""
    causal = getattr(attn_metadata, "causal", True)
    window_size = self._flash_v100_window_size(causal)
    num_actual_tokens = attn_metadata.num_actual_tokens
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    query_start_loc = (
        query_start_loc_cpu
        if query_start_loc_cpu is not None
        else attn_metadata.query_start_loc
    )
    return _dense_prefill.flash_v100_dense_prefill(
        query=query,
        key=key,
        value=value,
        output=output,
        query_start_loc=query_start_loc,
        num_actual_tokens=num_actual_tokens,
        softmax_scale=self.scale,
        causal=causal,
        window_size=window_size,
        query_start_loc_device=attn_metadata.query_start_loc,
    )


_BRIDGE_SHORT_QUERY_MIN_KV = 8192


def _should_use_fp8_prefill_bridge(
    self: PrefillExecutor,
    *,
    q_len: int,
    head_dim: int,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    causal: bool,
    window_size: tuple[int, int],
    seq_len: int | None = None,
) -> bool:
    # Eight-byte input loads and 16-byte output stores. Keep layouts
    # outside the native bridge contract on their existing fallback.
    if self.kv_codec in (FP8_E4M3, INT8_PER_TOKEN_HEAD) and not all(
        tensor.ndim == 4
        and tensor.stride(-1) == 1
        and tensor.data_ptr() % 16 == 0
        and all(stride % 8 == 0 for stride in tensor.stride()[:3])
        for tensor in (key_cache, value_cache)
    ):
        return False
    return (
        self.use_fp8_prefill_bridge
        and getattr(self, "fp8_bridge_head_groups", 1) != 0
        and self.use_flash_v100_prefill_paged
        and self.kv_codec in (FP8_E4M3, FP8_E5M2, INT8_PER_TOKEN_HEAD)
        and self.kv_codec.stores(key_cache, value_cache)
        and key_cache.shape == value_cache.shape
        and head_dim == 256
        and (
            q_len >= 32
            or (self.kv_codec is INT8_PER_TOKEN_HEAD and q_len >= 1)
            # Shorter chunks are padded to one query tile, which split-KV
            # spreads over a long prefix.
            or (
                q_len >= 1
                and seq_len is not None
                and seq_len >= _BRIDGE_SHORT_QUERY_MIN_KV
            )
        )
        and causal
        and window_size == (-1, -1)
    )


def _run_fp8_prefill_bridge(
    self: PrefillExecutor,
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_len: int,
    k_scale: float,
    v_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    out: torch.Tensor,
    head_groups: int | None = None,
) -> tuple[torch.Tensor, bool] | None:
    if block_table.shape[0] != 1:
        return None
    if head_groups is None:
        head_groups = self.fp8_bridge_head_groups
    if head_groups == 0:
        return None
    plan = getattr(self, "fp8_bridge_workspace_plan", None)
    if plan is not None and (
        int(query.shape[1]) > plan.max_query_tokens
        or int(block_table.shape[1]) * int(key_cache.shape[1]) > plan.max_kv_tokens
    ):
        # Configuration envelopes are not resized on a request or graph replay.
        return None
    kv_heads = int(key_cache.shape[2])
    q_heads = int(query.shape[2])
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        return None
    if head_groups > 1 and kv_heads % head_groups == 0:
        return fp8_bridge_by_head_groups(
            self,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            seq_len=seq_len,
            k_scale=k_scale,
            v_scale=v_scale,
            causal=causal,
            window_size=window_size,
            out=out,
            head_groups=head_groups,
        )
    input_block_size = int(key_cache.shape[1])
    active_input_blocks = min(
        int(block_table.shape[1]),
        _masks.cdiv_int(seq_len, input_block_size),
    )
    if active_input_blocks <= 0:
        return None
    active_block_table = block_table[:, :active_input_blocks]
    input_capacity = active_input_blocks * input_block_size
    required_blocks = _masks.cdiv_int(
        input_capacity,
        _config.FP8_PREFILL_BRIDGE_PAGE_SIZE,
    )
    workspace = _dense_prefill.get_fp8_prefill_bridge_workspace(
        key_cache,
        required_blocks,
        max_blocks=_masks.cdiv_int(
            int(block_table.shape[1]) * input_block_size,
            _config.FP8_PREFILL_BRIDGE_PAGE_SIZE,
        ),
    )
    if workspace is None:
        return None
    key_out, value_out, output_block_table = workspace
    if self.kv_codec is INT8_PER_TOKEN_HEAD:
        bridge = self.int8_pth_paged_kv_to_fp16
        if bridge is None:
            return None
        ks, vs = per_token_head_scales_for_kv_views(key_cache, value_cache)
        bridge(
            key_cache,
            value_cache,
            ks,
            vs,
            active_block_table,
            seq_lens,
            key_out,
            value_out,
        )
    else:
        bridge = (
            self.fp8_e4m3_paged_kv_to_fp16
            if self.kv_codec is FP8_E4M3
            else self.fp8_e5m2_paged_kv_to_fp16
        )
        if bridge is None:
            return None
        bridge(
            key_cache,
            value_cache,
            active_block_table,
            seq_lens,
            key_out,
            value_out,
            k_scale,
            v_scale,
        )
    q_len = int(query.shape[1])
    exact_query, exact_out, tail_prefix, kv_pad = pad_fp8_bridge_query(
        query, out, key_out, value_out, seq_len=seq_len, plan=plan
    )
    padded_seq_len = seq_len + kv_pad
    cu_q, cu_k = _dense_prefill.uniform_cu_seqlens(
        exact_query,
        batch_size=1,
        query_len=int(exact_query.shape[1]),
        kv_len=padded_seq_len,
    )
    key_dense = key_out.flatten(0, 1)[:padded_seq_len].unsqueeze(0)
    value_dense = value_out.flatten(0, 1)[:padded_seq_len].unsqueeze(0)
    exact_result = _dense_prefill.try_sm70_fa2_d256_prefill(
        exact_query,
        key_dense,
        value_dense,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=int(exact_query.shape[1]),
        max_seqlen_k=padded_seq_len,
        softmax_scale=self.scale,
        causal=causal,
        window_size=window_size,
        out=exact_out,
    )
    if exact_result is not None:
        if tail_prefix or kv_pad:
            out.copy_(exact_result[:, tail_prefix : tail_prefix + q_len])
            _routing.record_route(
                _routing.ROUTE_SPECS[
                    "prefill_prefix_fp8_bridge_exact_dense_d256_tailpad"
                ].name
            )
            return out, True
        _routing.record_route(
            _routing.ROUTE_SPECS["prefill_prefix_fp8_bridge_exact_dense_d256"].name
        )
        return exact_result, True
    if kv_pad:
        # The paged kernel reads the real sequence lengths, so drop the
        # dense-only query padding and refresh cu_q to match exact_query.
        exact_query, exact_out, tail_prefix = query, out, 0
        cu_q, _ = _dense_prefill.uniform_cu_seqlens(
            exact_query,
            batch_size=1,
            query_len=q_len,
            kv_len=seq_len,
        )
    exact_result = _dense_prefill.try_sm70_fa2_d256_prefill(
        exact_query,
        key_out,
        value_out,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=None,
        max_seqlen_q=int(exact_query.shape[1]),
        max_seqlen_k=seq_len,
        softmax_scale=self.scale,
        causal=causal,
        window_size=window_size,
        out=exact_out,
        seqused_k=seq_lens,
        block_table=output_block_table,
    )
    if exact_result is not None:
        if tail_prefix:
            out.copy_(exact_result[:, tail_prefix:])
            _routing.record_route(
                _routing.ROUTE_SPECS[
                    "prefill_prefix_fp8_bridge_exact_d256_tailpad"
                ].name
            )
            return out, True
        _routing.record_route(
            _routing.ROUTE_SPECS["prefill_prefix_fp8_bridge_exact_d256"].name
        )
        return exact_result, True
    paged_result = self.flash_attn_prefill_paged(
        query,
        key_out,
        value_out,
        output_block_table,
        seq_lens,
        softmax_scale=self.scale,
        kv_cache_dtype=FP16.name,
        k_scale=1.0,
        v_scale=1.0,
        causal=causal,
        window_size=window_size,
    )
    return paged_result, False


def fp8_bridge_by_head_groups(
    self: PrefillExecutor,
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_len: int,
    k_scale: float,
    v_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    out: torch.Tensor,
    head_groups: int,
) -> tuple[torch.Tensor, bool] | None:
    """Run the FP8 bridge one KV-head group at a time.

    Keep whole KV heads and their contiguous GQA query-head ranges. Reuse one
    group's FP16 KV, query and output buffers for every pass.
    """
    plan = getattr(self, "fp8_bridge_workspace_plan", None)
    kv_heads = int(key_cache.shape[2])
    kv_per_group = kv_heads // head_groups
    q_per_kv = int(query.shape[2]) // kv_heads
    q_per_group = kv_per_group * q_per_kv

    if plan is not None:
        scratch = _dense_prefill.get_fp8_prefill_bridge_tail_workspace(
            query[:, :, :q_per_group],
            int(query.shape[1]),
            max_query_len=plan.max_query_tokens,
            group_scratch=True,
        )
    else:

        def allocate_group_scratch() -> tuple[torch.Tensor, ...]:
            group_query = torch.empty(
                (*query.shape[:2], q_per_group, query.shape[3]),
                dtype=query.dtype,
                device=query.device,
            )
            return group_query, torch.empty_like(group_query)

        scratch = _workspace.allocate_growing_workspace(
            allocate_group_scratch, on_cuda=query.is_cuda
        )
    if scratch is None:
        return None
    group_query, group_out = scratch
    for group in range(head_groups):
        kv_lo = group * kv_per_group
        kv_hi = kv_lo + kv_per_group
        q_lo = kv_lo * q_per_kv
        q_hi = kv_hi * q_per_kv
        group_query.copy_(query[:, :, q_lo:q_hi])
        group_result = self._run_fp8_prefill_bridge(
            query=group_query,
            key_cache=key_cache[:, :, kv_lo:kv_hi],
            value_cache=value_cache[:, :, kv_lo:kv_hi],
            block_table=block_table,
            seq_lens=seq_lens,
            seq_len=seq_len,
            k_scale=k_scale,
            v_scale=v_scale,
            causal=causal,
            window_size=window_size,
            out=group_out,
            head_groups=1,
        )
        if group_result is None:
            return None
        out[:, :, q_lo:q_hi].copy_(group_result[0])
    return out, True


def pad_fp8_bridge_query(
    query: torch.Tensor,
    out: torch.Tensor,
    key_out: torch.Tensor,
    value_out: torch.Tensor,
    *,
    seq_len: int,
    plan,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Pad the bridge query to the exact kernels' tiles.

    Returns the query and output to run, the leading padding rows and the
    trailing key padding. The exact kernels take 64-row query and 32-row key
    tiles. Leading zero queries keep the causal offset of every real query.
    Below the 79T range an unaligned sequence is also padded at the end: the
    trailing zero keys lie past every real query, so causal masking hides them,
    and the rows querying them are dropped.
    """
    q_len = int(query.shape[1])
    exact_query = query
    exact_out = out
    tail_prefix = 0
    kv_pad = 0
    if (
        q_len < _config.SM70_79T_Q4096_MIN_QUERY_LEN
        and seq_len + 31 <= key_out.shape[0] * key_out.shape[1]
        and key_out.is_contiguous()
        and value_out.is_contiguous()
    ):
        kv_pad = -seq_len % 32
    if (q_len + kv_pad) % 64 != 0 or kv_pad:
        padded_q_len = _masks.cdiv_int(q_len + kv_pad, 64) * 64
        if padded_q_len <= seq_len + kv_pad:
            tail_workspace = _dense_prefill.get_fp8_prefill_bridge_tail_workspace(
                query,
                padded_q_len,
                max_query_len=(
                    _masks.cdiv_int(plan.max_query_tokens, 64) * 64
                    if plan is not None
                    else None
                ),
            )
            if tail_workspace is not None:
                exact_query, exact_out = tail_workspace
                tail_prefix = padded_q_len - q_len - kv_pad
                exact_query[:, :tail_prefix].zero_()
                exact_query[:, tail_prefix : tail_prefix + q_len].copy_(query)
                if kv_pad:
                    exact_query[:, tail_prefix + q_len :].zero_()
                    key_out.flatten(0, 1)[seq_len : seq_len + kv_pad].zero_()
                    value_out.flatten(0, 1)[seq_len : seq_len + kv_pad].zero_()
            else:
                kv_pad = 0
        else:
            kv_pad = 0
    return exact_query, exact_out, tail_prefix, kv_pad


def _should_use_prefill_splitkv(
    self: PrefillExecutor,
    *,
    q_len: int,
    seq_len: int,
    head_dim: int,
    key_cache: torch.Tensor,
    causal: bool,
) -> bool:
    if not self.use_flash_v100_prefill_splitkv:
        return False
    if self.flash_attn_prefill_paged_splitkv is None:
        return False
    if not causal:
        return False
    if head_dim != 256:
        return False
    if key_cache.dtype != torch.float16:
        return False
    if q_len < self.prefill_split_kv_min_q:
        return False
    if self.prefill_split_kv_max_q > 0 and q_len > self.prefill_split_kv_max_q:
        return False
    if seq_len < self.prefill_split_kv_min_kv:
        return False
    return seq_len > self.prefill_split_kv_tokens


def _should_use_prefill_bfla(
    self: PrefillExecutor,
    *,
    q_len: int,
    seq_len: int,
    head_dim: int,
    key_cache: torch.Tensor,
    causal: bool,
    window_size: tuple[int, int],
) -> bool:
    if not self.use_flash_v100_prefill_bfla:
        return False
    if self.flash_attn_prefill_paged_bfla is None:
        return False
    if not causal or window_size != (-1, -1):
        return False
    if head_dim != 256:
        return False
    if key_cache.dtype != torch.float16:
        return False
    if q_len < self.prefill_bfla_min_q:
        return False
    if seq_len < self.prefill_bfla_min_kv:
        return False
    return self.prefill_bfla_mask_block_n > 0


def _should_use_prefill_contig_dense(
    self: PrefillExecutor,
    *,
    q_len: int,
    seq_len: int,
    head_dim: int,
    key_cache: torch.Tensor,
    causal: bool,
    window_size: tuple[int, int],
) -> bool:
    if not self.use_flash_v100_prefill_contig_dense:
        return False
    if not causal or window_size != (-1, -1):
        return False
    if head_dim != 256:
        return False
    if key_cache.dtype != torch.float16:
        return False
    if q_len < self.prefill_contig_dense_min_q:
        return False
    return seq_len >= self.prefill_contig_dense_min_kv


def _should_use_prefill_gather_dense(
    self: PrefillExecutor,
    *,
    q_len: int,
    seq_len: int,
    head_dim: int,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    causal: bool,
    window_size: tuple[int, int],
    num_seqs: int,
) -> bool:
    graph_capture = _routing.is_cuda_graph_capturing(key_cache)
    q8192_family = (
        not _config.options().value("prefill_d256_gqa_v37")
        and _config.SM70_79T_CORE_QUERY_LEN <= q_len <= _config.SM70_79T_MAX_QUERY_LEN
    )
    aligned_shape = (q8192_family and seq_len % _config.SM70_79T_KV_ALIGNMENT == 0) or (
        q_len % _config.SM70_79T_EXACT_QUERY_ALIGNMENT == 0
        and seq_len % _config.SM70_SPLITD_KV_ALIGNMENT == 0
    )
    eligible = (
        self.use_flash_v100_prefill_gather_dense
        and q_len >= self.prefill_gather_dense_min_q
        and seq_len >= self.prefill_gather_dense_min_kv
        and seq_len >= q_len
        and aligned_shape
        and head_dim == 256
        and causal
        and window_size == (-1, -1)
        and key_cache.dtype == torch.float16
        and value_cache.dtype == torch.float16
        and key_cache.shape == value_cache.shape
        and not graph_capture
    )
    _debug.sm70_profile_trace(
        "prefill gather-dense policy: eligible=%s gate=%s q=%d min_q=%d "
        "kv=%d min_kv=%d num_seqs=%d head_dim=%d causal=%s window=%s "
        "key_dtype=%s value_dtype=%s same_shape=%s graph_capture=%s",
        eligible,
        self.use_flash_v100_prefill_gather_dense,
        q_len,
        self.prefill_gather_dense_min_q,
        seq_len,
        self.prefill_gather_dense_min_kv,
        num_seqs,
        head_dim,
        causal,
        window_size,
        key_cache.dtype,
        value_cache.dtype,
        key_cache.shape == value_cache.shape,
        graph_capture,
    )
    return eligible


def _prefill_prefix_decode_rows_allowed(
    self: PrefillExecutor,
    *,
    causal: bool,
    anchor_lens: torch.Tensor | None,
    num_seqs: int,
    query: torch.Tensor,
    window_size: tuple[int, int],
) -> bool:
    return (
        _config.options().value("prefill_prefix_decode_rows")
        and causal
        and anchor_lens is None
        and num_seqs > 1
        and self.use_flash_v100_decode
        and self.use_flash_v100_prefill_paged
        and not self.use_decode_paged_prefill
        and not self.use_decode_dense_cache
        and not self.use_decode_dense_reference
        and window_size == (-1, -1)
        and not _routing.is_cuda_graph_capturing(query)
    )


def _run_mixed_rows_grouped_e4m3(
    self: PrefillExecutor,
    layer: torch.nn.Module,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    attn_metadata: TritonAttentionMetadata,
    out_view: torch.Tensor,
    plan: _workspace.MixedDecodeRowsPlan,
) -> bool:
    """Run the resident rows of a mixed batch on the grouped E4M3 operator.

    This is the route a uniform verification batch already takes: eight
    query rows share one pass over the request's KV, accumulate in FP32 and
    keep the explicit per-row causal length. Without it a speculative target in
    a mixed batch reads the whole KV once per query token through the
    scalar decoder, and the cost grows with the context. Returns ``False``
    when the operator or the layout is not admitted; nothing has been
    written to ``out_view`` in that case.
    """
    grouped_op = getattr(self, "flash_attn_grouped_e4m3_fp32_paged", None)
    if grouped_op is None:
        return False
    table = plan.group_table(attn_metadata.block_table)
    lengths = plan.group_lengths(attn_metadata.seq_lens)
    total_rows = plan.num_groups * _workspace.MIXED_ROWS_GROUP
    q_pad = query.new_zeros((total_rows, query.shape[1], query.shape[2]))
    out_pad = torch.empty_like(q_pad)
    chunks = [
        (g0, min(g0 + MAX_GROUPS_PER_CALL, plan.num_groups))
        for g0 in range(0, plan.num_groups, MAX_GROUPS_PER_CALL)
    ]
    for g0, g1 in chunks:
        r0, r1 = g0 * _workspace.MIXED_ROWS_GROUP, g1 * _workspace.MIXED_ROWS_GROUP
        if not grouped_e4m3_fp32_groups_allowed(
            self,
            q_pad[r0:r1],
            key_cache,
            value_cache,
            table[g0:g1],
            lengths[r0:r1],
            causal=bool(getattr(attn_metadata, "causal", True)),
            out=out_pad[r0:r1],
        ):
            return False
    q_pad.index_copy_(0, plan.dst_idx, query.index_select(0, plan.src_idx))
    k_scale = float(layer._k_scale_float)
    v_scale = float(layer._v_scale_float)
    for g0, g1 in chunks:
        r0, r1 = g0 * _workspace.MIXED_ROWS_GROUP, g1 * _workspace.MIXED_ROWS_GROUP
        # Row lengths are authoritative: padding rows have length zero and
        # produce zero output, so no row can read an unwritten KV entry.
        grouped_op(
            q_pad[r0:r1],
            key_cache,
            value_cache,
            table[g0:g1],
            lengths[r0:r1],
            out=out_pad[r0:r1],
            softmax_scale=self.scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )
    out_view.index_copy_(0, plan.src_idx, out_pad.index_select(0, plan.dst_idx))
    if not log_once_seen("flash_v100._logged_prefill_prefix_decode_rows_grouped"):
        logger.info_once(
            "FLASH_ATTN_V100 mixed-batch small-query rows take the grouped "
            "E4M3 FP32 route (requests=%d, groups=%d, max_q=%d, "
            "max_seq_len=%d).",
            len(plan.rows),
            plan.num_groups,
            plan.max_query_len,
            plan.max_seq_len_hint,
            scope="process",
            key="flash_v100._logged_prefill_prefix_decode_rows_grouped",
        )
        set_log_once_state(
            "flash_v100._logged_prefill_prefix_decode_rows_grouped", True
        )
    _routing.log_fp8_kv_cache_route("decode", self.kv_cache_dtype, "grouped_fp32")
    _routing.record_route(
        _routing.ROUTE_SPECS["prefill_prefix_decode_rows_e4m3_grouped_fp32"].name
    )
    return True


def _run_prefill_prefix_decode_rows(
    self: PrefillExecutor,
    layer: torch.nn.Module,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    attn_metadata: TritonAttentionMetadata,
    out_view: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    window_size: tuple[int, int],
) -> set[int]:
    """Run the small-query rows of a mixed batch as one paged-decode batch.

    Inside a chunked-prefill batch every row takes the prefill route, and
    ``prefill_paged_fwd`` gives a small-q row one CTA per query head for
    the whole context (kernel/fused_mha_api.cpp launches ``grid(ceil(q/BM),
    1, B*H)``). A resident decoder at 240K pays ~58 ms per layer that way
    versus ~1.8 ms on the partitioned decode kernel (1CatAI/1Cat-vLLM#490),
    and a speculative verify row (q = K+1) has the same grid. The rows are
    therefore pulled out of the prefill batch and run on a decode operator.
    Every query token of a selected row becomes one decode row whose visible
    KV length grows by one, the expansion _flash_v100_small_query_prefill_as_decode
    uses for the verifier, so the causal mask is preserved. A speculative E4M3
    target takes the grouped FP32 operator like its uniform verifier does;
    other layouts use XQA or the scalar decoder. Returns the row indices
    consumed here; the caller's per-sequence loop skips them.
    """
    plan = _workspace.mixed_decode_rows_plan(
        attn_metadata,
        query_start_loc,
        seq_lens,
        max(1, int(self.smallq_decode_max_query_len)),
        query.device,
    )
    if plan is None:
        return set()
    num_rows = int(plan.src_idx.numel())
    max_seq_len_hint = plan.max_seq_len_hint
    max_query_len_rows = plan.max_query_len
    num_heads = int(query.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    xqa_codec = self._xqa_kv_codec(key_cache, value_cache, attn_metadata)
    # Same selection as the uniform-decode path (_flash_v100_decode), with
    # the sequence hint taken from this batch's rows because build() only
    # attaches decode shape hints when max_query_len == 1.
    use_xqa = (
        _routing.select_route(
            _routing.RouteContext(
                stage="mixed_decode",
                codec=xqa_codec,
                shape=_routing.RouteShape(
                    num_rows,
                    num_heads,
                    num_kv_heads,
                    int(query.shape[2]),
                    int(key_cache.shape[1]),
                ),
                enabled=self.use_decode_xqa,
                available=self.flash_attn_decode_paged_xqa is not None,
                max_seq_len_hint=max_seq_len_hint,
            ),
            ("prefill_prefix_decode_rows_xqa",),
        )
        is not None
    )
    if (
        self.kv_codec in (FP8_E4M3, INT8_PER_TOKEN_HEAD)
        and not use_xqa
        and self._run_mixed_rows_grouped_e4m3(
            layer,
            query,
            key_cache,
            value_cache,
            attn_metadata,
            out_view,
            plan,
        )
    ):
        return set(plan.rows)

    q_rows = query.index_select(0, plan.src_idx)
    out_rows = torch.empty_like(q_rows)
    block_table = attn_metadata.block_table.index_select(0, plan.token_req)
    seq_lens_rows = plan.token_lengths(attn_metadata.seq_lens)
    partition_size_hint = (
        _routing.g6_aligned_page_partition_size_hint(
            q_rows,
            key_cache,
            value_cache,
            self.kv_cache_dtype,
            strategy=getattr(self, "decode_strategy", "legacy"),
        )
        if use_xqa
        else None
    )
    k_scale = float(layer._k_scale_float)
    v_scale = float(layer._v_scale_float)
    if use_xqa:
        route = "prefill_prefix_decode_rows_xqa"

        def run() -> torch.Tensor:
            self.flash_attn_decode_paged_xqa(
                q_rows,
                key_cache,
                value_cache,
                block_table,
                seq_lens_rows,
                softmax_scale=self.scale,
                out=out_rows,
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=k_scale,
                v_scale=v_scale,
                window_size=window_size,
                max_seq_len_hint=max_seq_len_hint,
                partition_size_hint=partition_size_hint,
                # This path runs outside a decode graph, so the live
                # context length can safely select the same optimized
                # batch/long-context routes used by uniform decode.
                batch_context_routing=True,
            )
            return out_rows
    else:
        route = "prefill_prefix_decode_rows_scalar"

        def run() -> torch.Tensor:
            self._call_flash_attn_decode_paged(
                q_rows,
                key_cache,
                value_cache,
                block_table,
                seq_lens_rows,
                softmax_scale=self.scale,
                out=out_rows,
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=k_scale,
                v_scale=v_scale,
                window_size=window_size,
                max_seq_len_hint=max_seq_len_hint,
            )
            return out_rows

    if not log_once_seen("flash_v100._logged_prefill_prefix_decode_rows"):
        logger.info_once(
            "FLASH_ATTN_V100 mixed-batch small-query rows take the paged "
            "decode route (%s, rows=%d of %d, max_q=%d, max_seq_len=%d).",
            route,
            len(plan.rows),
            len(query_start_loc) - 1,
            max_query_len_rows,
            max_seq_len_hint,
            scope="process",
            key="flash_v100._logged_prefill_prefix_decode_rows",
        )
        set_log_once_state("flash_v100._logged_prefill_prefix_decode_rows", True)
    self._run_prefill_paged_call(
        route=route,
        q_len=max_query_len_rows,
        seq_len=max_seq_len_hint,
        heads_q=num_heads,
        heads_kv=num_kv_heads,
        head_dim=int(query.shape[2]),
        block_size=int(key_cache.shape[1]),
        fn=run,
    )
    _routing.log_fp8_kv_cache_route(
        "decode",
        self.kv_cache_dtype,
        "xqa_paged" if use_xqa else "scalar_paged",
    )
    _routing.record_route(route)
    out_view.index_copy_(0, plan.src_idx, out_rows)
    return set(plan.rows)


def _run_prefill_paged_call(
    self: PrefillExecutor,
    *,
    route: str,
    q_len: int,
    seq_len: int,
    heads_q: int,
    heads_kv: int,
    head_dim: int,
    block_size: int,
    fn: Callable[[], torch.Tensor],
) -> torch.Tensor:
    if not _config.trace().flash_v100.value("prefill_chunk_profile"):
        return fn()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    out = fn()
    end_event.record()
    torch.accelerator.synchronize()
    logger.info(
        "FLASH_ATTN_V100 prefill chunk profile: route=%s q_len=%d "
        "seq_len=%d heads_q=%d heads_kv=%d head_dim=%d block_size=%d "
        "elapsed_ms=%.3f",
        route,
        q_len,
        seq_len,
        heads_q,
        heads_kv,
        head_dim,
        block_size,
        float(start_event.elapsed_time(end_event)),
    )
    return out


def _flash_v100_prefill_with_prefix(
    self: PrefillExecutor,
    layer: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    kv_cache: torch.Tensor,
    attn_metadata: TritonAttentionMetadata,
    output: torch.Tensor,
) -> torch.Tensor:
    """Prefill path for prefix/chunked context via gathered contiguous KV."""
    causal = getattr(attn_metadata, "causal", True)
    window_size = self._flash_v100_window_size(causal)
    if self.prefix_anchored_decode_window is None:
        anchor_lens, anchored_window = None, 0
    else:
        anchor_lens, anchored_window = self._anchored_swa_params(attn_metadata)
    _validate_prefix_mask(self, anchor_lens)

    num_actual_tokens = attn_metadata.num_actual_tokens
    query = query[:num_actual_tokens]
    out_view = output[:num_actual_tokens]

    query_start_loc, seq_lens = _prefix_host_metadata(attn_metadata, query)

    num_seqs = len(query_start_loc) - 1

    key_cache, value_cache = _kv_layout.split_paged_kv_cache(kv_cache)
    block_size = key_cache.shape[1]
    num_kv_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]
    debug_compare = _config.trace().flash_v100.value("debug_prefill_compare")
    feature_dump = (
        self.ops.prefix_dump_enabled()
        and not _config.diagnostic_seen("flash_v100.prefix_dump")
        and self.ops.is_draft_layer(layer)
    )

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    max_query_len = int(query_lens.max().item()) if num_seqs > 0 else 0
    batch_complete, batch_output, decode_rows = execute_prefill_batch(
        self,
        layer,
        query,
        key,
        value,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        out_view,
        query_start_loc,
        seq_lens,
        query_lens,
        num_seqs,
        max_query_len,
        num_kv_heads,
        head_dim,
        block_size,
        causal,
        window_size,
        anchor_lens,
        debug_compare,
        feature_dump,
    )
    if batch_complete:
        return batch_output

    for i in range(num_seqs):
        if i in decode_rows:
            continue
        start = int(query_start_loc[i].item())
        end = int(query_start_loc[i + 1].item())
        if end <= start:
            continue
        out_is_destination = False

        if self.use_flash_v100_prefill_paged:
            q_len = end - start
            seq_len = int(seq_lens[i].item())
            q_seq = query[start:end].unsqueeze(0)
            if anchor_lens is not None:
                # Anchored decode-window mask: single masked paged
                # prefill route; every unmasked fast path is bypassed.
                _routing.record_route(
                    _routing.ROUTE_SPECS["prefill_prefix_paged_anchored"].name
                )
                out_seq = self._run_prefill_paged_call(
                    route="prefill_prefix_paged_anchored",
                    q_len=q_len,
                    seq_len=seq_len,
                    heads_q=query.shape[1],
                    heads_kv=num_kv_heads,
                    head_dim=head_dim,
                    block_size=block_size,
                    fn=lambda q_seq=q_seq, i=i: self.flash_attn_prefill_paged(  # type: ignore[misc]
                        q_seq,
                        key_cache,
                        value_cache,
                        attn_metadata.block_table[i : i + 1],
                        attn_metadata.seq_lens[i : i + 1],
                        softmax_scale=self.scale,
                        kv_cache_dtype=self.kv_cache_dtype,
                        k_scale=float(layer._k_scale_float),
                        v_scale=float(layer._v_scale_float),
                        causal=causal,
                        window_size=window_size,
                        anchor_lens=anchor_lens[i : i + 1],
                        anchored_window=anchored_window,
                    ),
                )
                out_view[start:end].copy_(out_seq.squeeze(0))
                continue
            out_seq, out_is_destination, skip_debug = execute_prefill_sequence(
                self,
                layer,
                query,
                key_cache,
                value_cache,
                attn_metadata,
                out_view,
                i,
                start,
                end,
                q_len,
                seq_len,
                q_seq,
                num_seqs,
                num_kv_heads,
                head_dim,
                block_size,
                causal,
                window_size,
            )
            if skip_debug:
                continue
            need_dense_debug = (
                debug_compare
                and not _config.diagnostic_seen("flash_v100._logged_prefill_compare")
            ) or feature_dump
            if need_dense_debug:
                observe_prefill_reference(
                    self,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    key_cache,
                    value_cache,
                    attn_metadata,
                    out_seq,
                    i,
                    start,
                    end,
                    seq_len,
                    num_kv_heads,
                    head_dim,
                    block_size,
                    causal,
                    window_size,
                    query_start_loc,
                    seq_lens,
                    debug_compare,
                    feature_dump,
                )
        else:
            seq_len = int(seq_lens[i].item())
            k_cont, v_cont = _kv_layout.extract_contiguous_kv_from_paged_cache(
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[i : i + 1],
                seq_lens=attn_metadata.seq_lens[i : i + 1],
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=block_size,
                total_tokens=seq_len,
            )
            k_cont, v_cont = _kv_layout.dequantize_fp8_contiguous_kv(
                k_cont,
                v_cont,
                self.kv_cache_dtype,
                float(layer._k_scale_float),
                float(layer._v_scale_float),
            )

            out_seq = self.flash_attn_func(
                query[start:end].unsqueeze(0),
                k_cont.unsqueeze(0),
                v_cont.unsqueeze(0),
                causal=causal,
                softmax_scale=self.scale,
                window_size=window_size,
            )
        if not out_is_destination:
            out_view[start:end].copy_(out_seq.squeeze(0))

    return output


def log_bfla(config):
    if not log_once_seen("flash_v100._logged_prefill_prefix_bfla"):
        logger.info_once(
            "FLASH_ATTN_V100 prefix prefill BFLA sparse path active (min_q=%d "
            "min_kv=%d mask_block_n=%d keep_mass=%.4f local_blocks=%d pool=%s).",
            config.policy.prefill_bfla_min_q,
            config.policy.prefill_bfla_min_kv,
            config.policy.prefill_bfla_mask_block_n,
            _config.options().value("bfla_keep_mass"),
            _config.options().value("bfla_local_blocks"),
            _config.options().value("bfla_pool"),
            scope="process",
            key="flash_v100._logged_prefill_prefix_bfla",
        )
        set_log_once_state("flash_v100._logged_prefill_prefix_bfla", True)


def log_fa2(config, fa2_route):
    if not log_once_seen("flash_v100._logged_prefill_fa2_d256"):
        logger.info_once(
            "FLASH_ATTN_V100 SM70 Split-D D256 software-pipelined prefill path "
            "active (route=%s).",
            fa2_route,
            scope="process",
            key="flash_v100._logged_prefill_fa2_d256",
        )
        set_log_once_state("flash_v100._logged_prefill_fa2_d256", True)


def log_contiguous_bhmd(config):
    if not log_once_seen("flash_v100._logged_prefill_prefix_contig_dense"):
        logger.info_once(
            "FLASH_ATTN_V100 prefix prefill contiguous dense BHMD path active "
            "(min_q=%d min_kv=%d allow_copy=%s).",
            config.policy.prefill_contig_dense_min_q,
            config.policy.prefill_contig_dense_min_kv,
            str(config.policy.prefill_contig_dense_allow_copy),
            scope="process",
            key="flash_v100._logged_prefill_prefix_contig_dense",
        )
        set_log_once_state("flash_v100._logged_prefill_prefix_contig_dense", True)


def log_contiguous_dense(config):
    if not log_once_seen("flash_v100._logged_prefill_prefix_contig_dense"):
        logger.info_once(
            "FLASH_ATTN_V100 prefix prefill contiguous dense path active "
            "(min_q=%d min_kv=%d).",
            config.policy.prefill_contig_dense_min_q,
            config.policy.prefill_contig_dense_min_kv,
            scope="process",
            key="flash_v100._logged_prefill_prefix_contig_dense",
        )
        set_log_once_state("flash_v100._logged_prefill_prefix_contig_dense", True)


def log_dense_fa2(config):
    if not log_once_seen("flash_v100._logged_prefill_fa2_d256"):
        logger.info_once(
            "FLASH_ATTN_V100 SM70 FA2 D256 software-pipelined dense prefill path "
            "active.",
            scope="process",
            key="flash_v100._logged_prefill_fa2_d256",
        )
        set_log_once_state("flash_v100._logged_prefill_fa2_d256", True)


def log_fp8_bridge(config):
    if not log_once_seen("flash_v100._logged_fp8_prefill_bridge"):
        logger.info_once(
            "FLASH_ATTN_V100 %s prefill bridge active (one-pass dequant, shared "
            "FP16 page-%d workspace).",
            config.kv_cache_dtype,
            _config.FP8_PREFILL_BRIDGE_PAGE_SIZE,
            scope="process",
            key="flash_v100._logged_fp8_prefill_bridge",
        )
        set_log_once_state("flash_v100._logged_fp8_prefill_bridge", True)


def log_splitkv(config):
    if not log_once_seen("flash_v100._logged_prefill_prefix_splitkv"):
        logger.info_once(
            "FLASH_ATTN_V100 prefix prefill split-KV path active "
            "(split_kv_tokens=%d min_q=%d max_q=%d min_kv=%d).",
            config.policy.prefill_split_kv_tokens,
            config.policy.prefill_split_kv_min_q,
            config.policy.prefill_split_kv_max_q,
            config.policy.prefill_split_kv_min_kv,
            scope="process",
            key="flash_v100._logged_prefill_prefix_splitkv",
        )
        set_log_once_state("flash_v100._logged_prefill_prefix_splitkv", True)


def execute_prefill_sequence(
    self,
    layer,
    query,
    key_cache,
    value_cache,
    attn_metadata,
    out_view,
    i,
    start,
    end,
    q_len,
    seq_len,
    q_seq,
    num_seqs,
    num_kv_heads,
    head_dim,
    block_size,
    causal,
    window_size,
):
    executor = create_prefill_executor(self)
    result = executor.sequence(
        _sequence.PrefillRequest(
            layer,
            query,
            key_cache,
            value_cache,
            attn_metadata,
            out_view,
            i,
            start,
            end,
            q_len,
            seq_len,
            q_seq,
            num_seqs,
            num_kv_heads,
            head_dim,
            block_size,
            causal,
            window_size,
        )
    )
    return result.output, result.is_destination, result.skip_debug


def create_prefill_executor(self):
    config = self.settings
    ops = _sequence.PrefillOps(
        bridge=getattr(self, "_run_fp8_prefill_bridge", None),
        run_paged=getattr(self, "_run_prefill_paged_call", None),
        should_bridge=getattr(self, "_should_use_fp8_prefill_bridge", None),
        should_bfla=getattr(self, "_should_use_prefill_bfla", None),
        should_contig=getattr(self, "_should_use_prefill_contig_dense", None),
        should_gather=getattr(self, "_should_use_prefill_gather_dense", None),
        should_split=getattr(self, "_should_use_prefill_splitkv", None),
        bhmd=getattr(self, "flash_attn_bhmd_func", None),
        dense=getattr(self, "flash_attn_func", None),
        paged=getattr(self, "flash_attn_prefill_paged", None),
        bfla=getattr(self, "flash_attn_prefill_paged_bfla", None),
        splitkv=getattr(self, "flash_attn_prefill_paged_splitkv", None),
        uniform=_dense_prefill.uniform_cu_seqlens,
        try_fa2=_dense_prefill.try_sm70_fa2_d256_prefill,
        log_bfla=log_bfla,
        log_fa2=log_fa2,
        log_contiguous_bhmd=log_contiguous_bhmd,
        log_contiguous_dense=log_contiguous_dense,
        log_dense_fa2=log_dense_fa2,
        log_fp8_bridge=log_fp8_bridge,
        log_splitkv=log_splitkv,
        supports_bmhd=self.ops.supports_bmhd,
        split_pages=self.ops.split_pages,
        tree_requires_branch=self.ops.tree_requires_branch,
        tree_prefill=self.ops.tree_prefill,
        small_query=self.ops.small_query,
        allow_rows=getattr(self, "_prefill_prefix_decode_rows_allowed", None),
        decode_rows=getattr(self, "_run_prefill_prefix_decode_rows", None),
        log_noncausal=self.ops.log_noncausal,
        is_draft_layer=self.ops.is_draft_layer,
        noncausal_batch=self.ops.noncausal_batch,
        reject_tree_anchor=self.ops.reject_tree_anchor,
        log_small_query=log_small_query,
    )
    return _sequence.PrefillExecutor(
        config, ops, getattr(self, "workspace", None) or _workspace.V100Workspace()
    )


def log_small_query(config):
    if not log_once_seen("flash_v100._logged_prefill_smallq_decode"):
        logger.info_once(
            "FLASH_ATTN_V100 prefix prefill small-query path active "
            "(paged decode verifier, max_query_len<=%d).",
            config.policy.smallq_decode_max_query_len,
            scope="process",
            key="flash_v100._logged_prefill_smallq_decode",
        )
        set_log_once_state("flash_v100._logged_prefill_smallq_decode", True)


def execute_prefill_batch(
    self,
    layer,
    query,
    key,
    value,
    key_cache,
    value_cache,
    attn_metadata,
    output,
    out_view,
    query_start_loc,
    seq_lens,
    query_lens,
    num_seqs,
    max_query_len,
    num_kv_heads,
    head_dim,
    block_size,
    causal,
    window_size,
    anchor_lens,
    debug_compare,
    dump_enabled,
):
    result = create_prefill_executor(self).batch(
        _sequence.PrefillBatchRequest(
            layer,
            query,
            key,
            value,
            key_cache,
            value_cache,
            attn_metadata,
            output,
            out_view,
            query_start_loc,
            seq_lens,
            query_lens,
            num_seqs,
            max_query_len,
            num_kv_heads,
            head_dim,
            block_size,
            causal,
            window_size,
            anchor_lens,
            debug_compare,
            dump_enabled,
        )
    )
    return result.complete, result.output, result.rows


def observe_prefill_reference(
    self,
    layer,
    query,
    key,
    value,
    kv_cache,
    key_cache,
    value_cache,
    attn_metadata,
    out_seq,
    i,
    start,
    end,
    seq_len,
    num_kv_heads,
    head_dim,
    block_size,
    causal,
    window_size,
    query_start_loc,
    seq_lens,
    debug_compare,
    dump_enabled,
):
    _events.prefill_debug.emit(
        _events.PrefillDebugEvent(
            layer,
            query,
            key,
            value,
            kv_cache,
            key_cache,
            value_cache,
            attn_metadata,
            out_seq,
            i,
            start,
            end,
            seq_len,
            num_kv_heads,
            head_dim,
            block_size,
            causal,
            window_size,
            query_start_loc,
            seq_lens,
            debug_compare,
            dump_enabled,
            self.kv_cache_dtype,
            self.scale,
            self.flash_attn_func,
            _masks.torch_attention_reference,
            self._layer_debug_info,
        )
    )


def forward(
    self: PrefillExecutor,
    layer: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: TritonAttentionMetadata,
    output: torch.Tensor,
    output_scale: torch.Tensor | None,
    output_block_scale: torch.Tensor | None,
    is_capturing: bool,
    layer_name: object,
) -> torch.Tensor:
    available_query_tokens = min(
        int(query.shape[0]),
        int(key.shape[0]),
        int(value.shape[0]),
        int(output.shape[0]),
    )
    metadata_live_token_mismatch = (
        _kv_layout.metadata_expects_more_query_tokens_than_available(
            attn_metadata,
            available_query_tokens,
        )
    )
    if self.use_triton_prefill:
        if not log_once_seen("flash_v100._logged_prefill_triton_safe"):
            logger.info_once(
                "FLASH_ATTN_V100 prefill uses explicit Triton diagnostic "
                "fallback because VLLM_FLASH_V100_PREFILL_USE_TRITON=1; "
                "this mixed route is not a final performance path.",
                scope="process",
                key="flash_v100._logged_prefill_triton_safe",
            )
            set_log_once_state("flash_v100._logged_prefill_triton_safe", True)
        _debug.sm70_profile_trace(
            "forward branch=prefill_triton_safe layer=%s",
            layer_name,
        )
        self.workspace.decode_cache.invalidate()
        _routing.record_route(_routing.ROUTE_SPECS["prefill_triton_safe"].name)
        return self.ops.triton_forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )
    if is_capturing:
        # CUDA graph capture uses dummy metadata whose seq_lens can
        # look like no-prefix prefill, while replayed MTP verification
        # is a uniform small-query decode over an existing KV prefix.
        # Capture the same small-query kernel branch that replay needs.
        capture_prefix = self.ops.capture_prefix_kind(layer, attn_metadata)
        if capture_prefix:
            self.ops.record_capture_prefix()
            return self._flash_v100_prefill_with_prefix(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
            )
        smallq_decode = self.ops.small_query_enabled(attn_metadata)
        if smallq_decode:
            _observe_capture_smallq(attn_metadata, layer_name)

            _routing.record_route(_routing.ROUTE_SPECS["prefill_capture_smallq"].name)
            self.ops.record_capture_layout(attn_metadata)
            return self._flash_v100_prefill_with_prefix(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
            )
        _debug.sm70_profile_trace(
            "forward branch=prefill_capture_full_flash layer=%s",
            layer_name,
        )
    has_prefix_context = metadata_live_token_mismatch or _kv_layout.has_prefix_context(
        attn_metadata
    )
    smallq_decode = has_prefix_context and self.ops.small_query_enabled(attn_metadata)
    if has_prefix_context:
        return _forward_with_prefix(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            layer_name,
            smallq_decode,
            metadata_live_token_mismatch,
            available_query_tokens,
        )
    if not log_once_seen("flash_v100._logged_prefill_flash"):
        logger.info_once(
            "FLASH_ATTN_V100 prefill path active (no prefix/chunked context).",
            scope="process",
            key="flash_v100._logged_prefill_flash",
        )
        set_log_once_state("flash_v100._logged_prefill_flash", True)
    self.workspace.decode_cache.invalidate()
    if self.use_prefill_paged_cache and self.use_flash_v100_prefill_paged:
        _debug.sm70_profile_trace(
            "forward branch=prefill_no_prefix_paged_cache layer=%s",
            layer_name,
        )
        if not log_once_seen("flash_v100._logged_prefill_paged_cache"):
            logger.warning_once(
                "FLASH_ATTN_V100 no-prefix prefill is reading paged "
                "KV cache for strict input-source diagnostics. This "
                "may be slower than dense raw-KV prefill.",
                scope="process",
                key="flash_v100._logged_prefill_paged_cache",
            )
            set_log_once_state("flash_v100._logged_prefill_paged_cache", True)
        _routing.log_fp8_kv_cache_route(
            "prefill", self.kv_cache_dtype, "no_prefix_paged_cache"
        )
        result = self._flash_v100_prefill_with_prefix(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
        )
        self.ops.compare_triton(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            "prefill_no_prefix_paged_cache",
        )
        _routing.record_route(
            _routing.ROUTE_SPECS["prefill_no_prefix_paged_cache_flash"].name
        )
        return result
    _debug.sm70_profile_trace(
        "forward branch=prefill_no_prefix_dense layer=%s",
        layer_name,
    )
    result = self._flash_v100_prefill(query, key, value, attn_metadata, output)
    self.ops.compare_triton(
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale,
        output_block_scale,
        "prefill_no_prefix",
    )
    _routing.record_route(_routing.ROUTE_SPECS["prefill_no_prefix_dense_flash"].name)
    return result


@dataclass(frozen=True)
class PrefillDriverOps:
    triton_forward: Any = None
    compare_triton: Any = None
    small_query_enabled: Any = None
    capture_prefix_kind: Any = None
    record_capture_prefix: Any = None
    record_capture_layout: Any = None
    dense: Any = None
    bhmd: Any = None
    paged: Any = None
    bfla: Any = None
    splitkv: Any = None
    bridge_e4: Any = None
    bridge_e5: Any = None
    bridge_i8: Any = None
    xqa: Any = None
    grouped_e4m3: Any = None
    window: Any = None
    anchored: Any = None
    decode: Any = None
    xqa_codec: Any = None
    layer_info: Any = None
    tree_requires_branch: Any = None
    tree_prefill: Any = None
    small_query: Any = None
    supports_anchor: bool = False
    supports_bmhd: bool = False
    split_pages: tuple[int, ...] = ()
    prefix_dump_enabled: Any = None
    log_noncausal: Any = None
    is_draft_layer: Any = None
    noncausal_batch: Any = None
    reject_tree_anchor: Any = None


# Calculation bodies keep their old local spelling. Each binding below resolves
# to a bounded native operator/callback rather than an attention implementation.
OPERATOR_FIELDS = {
    "flash_attn_func": "dense",
    "flash_attn_bhmd_func": "bhmd",
    "flash_attn_prefill_paged": "paged",
    "flash_attn_prefill_paged_bfla": "bfla",
    "flash_attn_prefill_paged_splitkv": "splitkv",
    "fp8_e4m3_paged_kv_to_fp16": "bridge_e4",
    "fp8_e5m2_paged_kv_to_fp16": "bridge_e5",
    "int8_pth_paged_kv_to_fp16": "bridge_i8",
    "flash_attn_decode_paged_xqa": "xqa",
    "flash_attn_grouped_e4m3_fp32_paged": "grouped_e4m3",
    "_flash_v100_window_size": "window",
    "_anchored_swa_params": "anchored",
    "_call_flash_attn_decode_paged": "decode",
    "_xqa_kv_codec": "xqa_codec",
    "_layer_debug_info": "layer_info",
    "_flash_prefill_paged_supports_anchor": "supports_anchor",
}


class PrefillExecutor:
    def __init__(self, settings, ops, workspace, overrides=None):
        self.settings = settings
        self.config = settings.policy
        self.ops = ops
        self.workspace = workspace
        # Preserve explicit instance-level compatibility overrides, including
        # falsey callables. Default methods execute on this owner.
        if overrides:
            vars(self).update(overrides)

    @property
    def scale(self):
        return self.settings.scale

    @property
    def kv_cache_dtype(self):
        return self.settings.kv_cache_dtype

    @property
    def kv_codec(self):
        return self.settings.kv_codec

    def __getattr__(self, name):
        if name in OPERATOR_FIELDS:
            return getattr(self.ops, OPERATOR_FIELDS[name])
        return getattr(self.config, name)

    forward = forward
    _flash_v100_prefill = _flash_v100_prefill
    _should_use_fp8_prefill_bridge = _should_use_fp8_prefill_bridge
    _run_fp8_prefill_bridge = _run_fp8_prefill_bridge
    _should_use_prefill_splitkv = _should_use_prefill_splitkv
    _should_use_prefill_bfla = _should_use_prefill_bfla
    _should_use_prefill_contig_dense = _should_use_prefill_contig_dense
    _should_use_prefill_gather_dense = _should_use_prefill_gather_dense
    _prefill_prefix_decode_rows_allowed = _prefill_prefix_decode_rows_allowed
    _run_mixed_rows_grouped_e4m3 = _run_mixed_rows_grouped_e4m3
    _run_prefill_prefix_decode_rows = _run_prefill_prefix_decode_rows

    def run_paged_call(self, **kwargs):
        return type(self)._run_prefill_paged_call(self, **kwargs)

    _run_prefill_paged_call = _run_prefill_paged_call
    _flash_v100_prefill_with_prefix = _flash_v100_prefill_with_prefix


LEGACY_METHODS = (
    "_flash_v100_prefill",
    "_should_use_fp8_prefill_bridge",
    "_run_fp8_prefill_bridge",
    "_should_use_prefill_splitkv",
    "_should_use_prefill_bfla",
    "_should_use_prefill_contig_dense",
    "_should_use_prefill_gather_dense",
    "_prefill_prefix_decode_rows_allowed",
    "_run_mixed_rows_grouped_e4m3",
    "_run_prefill_prefix_decode_rows",
    "_run_prefill_paged_call",
    "_flash_v100_prefill_with_prefix",
)


def _validate_prefix_mask(self, anchor_lens):
    if anchor_lens is not None:
        # Fail closed: with the anchored decode-window mask active the
        # KV cache manager evicts gap blocks, so running any unmasked
        # prefill route would silently produce wrong output.
        if not self.use_flash_v100_prefill_paged:
            raise RuntimeError(
                "FLASH_ATTN_V100 anchored decode-window mask requires "
                "the paged prefill kernel; it is disabled or unavailable."
            )
        if not self._flash_prefill_paged_supports_anchor:
            raise RuntimeError(
                "FLASH_ATTN_V100 prefill op does not support the "
                "anchored decode-window mask with this extension build; "
                "rebuild flash_attn_v100."
            )


def _forward_with_prefix(
    self,
    layer,
    query,
    key,
    value,
    kv_cache,
    attn_metadata,
    output,
    output_scale,
    output_block_scale,
    layer_name,
    smallq_decode,
    metadata_live_token_mismatch,
    available_query_tokens,
):
    if _debug.draft_graph_debug_enabled():
        _debug.draft_graph_debug_log(
            "forward:prefill_prefix",
            "layer=%s smallq=%s metadata_live_token_mismatch=%s %s %s %s",
            layer_name,
            smallq_decode,
            metadata_live_token_mismatch,
            _debug.format_tensor_debug(
                getattr(attn_metadata, "smallq_decode_block_table", None),
                "smallq_bt",
            ),
            _debug.format_tensor_debug(
                getattr(attn_metadata, "smallq_decode_seq_lens", None),
                "smallq_seq",
            ),
            _debug.format_tensor_debug(
                getattr(attn_metadata, "smallq_query_start_loc", None),
                "smallq_qsl",
            ),
        )
    _debug.sm70_profile_trace(
        "forward branch=prefill_prefix layer=%s smallq=%s",
        layer_name,
        smallq_decode,
    )
    if not log_once_seen("flash_v100._logged_prefill_prefix_flash"):
        if smallq_decode:
            logger.info_once(
                "FLASH_ATTN_V100 prefill path active "
                "(prefix/chunked via small-query paged decode).",
                scope="process",
                key="flash_v100._logged_prefill_prefix_flash",
            )
        elif self.use_flash_v100_prefill_paged:
            logger.info_once(
                "FLASH_ATTN_V100 prefill path active "
                "(prefix/chunked via direct paged prefill kernel).",
                scope="process",
                key="flash_v100._logged_prefill_prefix_flash",
            )
        else:
            logger.info_once(
                "FLASH_ATTN_V100 prefill path active "
                "(prefix/chunked via paged-KV gather).",
                scope="process",
                key="flash_v100._logged_prefill_prefix_flash",
            )
        set_log_once_state("flash_v100._logged_prefill_prefix_flash", True)
    if metadata_live_token_mismatch:
        logger.info(
            "FLASH_ATTN_V100 prefill switched to prefix/live-token "
            "path because layer QKV tokens (%d) are shorter than "
            "query metadata span.",
            available_query_tokens,
        )
    _routing.log_fp8_kv_cache_route("prefill", self.kv_cache_dtype, "prefix")
    self.workspace.decode_cache.invalidate()
    result = self._flash_v100_prefill_with_prefix(
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
    )
    self.ops.compare_triton(
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale,
        output_block_scale,
        "prefill_prefix",
    )
    _routing.record_route(_routing.ROUTE_SPECS["prefill_prefix_flash"].name)
    return result


def _prefix_host_metadata(attn_metadata, query):
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    query_start_loc = (
        query_start_loc_cpu
        if query_start_loc_cpu is not None
        else attn_metadata.query_start_loc
    )
    query_start_loc = _kv_layout.normalize_query_start_loc_for_available_tokens(
        query_start_loc,
        int(query.shape[0]),
    )
    seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
    seq_lens = seq_lens_cpu if seq_lens_cpu is not None else attn_metadata.seq_lens
    return query_start_loc, seq_lens


def _observe_capture_smallq(attn_metadata, layer_name):
    if _debug.draft_graph_debug_enabled():
        _debug.draft_graph_debug_log(
            "forward:prefill_capture_smallq",
            "layer=%s %s %s %s",
            layer_name,
            _debug.format_tensor_debug(
                getattr(
                    attn_metadata,
                    "smallq_decode_block_table",
                    None,
                ),
                "smallq_bt",
            ),
            _debug.format_tensor_debug(
                getattr(
                    attn_metadata,
                    "smallq_decode_seq_lens",
                    None,
                ),
                "smallq_seq",
            ),
            _debug.format_tensor_debug(
                getattr(
                    attn_metadata,
                    "smallq_query_start_loc",
                    None,
                ),
                "smallq_qsl",
            ),
        )
    _debug.sm70_profile_trace(
        "forward branch=prefill_capture_smallq layer=%s",
        layer_name,
    )
