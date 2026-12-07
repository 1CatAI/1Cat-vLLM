# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)

from ..common.qsa_cache import (
    QSACompressedKeyCache,
    QSAForwardMetadata,
    QSAKeyStateCache,
    canonical_qsa_rope_positions,
)
from .ops.qsa_pre_indexer import qsa_pre_indexer


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""

    num_tokens, _, head_dim = tensor.shape
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb.forward_cuda(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def _supports_fused_pre_indexer(
    rotary_emb: nn.Module,
    head_dim: int,
    num_kv_heads: int,
    compress_ratio: int,
) -> bool:
    rotary_dim = int(rotary_emb.rotary_dim)
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    return (
        bool(getattr(rotary_emb, "is_neox_style", False))
        and (
            not mrope_section
            or (
                len(mrope_section) == 3
                and sum(mrope_section) == rotary_dim // 2
                and bool(getattr(rotary_emb, "mrope_interleaved", False))
            )
        )
        and head_dim == 128
        and rotary_dim == 64
        and num_kv_heads == 1
        and compress_ratio > 1
        and compress_ratio & (compress_ratio - 1) == 0
    )


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    ``prefix`` must be the checkpoint's indexer prefix, normally
    ``model.layers.N.self_attn.indexer``.  Consequently the trainable names are
    ``index_qk_proj``, ``q_layernorm`` and ``k_layernorm`` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("Qwen4Exp QSA requires FP16 or BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.use_fused_pre_indexer = (
            _supports_fused_pre_indexer(
                rotary_emb,
                self.index_head_dim,
                self.index_kv_heads,
                self.compress_ratio,
            )
            and vllm_config.cache_config.cache_dtype != "nvfp4"
        )
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA side cache.
        self.skip_topk = False
        self.shared_key_scoring = vllm_config.kernel_config.sm70_qsa_shared_key
        self.prefill_tp_group = None
        parallel = vllm_config.parallel_config
        if (
            vllm_config.kernel_config.sm70_sparse.qsa_prefill_tp_rows
            and parallel.tensor_parallel_size in (2, 4)
            and parallel.decode_context_parallel_size in (1, 2)
            and parallel.prefill_context_parallel_size == 1
        ):
            from vllm.distributed.parallel_state import get_tp_group

            self.prefill_tp_group = get_tp_group()

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        self.raw_key_cache = QSAKeyStateCache(
            head_size=self.index_head_dim,
            dtype=vllm_config.model_config.dtype,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        from vllm import envs as _envs

        _idx_fp8_env = _envs.VLLM_QSA_INDEXER_DTYPE
        _use_fp8_indexer = _idx_fp8_env in ("fp8", "fp8_e4m3") or (
            _idx_fp8_env == "" and cache_config.cache_dtype == "nvfp4"
        )
        self.indexer_cache_dtype = (
            torch.float8_e4m3fn if _use_fp8_indexer else vllm_config.model_config.dtype
        )
        self.indexer_k_scale = float(_envs.VLLM_QSA_INDEXER_K_SCALE)
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=self.indexer_cache_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def _metadata(
        self,
    ) -> tuple[QSAForwardMetadata, QSAForwardMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAForwardMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAForwardMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        if not raw.logical_positions.is_cuda and (
            not torch.equal(raw.logical_positions, compressed.logical_positions)
        ):
            raise RuntimeError("QSA side-cache metadata positions disagree")
        return raw, compressed

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        select: bool = True,
    ) -> torch.Tensor:
        """Return fixed-width request-relative token indices padded with ``-1``.

        ``select=False`` still writes the raw and compressed key caches but skips
        scoring and top-k; the caller attends densely.
        """

        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result

        from .ops.qsa import (
            qsa_compress_groups_with_ratio,
            qsa_select_paged_tokens,
            qsa_store_cache_rows,
        )

        if self.skip_topk and out is not None:
            # Draft steps >= 1 reuse step-0 top-k indices; their speculative
            # raw/compressed key slots are never read during drafting and are
            # overwritten by the accepted tokens on the next round's step 0.
            return out

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_tokens]
        positions = positions[..., :num_tokens]

        # Q/K projection
        q_already_folded8 = False
        q_positions_override: torch.Tensor | None = None
        if hidden_states.shape[-1] != self.index_qk_proj.input_size:
            # Already projected inside the fused SM70 qkv launch.
            from vllm._sm70_flashnext_prefill_ops import pop_pending_qsa_folded8

            folded8_pair = pop_pending_qsa_folded8(
                hidden_states.device.index or 0, int(hidden_states.data_ptr())
            )
            if (
                folded8_pair is not None
                and self.use_fused_pre_indexer
                and self.prefill_tp_group is not None
                and self.prefill_tp_group.world_size == 4
                and folded8_pair[1].shape[0] == num_tokens
            ):
                projected_q, raw_keys = folded8_pair
                q_already_folded8 = True
                h_step = num_tokens >> 3
                rk = self.prefill_tp_group.rank_in_group
                q_positions_override = torch.cat(
                    (
                        positions[..., rk * h_step : (rk + 1) * h_step],
                        positions[..., (7 - rk) * h_step : (8 - rk) * h_step],
                    ),
                    dim=-1,
                )
            elif folded8_pair is not None:
                raise RuntimeError(
                    "QSAIndexer received a folded-8 prefill stub without an active "
                    "TP4 fused pre-indexer contract."
                )
            else:
                projected_q, raw_keys = hidden_states.split(
                    (
                        self.index_n_heads * self.index_head_dim,
                        self.index_kv_heads * self.index_head_dim,
                    ),
                    dim=-1,
                )
        else:
            projected_qk, _ = self.index_qk_proj(hidden_states)
            projected_q, raw_keys = projected_qk.split(
                (
                    self.index_n_heads * self.index_head_dim,
                    self.index_kv_heads * self.index_head_dim,
                ),
                dim=-1,
            )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        if self.use_fused_pre_indexer:
            q = projected_q.new_empty(
                projected_q.shape[0],
                self.index_n_heads,
                self.index_head_dim,
            )
            qsa_pre_indexer(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
                q_positions=q_positions_override,
                skip_q=not select,
            )
        else:
            # Unfused reference path
            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            # FlashInfer's gemma_rmsnorm JITs sm75+ kernels; use the equivalent
            # GemmaRMSNorm torch reference so the unfused path runs on SM70.
            q = GemmaRMSNorm._forward_static_no_residual(
                self.q_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q.reshape(-1, self.index_head_dim),
            ).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = GemmaRMSNorm._forward_static_no_residual(
                self.k_layernorm.weight,
                self.k_layernorm.variance_epsilon,
                pooled.reshape(-1, self.index_head_dim),
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            if compressed_key_cache.dtype in (torch.uint8, torch.float8_e4m3fn):
                from .ops.qsa_shared_key import load_operator

                load_operator()
                torch.ops.vllm_sm70_qsa_indexer.store_fp8_indexer_rows_sm70(
                    compressed_key_cache.view(torch.uint8),
                    compressed_metadata.slot_mapping,
                    compressed_keys,
                    1.0 / self.indexer_k_scale,
                )
            else:
                qsa_store_cache_rows(
                    compressed_key_cache,
                    compressed_metadata.slot_mapping,
                    compressed_keys,
                )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

        if self.skip_topk or not select:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out

        # Score compressed keys, select blocks, then expand them to token indices.
        return qsa_select_paged_tokens(
            q,
            compressed_key_cache,
            compressed_metadata.block_table,
            compressed_metadata.token_to_req,
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
            query_start_loc_cpu=compressed_metadata.query_start_loc_cpu,
            shared_key_scoring=self.shared_key_scoring,
            max_seq_len=compressed_metadata.max_seq_len,
            tp_group=self.prefill_tp_group,
            seq_lens_cpu_upper_bound=compressed_metadata.seq_lens_cpu_upper_bound,
            q_already_folded8=q_already_folded8,
            indexer_k_scale=self.indexer_k_scale,
        )

    def select_from_prepared_q(
        self,
        q: torch.Tensor,
        out: torch.Tensor,
        *,
        allow_direct_union: bool = False,
    ) -> tuple[
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        """Run compressed-key scoring + Top-K after pre-indexer already prepared `q`."""
        metadata = self._metadata()
        if metadata is None:
            out.fill_(-1)
            return out, None
        _, compressed_metadata = metadata
        compressed_key_cache = self.compressed_key_cache.kv_cache
        num_tokens = q.shape[0]
        nreq = int(compressed_metadata.block_table.shape[0])
        if (
            allow_direct_union
            and self.shared_key_scoring
            and self.token_topk == 2048
            and self.compress_ratio == 4
            and 1 <= nreq <= 8
            and num_tokens >= nreq
            and (num_tokens % nreq) == 0
            and (num_tokens // nreq) <= 8
        ):
            import math

            from .ops.qsa_shared_key import maybe_shared_key_topk_union

            capacity_columns = (
                compressed_metadata.block_table.shape[1] * compressed_key_cache.shape[1]
            )
            bounded_columns = capacity_columns
            if (
                compressed_metadata.max_seq_len is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                live_bound = max(
                    self.token_topk // self.compress_ratio,
                    (compressed_metadata.max_seq_len + self.compress_ratio - 1)
                    // self.compress_ratio,
                )
                bounded_columns = min(capacity_columns, ((live_bound + 3) // 4) * 4)
            union = maybe_shared_key_topk_union(
                q,
                compressed_key_cache,
                compressed_metadata.block_table,
                compressed_metadata.token_to_req[:num_tokens],
                compressed_metadata.logical_positions[:num_tokens],
                compressed_metadata.seq_lens,
                self.compress_ratio,
                bounded_columns,
                math.sqrt(q.shape[2]),
            )
            if union is not None:
                return None, union

        from .ops.qsa import qsa_select_paged_tokens

        selected = qsa_select_paged_tokens(
            q,
            compressed_key_cache,
            compressed_metadata.block_table,
            compressed_metadata.token_to_req[:num_tokens],
            compressed_metadata.logical_positions[:num_tokens],
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
            query_start_loc_cpu=compressed_metadata.query_start_loc_cpu,
            shared_key_scoring=self.shared_key_scoring,
            max_seq_len=compressed_metadata.max_seq_len,
            tp_group=self.prefill_tp_group,
            seq_lens_cpu_upper_bound=compressed_metadata.seq_lens_cpu_upper_bound,
            indexer_k_scale=self.indexer_k_scale,
        )
        return selected, None

    def write_and_select_rows(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        row_indices: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Write raw/compressed key caches, then score/select `row_indices`."""
        metadata = self._metadata()
        if metadata is None:
            out.fill_(-1)
            return out

        from .ops.qsa import (
            qsa_compress_groups_with_ratio,
            qsa_select_paged_tokens,
            qsa_store_cache_rows,
        )

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_tokens]
        positions = positions[..., :num_tokens]

        if hidden_states.shape[-1] != self.index_qk_proj.input_size:
            projected_qk = hidden_states
        else:
            projected_qk, _ = self.index_qk_proj(hidden_states)
        projected_q, raw_keys = projected_qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        if self.use_fused_pre_indexer:
            q = projected_q.new_empty(
                num_tokens,
                self.index_n_heads,
                self.index_head_dim,
            )
            qsa_pre_indexer(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
            )
        else:
            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            # FlashInfer's gemma_rmsnorm JITs sm75+ kernels; use the equivalent
            # GemmaRMSNorm torch reference so the unfused path runs on SM70.
            q = GemmaRMSNorm._forward_static_no_residual(
                self.q_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q.reshape(-1, self.index_head_dim),
            ).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = GemmaRMSNorm._forward_static_no_residual(
                self.k_layernorm.weight,
                self.k_layernorm.variance_epsilon,
                pooled.reshape(-1, self.index_head_dim),
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            if compressed_key_cache.dtype in (torch.uint8, torch.float8_e4m3fn):
                from .ops.qsa_shared_key import load_operator

                load_operator()
                torch.ops.vllm_sm70_qsa_indexer.store_fp8_indexer_rows_sm70(
                    compressed_key_cache.view(torch.uint8),
                    compressed_metadata.slot_mapping,
                    compressed_keys,
                    1.0 / self.indexer_k_scale,
                )
            else:
                qsa_store_cache_rows(
                    compressed_key_cache,
                    compressed_metadata.slot_mapping,
                    compressed_keys,
                )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )

        q_sel = q.index_select(0, row_indices)
        tok_to_req_sel = compressed_metadata.token_to_req[:num_tokens].index_select(
            0, row_indices
        )
        log_pos_sel = compressed_metadata.logical_positions[:num_tokens].index_select(
            0, row_indices
        )
        return qsa_select_paged_tokens(
            q_sel,
            compressed_key_cache,
            compressed_metadata.block_table,
            tok_to_req_sel,
            log_pos_sel,
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
            query_start_loc_cpu=None,
            shared_key_scoring=self.shared_key_scoring,
            max_seq_len=compressed_metadata.max_seq_len,
            tp_group=None,
            seq_lens_cpu_upper_bound=compressed_metadata.seq_lens_cpu_upper_bound,
            indexer_k_scale=self.indexer_k_scale,
        )


__all__ = ["QSAIndexer", "apply_qsa_rope"]
