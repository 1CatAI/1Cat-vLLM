# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner with Triton kernels."""

from __future__ import annotations

import math
import os
from itertools import pairwise
from typing import Any, ClassVar, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    _sm70_dump_qwen_layer_tensor,
    _sm70_qwen_layer_dump_requested,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    get_dtype_size,
    kv_cache_dtype_str_to_dtype,
    kv_cache_uses_per_token_head_scales,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
)

from ..common.qsa_cache import (
    QSAForwardMetadata,
    build_qsa_metadata,
    qsa_dcp_block_geometry,
)
from .indexer_qsa import QSAIndexer

logger = init_logger(__name__)

# Target-model QSA host histories in layer order (prefill staging prefetch).
_TARGET_HOST_KV: list = []
# Prefix staging prefetch: side stream, per-buffer "free" events (after the
# last attention that read it) and pending prefetches by owner.
_PREFETCH: dict = {
    "stream": None,
    "d2h_stream": None,
    "free": [None, None],
    "pending": {},
}

# Diagnostics: real prefill reader inputs (TP rank 0, one long-context step
# per selected target layer) for offline kernel work. Off unless set.
_QSA_DUMP_DIR = envs.VLLM_QSA_DUMP_DIR
_QSA_DUMPED: set[int] = set()


def _dump_prefill_inputs(
    order,
    query,
    history,
    scales,
    indices,
    table,
    requests,
    positions,
    lengths,
    output,
    gate,
):
    from vllm.distributed import get_tensor_model_parallel_rank

    if (
        order in _QSA_DUMPED
        or get_tensor_model_parallel_rank() != 0
        or query.shape[0] < 8000
        or int(lengths.max()) < 24000
    ):
        return
    _QSA_DUMPED.add(order)
    tensors = {
        "query": query,
        "history": history,
        "scales": scales,
        "indices": indices,
        "table": table,
        "requests": requests,
        "positions": positions,
        "lengths": lengths,
        "output": output,
        "gate": gate,
    }
    torch.save(
        {k: v.detach().cpu() if v is not None else None for k, v in tensors.items()},
        os.path.join(str(_QSA_DUMP_DIR), f"qsa_prefill_{order}.pt"),
    )
    logger.info("Dumped QSA prefill reader inputs of target layer %d.", order)


def _host_kv_request_segments(
    query_start_loc: list[int], row_threshold: int
) -> list[tuple[int, int, int | None]]:
    """Partition a multi-request batch into contiguous short runs and
    individual long requests for host-KV staged prefill."""
    segments: list[tuple[int, int, int | None]] = []
    short_start: int | None = None
    short_end = 0
    for request, (start, end) in enumerate(pairwise(query_start_loc)):
        if end <= start:
            continue
        if end - start > row_threshold:
            if short_start is not None:
                segments.append((short_start, short_end, None))
                short_start = None
            segments.append((start, end, request))
        else:
            if short_start is None:
                short_start = start
            short_end = end
    if short_start is not None:
        segments.append((short_start, short_end, None))
    return segments


def _prefetch_next_prefix(order, plan, new_tokens, capacity_tokens, stage_slots=2):
    """After target layer `order`'s attention: mark its buffer free and stage
    the next target layer's prefix pages into a released buffer."""
    free = torch.cuda.Event()
    free.record()
    _PREFETCH["free"][order % stage_slots] = free
    if order + 1 >= len(_TARGET_HOST_KV):
        return
    nxt = _TARGET_HOST_KV[order + 1]
    if nxt.prefix_pages(plan, new_tokens) <= 0 or nxt.has_all_prefix_pages_on_gpu(
        plan, new_tokens
    ):
        return
    if _PREFETCH["stream"] is None:
        _PREFETCH["stream"] = torch.cuda.Stream()
    slot = (order + 1) % stage_slots
    done, prefix = nxt.prefetch_prefix(
        plan,
        new_tokens,
        capacity_tokens,
        slot,
        _PREFETCH["stream"],
        _PREFETCH["free"][slot],
    )
    _PREFETCH["pending"][id(nxt)] = (plan, done, prefix)


def _qsa_rope_cache_length(config, model_config) -> int:
    """Bound fixed-frequency text RoPE by the engine's position limit."""
    mm_config = model_config.multimodal_config
    text_only = mm_config is None or mm_config.language_model_only
    # Image MRoPE positions advance by at most one per token, so they stay
    # below max_model_len like text; only video time indices can exceed it.
    bounded = text_only or mm_config.get_limit_per_prompt("video") == 0
    if not bounded or config.rope_parameters.get("rope_type", "default") != "default":
        return config.max_position_embeddings
    limit = min(config.max_position_embeddings, model_config.max_model_len)
    if config.rope_parameters.get("mrope_section"):
        # MRotaryEmbedding enlarges its cache 4x for video positions. Text and
        # image positions stay below max_model_len, so a quarter covers every row;
        # each row's values do not depend on the table length.
        return -(-limit // 4)
    return limit


def _bound_scaled_rope_cache(rotary_emb, config, model_config) -> None:
    """Trim a scaled (YaRN) RoPE table to the engine's position limit.

    Scaled tables span original_max_position * factor rows, and MRoPE enlarges
    that 4x for video time indices. Text and image positions stay below
    max_model_len and each row depends only on its own position, so the
    trimmed table is exact. Stock RoPE is already bounded at construction.
    """
    if config.rope_parameters.get("rope_type", "default") == "default":
        return
    mm_config = model_config.multimodal_config
    text_only = mm_config is None or mm_config.language_model_only
    if not (text_only or mm_config.get_limit_per_prompt("video") == 0):
        return
    cache = getattr(rotary_emb, "cos_sin_cache", None)
    # A draft serves its target's window; the scaled config spans it.
    limit = max(
        int(model_config.max_model_len),
        int(getattr(model_config, "spec_target_max_model_len", None) or 0),
        int(config.max_position_embeddings),
    )
    if cache is not None and cache.shape[0] > limit:
        rotary_emb.cos_sin_cache = cache[:limit].clone()


class Qwen4ExpQSAMetadataBuilder(FlashAttentionMetadataBuilder):
    """Flash metadata supporting uniform decode and target-verify graphs."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # The replicated draft's slot map depends on logical positions as well
    # as the block table; FlashAttention's update hook only receives a table.
    supports_update_block_table: bool = False
    # QSA's DCP attention localizes its own selections and never reads the
    # per-rank context lengths, which cost a dozen small kernels per build.
    builds_dcp_context_lens: ClassVar[bool] = False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.replicated_draft = (
            vllm_config.parallel_config.decode_context_parallel_size == 2
            and all("mtp" in name.split(".") for name in layer_names)
        )
        if self.replicated_draft:
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.draft_block_table_buffer: torch.Tensor | None = None
            self.draft_token_to_req = torch.empty(
                max_tokens, dtype=torch.int32, device=device
            )
            self.draft_logical_positions = torch.empty(
                max_tokens, dtype=torch.int64, device=device
            )
            self.draft_slot_mapping = torch.empty(
                max_tokens, dtype=torch.int64, device=device
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        metadata._qsa_query_start_loc_cpu = (  # type: ignore[attr-defined]
            None
            if common_attn_metadata.is_dummy_batch
            else common_attn_metadata.query_start_loc_cpu
        )
        if not self.replicated_draft:
            if not common_attn_metadata.is_dummy_batch:
                bt_np = getattr(common_attn_metadata, "_block_table_cpu", None)
                g_sl_cpu = getattr(common_attn_metadata, "_seq_lens_cpu", None)
                loc_sl_cpu = getattr(
                    common_attn_metadata, "dcp_local_seq_lens_cpu", None
                )
                dcp_ws = self.vllm_config.parallel_config.decode_context_parallel_size
                if g_sl_cpu is not None and loc_sl_cpu is None and dcp_ws > 1:
                    from vllm.distributed import get_dcp_group

                    inter = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
                    dcp_rk = get_dcp_group().rank_in_group
                    cycle = dcp_ws * inter
                    rank_off = dcp_rk * inter
                    clamped = g_sl_cpu.clamp(min=0)
                    loc_sl_cpu = (clamped // cycle) * inter + (
                        (clamped % cycle) - rank_off
                    ).clamp(min=0, max=inter)
                metadata._qsa_block_table_np = bt_np  # type: ignore[attr-defined]
                metadata._qsa_global_seq_lens_cpu = g_sl_cpu  # type: ignore[attr-defined]
                metadata._qsa_dcp_local_seq_lens_cpu = loc_sl_cpu  # type: ignore[attr-defined]
                if _TARGET_HOST_KV and (
                    common_attn_metadata.num_actual_tokens <= 64
                    or common_attn_metadata.max_query_len <= 16
                    or bt_np is None
                ):
                    sl_ref = loc_sl_cpu if loc_sl_cpu is not None else g_sl_cpu
                    ub_ref = common_attn_metadata.seq_lens_cpu_upper_bound
                    qsl_ref = common_attn_metadata.query_start_loc_cpu
                    if (
                        bt_np is not None
                        and qsl_ref is not None
                        and not qsl_ref.is_cuda
                        and qsl_ref.numel() >= bt_np.shape[0] + 1
                        and (
                            (sl_ref is not None and not sl_ref.is_cuda)
                            or (ub_ref is not None and not ub_ref.is_cuda)
                        )
                    ):
                        page = _TARGET_HOST_KV[0].page_size
                        qsl_l = [int(v) for v in qsl_ref[: bt_np.shape[0] + 1].tolist()]
                        dirty: set[int] = set()
                        if sl_ref is not None and not sl_ref.is_cuda:
                            sl_list = [
                                int(v) for v in sl_ref[: bt_np.shape[0]].tolist()
                            ]
                            for r, tot in enumerate(sl_list):
                                if tot <= 0:
                                    continue
                                q_r = max(1, qsl_l[r + 1] - qsl_l[r])
                                lo_b = max(0, tot - q_r) // page
                                hi_b = min((tot - 1) // page, bt_np.shape[1] - 1)
                                for bi in range(lo_b, hi_b + 1):
                                    dirty.add(int(bt_np[r, bi]))
                        else:
                            assert ub_ref is not None
                            ub_list = [
                                int(v) for v in ub_ref[: bt_np.shape[0]].tolist()
                            ]
                            for r, ub_g in enumerate(ub_list):
                                if ub_g <= 0:
                                    continue
                                q_r = max(1, qsl_l[r + 1] - qsl_l[r])
                                lo_g = max(0, ub_g - q_r - 16)
                                if dcp_ws > 1:
                                    lo_tok = lo_g // dcp_ws
                                    hi_tok = (ub_g + dcp_ws - 1) // dcp_ws
                                else:
                                    lo_tok = lo_g
                                    hi_tok = ub_g
                                lo_b = max(0, lo_tok // page)
                                hi_b = min(max(0, hi_tok) // page, bt_np.shape[1] - 1)
                                for bi in range(lo_b, hi_b + 1):
                                    dirty.add(int(bt_np[r, bi]))
                        if dirty:
                            for st in _TARGET_HOST_KV:
                                st.invalidate_gpu_page_cache(dirty)
                    else:
                        for st in _TARGET_HOST_KV:
                            st.clear_gpu_page_cache()
            return metadata
        # Draft K/V owns the full global span on every DCP rank. The mixed
        # target/draft group has already expanded each scheduler page into
        # kernel blocks using the target's rank-local page size, so only
        # expand the remaining draft-to-target ratio.
        draft_page_size, _, _ = qsa_dcp_block_geometry(
            self.vllm_config, self.layer_names[0]
        )
        if draft_page_size % self.block_size:
            raise RuntimeError("QSA draft kernel block must divide its physical page")
        group_page_size = (
            self.vllm_config.cache_config.block_size
            // self.vllm_config.parallel_config.decode_context_parallel_size
        )
        if group_page_size >= self.block_size and group_page_size % self.block_size:
            raise RuntimeError("QSA group page must divide into kernel blocks")
        group_blocks_per_page = max(1, group_page_size // self.block_size)
        draft_blocks_per_page = draft_page_size // self.block_size
        if draft_blocks_per_page % group_blocks_per_page:
            raise RuntimeError("QSA draft blocks must divide the group page")
        expansion = draft_blocks_per_page // group_blocks_per_page
        if expansion > 1:
            table = common_attn_metadata.block_table_tensor
            rows, columns = table.shape
            if self.draft_block_table_buffer is None:
                self.draft_block_table_buffer = torch.empty(
                    (
                        self.vllm_config.scheduler_config.max_num_seqs,
                        columns * expansion,
                    ),
                    dtype=table.dtype,
                    device=table.device,
                )
            if (
                rows > self.draft_block_table_buffer.shape[0]
                or columns * expansion > self.draft_block_table_buffer.shape[1]
            ):
                raise RuntimeError("QSA draft block-table buffer is too small")
            expanded = self.draft_block_table_buffer[:rows, : columns * expansion]
            expanded_view = expanded.view(rows, columns, expansion)
            for sub_block in range(expansion):
                torch.mul(table, expansion, out=expanded_view[:, :, sub_block])
                expanded_view[:, :, sub_block].add_(sub_block)
            common_attn_metadata = common_attn_metadata.replace(
                block_table_tensor=expanded
            )
            metadata.block_table = expanded
        _, _, slot_mapping = build_qsa_metadata(
            common_attn_metadata,
            self.draft_token_to_req,
            self.draft_logical_positions,
            self.draft_slot_mapping,
            storage_block_size=self.block_size,
            compress_ratio=1,
            map_plain_slot=True,
        )
        if common_attn_metadata.is_dummy_batch:
            slot_mapping.fill_(PAD_SLOT_ID)
        metadata.slot_mapping = slot_mapping
        return metadata


class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner."""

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
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        padded_head_size = head_size
        if kv_cache_uses_per_token_head_scales(cache_dtype_str):
            cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_dtype_str]
            padded_head_size += torch.float32.itemsize // get_dtype_size(cache_dtype)
        return (num_blocks, 2, block_size, num_kv_heads, padded_head_size)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        return kv_cache_dtype in cls.supported_kv_cache_dtypes

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAFlashAttentionImpl]:
        return Qwen4ExpQSAFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # QSA chooses its split-K reduction depth from the runtime batch
        # shape, so it cannot inherit FlashAttention's stronger guarantee.
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAFlashAttentionImpl(FlashAttentionImpl):
    """Run paged sparse GQA with the QSA Triton kernel."""

    supports_dcp: bool = True
    supports_pcp: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not is_flash_attn_varlen_func_available():
            raise NotImplementedError("Qwen4Exp QSA requires FlashAttention")
        if self.dcp_world_size not in (1, 2):
            raise NotImplementedError("Qwen4Exp QSA supports DCP1 or DCP2")
        if self.kv_cache_dtype not in (
            "auto",
            "float16",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            "int8",
            "int8_per_token_head",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires FP16/BF16, E4M3, or INT8 main KV cache"
            )
        self.supports_quant_query_input = False
        self._pth_cache_key: tuple[int, int] | None = None
        self._pth_views: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None

    def _get_pth_views(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.v1.attention.kv_codecs import split_per_token_head_kv_cache

        key = (kv_cache.untyped_storage().data_ptr(), kv_cache.storage_offset())
        if self._pth_cache_key != key or self._pth_views is None:
            self._pth_views = split_per_token_head_kv_cache(kv_cache, self.head_size)
            self._pth_cache_key = key
        return self._pth_views

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.kv_cache_dtype in ("int8", "int8_per_token_head"):
            from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
                triton_reshape_and_cache_flash_per_token_head_quant,
            )

            kc, vc, ks, vs = self._get_pth_views(kv_cache)
            fa2_ns = getattr(torch.ops, "_vllm_fa2_C", None)
            native_writer = (
                getattr(fa2_ns, "sm70_reshape_and_cache_int8_pth", None)
                if fa2_ns is not None
                else None
            )
            if (
                native_writer is not None
                and key.is_cuda
                and key.dtype == torch.float16
                and value.dtype == torch.float16
                and key.shape == value.shape
                and self.head_size % 8 == 0
                and self.head_size <= 512
            ):
                native_writer(key, value, kc, vc, ks, vs, slot_mapping)
            else:
                triton_reshape_and_cache_flash_per_token_head_quant(
                    key, value, kc, vc, ks, vs, slot_mapping
                )
            return
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

    def forward_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        output_gate: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        dense_short_context: bool = False,
        dense_short_prefill: bool = False,
        block_union: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA does not support fused output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("QSA does not support ALiBi or attention sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("QSA does not support sliding-window attention")

        num_tokens = attn_metadata.num_actual_tokens
        writes_all_active_rows = (
            getattr(layer, "host_kv_enabled", False)
            or dense_short_prefill
            or dense_short_context
            or block_union is not None
            or (
                not getattr(layer, "qsa_dcp_sharded", False)
                and self.kv_cache_dtype
                in ("auto", "float16", "int8", "int8_per_token_head")
            )
        )
        if num_tokens and writes_all_active_rows:
            # Direct host QSA, dense prefill/decode, and GPU sparse QSA kernels
            # unconditionally overwrite every active row (0.0 when denom == 0).
            if num_tokens < output.shape[0]:
                output[num_tokens:].zero_()
        else:
            output.zero_()
        if num_tokens == 0:
            return output

        logical_indices: torch.Tensor | None = None
        if block_union is None:
            topk_buffer = getattr(layer, "topk_indices_buffer", None)
            if topk_buffer is None:
                raise RuntimeError("QSA owner did not provide its top-k buffer")
            logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        if getattr(layer, "host_kv_enabled", False):
            if query_positions is None or sequence_lengths is None:
                raise RuntimeError(
                    "Host QSA requires exact positions and sequence lengths"
                )
            assert logical_indices is not None
            layer.host_kv_forward(
                query[:num_tokens],
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                query_positions[:num_tokens],
                sequence_lengths,
                output[:num_tokens],
                output_gate[:num_tokens] if output_gate is not None else None,
                attn_metadata,
            )
            return output
        k_scale_cache = v_scale_cache = None
        if self.kv_cache_dtype in ("int8", "int8_per_token_head"):
            key_cache, value_cache, k_scale_cache, v_scale_cache = self._get_pth_views(
                kv_cache
            )
            key_cache = canonicalize_singleton_dim_strides(key_cache)
            value_cache = canonicalize_singleton_dim_strides(value_cache)
        else:
            # This tree's FlashAttention cache ABI keeps K/V on dimension 1:
            # [num_blocks, 2, block_size, num_kv_heads, head_size].
            key_cache, value_cache = kv_cache.unbind(1)
            key_cache = canonicalize_singleton_dim_strides(key_cache)
            value_cache = canonicalize_singleton_dim_strides(value_cache)
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("Qwen4Exp QSA requires FP16/BF16 queries")
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
                raise RuntimeError("Qwen4Exp QSA E4M3 cache must use uint8 storage")
        elif self.kv_cache_dtype in ("int8", "int8_per_token_head"):
            if key_cache.dtype != torch.int8 or value_cache.dtype != torch.int8:
                raise RuntimeError("Qwen4Exp QSA INT8 cache must use int8 storage")
        elif key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
            raise RuntimeError("Qwen4Exp QSA FP16/BF16 cache must match query dtype")

        from .ops.qsa import _qsa_output_gate, qsa_sparse_paged_attention

        if dense_short_prefill:
            from flash_attn_v100 import flash_attn_prefill_paged

            qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
            if qsl_cpu is not None:
                q_starts = qsl_cpu[: attn_metadata.seq_lens.shape[0] + 1].tolist()
            else:
                q_starts = attn_metadata.query_start_loc.tolist()
            num_reqs = len(q_starts) - 1
            for req_i in range(num_reqs):
                st = int(q_starts[req_i])
                ed = int(q_starts[req_i + 1])
                if ed <= st:
                    continue
                q_seq = query[st:ed].unsqueeze(0)
                out_seq = output[st:ed].unsqueeze(0)
                res = flash_attn_prefill_paged(
                    q_seq,
                    key_cache,
                    value_cache,
                    attn_metadata.block_table[req_i : req_i + 1],
                    attn_metadata.seq_lens[req_i : req_i + 1],
                    softmax_scale=self.scale,
                    out=out_seq,
                    kv_cache_dtype="auto",
                    causal=True,
                )
                if res is not out_seq:
                    out_seq.copy_(res)
            if output_gate is not None:
                _qsa_output_gate(
                    output[:num_tokens],
                    output_gate[:num_tokens].view_as(output[:num_tokens]),
                )
            logger.info_once(
                "Using SM70 dense causal Flash-V100 QSA prefill "
                "(tokens=%d, max_seq_len=%d).",
                num_tokens,
                attn_metadata.max_seq_len,
            )
            return output

        if dense_short_context:
            from .ops.qsa_dense import qsa_dense_decode

            gate = None
            if output_gate is not None:
                gate = (
                    output_gate[:num_tokens]
                    if output_gate.ndim == 3
                    else output_gate[:num_tokens].reshape(
                        num_tokens, query.shape[1], query.shape[2]
                    )
                )
            assert sequence_lengths is not None and query_positions is not None
            qsa_dense_decode(
                query[:num_tokens],
                key_cache,
                value_cache,
                attn_metadata.block_table,
                token_to_req,
                query_positions[:num_tokens],
                output[:num_tokens],
                gate,
                sequence_lengths.shape[0],
            )
            return output

        if block_union is not None:
            from .ops.qsa import qsa_sparse_m8_w8_attention

            assert query_positions is not None and sequence_lengths is not None
            u_blocks, u_mask, u_count = block_union
            if not qsa_sparse_m8_w8_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                u_blocks,
                u_mask,
                u_count,
                attn_metadata.block_table,
                query_positions[:num_tokens],
                sequence_lengths,
                output[:num_tokens],
                output_gate[:num_tokens] if output_gate is not None else None,
            ):
                raise RuntimeError(
                    "SM70 QSA block-union sparse attention rejected an admitted batch"
                )
            return output

        assert logical_indices is not None
        if getattr(layer, "qsa_dcp_sharded", False):
            if output_gate is None:
                raise RuntimeError("QSA DCP requires its output gate")
            self._forward_qsa_dcp(
                layer,
                query[:num_tokens],
                key_cache,
                value_cache,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                output[:num_tokens],
                output_gate[:num_tokens],
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
            )
            return output

        qsa_metadata: dict[str, torch.Tensor] = {}
        if query_positions is not None:
            qsa_metadata["query_positions"] = query_positions[:num_tokens]
        if sequence_lengths is not None:
            qsa_metadata["sequence_lengths"] = sequence_lengths
        if output_gate is not None:
            qsa_metadata["output_gate"] = output_gate[:num_tokens]
        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            output[:num_tokens],
            kv_cache_dtype=self.kv_cache_dtype,
            k_scale=layer._k_scale_float,
            v_scale=layer._v_scale_float,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            max_seq_len=(
                int(attn_metadata.max_seq_len)
                if attn_metadata.max_seq_len > 0
                else None
            ),
            **qsa_metadata,
        )
        return output

    def _forward_qsa_dcp(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        logical_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        k_scale_cache: torch.Tensor | None = None,
        v_scale_cache: torch.Tensor | None = None,
    ) -> None:
        from vllm.distributed import get_dcp_group

        from .ops.qsa import (
            _qsa_output_gate,
            qsa_dcp_sparse_paged_attention_sm70_grouped_page4,
            qsa_sparse_paged_attention,
        )
        from .ops.qsa_dcp import (
            qsa_dcp_local_selection_width,
            qsa_localize_dcp_indices,
        )

        local_indices_buffer = layer.dcp_local_indices_buffer
        partial_output_buffer = layer.dcp_partial_output_buffer
        partial_lse_buffer = layer.dcp_partial_lse_buffer
        if any(
            buffer is None
            for buffer in (
                local_indices_buffer,
                partial_output_buffer,
                partial_lse_buffer,
            )
        ):
            raise RuntimeError("QSA DCP target workspaces are not initialized")
        m_q = query.shape[0]
        local_idx_out = (
            local_indices_buffer[:m_q]
            if m_q <= local_indices_buffer.shape[0]
            else torch.empty(
                (m_q, logical_indices.shape[1]),
                dtype=torch.int32,
                device=logical_indices.device,
            )
        )
        local_indices = qsa_localize_dcp_indices(
            logical_indices,
            local_idx_out,
            dcp_world_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            interleave_size=layer.cp_kv_cache_interleave_size,
            local_block_size=key_cache.shape[1],
        )
        group = get_dcp_group()
        gathered_query = group.all_gather(query.contiguous(), dim=1)
        if (
            partial_output_buffer.dtype == torch.float32
            and m_q <= partial_output_buffer.shape[0]
        ):
            partial_output = partial_output_buffer[:m_q]
        elif m_q * 2 <= partial_output_buffer.shape[0]:
            partial_output = (
                partial_output_buffer.view(-1)
                .view(torch.float32)[
                    : m_q * gathered_query.shape[1] * gathered_query.shape[2]
                ]
                .view_as(gathered_query)
            )
        else:
            partial_output = torch.empty_like(gathered_query, dtype=torch.float32)
        partial_lse = (
            partial_lse_buffer[:m_q]
            if m_q <= partial_lse_buffer.shape[0]
            else torch.empty(
                (m_q, gathered_query.shape[1]),
                dtype=torch.float32,
                device=query.device,
            )
        )
        if partial_output.shape != gathered_query.shape:
            raise RuntimeError("QSA DCP partial output has wrong head geometry")
        # Only this prefix of the compacted columns can hold an owned token.
        local_width = qsa_dcp_local_selection_width(
            layer.indexer.token_topk,
            layer.indexer.compress_ratio,
            self.dcp_world_size,
            layer.cp_kv_cache_interleave_size,
            local_indices.shape[1],
        )
        # Prefill-sized batches use the grouped page4 route for their leading
        # multiple of eight rows; decode batches and the rest stay on Triton.
        grouped_rows = 0
        if layer._sm70_qsa_dcp_grouped_page4:
            grouped_rows = qsa_dcp_sparse_paged_attention_sm70_grouped_page4(
                gathered_query,
                key_cache,
                value_cache,
                local_indices,
                block_table,
                token_to_req,
                partial_output,
                partial_lse,
                self.kv_cache_dtype,
                layer._k_scale_float,
                layer._v_scale_float,
            )
        if grouped_rows < query.shape[0]:
            qsa_sparse_paged_attention(
                gathered_query[grouped_rows:],
                key_cache,
                value_cache,
                local_indices[grouped_rows:, :local_width],
                block_table,
                token_to_req[grouped_rows:],
                partial_output[grouped_rows:],
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=layer._k_scale_float,
                v_scale=layer._v_scale_float,
                lse=partial_lse[grouped_rows:],
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
            )
        merged = cast(
            torch.Tensor,
            self.dcp_combine(
                partial_output,
                partial_lse,
                group,
                is_lse_base_on_e=False,
            ),
        )
        # Round to the output dtype first, as DCP1's attention output is, then
        # apply the Triton gate DCP1's page4 route uses. This replaces a chain
        # of five elementwise kernels (12.2 us per decode layer on V100).
        output.copy_(merged)
        _qsa_output_gate(output, output_gate.view_as(output))


def _verify_e4m3_kv_requirements(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    cache_config: CacheConfig,
) -> None:
    """Admit calibrated E4M3 from kernel capabilities, independent of TP/MTP."""
    if cache_config.cache_dtype not in ("fp8", "fp8_e4m3"):
        return
    from .ops.qsa import qsa_e4m3_capability_reason

    if reason := qsa_e4m3_capability_reason(model_config.dtype):
        raise NotImplementedError(f"QSA E4M3 cache unavailable: {reason}")


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA index side branch."""

    supports_dcp = True
    # The paged indexer and sparse attention switch launch profiles after 32
    # query rows. Advertise the first row count in the wider profile so the
    # generic MRV2 warmup can compile it before serving traffic.
    kernel_warmup_prefill_token_counts = (33,)

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        dcp_local_indices_buffer: torch.Tensor | None = None,
        dcp_partial_output_buffer: torch.Tensor | None = None,
        dcp_partial_lse_buffer: torch.Tensor | None = None,
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("Qwen4Exp QSA requires FP16 or BF16")
        if cache_config.cache_dtype not in (
            "auto",
            "float16",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            "int8",
            "int8_per_token_head",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires FP16/BF16, E4M3, or INT8 main KV cache"
            )
        _verify_e4m3_kv_requirements(vllm_config, model_config, cache_config)
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size > 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support prefill context parallelism"
            )
        if parallel_config.decode_context_parallel_size not in (1, 2):
            raise NotImplementedError("Qwen4Exp QSA supports DCP1 or DCP2")
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True
        qkv_quant_config = quant_config
        if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
            qkv_quant_config = None

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=qkv_quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=_qsa_rope_cache_length(config, model_config),
            rope_parameters=config.rope_parameters,
        )
        _bound_scaled_rope_cache(self.rotary_emb, config, model_config)
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        self._text_only = text_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        qsa_block_size, _, self.qsa_dcp_sharded = qsa_dcp_block_geometry(
            vllm_config, self.layer_name
        )
        self._qsa_block_size = qsa_block_size
        self.qsa_dcp_sharded &= parallel_config.decode_context_parallel_size > 1
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
        self.dcp_local_indices_buffer = dcp_local_indices_buffer
        self.dcp_partial_output_buffer = dcp_partial_output_buffer
        self.dcp_partial_lse_buffer = dcp_partial_lse_buffer
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_config.cache_dtype
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3") and (
            cache_config.calculate_kv_scales
        ):
            raise ValueError(
                "QSA calibrated E4M3 forbids calculate_kv_scales; "
                "load an offline scale overlay instead"
            )
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        self.host_kv_enabled = vllm_config.kernel_config.qsa_host_kv_active
        self.host_kv_hot_tokens = vllm_config.kernel_config.qsa_host_kv_hot_tokens
        self.host_kv_staging_rows = vllm_config.kernel_config.qsa_host_kv_staging_rows
        # Verification batches (every concurrent request with its drafts)
        # stay on the graph-capturable decode reader.
        spec = vllm_config.speculative_config
        self.host_kv_decode_rows = vllm_config.scheduler_config.max_num_seqs * (
            1 + ((spec.num_speculative_tokens or 0) if spec is not None else 0)
        )
        self.host_kv_prefill_stage_tokens = (
            vllm_config.kernel_config.qsa_host_kv_prefill_stage_tokens
        )
        self.host_kv_prefill_stage_slots = (
            vllm_config.kernel_config.qsa_host_kv_prefill_stage_slots
        )
        self.host_kv_device_reference = (
            vllm_config.kernel_config.qsa_host_kv_device_reference
        )
        # Cache binding runs under the target worker's config, also for draft
        # layers. Retain each owner's policy from model construction.
        self.host_kv_is_draft = vllm_config.is_speculative_draft
        if self.host_kv_is_draft:
            self.host_kv_hot_tokens = (
                vllm_config.kernel_config.qsa_host_kv_draft_hot_tokens
                or self.host_kv_hot_tokens
            )
        self.host_kv_dtype = (
            vllm_config.kernel_config.qsa_host_kv_draft_dtype
            if self.host_kv_is_draft
            else vllm_config.kernel_config.qsa_host_kv_dtype
        )
        hot_dtype = vllm_config.kernel_config.qsa_host_kv_hot_dtype
        if hot_dtype == "auto":
            hot_dtype = self.host_kv_dtype
        if (
            not self.host_kv_is_draft
            and self.host_kv_enabled
            and hot_dtype in ("fp8_e4m3", "int8", "int8_per_token_head")
        ):
            host_is_int8 = self.host_kv_dtype in ("int8", "int8_per_token_head")
            hot_is_int8 = hot_dtype in ("int8", "int8_per_token_head")
            if self.host_kv_dtype == "float16" or host_is_int8 != hot_is_int8:
                raise ValueError(
                    f"Incompatible qsa_host_kv_hot_dtype={hot_dtype!r} for "
                    f"qsa_host_kv_dtype={self.host_kv_dtype!r}"
                )
        self.host_kv_hot_fp8 = not self.host_kv_is_draft and hot_dtype in (
            "fp8_e4m3",
            "int8",
            "int8_per_token_head",
        )
        self.host_kv_direct_device = vllm_config.kernel_config.sm70_qsa_device_history
        if self.kv_cache_dtype not in (
            "fp8",
            "fp8_e4m3",
            "int8",
            "int8_per_token_head",
        ) and (self.kv_cache_torch_dtype != model_config.dtype):
            raise NotImplementedError(
                "Qwen4Exp QSA main cache dtype must match the model dtype"
            )
        if self.host_kv_enabled:
            if self.host_kv_dtype == "fp8_e4m3":
                self.kv_cache_torch_dtype = torch.uint8
            elif self.host_kv_dtype in ("int8", "int8_per_token_head"):
                self.kv_cache_torch_dtype = torch.int8
            else:
                self.kv_cache_torch_dtype = torch.float16
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)
        self._qsa_kv_scales_finalized = self.kv_cache_dtype not in (
            "fp8",
            "fp8_e4m3",
        )
        if not self._qsa_kv_scales_finalized:
            # Keep checkpoint loading state separate from runtime scales.
            # Negative is deliberately invalid and the slots are deleted once
            # validation copies them into the runtime buffers.
            self.k_scale = nn.Parameter(torch.tensor(-1.0), requires_grad=False)
            self.v_scale = nn.Parameter(torch.tensor(-1.0), requires_grad=False)

        self.attn_backend = Qwen4ExpQSAFlashAttentionBackend
        self.impl = Qwen4ExpQSAFlashAttentionImpl(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            None,
            None,
            self.kv_cache_dtype,
            None,
            AttentionType.DECODER,
            None,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        self._dense_short_context = bool(
            vllm_config.kernel_config.qsa_dense_short_context
        )
        self._sm70_qsa_prep = bool(
            vllm_config.kernel_config.sm70_qsa_prep
            and not self.host_kv_enabled
            and getattr(self.rotary_emb, "is_neox_style", False)
            and self.head_dim == 256
            and self.num_kv_heads == 1
            and cache_config.cache_dtype in ("auto", "float16")
            and model_config.dtype == torch.float16
            and self.attn_output_gate
        )
        self._sm70_qsa_host_prep = bool(
            vllm_config.kernel_config.sm70_qsa_prep
            and self.host_kv_enabled
            and current_platform.is_device_capability(70)
            and getattr(self.rotary_emb, "is_neox_style", False)
            and self.head_dim == 256
            and self.num_kv_heads == 1
            and 1 <= self.num_heads <= 24
            and model_config.dtype == torch.float16
            and self.attn_output_gate
        )
        speculative = vllm_config.speculative_config
        # Bucketed graphs are only replayed for uniform decode batches, whose
        # requests each hold exactly this many query tokens.
        self._decode_query_len = 1 + (
            speculative.num_speculative_tokens if speculative is not None else 0
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._set_topk_indices_buffer(
            max_tokens=max_tokens,
            topk_indices_buffer=topk_indices_buffer,
        )
        from .ops import qsa as qsa_ops

        self._sm70_qsa_dcp_grouped_page4_reason = (
            qsa_ops.qsa_dcp_grouped_page4_config_reason(
                sharded=self.qsa_dcp_sharded,
                query_heads=(
                    self.num_heads * parallel_config.decode_context_parallel_size
                ),
                kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                dtype=model_config.dtype,
                kv_cache_dtype=self.kv_cache_dtype,
                selection_width=self.topk_indices_buffer.shape[1],
                max_rows=max_tokens,
            )
        )
        self._sm70_qsa_dcp_grouped_page4 = (
            self._sm70_qsa_dcp_grouped_page4_reason is None
        )
        qsa_ops.logger.info_once(
            "SM70 QSA DCP grouped page4 capability: %s; row alignment, "
            "batch size and tensor strides are checked at execution.",
            self._sm70_qsa_dcp_grouped_page4_reason or "available",
        )

        self._round_cost_selection = None
        if (
            vllm_config.kernel_config.sm70_round_cost_diagnostics
            and self.topk_indices_buffer.is_cuda
        ):
            from vllm.sm70_round_cost import attach_selection_recorder

            self._round_cost_selection = attach_selection_recorder(
                self.layer_name,
                self.indexer.output_width,
                self.topk_indices_buffer.device,
                self,
            )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self
        self._prealloc_gpu_page_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            self.host_kv_enabled
            and not self.host_kv_is_draft
            and not self.host_kv_device_reference
            and self.head_dim == 256
            and self.kv_cache_torch_dtype in (torch.uint8, torch.int8)
            and self.topk_indices_buffer.is_cuda
        ):
            from vllm._sm70_flashnext_prefill_ops import (
                has_sm70_flashnext_prefill_ops,
            )

            if has_sm70_flashnext_prefill_ops():
                dev = self.topk_indices_buffer.device
                dcp_sz = max(
                    1, int(vllm_config.parallel_config.decode_context_parallel_size)
                )
                pg_sz = max(1, int(vllm_config.cache_config.block_size) // dcp_sz)
                cap_pages = max(16, min(128, 16384 // pg_sz))
                self._prealloc_gpu_page_cache = (
                    torch.empty(
                        (cap_pages, 2, pg_sz, 1, self.head_dim),
                        dtype=self.kv_cache_torch_dtype,
                        device=dev,
                    ),
                    torch.empty(
                        (cap_pages * pg_sz, 2), dtype=torch.float32, device=dev
                    ),
                )
                init_width = self.indexer.output_width
                if getattr(self, "qsa_dcp_sharded", False):
                    from .ops.qsa_dcp import qsa_dcp_local_selection_width
                    from .ops.sm70_dcp2 import get_sm70_dcp2_runtime

                    init_width = qsa_dcp_local_selection_width(
                        self.indexer.token_topk,
                        self.indexer.compress_ratio,
                        self.impl.dcp_world_size,
                        self.cp_kv_cache_interleave_size,
                        init_width,
                    )
                    if self.impl.dcp_world_size == 2:
                        rt = get_sm70_dcp2_runtime(dev)
                        if rt is not None:
                            rt.preallocate_bulk(max_tokens)
                if hasattr(torch.ops.vllm_sm70_fn_prefill, "init_qsa_merge_workspace"):
                    torch.ops.vllm_sm70_fn_prefill.init_qsa_merge_workspace(
                        max_tokens, init_width, dev.index or 0
                    )

    def _set_topk_indices_buffer(
        self,
        *,
        max_tokens: int,
        topk_indices_buffer: torch.Tensor | None,
    ) -> None:
        if topk_indices_buffer is None:
            self.register_buffer(
                "topk_indices_buffer",
                torch.empty(
                    max_tokens,
                    self.indexer.output_width,
                    dtype=torch.int32,
                ),
                persistent=False,
            )
            return

        expected_width = self.indexer.output_width
        if (
            topk_indices_buffer.dtype != torch.int32
            or topk_indices_buffer.ndim != 2
            or topk_indices_buffer.shape[0] < max_tokens
            or topk_indices_buffer.shape[1] != expected_width
        ):
            raise ValueError(
                "QSA shared top-k buffer must have dtype int32 and shape "
                f"[{max_tokens} or more, {expected_width}], got "
                f"dtype={topk_indices_buffer.dtype}, "
                f"shape={tuple(topk_indices_buffer.shape)}"
            )
        self.topk_indices_buffer = topk_indices_buffer

    def adopt_default_kv_scales(self) -> None:
        """Use the module's own unit scales when the checkpoint has none.

        The calibrated overlay exists to keep FP8 E4M3 K/V inside range; a
        checkpoint that was never calibrated has no such overlay, so the layer
        keeps the 1.0 defaults set at construction instead of the -1.0 loading
        sentinel and is marked finalized so nothing re-validates it.
        """
        set_default_quant_scales(self, register_buffer=False)
        if hasattr(self, "k_scale"):
            del self.k_scale
        if hasattr(self, "v_scale"):
            del self.v_scale
        self._qsa_kv_scales_finalized = True

    def validate_loaded_kv_scales(self) -> None:
        if self.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            return
        if self._qsa_kv_scales_finalized:
            raise RuntimeError(
                f"QSA E4M3 scales already finalized for {self.layer_name}"
            )
        if not hasattr(self, "k_scale") or not hasattr(self, "v_scale"):
            raise RuntimeError(
                f"QSA E4M3 loading slots are unavailable for {self.layer_name}"
            )

        scales = {
            "K": float(self.k_scale.item()),
            "V": float(self.v_scale.item()),
        }
        invalid = [
            name
            for name, value in scales.items()
            if not math.isfinite(value) or value <= 0.0
        ]
        if invalid:
            raise ValueError(
                f"QSA E4M3 calibrated scales are required for {self.layer_name} "
                f"(invalid: {', '.join(invalid)}). Refusing to start."
            )
        self._k_scale.copy_(scales["K"])
        self._v_scale.copy_(scales["V"])
        self._k_scale_float = scales["K"]
        self._v_scale_float = scales["V"]
        del self.k_scale
        del self.v_scale
        self._qsa_kv_scales_finalized = True

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        if self.host_kv_enabled:
            from .ops.host_kv import HostQSAKV

            host_width = self.indexer.output_width
            if getattr(self, "qsa_dcp_sharded", False):
                from .ops.qsa_dcp import qsa_dcp_local_selection_width
                from .ops.sm70_dcp2 import get_sm70_dcp2_runtime

                host_width = qsa_dcp_local_selection_width(
                    self.indexer.token_topk,
                    self.indexer.compress_ratio,
                    self.impl.dcp_world_size,
                    self.cp_kv_cache_interleave_size,
                    host_width,
                )
                self._sm70_dcp2_runtime = (
                    get_sm70_dcp2_runtime(kv_cache.device)
                    if self.impl.dcp_world_size == 2
                    else None
                )
            else:
                self._sm70_dcp2_runtime = None

            prealloc_cache = getattr(self, "_prealloc_gpu_page_cache", None)
            if (
                prealloc_cache is not None
                and prealloc_cache[0].shape[2] != kv_cache.shape[2]
            ):
                prealloc_cache = None
            self._prealloc_gpu_page_cache = None
            self.host_kv = HostQSAKV(
                kv_cache.shape[0],
                kv_cache.shape[2],
                self.head_dim,
                kv_cache.device,
                hot_tokens=self.host_kv_hot_tokens,
                rows=self.host_kv_staging_rows,
                history=kv_cache,
                width=host_width,
                device_reference=self.host_kv_device_reference,
                direct_device=self.host_kv_direct_device,
                is_speculative_draft=self.host_kv_is_draft,
                resolve_rows=max(32, min(64, self.host_kv_decode_rows)),
                hot_fp8=self.host_kv_hot_fp8,
                gpu_page_cache=prealloc_cache,
            )
            if not self.host_kv_is_draft:
                _TARGET_HOST_KV.append(self.host_kv)
            if (
                not self.host_kv_device_reference
                and self.host_kv_prefill_stage_tokens > 0
            ):
                # Preallocate all shared prefill stage slots during startup so
                # slot 1 cannot fail lazily mid-prefill after warmup fragmentation
                # consumes headroom (#1679). Idempotent across layers (_STAGES is
                # keyed by (device.index, budget, slot)).
                for _slot in range(self.host_kv_prefill_stage_slots):
                    self.host_kv._stage_views(self.host_kv_prefill_stage_tokens, _slot)
            logger.info_once(
                "QSA encoded history initialized: storage=%s, dtype=%s, hot_tokens=%d; "
                "direct device M1..20/H6/D256=%s, fallback_reason=%s; "
                "other shapes use protected hot pages and FP16 miss staging.",
                "device_reference" if self.host_kv_device_reference else "host",
                self.host_kv_dtype,
                self.host_kv_hot_tokens,
                self.host_kv.device_history_workspace is not None,
                self.host_kv.device_history_reason,
            )

    def _windowed_rows(
        self,
        windows,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        workspace,
        lse=None,
    ) -> None:
        from .ops.device_kv_attention import PREFILL_ROWS
        from .ops.host_kv import merge_windows

        state = self.host_kv
        rows = query.shape[0]
        total_heads = query.shape[1]
        acc = torch.empty((rows, 6, 256), dtype=torch.float32, device=query.device)
        part = torch.empty_like(acc)
        acc_state = torch.empty((rows, 6, 2), dtype=torch.float32, device=query.device)
        part_state = torch.empty_like(acc_state)
        gate_rows = gate.view_as(query) if gate is not None else None
        for h0 in range(0, total_heads, 6):
            q_chunk = query[:, h0 : h0 + 6, :]
            out_chunk = output[:, h0 : h0 + 6, :]
            gate_chunk = gate_rows[:, h0 : h0 + 6, :] if gate_rows is not None else None
            lse_chunk = lse[:, h0 : h0 + 6] if lse is not None else None
            for number, plan in enumerate(windows):
                history, scales, staged_table = state.stage_history(
                    table,
                    lengths,
                    self.host_kv_prefill_stage_tokens,
                    plan,
                    use_gpu_cache=False,
                )
                first = number == 0
                if history.dtype in (torch.uint8, torch.int8):
                    torch.ops.vllm_sm70_qsa_device.run_rows_window(
                        q_chunk,
                        history,
                        scales,
                        indices,
                        staged_table,
                        requests,
                        positions,
                        lengths,
                        acc if first else part,
                        acc_state if first else part_state,
                        12,
                    )
                else:
                    torch.ops.vllm_sm70_qsa_device.run_tiled_window(
                        q_chunk,
                        history,
                        scales,
                        indices,
                        staged_table,
                        requests,
                        positions,
                        lengths,
                        *workspace,
                        acc if first else part,
                        acc_state if first else part_state,
                        PREFILL_ROWS,
                    )
                if not first:
                    last = number == len(windows) - 1
                    merge_windows(
                        acc,
                        acc_state,
                        part,
                        part_state,
                        out_chunk if last else None,
                        gate_chunk if last else None,
                        lse_chunk if last else None,
                    )

    @staticmethod
    def _dcp_local_positions_and_lengths(
        positions: torch.Tensor,
        lengths: torch.Tensor,
        dcp_world_size: int,
        dcp_rank: int,
        interleave: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cycle = dcp_world_size * interleave
        rank_off = dcp_rank * interleave
        len_clamped = lengths.clamp(min=0)
        local_lengths = (len_clamped // cycle) * interleave + (
            (len_clamped % cycle) - rank_off
        ).clamp(min=0, max=interleave)
        pos_plus_1 = (positions + 1).clamp(min=0)
        local_positions = (
            (pos_plus_1 // cycle) * interleave
            + ((pos_plus_1 % cycle) - rank_off).clamp(min=0, max=interleave)
            - 1
        )
        return local_positions.to(positions.dtype), local_lengths.to(lengths.dtype)

    def host_kv_forward(
        self,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        metadata=None,
    ) -> None:
        if getattr(self, "qsa_dcp_sharded", False):
            from vllm.distributed import get_dcp_group

            from .ops.qsa import _qsa_output_gate
            from .ops.qsa_dcp import qsa_localize_dcp_indices

            if gate is None:
                raise RuntimeError("Host QSA DCP requires its output gate")
            local_indices_buffer = self.dcp_local_indices_buffer
            partial_output_buffer = self.dcp_partial_output_buffer
            partial_lse_buffer = self.dcp_partial_lse_buffer
            if (
                local_indices_buffer is None
                or partial_output_buffer is None
                or partial_lse_buffer is None
            ):
                raise RuntimeError("Host QSA DCP workspaces are not initialized")
            dcp_world_size = self.impl.dcp_world_size
            dcp_rank = self.impl.dcp_rank
            if metadata is not None:
                metadata._qsa_global_seq_lens = lengths
            m_q = query.shape[0]
            local_idx_out = (
                local_indices_buffer[:m_q]
                if m_q <= local_indices_buffer.shape[0]
                else torch.empty(
                    (m_q, indices.shape[1]),
                    dtype=torch.int32,
                    device=indices.device,
                )
            )
            local_indices = qsa_localize_dcp_indices(
                indices,
                local_idx_out,
                dcp_world_size=dcp_world_size,
                dcp_rank=dcp_rank,
                interleave_size=self.cp_kv_cache_interleave_size,
                local_block_size=self.host_kv.page_size,
            )[:, : self.host_kv.width]
            dcp2_rt = getattr(self, "_sm70_dcp2_runtime", None)
            pre_gathered = getattr(self, "_dcp2_pre_gathered", None)
            self._dcp2_pre_gathered: (
                tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
            ) = None
            if (
                dcp2_rt is not None
                and dcp2_rt.enabled
                and dcp_world_size == 2
                and query.dtype == torch.float16
                and 0 < m_q <= 64
                and (
                    (pre_gathered is not None and query.shape[1] == 12)
                    or query.shape[1] == 6
                )
                and query.shape[2] == 256
                and query.stride(2) == 1
                and positions.dtype == torch.int64
                and lengths.dtype == torch.int32
                and 0 < lengths.shape[0] <= 128
            ):
                if pre_gathered is not None:
                    gathered_query, local_positions, local_lengths = pre_gathered
                else:
                    gathered_query, local_positions, local_lengths = dcp2_rt.q_prep(
                        query,
                        positions,
                        lengths,
                        self.cp_kv_cache_interleave_size,
                    )
                partial_output = (
                    partial_output_buffer[:m_q]
                    if partial_output_buffer.dtype == torch.float32
                    and m_q <= partial_output_buffer.shape[0]
                    else partial_output_buffer.view(-1)
                    .view(torch.float32)[: m_q * 12 * 256]
                    .view(m_q, 12, 256)
                    if m_q * 12 * 256 * 4
                    <= partial_output_buffer.numel()
                    * partial_output_buffer.element_size()
                    else torch.empty(
                        (m_q, 12, 256), dtype=torch.float32, device=query.device
                    )
                )
                state = self.host_kv
                ws = getattr(state, "device_history_workspace", None)
                if (
                    dcp2_rt.has_fused_merge_combine
                    and ws is not None
                    and getattr(state, "device_history_hot", False)
                    and getattr(state, "hot_fp8", False)
                    and not getattr(self, "_host_kv_write_deferred", False)
                    and not (
                        self.host_kv_prefill_stage_tokens
                        and m_q > max(state.resolve_rows, self.host_kv_decode_rows)
                    )
                    and m_q <= state.resolve_rows
                    and local_indices.shape[1] == state.width
                    and gathered_query.data_ptr() % 16 == 0
                    and gathered_query.stride(2) == 1
                    and gathered_query.stride(0) % 8 == 0
                    and gathered_query.stride(1) % 8 == 0
                    and local_indices.dtype == torch.int32
                    and local_indices.stride(1) == 1
                    and table.dtype == torch.int32
                    and table.stride(1) == 1
                    and requests.dtype == torch.int32
                    and requests.is_contiguous()
                    and local_positions.dtype == torch.int64
                    and local_positions.is_contiguous()
                    and local_lengths.dtype == torch.int32
                    and local_lengths.is_contiguous()
                ):
                    hot_tiles = (
                        3
                        if (m_q >= 16 and local_indices.shape[1] >= 1024)
                        else (2 if m_q >= 32 else 1)
                    )
                    splits = (local_indices.shape[1] + 64 * hot_tiles - 1) // (
                        64 * hot_tiles
                    )
                    partial_ws, state_ws = ws
                    if (
                        splits <= 64
                        and partial_ws.numel() >= m_q * 12 * splits * 256
                        and state_ws.numel() >= m_q * 12 * splits * 2
                    ):
                        resolved = state.resolve_hot(
                            local_indices,
                            table,
                            requests,
                            local_positions,
                            local_lengths,
                        )
                        torch.ops.vllm_sm70_qsa_device.run_hot_fp8_partial(
                            gathered_query,
                            state.history,
                            state.scales,
                            local_indices,
                            table,
                            requests,
                            local_positions,
                            local_lengths,
                            partial_output,
                            partial_ws,
                            state_ws,
                            state.hot_values,
                            resolved,
                            state.hot_scales,
                            hot_tiles,
                            getattr(state, "page_slots", None),
                            getattr(state, "tags", None),
                        )
                        dcp2_rt.merge_combine_gate(
                            partial_ws,
                            state_ws,
                            splits,
                            gate.view_as(output),
                            output,
                        )
                        state.device_history_reason = None
                        return
                partial_lse = (
                    partial_lse_buffer[:m_q]
                    if m_q <= partial_lse_buffer.shape[0]
                    else torch.empty(
                        (m_q, 12), dtype=torch.float32, device=query.device
                    )
                )
                self._host_kv_forward_local(
                    gathered_query,
                    local_indices,
                    table,
                    requests,
                    local_positions,
                    local_lengths,
                    partial_output,
                    None,
                    metadata=metadata,
                    lse=partial_lse,
                )
                dcp2_rt.combine_gate(
                    partial_output,
                    partial_lse,
                    gate.view_as(output),
                    output,
                )
                return
            if (
                dcp2_rt is not None
                and dcp2_rt.enabled
                and getattr(dcp2_rt, "bulk_enabled", False)
                and dcp_world_size == 2
                and query.dtype == torch.float16
                and m_q > 64
                and query.shape[1] == 6
                and query.shape[2] == 256
                and query.stride(2) == 1
                and positions.dtype == torch.int64
                and lengths.dtype == torch.int32
            ):
                gathered_query, local_positions, local_lengths = dcp2_rt.q_prep_any_m(
                    query,
                    positions,
                    lengths,
                    self.cp_kv_cache_interleave_size,
                )
                partial_output = (
                    partial_output_buffer[:m_q]
                    if m_q <= partial_output_buffer.shape[0]
                    else torch.empty(
                        (m_q, 12, 256),
                        dtype=partial_output_buffer.dtype,
                        device=query.device,
                    )
                )
                partial_lse = (
                    partial_lse_buffer[:m_q]
                    if m_q <= partial_lse_buffer.shape[0]
                    else torch.empty(
                        (m_q, 12), dtype=torch.float32, device=query.device
                    )
                )
                self._host_kv_forward_local(
                    gathered_query,
                    local_indices,
                    table,
                    requests,
                    local_positions,
                    local_lengths,
                    partial_output,
                    None,
                    metadata=metadata,
                    lse=partial_lse,
                )
                dcp2_rt.combine_gate_any_m(
                    partial_output,
                    partial_lse,
                    gate.view_as(output),
                    output,
                )
                return
            local_positions, local_lengths = self._dcp_local_positions_and_lengths(
                positions,
                lengths,
                dcp_world_size,
                dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            group = get_dcp_group()
            gathered_query = group.all_gather(query.contiguous(), dim=1)
            partial_output = (
                partial_output_buffer[:m_q]
                if partial_output_buffer.dtype == torch.float32
                and m_q <= partial_output_buffer.shape[0]
                else torch.empty(
                    (m_q, gathered_query.shape[1], gathered_query.shape[2]),
                    dtype=torch.float32,
                    device=query.device,
                )
            )
            partial_lse = (
                partial_lse_buffer[:m_q]
                if m_q <= partial_lse_buffer.shape[0]
                else torch.empty(
                    (m_q, gathered_query.shape[1]),
                    dtype=torch.float32,
                    device=query.device,
                )
            )
            self._host_kv_forward_local(
                gathered_query,
                local_indices,
                table,
                requests,
                local_positions,
                local_lengths,
                partial_output,
                None,
                metadata=metadata,
                lse=partial_lse,
            )
            merged = cast(
                torch.Tensor,
                cast(Any, self.impl).dcp_combine(
                    partial_output,
                    partial_lse,
                    group,
                    is_lse_base_on_e=False,
                ),
            )
            output.copy_(merged)
            _qsa_output_gate(output, gate.view_as(output))
            return
        self._host_kv_forward_local(
            query,
            indices,
            table,
            requests,
            positions,
            lengths,
            output,
            gate,
            metadata=metadata,
        )

    def _host_kv_forward_direct(
        self,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        *,
        lse=None,
    ) -> None:
        from .ops.host_kv_attention import host_qsa_attention

        state = self.host_kv
        if (
            state.device_history_workspace is not None
            and state.device_history_hot
            and indices.shape[1] == state.width
        ):
            # The native reader needs no staging: one resolve and one launch per
            # resolve_rows slice. Rows are independent, so slicing does not
            # change the arithmetic.
            step = state.resolve_rows
            for start in range(0, query.shape[0], step):
                stop = min(start + step, query.shape[0])
                host_qsa_attention(
                    query[start:stop],
                    state,
                    indices[start:stop],
                    table,
                    requests[start:stop],
                    positions[start:stop],
                    lengths,
                    output[start:stop],
                    gate[start:stop] if gate is not None else None,
                    lse=lse[start:stop] if lse is not None else None,
                )
            return
        # Preserve the default 32-row grouping and its arithmetic while
        # subdividing only the shared host-miss staging allocation.
        for base in range(0, query.shape[0], 32):
            end = min(base + 32, query.shape[0])
            for start in range(base, end, state.rows):
                stop = min(start + state.rows, end)
                host_qsa_attention(
                    query[start:stop],
                    state,
                    indices[start:stop],
                    table,
                    requests[start:stop],
                    positions[start:stop],
                    lengths,
                    output[start:stop],
                    gate[start:stop] if gate is not None else None,
                    launch_rows=end - base,
                    lse=lse[start:stop] if lse is not None else None,
                )

    def _host_kv_forward_staged(
        self,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        workspace,
        *,
        plans: dict,
        host_inputs,
        query_lens: list[int] | None,
        new_kv: tuple[torch.Tensor, ...] | None,
        write_deferred: bool = False,
        plan_tag=None,
        allow_prefetch: bool = True,
        lse=None,
    ) -> bool:
        from .ops.device_kv_attention import PREFILL_ROWS

        state = self.host_kv
        plan_key = (
            state.page_size,
            state.blocks,
            state.history.dtype,
            query_lens is not None,
            plan_tag,
        )
        if plan_key not in plans:
            plans[plan_key] = state.stage_plan(
                table,
                lengths,
                self.host_kv_prefill_stage_tokens,
                query_lens=query_lens,
                host_inputs=host_inputs,
            )
        plan = plans[plan_key]
        # Target layers reuse the configured stage buffers. The previous
        # layer staged this layer's prefix pages (written before this
        # step) on a side stream; only the rest is copied here, after
        # this step's writes.
        order = (
            _TARGET_HOST_KV.index(state)
            if not self.host_kv_is_draft and state in _TARGET_HOST_KV
            else -1
        )
        stage_slots = getattr(self, "host_kv_prefill_stage_slots", 2)
        slot = order % stage_slots if order >= 0 else 0
        staged_pages = 0
        pending = _PREFETCH["pending"].pop(id(state), None)
        if plan and pending is not None and pending[0] is plan:
            torch.cuda.current_stream().wait_event(pending[1])
            staged_pages = pending[2]
        # Pages holding only this step's tokens are written into the stage
        # buffer directly (write_staged) instead of being copied back from
        # the host they were just written to.
        upto = None
        if plan and new_kv is not None:
            if len(plan) >= 7 and plan[6] is not None:
                upto = int(plan[6])
            elif len(plan[4]) == 1 and not getattr(self, "qsa_dcp_sharded", False):
                old_tokens = max(0, plan[4][0] - query.shape[0])
                upto = -(-old_tokens // state.page_size)
        staged = (
            state.stage_history(
                table,
                lengths,
                self.host_kv_prefill_stage_tokens,
                plan,
                slot=slot,
                staged_pages=staged_pages,
                upto=upto,
            )
            if plan
            else None
        )
        if staged is not None:
            history, scales, staged_table = staged
            if upto is not None and new_kv is not None:
                new_key, new_value, new_slots = new_kv
                state.write_staged(new_key, new_value, new_slots, plan, history, scales)
                persist_from = (
                    int(plan[5]) if (len(plan) >= 6 and plan[5] is not None) else 0
                )
                if write_deferred:
                    if _PREFETCH["d2h_stream"] is None:
                        _PREFETCH["d2h_stream"] = torch.cuda.Stream()
                    state.cache_and_persist_staged_pages(
                        plan,
                        history,
                        scales,
                        persist_from,
                        _PREFETCH["d2h_stream"],
                    )
                elif not torch.cuda.is_current_stream_capturing():
                    state.cache_staged_pages_only(
                        plan,
                        history,
                        scales,
                        persist_from,
                    )
            elif write_deferred and new_kv is not None:
                state.write(*new_kv)
            if state.device_history_hot:
                state.warm_hot_staged(table, staged_table, history, scales, lengths)
            gate_rows = gate.view_as(query) if gate is not None else None
            if history.dtype in (torch.uint8, torch.int8):
                from vllm._sm70_flashnext_prefill_ops import (
                    has_sm70_flashnext_prefill_ops,
                )

                if (
                    query.shape[1] == 12
                    and has_sm70_flashnext_prefill_ops()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    torch.ops.vllm_sm70_fn_prefill.run_rows_h12(
                        query,
                        history,
                        scales,
                        indices,
                        staged_table,
                        requests,
                        positions,
                        lengths,
                        output,
                        gate_rows,
                        lse,
                    )
                else:
                    # One CTA per row over all its keys (tensor-core QK/PV,
                    # 2 CTAs per SM): no partial workspace, no merge pass.
                    torch.ops.vllm_sm70_qsa_device.run_rows(
                        query,
                        history,
                        scales,
                        indices,
                        staged_table,
                        requests,
                        positions,
                        lengths,
                        output,
                        gate_rows,
                        12,
                        lse,
                    )
            else:
                torch.ops.vllm_sm70_qsa_device.run_tiled(
                    query,
                    history,
                    scales,
                    indices,
                    staged_table,
                    requests,
                    positions,
                    lengths,
                    output,
                    gate_rows,
                    *workspace,
                    PREFILL_ROWS,
                    1,
                    lse,
                )
            if allow_prefetch and order >= 0:
                _prefetch_next_prefix(
                    order,
                    plan,
                    query.shape[0],
                    self.host_kv_prefill_stage_tokens,
                    stage_slots,
                )
            if _QSA_DUMP_DIR and order in (0, 5, 11):
                _dump_prefill_inputs(
                    order,
                    query,
                    history,
                    scales,
                    indices,
                    staged_table,
                    requests,
                    positions,
                    lengths,
                    output,
                    gate,
                )
            logger.info_once(
                "QSA prefill reads host history staged on device (draft=%s).",
                self.host_kv_is_draft,
            )
            return True
        if write_deferred and new_kv is not None:
            # No single stage called write_staged for the new rows. Persist
            # them before any window or direct reader reads physical pages.
            state.write(*new_kv)
            state.clear_gpu_page_cache()
        if plan is None and query.shape[0] > 0:
            # Longer than the stage buffer: stage it window by window and
            # merge the windows' softmax states instead of falling back to
            # per-row host reads.
            window_key = plan_key + ("windows",)
            if window_key not in plans:
                plans[window_key] = state.stage_window_plans(
                    table,
                    lengths,
                    self.host_kv_prefill_stage_tokens,
                    host_inputs=host_inputs,
                )
            windows = plans[window_key]
            if windows:
                self._windowed_rows(
                    windows,
                    query,
                    indices,
                    table,
                    requests,
                    positions,
                    lengths,
                    output,
                    gate,
                    workspace,
                    lse=lse,
                )
                logger.info_once(
                    "QSA prefill stages host history in %d windows.",
                    len(windows),
                )
                return True
        return False

    def _host_kv_forward_local(
        self,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        metadata=None,
        lse=None,
    ) -> None:
        state = self.host_kv
        new_kv = getattr(self, "_host_kv_new", None)
        self._host_kv_new: tuple[torch.Tensor, ...] | None = None
        write_deferred = bool(getattr(self, "_host_kv_write_deferred", False))
        self._host_kv_write_deferred = False
        row_threshold = max(state.resolve_rows, self.host_kv_decode_rows)
        workspace = None
        if (
            self.host_kv_prefill_stage_tokens
            and query.shape[0] > row_threshold
            and query.shape[1] > 0
            and query.shape[1] % 6 == 0
            and query.shape[2] == 256
            and indices.shape[1] <= state.width
        ):
            from .ops.device_kv_attention import prefill_history_workspace

            workspace = prefill_history_workspace(state)
        if workspace is None and write_deferred and new_kv is not None:
            state.write(*new_kv)

        if workspace is not None:
            # Prefill: one DMA of the whole history per layer, then device
            # reads, instead of re-reading host history for every query row.
            # Every layer of a step shares the block table: plan the copies
            # (one host sync) once per step and geometry.
            plans = getattr(metadata, "_qsa_stage_plans", None)
            if plans is None:
                plans = {}
                if metadata is not None:
                    metadata._qsa_stage_plans = plans
            qsl_cpu = getattr(metadata, "_qsa_query_start_loc_cpu", None)
            qsl_list: list[int] | None = None
            global_query_lens: list[int] | None = None
            if (
                qsl_cpu is not None
                and not torch.cuda.is_current_stream_capturing()
                and not qsl_cpu.is_cuda
                and qsl_cpu.numel() >= table.shape[0] + 1
            ):
                candidate = [int(v) for v in qsl_cpu[: table.shape[0] + 1].tolist()]
                if candidate[0] == 0 and candidate[-1] == query.shape[0]:
                    qsl_list = candidate
                    global_query_lens = [
                        candidate[i + 1] - candidate[i] for i in range(table.shape[0])
                    ]
            host_key = (
                "_host_inputs",
                table.data_ptr(),
                table.shape,
                lengths.data_ptr(),
                lengths.shape,
            )
            if host_key not in plans:
                bt_np = getattr(metadata, "_qsa_block_table_np", None)
                g_sl_cpu = getattr(metadata, "_qsa_global_seq_lens_cpu", None)
                loc_sl_cpu = getattr(metadata, "_qsa_dcp_local_seq_lens_cpu", None)
                dcp_sharded = bool(getattr(self, "qsa_dcp_sharded", False))
                sl_cpu = loc_sl_cpu if dcp_sharded else g_sl_cpu
                if (
                    bt_np is not None
                    and sl_cpu is not None
                    and not sl_cpu.is_cuda
                    and bt_np.shape[0] == table.shape[0]
                    and sl_cpu.numel() >= lengths.shape[0]
                    and (
                        not dcp_sharded
                        or (g_sl_cpu is not None and not g_sl_cpu.is_cuda)
                    )
                ):
                    plans[host_key] = (
                        bt_np[:, : table.shape[1]],
                        [int(n) for n in sl_cpu[: lengths.shape[0]].tolist()],
                    )
                    if dcp_sharded and g_sl_cpu is not None:
                        plans["_global_seq_lens_host"] = [
                            int(n) for n in g_sl_cpu[: lengths.shape[0]].tolist()
                        ]
                else:
                    global_sl = getattr(metadata, "_qsa_global_seq_lens", None)
                    global_sl_cpu = (
                        global_sl.to("cpu", non_blocking=True)
                        if isinstance(global_sl, torch.Tensor) and dcp_sharded
                        else None
                    )
                    synced = state.sync_stage_inputs(table, lengths)
                    plans[host_key] = synced
                    if global_sl_cpu is not None:
                        plans["_global_seq_lens_host"] = [
                            int(n) for n in global_sl_cpu.tolist()
                        ]
            host_inputs = plans[host_key]
            query_lens: list[int] | None = None
            if global_query_lens is not None:
                if not getattr(self, "qsa_dcp_sharded", False):
                    query_lens = global_query_lens
                else:
                    global_sl_host = plans.get("_global_seq_lens_host")
                    local_sl_host = host_inputs[1]
                    if (
                        global_sl_host is not None
                        and len(global_sl_host) == len(global_query_lens)
                        and len(local_sl_host) == len(global_query_lens)
                    ):
                        interleave = self.cp_kv_cache_interleave_size
                        cycle = self.impl.dcp_world_size * interleave
                        rank_off = self.impl.dcp_rank * interleave
                        query_lens = []
                        for g_tot, g_q, loc_tot in zip(
                            global_sl_host, global_query_lens, local_sl_host
                        ):
                            g_old = max(0, g_tot - max(0, g_q))
                            rem = g_old % cycle
                            extra = min(max(rem - rank_off, 0), interleave)
                            loc_old = (g_old // cycle) * interleave + extra
                            query_lens.append(max(0, loc_tot - loc_old))
            segments = (
                _host_kv_request_segments(qsl_list, row_threshold)
                if qsl_list is not None and table.shape[0] >= 2
                else None
            )
            if (
                segments is not None
                and any(req is None for _, _, req in segments)
                and any(req is not None for _, _, req in segments)
            ):
                # Mixed decode + prefill batch: keep short (decode/MTP) rows on
                # the hot-cache reader and stage only the long prefill request's
                # history so a long decoding neighbor is never re-staged across
                # PCIe on every prefill chunk.
                long_count = sum(1 for _, _, req in segments if req is not None)
                for start, end, req in segments:
                    q_seg = query[start:end]
                    idx_seg = indices[start:end]
                    pos_seg = positions[start:end]
                    out_seg = output[start:end]
                    gate_seg = gate[start:end] if gate is not None else None
                    lse_seg = lse[start:end] if lse is not None else None
                    seg_new_kv = (
                        (
                            new_kv[0][start:end],
                            new_kv[1][start:end],
                            new_kv[2][start:end],
                        )
                        if new_kv is not None
                        else None
                    )
                    if req is None:
                        if write_deferred and seg_new_kv is not None:
                            state.write(*seg_new_kv)
                        Qwen4ExpQSAAttention._host_kv_forward_direct(
                            self,
                            q_seg,
                            idx_seg,
                            table,
                            requests[start:end],
                            pos_seg,
                            lengths,
                            out_seg,
                            gate_seg,
                            lse=lse_seg,
                        )
                        continue
                    req_table = table[req : req + 1]
                    req_lengths = lengths[req : req + 1]
                    req_ids = torch.zeros_like(requests[start:end])
                    req_host_inputs = (
                        host_inputs[0][req : req + 1],
                        [host_inputs[1][req]],
                    )
                    req_query_lens = (
                        [query_lens[req]] if query_lens is not None else None
                    )
                    if not Qwen4ExpQSAAttention._host_kv_forward_staged(
                        self,
                        q_seg,
                        idx_seg,
                        req_table,
                        req_ids,
                        pos_seg,
                        req_lengths,
                        out_seg,
                        gate_seg,
                        workspace,
                        plans=plans,
                        host_inputs=req_host_inputs,
                        query_lens=req_query_lens,
                        new_kv=seg_new_kv,
                        write_deferred=write_deferred,
                        plan_tag=("req", req),
                        allow_prefetch=long_count == 1,
                        lse=lse_seg,
                    ):
                        Qwen4ExpQSAAttention._host_kv_forward_direct(
                            self,
                            q_seg,
                            idx_seg,
                            req_table,
                            req_ids,
                            pos_seg,
                            req_lengths,
                            out_seg,
                            gate_seg,
                            lse=lse_seg,
                        )
                logger.info_once(
                    "QSA host KV split mixed prefill+decode batch by request."
                )
                return
            if Qwen4ExpQSAAttention._host_kv_forward_staged(
                self,
                query,
                indices,
                table,
                requests,
                positions,
                lengths,
                output,
                gate,
                workspace,
                plans=plans,
                host_inputs=host_inputs,
                query_lens=query_lens,
                new_kv=new_kv,
                write_deferred=write_deferred,
                plan_tag=None,
                allow_prefetch=True,
                lse=lse,
            ):
                return
        Qwen4ExpQSAAttention._host_kv_forward_direct(
            self,
            query,
            indices,
            table,
            requests,
            positions,
            lengths,
            output,
            gate,
            lse=lse,
        )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        block_size, _, dcp_sharded = qsa_dcp_block_geometry(
            vllm_config, self.layer_name
        )
        return FullAttentionSpec(
            block_size=block_size,
            host_backed=self.host_kv_enabled,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=(
                KVQuantMode.NONE
                if self.host_kv_enabled
                else get_kv_quant_mode(self.kv_cache_dtype)
            ),
            dcp_sharded=dcp_sharded,
        )

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split, normalize, and rotate Q/K using this tree's Qwen3 API."""
        q_gate, key, value = qkv.split(
            [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
        )
        token_shape = q_gate.shape[:-1]
        q_gate = q_gate.view(*token_shape, self.num_heads, 2 * self.head_dim)
        query, gate = torch.chunk(q_gate, 2, dim=-1)
        query = self.q_norm(query).reshape(*token_shape, self.q_size)
        key = self.k_norm(
            key.view(*token_shape, self.num_kv_heads, self.head_dim)
        ).reshape(*token_shape, self.kv_size)
        query, key = self.rotary_emb(positions, query, key)
        return query, key, value, gate.reshape(*token_shape, self.q_size)

    def _use_dense_short_context(
        self,
        num_tokens: int,
        side_metadata: QSAForwardMetadata,
        main_metadata: FlashAttentionMetadata | None = None,
    ) -> bool:
        """True when every query attends densely within the indexer budget."""
        if not self._dense_short_context or self.indexer.skip_topk:
            return False
        if self.host_kv_enabled or getattr(self, "qsa_dcp_sharded", False):
            return False
        descriptor = get_forward_context().batch_descriptor
        bucket = getattr(descriptor, "attention_context_bucket", None)
        max_query_len = self._decode_query_len
        if bucket is None or bucket > self.indexer.token_topk:
            if (
                not torch.cuda.is_current_stream_capturing()
                and main_metadata is not None
                and 0 < main_metadata.max_seq_len <= self.indexer.token_topk
                and num_tokens > 0
            ):
                max_query_len = num_tokens
            else:
                logger.info_once(
                    "QSA dense short-context skipped: tokens=%d bucket=%s budget=%d",
                    num_tokens,
                    bucket,
                    self.indexer.token_topk,
                )
                return False
        from .ops.qsa_dense import qsa_dense_supported

        supported = qsa_dense_supported(
            max_query_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.kv_cache.dtype,
            side_metadata.seq_lens.shape[0],
        )
        logger.info_once(
            "QSA dense short-context %s: tokens=%d requests=%d bucket=%s",
            "enabled" if supported else "unsupported",
            num_tokens,
            side_metadata.seq_lens.shape[0],
            bucket,
        )
        return supported

    def _use_dense_short_prefill(
        self,
        num_tokens: int,
        main_metadata: FlashAttentionMetadata,
    ) -> bool:
        """Dense causal Flash-V100 prefill when every sequence fits within topk."""
        return bool(
            current_platform.is_device_capability(70)
            and not self.indexer.skip_topk
            and not self.host_kv_enabled
            and not getattr(self, "qsa_dcp_sharded", False)
            and not torch.cuda.is_current_stream_capturing()
            and num_tokens >= 1
            and main_metadata.max_seq_len > 0
            and main_metadata.max_seq_len <= self.indexer.token_topk
            and self.kv_cache_dtype in ("auto", "float16")
            and self.kv_cache.dtype == torch.float16
            and self.head_dim == 256
        )

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        if not self._qsa_kv_scales_finalized:
            raise RuntimeError(
                f"QSA E4M3 scales were not finalized for {self.layer_name}"
            )
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        from vllm.diagnostics import diagnostic_channel

        if diagnostic_channel("qsa_calibration").policy.directory:
            from .ops.qsa_kv_calibration import observe_qsa_kv

            observe_qsa_kv(
                self.indexer.layer_id,
                key[:num_tokens],
                value[:num_tokens],
            )
        dense_decode = self._use_dense_short_context(
            num_tokens, side_metadata, main_metadata=main_metadata
        )
        dense_prefill = (not dense_decode) and self._use_dense_short_prefill(
            num_tokens, main_metadata
        )
        dense = dense_decode or dense_prefill
        fused_dense_prep_done = False
        block_union: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        selected: torch.Tensor | None = None
        if (
            dense_decode
            and not self.host_kv_enabled
            and query.dim() == 2
            and not self.indexer.skip_topk
            and self.indexer.use_fused_pre_indexer
            and hidden_states.shape[-1]
            == (self.indexer.index_n_heads + self.indexer.index_kv_heads)
            * self.indexer.index_head_dim
        ):
            idx_meta = self.indexer._metadata()
            if idx_meta is not None:
                from .ops.qsa_dense import (
                    qsa_dense_pre_indexer_and_prep,
                    qsa_dense_pre_indexer_and_prep_supported,
                )

                raw_meta, comp_meta = idx_meta
                idx_k = hidden_states[
                    :num_tokens,
                    self.indexer.index_n_heads * self.indexer.index_head_dim :,
                ]
                if (
                    raw_meta.num_actual_tokens == num_tokens
                    and qsa_dense_pre_indexer_and_prep_supported(
                        num_tokens,
                        self.num_heads,
                        self.head_dim,
                        self.indexer.index_head_dim,
                        query[:num_tokens],
                        idx_k,
                        self.rotary_emb.cos_sin_cache,
                        self.indexer.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.indexer.k_layernorm.weight,
                        comp_meta.k_work_metadata,
                    )
                ):
                    key_cache, value_cache = self.kv_cache.unbind(1)
                    prepared = query.new_empty(
                        (num_tokens, self.num_heads, self.head_dim)
                    )
                    raw_state_cache = self.indexer.raw_key_cache
                    qsa_dense_pre_indexer_and_prep(
                        query[:num_tokens],
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        prepared,
                        key_cache,
                        value_cache,
                        main_metadata.slot_mapping[:num_tokens],
                        idx_k,
                        positions[..., :num_tokens],
                        self.indexer.rotary_emb.cos_sin_cache,
                        self.indexer.k_layernorm.weight,
                        self.indexer.q_layernorm.variance_epsilon,
                        raw_state_cache.kv_cache,
                        raw_meta.slot_mapping,
                        raw_meta.block_table,
                        raw_meta.query_start_loc,
                        raw_meta.logical_positions,
                        self.indexer.compressed_key_cache.kv_cache,
                        comp_meta.slot_mapping,
                        comp_meta.k_work_metadata,
                        compress_ratio=self.indexer.compress_ratio,
                        mrope_section=getattr(
                            self.indexer.rotary_emb, "mrope_section", None
                        ),
                        rope_pos_offset=(
                            raw_state_cache.rope_position_offset
                            if raw_state_cache.rope_position_cache is not None
                            else None
                        ),
                    )
                    selected = self.topk_indices_buffer[:num_tokens]
                    query = key = value = prepared
                    fused_dense_prep_done = True
        elif (
            not dense
            and not self.host_kv_enabled
            and query.dim() == 2
            and not self.indexer.skip_topk
            and self.indexer.use_fused_pre_indexer
            and self.kv_cache_dtype in ("auto", "float16")
            and self.kv_cache.dtype == torch.float16
            and hidden_states.shape[-1]
            == (self.indexer.index_n_heads + self.indexer.index_kv_heads)
            * self.indexer.index_head_dim
        ):
            idx_meta = self.indexer._metadata()
            if idx_meta is not None:
                from .ops.qsa_shared_key import (
                    pre_indexer_and_prep,
                    pre_indexer_and_prep_supported,
                )

                raw_meta, comp_meta = idx_meta
                idx_q_width = self.indexer.index_n_heads * self.indexer.index_head_dim
                idx_q_in = hidden_states[:num_tokens, :idx_q_width]
                idx_k_in = hidden_states[:num_tokens, idx_q_width:]
                key_cache, value_cache = self.kv_cache.unbind(1)
                raw_state_cache = self.indexer.raw_key_cache
                comp_key_cache = self.indexer.compressed_key_cache.kv_cache
                pos_slice = positions[..., :num_tokens]
                main_slots = main_metadata.slot_mapping[:num_tokens]
                if (
                    raw_meta.num_actual_tokens == num_tokens
                    and pre_indexer_and_prep_supported(
                        num_tokens,
                        self.num_heads,
                        self.head_dim,
                        self.indexer.index_n_heads,
                        self.indexer.index_head_dim,
                        query[:num_tokens],
                        idx_q_in,
                        idx_k_in,
                        self.rotary_emb.cos_sin_cache,
                        self.indexer.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.indexer.q_layernorm.weight,
                        self.indexer.k_layernorm.weight,
                        key_cache,
                        value_cache,
                        raw_state_cache.kv_cache,
                        comp_key_cache,
                        pos_slice,
                        main_slots,
                        comp_meta.k_work_metadata,
                    )
                ):
                    prepared = query.new_empty(
                        (num_tokens, self.num_heads, self.head_dim)
                    )
                    idx_q_out = idx_q_in.new_empty(
                        (
                            num_tokens,
                            self.indexer.index_n_heads,
                            self.indexer.index_head_dim,
                        )
                    )
                    pre_indexer_and_prep(
                        query[:num_tokens],
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        prepared,
                        key_cache,
                        value_cache,
                        main_slots,
                        idx_q_in,
                        idx_k_in,
                        pos_slice,
                        self.indexer.rotary_emb.cos_sin_cache,
                        self.indexer.q_layernorm.weight,
                        self.indexer.k_layernorm.weight,
                        self.indexer.q_layernorm.variance_epsilon,
                        idx_q_out,
                        raw_state_cache.kv_cache,
                        raw_meta.slot_mapping,
                        raw_meta.block_table,
                        raw_meta.query_start_loc,
                        raw_meta.logical_positions,
                        comp_key_cache,
                        comp_meta.slot_mapping,
                        comp_meta.k_work_metadata,
                        compress_ratio=self.indexer.compress_ratio,
                        mrope_section=getattr(
                            self.indexer.rotary_emb, "mrope_section", None
                        ),
                        rope_pos_offset=(
                            raw_state_cache.rope_position_offset
                            if raw_state_cache.rope_position_cache is not None
                            else None
                        ),
                        skip_idx_q=False,
                    )
                    query = key = value = prepared
                    fused_dense_prep_done = True

                    allow_direct_union = False
                    nreq = int(main_metadata.block_table.shape[0])
                    max_q_len = int(getattr(main_metadata, "max_query_len", 0))
                    uniform_verify_batch = (nreq == 1 and 1 <= num_tokens <= 8) or (
                        2 <= nreq <= 8
                        and 2 <= max_q_len <= 8
                        and num_tokens == max_q_len * nreq
                    )
                    if (
                        not self.host_kv_is_draft
                        and not getattr(self, "qsa_dcp_sharded", False)
                        and self.num_kv_heads == 1
                        and uniform_verify_batch
                        and side_metadata.seq_lens.shape[0] == nreq
                        and self.indexer.compress_ratio == 4
                        and self.indexer.token_topk == 2048
                        and self._round_cost_selection is None
                        and not _sm70_qwen_layer_dump_requested(self.indexer.layer_id)
                        and output[:num_tokens].shape == prepared.shape
                        and output.dtype == torch.float16
                        and output.stride(-1) == 1
                        and (
                            output_gate is None
                            or (
                                output_gate.dtype == torch.float16
                                and output_gate.stride(-1) == 1
                            )
                        )
                    ):
                        from .ops.qsa import sm70_qsa_sparse_m8_supported

                        kc_u = canonicalize_singleton_dim_strides(key_cache)
                        vc_u = canonicalize_singleton_dim_strides(value_cache)
                        allow_direct_union = sm70_qsa_sparse_m8_supported(
                            prepared,
                            kc_u,
                            vc_u,
                            main_metadata.block_table,
                            side_metadata.logical_positions[:num_tokens],
                            side_metadata.seq_lens,
                        )
                    selected, block_union = self.indexer.select_from_prepared_q(
                        idx_q_out,
                        self.topk_indices_buffer[:num_tokens],
                        allow_direct_union=allow_direct_union,
                    )
        if not fused_dense_prep_done:
            selected = self.indexer(
                hidden_states,
                positions,
                self.topk_indices_buffer[:num_tokens],
                select=not dense,
            )
        if block_union is None:
            assert selected is not None
            if selected.shape != (
                num_tokens,
                self.indexer.output_width,
            ):
                raise RuntimeError("QSA indexer returned an invalid selection shape")
            selected = _sm70_dump_qwen_layer_tensor(
                "qsa_selected_indices",
                self.indexer.layer_id,
                "qsa",
                selected,
            )
            recorder = self._round_cost_selection
            if recorder is not None and not dense:
                recorder.capture(
                    selected,
                    side_metadata.token_to_req[:num_tokens],
                    side_metadata.logical_positions[:num_tokens],
                )
        else:
            recorder = self._round_cost_selection
        impl = cast(Qwen4ExpQSAFlashAttentionImpl, self.impl)
        if self.host_kv_enabled:
            self._dcp2_pre_gathered = None
            if query.dim() == 2:
                raw_qkv = query[:num_tokens]
                prepared_k = raw_qkv.new_empty((num_tokens, 1, self.head_dim))
                text_positions = positions[0] if positions.dim() == 2 else positions
                pos_slice = text_positions[:num_tokens]
                if not pos_slice.is_contiguous():
                    pos_slice = pos_slice.contiguous()
                slot_slice = main_metadata.slot_mapping[:num_tokens]
                if not slot_slice.is_contiguous():
                    slot_slice = slot_slice.contiguous()
                state = self.host_kv
                dcp2_rt = getattr(self, "_sm70_dcp2_runtime", None)
                use_fused_prep_dcp2 = (
                    num_tokens > 0
                    and num_tokens <= 64
                    and getattr(self, "qsa_dcp_sharded", False)
                    and dcp2_rt is not None
                    and dcp2_rt.enabled
                    and dcp2_rt.has_fused_prep_write
                    and impl.dcp_world_size == 2
                    and self.num_heads == 6
                    and self.head_dim == 256
                    and raw_qkv.dtype == torch.float16
                    and output_gate is not None
                    and side_metadata.logical_positions.dtype == torch.int64
                    and side_metadata.seq_lens.dtype == torch.int32
                    and 0 < side_metadata.seq_lens.shape[0] <= 128
                )
                if use_fused_prep_dcp2 and dcp2_rt is not None:
                    state.sync_pending_d2h()
                    gq, lp, ll = dcp2_rt.prep_write_q(
                        raw_qkv,
                        pos_slice,
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        prepared_k,
                        slot_slice,
                        state,
                        side_metadata.logical_positions[:num_tokens],
                        side_metadata.seq_lens,
                        self.cp_kv_cache_interleave_size,
                    )
                    self._dcp2_pre_gathered = (gq, lp, ll)
                    prepared_q = gq
                else:
                    prepared_q = raw_qkv.new_empty(
                        (num_tokens, self.num_heads, self.head_dim)
                    )
                    if num_tokens > 0:
                        state.sync_pending_d2h()
                        # Native prep_write enforces M <= 64 per launch; chunk
                        # larger compiled decode/capture batches (e.g. 72..256)
                        # into 64-row slices with zero overhead for M <= 64.
                        for prep_start in range(0, num_tokens, 64):
                            prep_end = min(prep_start + 64, num_tokens)
                            torch.ops.vllm_sm70_qsa_device.prep_write(
                                raw_qkv[prep_start:prep_end],
                                pos_slice[prep_start:prep_end],
                                self.rotary_emb.cos_sin_cache,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                self.q_norm.variance_epsilon,
                                prepared_q[prep_start:prep_end],
                                prepared_k[prep_start:prep_end],
                                slot_slice[prep_start:prep_end],
                                state.history,
                                state.scales,
                                state.tags,
                                state.page_slots,
                                state.hot_values,
                                state.hot_scales if state.hot_fp8 else None,
                                state.epoch,
                            )
                prepared_v = raw_qkv[
                    :,
                    self.q_size * 2 + self.kv_size : self.q_size * 2 + 2 * self.kv_size,
                ].unsqueeze(1)
                self._host_kv_new = (prepared_k, prepared_v, slot_slice)
                query = prepared_q
                key = prepared_k
                value = prepared_v
            else:
                state = self.host_kv
                can_defer_host_write = bool(
                    not self.host_kv_is_draft
                    and state._gpu_cache_cap > 0
                    and self.host_kv_prefill_stage_tokens > 0
                    and not dense
                    and num_tokens > max(state.resolve_rows, self.host_kv_decode_rows)
                    and not torch.cuda.is_current_stream_capturing()
                )
                if can_defer_host_write:
                    self._host_kv_new = (
                        key[:num_tokens],
                        value[:num_tokens],
                        main_metadata.slot_mapping[:num_tokens],
                    )
                    self._host_kv_write_deferred = True
                else:
                    state.write(
                        key[:num_tokens],
                        value[:num_tokens],
                        main_metadata.slot_mapping[:num_tokens],
                    )
                    self._host_kv_new = (
                        key[:num_tokens],
                        value[:num_tokens],
                        main_metadata.slot_mapping[:num_tokens],
                    )
                    self._host_kv_write_deferred = False
        elif not fused_dense_prep_done and query.dim() == 2:
            # SM70 prep: raw qkv rows -> normalized/rotated query + cache write.
            key_cache, value_cache = self.kv_cache.unbind(1)
            prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
            text_positions = positions[0] if positions.dim() == 2 else positions
            torch.ops._C.qsa_prep_sm70_out(
                query[:num_tokens],
                text_positions[:num_tokens].to(torch.int64),
                self.rotary_emb.cos_sin_cache,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.variance_epsilon,
                prepared,
                key_cache,
                value_cache,
                main_metadata.slot_mapping[:num_tokens].to(torch.int64),
            )
            query = key = value = prepared
        elif not fused_dense_prep_done:
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        impl.forward_qsa(
            self,
            query,
            key,
            value,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=side_metadata.token_to_req,
            output_gate=output_gate,
            query_positions=side_metadata.logical_positions,
            sequence_lengths=side_metadata.seq_lens,
            dense_short_context=dense_decode,
            dense_short_prefill=dense_prefill,
            block_union=block_union,
        )
        if getattr(self, "_host_kv_write_deferred", False):
            self._host_kv_write_deferred = False
            deferred_kv = getattr(self, "_host_kv_new", None)
            if deferred_kv is not None:
                self.host_kv.write(*deferred_kv)
        # Drop transient per-step K/V slices so QKV backing storage is not
        # pinned across decode steps on all QSA layers.
        self._host_kv_new = None
        if recorder is not None and self.host_kv_enabled and not dense:
            recorder.capture_cache(self.host_kv._stats, num_tokens)
        _sm70_dump_qwen_layer_tensor(
            "qsa_core_out",
            self.indexer.layer_id,
            "qsa",
            output[:num_tokens],
        )

    def forward(
        self,
        positions: torch.Tensor,
        output: torch.Tensor | None,
        hidden_states: torch.Tensor,
        *,
        hc_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        side = getattr(self, "sm70_side_projection", None)
        indexer_input = hidden_states
        if side is not None:
            # The indexer receives its projected q/k instead of hidden states.
            # The opaque op fuses both projections for small batches; a
            # Python bound here would be frozen for the whole compiled range.
            qkv, indexer_input = side(hidden_states)
        elif (
            getattr(self.qkv_proj, "_fn_packed_4224", False)
            and getattr(self.qkv_proj, "bias", None) is None
            and getattr(self.indexer.index_qk_proj, "bias", None) is None
            and not torch.compiler.is_compiling()
            and hidden_states.ndim == 2
            and hidden_states.shape[0] > 64
        ):
            from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

            if has_sm70_flashnext_prefill_ops() and self.qkv_proj.weight.is_cuda:
                qkv, indexer_input = torch.ops.vllm.qwen38_fn_qsa_input_prefill(
                    hidden_states,
                    self.qkv_proj.weight,
                    self.indexer.index_qk_proj.weight,
                )
            else:
                qkv, _ = self.qkv_proj(hidden_states)
        else:
            if not torch.compiler.is_compiling():
                from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

                wait_hc_ag_peers_if_needed(hidden_states)
            qkv, _ = self.qkv_proj(hidden_states)

        hcx_projection = getattr(self, "sm70_hcx_projection_name", None)
        fused_hcx_output = False
        prepare_row_prefill = False
        use_host_prep = self._sm70_qsa_host_prep and _sm70_qsa_host_prep_ready()
        if (self._sm70_qsa_prep or use_host_prep) and (
            is_sm70_decode_graph_compiling()
            or (
                not torch.compiler.is_compiling()
                and num_tokens <= 64
                and (self._text_only or positions.dim() == 1)
            )
        ):
            # Raw rows go to the attention op, which normalizes, rotates and
            # caches them in one launch; the gate stays strided in q_gate.
            q_gate = qkv[:, : self.q_size * 2].view(
                num_tokens, self.num_heads, 2 * self.head_dim
            )
            gate = q_gate[..., self.head_dim :]
            query = qkv
            key = value = qkv
            if (
                hcx_projection is not None
                and self.o_proj.output_size >= self.num_heads * self.head_dim
            ):
                fused_hcx_output = True
                if (
                    output is not None
                    and output.ndim == 2
                    and output.shape == (num_tokens, self.o_proj.output_size)
                    and output.dtype == qkv.dtype
                    and output.is_contiguous()
                ):
                    attn_output = output
                else:
                    attn_output = qkv.new_empty((num_tokens, self.o_proj.output_size))
            else:
                attn_output = qkv.new_empty((num_tokens, self.num_heads, self.head_dim))
        elif (
            hc_sequence_parallel
            and self.hidden_size == 2048
            and hcx_projection is not None
            and qkv.dtype == torch.float16
        ):
            # The HC prefill graph can fuse normalization and rotation across
            # their FP16 boundary. Prepare the packed rows inside the existing
            # attention op, where each stage uses the reference dtype.
            prepare_row_prefill = True
            query = key = value = qkv
            gate = None
            attn_output = qkv.new_empty((num_tokens, self.num_heads, self.head_dim))
        else:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
            attn_output = torch.empty_like(query)
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_with_output(
                indexer_input,
                positions,
                query,
                key,
                value,
                attn_output,
                gate,
                encoded_layer_name,
                prepare_row_prefill,
            )
        else:
            qwen4_exp_qsa_with_output(
                indexer_input,
                positions,
                query,
                key,
                value,
                attn_output,
                gate,
                encoded_layer_name,
                prepare_row_prefill,
            )
        if fused_hcx_output:
            if output is not None and output.data_ptr() != attn_output.data_ptr():
                output.copy_(attn_output)
            return attn_output
        flat_output = attn_output.view(num_tokens, -1)
        if hcx_projection is not None:
            projected_output = torch.ops.vllm.qwen38_sm70_hcx_output_projection(
                flat_output, hcx_projection
            )
            if output is not None:
                output.copy_(projected_output)
            return projected_output
        projected_output, _ = self.o_proj(flat_output)
        if output is not None:
            output.copy_(projected_output)
        return projected_output

    def forward_kv_only(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        """Populate QSA main K/V cache and indexer key caches without attending."""
        if not self._qsa_kv_scales_finalized:
            raise RuntimeError(
                f"QSA E4M3 scales were not finalized for {self.layer_name}"
            )
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        num_tokens = main_metadata.num_actual_tokens
        if num_tokens <= 0:
            return

        side = getattr(self, "sm70_side_projection", None)
        if side is not None:
            qkv, indexer_input = side(hidden_states)
        else:
            if not torch.compiler.is_compiling():
                from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

                wait_hc_ag_peers_if_needed(hidden_states)
            qkv, _ = self.qkv_proj(hidden_states)
            indexer_input = hidden_states

        self.indexer(
            indexer_input,
            positions,
            self.topk_indices_buffer[:num_tokens],
            select=False,
        )
        _, k, v, _ = self._project_qkv_gate(qkv, positions)
        key = k.view(hidden_states.shape[0], self.num_kv_heads, self.head_dim)
        value = v.view(hidden_states.shape[0], self.num_kv_heads, self.head_dim)
        if self.host_kv_enabled:
            self.host_kv.write(
                key[:num_tokens],
                value[:num_tokens],
                main_metadata.slot_mapping[:num_tokens],
            )
        else:
            impl = cast(Qwen4ExpQSAFlashAttentionImpl, self.impl)
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )

    def forward_last_rows(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        row_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        """Write caches for all tokens, then attend and project only `row_indices`."""
        from vllm.diagnostics import diagnostic_channel

        if (
            not self._qsa_kv_scales_finalized
            or not self.host_kv_enabled
            or self._round_cost_selection is not None
            or diagnostic_channel("qsa_calibration").policy.directory
        ):
            return None
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        total_rows = hidden_states.shape[0]
        num_sel = int(row_indices.numel())
        if metadata is None:
            if total_rows <= 64 or num_sel <= 0 or num_sel > 64:
                return None
            side = getattr(self, "sm70_side_projection", None)
            if side is not None:
                qkv, _ = side(hidden_states)
            else:
                if not torch.compiler.is_compiling():
                    from vllm._sm70_flashnext_prefill_ops import (
                        wait_hc_ag_peers_if_needed,
                    )

                    wait_hc_ag_peers_if_needed(hidden_states)
                qkv, _ = self.qkv_proj(hidden_states)
            self._project_qkv_gate(qkv, positions)
            del qkv
            flat_sel = hidden_states.new_zeros(
                (num_sel, self.num_heads * self.head_dim)
            )
            hcx_projection = getattr(self, "sm70_hcx_projection_name", None)
            if hcx_projection is not None:
                return torch.ops.vllm.qwen38_sm70_hcx_output_projection(
                    flat_sel, hcx_projection
                )
            projected_output, _ = self.o_proj(flat_sel)
            return projected_output
        if not isinstance(metadata, dict):
            return None
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        num_tokens = main_metadata.num_actual_tokens
        if (
            num_tokens <= 64
            or num_sel <= 0
            or num_sel > 64
            or side_metadata.num_actual_tokens != num_tokens
            or self._use_dense_short_context(num_tokens, side_metadata)
        ):
            return None
        side = getattr(self, "sm70_side_projection", None)
        if side is not None:
            qkv, indexer_input = side(hidden_states)
        else:
            if not torch.compiler.is_compiling():
                from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

                wait_hc_ag_peers_if_needed(hidden_states)
            qkv, _ = self.qkv_proj(hidden_states)
            indexer_input = hidden_states

        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(total_rows, self.num_heads, self.head_dim)
        key = k.view(total_rows, self.num_kv_heads, self.head_dim)
        value = v.view(total_rows, self.num_kv_heads, self.head_dim)

        self.host_kv.write(
            key[:num_tokens],
            value[:num_tokens],
            main_metadata.slot_mapping[:num_tokens],
        )
        selected_sel = torch.empty(
            (num_sel, self.indexer.output_width),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        self.indexer.write_and_select_rows(
            indexer_input, positions, row_indices, selected_sel
        )
        self.topk_indices_buffer.index_copy_(0, row_indices, selected_sel)

        query_sel = query.index_select(0, row_indices).contiguous()
        gate_sel = (
            gate.view(total_rows, self.num_heads, self.head_dim)
            .index_select(0, row_indices)
            .contiguous()
        )
        tok_to_req_sel = (
            side_metadata.token_to_req[:num_tokens]
            .index_select(0, row_indices)
            .contiguous()
        )
        log_pos_sel = (
            side_metadata.logical_positions[:num_tokens]
            .index_select(0, row_indices)
            .contiguous()
        )
        attn_out_sel = query_sel.new_empty((num_sel, self.num_heads, self.head_dim))
        self.host_kv_forward(
            query_sel,
            selected_sel,
            main_metadata.block_table,
            tok_to_req_sel,
            log_pos_sel,
            side_metadata.seq_lens,
            attn_out_sel,
            gate_sel,
            metadata=None,
        )
        flat_sel = attn_out_sel.view(num_sel, -1)
        hcx_projection = getattr(self, "sm70_hcx_projection_name", None)
        if hcx_projection is not None:
            return torch.ops.vllm.qwen38_sm70_hcx_output_projection(
                flat_sel, hcx_projection
            )
        projected_output, _ = self.o_proj(flat_sel)
        return projected_output


@torch.compiler.assume_constant_result
def _sm70_qsa_host_prep_ready() -> bool:
    from vllm.diagnostics import diagnostic_channel

    if diagnostic_channel("qsa_calibration").policy.directory:
        return False
    try:
        import importlib

        importlib.import_module("vllm._sm70_qsa_device_C")
    except ImportError:
        return False
    ns = getattr(torch.ops, "vllm_sm70_qsa_device", None)
    return ns is not None and hasattr(ns, "prep_write")


def qwen4_exp_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    layer_name: LayerNameType,
    prepare_row_prefill: bool = False,
) -> None:
    """Run the complete QSA state/update/attend transaction."""

    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    if prepare_row_prefill:
        q, k, v, output_gate = layer._project_qkv_gate(query, positions)
        query = q.view(-1, layer.num_heads, layer.head_dim)
        key = k.view(-1, layer.num_kv_heads, layer.head_dim)
        value = v.view_as(key)
    if output.ndim == 2:
        rows = output.shape[0]
        if rows == 0:
            return
        hcx_projection = getattr(layer, "sm70_hcx_projection_name", None)
        if hcx_projection is None:
            raise RuntimeError(f"{layer_name} missing sm70_hcx_projection_name")
        val_width = layer.num_heads * layer.head_dim
        from .sm70_hcx import (
            _output_projection_out,
            hcx_batch_m_for,
            is_output_projection_deferred,
        )

        batch_m = hcx_batch_m_for(output.shape[1], output)
        if (
            0 < rows <= batch_m
            and output.is_contiguous()
            and output.numel() >= rows * val_width
            and is_output_projection_deferred(hcx_projection)
        ):
            attn_out_3d = output.reshape(-1)[: rows * val_width].view(
                rows, layer.num_heads, layer.head_dim
            )
            layer._run_qsa(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_out_3d,
                output_gate,
            )
        else:
            attn_out_3d = query.new_empty((rows, layer.num_heads, layer.head_dim))
            layer._run_qsa(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_out_3d,
                output_gate,
            )
            _output_projection_out(output, attn_out_3d.view(rows, -1), hcx_projection)
        return
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
        output_gate,
    )


def qwen4_exp_qsa_with_output_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    layer_name: LayerNameType,
    prepare_row_prefill: bool = False,
) -> None:
    del hidden_states, positions, query, key, value, output, output_gate, layer_name


direct_register_custom_op(
    op_name="qwen4_exp_qsa_with_output",
    op_func=qwen4_exp_qsa_with_output,
    mutates_args=["output"],
    fake_impl=qwen4_exp_qsa_with_output_fake,
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSAFlashAttentionBackend",
    "Qwen4ExpQSAFlashAttentionImpl",
    "qwen4_exp_qsa_with_output",
]
