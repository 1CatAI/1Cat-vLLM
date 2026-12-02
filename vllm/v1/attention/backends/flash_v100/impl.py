# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-V100 attention implementation (forward and route bodies)."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import Any, cast

import torch

from vllm.config.execution_policy import flash_v100_policy
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_v100 import config as _config
from vllm.v1.attention.backends.flash_v100 import debug_compare as _debug_compare
from vllm.v1.attention.backends.flash_v100 import decode as _decode
from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill
from vllm.v1.attention.backends.flash_v100 import masks as _masks
from vllm.v1.attention.backends.flash_v100 import ops as _ops
from vllm.v1.attention.backends.flash_v100 import prefill as _prefill
from vllm.v1.attention.backends.flash_v100 import routing as _routing
from vllm.v1.attention.backends.flash_v100.plan import diagnostics as _debug
from vllm.v1.attention.backends.flash_v100.spec import attention as _feature
from vllm.v1.attention.backends.flash_v100.spec import verifier as _verify
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
)
from vllm.v1.attention.kv_codecs import (
    FP8_E4M3,
    FP8_E5M2,
    FP16,
    INT8_PER_TOKEN_HEAD,
    KVCodec,
    resolve_kv_codec,
)
from vllm.v1.attention.ops.sm70_grouped import (
    load_grouped_e4m3_fp32,
    load_grouped_fp16_fp32,
    load_grouped_int8_pth_fp32,
)

logger = init_logger("vllm.v1.attention.backends.flash_attn_v100")


class FlashAttnV100Impl(TritonAttentionImpl):
    """Flash Attention V100 implementation with explicit fallback policy."""

    allow_triton_fallback = _config.ConfigField[bool]("allow_triton_fallback")
    compare_bhmd_out_dir = _config.ConfigField[str | None]("compare_bhmd_out_dir")
    compare_bhmd_out_max_calls = _config.ConfigField[int]("compare_bhmd_out_max_calls")
    compare_triton_out_dir = _config.ConfigField[str | None]("compare_triton_out_dir")
    compare_triton_out_max_calls = _config.ConfigField[int](
        "compare_triton_out_max_calls"
    )
    compare_triton_tensor_dump_dir = _config.ConfigField[str | None](
        "compare_triton_tensor_dump_dir"
    )
    compare_triton_tensor_dump_max_tokens = _config.ConfigField[int](
        "compare_triton_tensor_dump_max_tokens"
    )
    decode_strategy = _config.ConfigField[str]("decode_strategy")
    prefill_bfla_mask_block_n = _config.ConfigField[int]("prefill_bfla_mask_block_n")
    prefill_bfla_min_kv = _config.ConfigField[int]("prefill_bfla_min_kv")
    prefill_bfla_min_q = _config.ConfigField[int]("prefill_bfla_min_q")
    prefill_contig_dense_allow_copy = _config.ConfigField[bool](
        "prefill_contig_dense_allow_copy"
    )
    prefill_contig_dense_min_kv = _config.ConfigField[int](
        "prefill_contig_dense_min_kv"
    )
    prefill_contig_dense_min_q = _config.ConfigField[int]("prefill_contig_dense_min_q")
    prefill_gather_dense_min_kv = _config.ConfigField[int](
        "prefill_gather_dense_min_kv"
    )
    prefill_gather_dense_min_q = _config.ConfigField[int]("prefill_gather_dense_min_q")
    prefill_split_kv_max_q = _config.ConfigField[int]("prefill_split_kv_max_q")
    prefill_split_kv_min_kv = _config.ConfigField[int]("prefill_split_kv_min_kv")
    prefill_split_kv_min_q = _config.ConfigField[int]("prefill_split_kv_min_q")
    prefill_split_kv_tokens = _config.ConfigField[int]("prefill_split_kv_tokens")
    prefix_anchored_decode_window = _config.ConfigField[int | None](
        "prefix_anchored_decode_window"
    )
    smallq_decode_max_model_len = _config.ConfigField[int](
        "smallq_decode_max_model_len"
    )
    smallq_decode_max_query_len = _config.ConfigField[int](
        "smallq_decode_max_query_len"
    )
    use_decode_dense_cache = _config.ConfigField[bool]("use_decode_dense_cache")
    use_decode_dense_reference = _config.ConfigField[bool]("use_decode_dense_reference")
    use_decode_paged_prefill = _config.ConfigField[bool]("use_decode_paged_prefill")
    use_decode_paged_prefill_bhmd_out = _config.ConfigField[bool](
        "use_decode_paged_prefill_bhmd_out"
    )
    use_decode_scalar_paged = _config.ConfigField[bool]("use_decode_scalar_paged")
    use_decode_wmma_wrapper = _config.ConfigField[bool]("use_decode_wmma_wrapper")
    use_decode_xqa = _config.ConfigField[bool]("use_decode_xqa")
    use_flash_v100 = _config.ConfigField[bool]("use_flash_v100")
    use_flash_v100_decode = _config.ConfigField[bool]("use_flash_v100_decode")
    use_flash_v100_prefill_bfla = _config.ConfigField[bool](
        "use_flash_v100_prefill_bfla"
    )
    use_flash_v100_prefill_contig_dense = _config.ConfigField[bool](
        "use_flash_v100_prefill_contig_dense"
    )
    use_flash_v100_prefill_gather_dense = _config.ConfigField[bool](
        "use_flash_v100_prefill_gather_dense"
    )
    use_flash_v100_prefill_paged = _config.ConfigField[bool](
        "use_flash_v100_prefill_paged"
    )
    use_flash_v100_prefill_splitkv = _config.ConfigField[bool](
        "use_flash_v100_prefill_splitkv"
    )
    use_fp8_prefill_bridge = _config.ConfigField[bool]("use_fp8_prefill_bridge")
    fp8_bridge_head_groups = _config.ConfigField[int]("fp8_bridge_head_groups")
    fp8_bridge_workspace_plan = _config.ConfigField[
        _config.Fp8BridgeWorkspacePlan | None
    ]("fp8_bridge_workspace_plan")
    use_prefill_paged_cache = _config.ConfigField[bool]("use_prefill_paged_cache")
    use_smallq_decode_xqa = _config.ConfigField[bool]("use_smallq_decode_xqa")
    use_triton_prefill = _config.ConfigField[bool]("use_triton_prefill")

    @property
    def spec_attention(self) -> _feature.SpecAttentionState:
        attributes = vars(self)
        if "_spec_attention" not in attributes:
            attributes["_spec_attention"] = _feature.SpecAttentionState(
                _ops.callable_accepts_keyword
            )
        return attributes["_spec_attention"]

    @property
    def comparison_state(self):
        attributes = vars(self)
        if "_comparison_state" not in attributes:
            state = _debug_compare.ComparisonState()
            for name in _debug_compare.COUNTER_FIELDS:
                if name in attributes:
                    setattr(state, name, attributes.pop(name))
            attributes["_comparison_state"] = state
        return attributes["_comparison_state"]

    def __getattr__(self, name: str) -> Any:
        if name in _feature.POLICY_FIELDS:
            return getattr(self.spec_attention, name)
        if name in _debug_compare.COUNTER_FIELDS:
            return getattr(self.comparison_state, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _feature.POLICY_FIELDS:
            setattr(self.spec_attention, name, value)
        elif name in _debug_compare.COUNTER_FIELDS:
            setattr(self.comparison_state, name, value)
        else:
            super().__setattr__(name, value)

    def _policy(self):
        policy = getattr(self, "config", None)
        if policy is None:
            attributes = vars(self)
            policy = SimpleNamespace(
                **{
                    field.name: attributes[field.name]
                    for field in fields(_config.V100AttnConfig)
                    if field.name in attributes
                }
            )
        return policy

    def _contract_validator(self):
        return getattr(self, _feature.VALIDATION_METHOD)

    def _initialize_native_ops(self):
        (
            self.flash_attn_func,
            self.flash_attn_bhmd_func,
            self.flash_attn_decode_paged,
            self.flash_attn_decode_paged_xqa,
            self.flash_attn_decode_paged_wmma,
            self.flash_attn_prefill_paged,
            self.flash_attn_prefill_paged_bhmd,
            self.flash_attn_prefill_paged_bfla,
            self.flash_attn_prefill_paged_splitkv,
        ) = _ops.get_flash_ops()
        self.flash_attn_grouped_verify_paged = _ops.get_flash_grouped_verify_op()
        is_sm70 = current_platform.is_device_capability(70)
        grouped_opt = _config.options().value("e4m3_grouped_fp32")
        use_e4m3_fp32 = grouped_opt and self.kv_codec is FP8_E4M3 and is_sm70
        use_int8_pth_fp32 = (
            grouped_opt and self.kv_codec is INT8_PER_TOKEN_HEAD and is_sm70
        )
        self.flash_attn_grouped_e4m3_fp32_paged = (
            load_grouped_e4m3_fp32()
            if use_e4m3_fp32
            else load_grouped_int8_pth_fp32()
            if use_int8_pth_fp32
            else None
        )
        self.flash_attn_grouped_fp16_fp32_paged = (
            load_grouped_fp16_fp32() if self.kv_codec is FP16 and is_sm70 else None
        )
        self.spec_attention.initialize_scalar_tail(
            use_e4m3_fp32,
            use_int8_pth=bool(
                use_int8_pth_fp32
                and self.flash_attn_grouped_e4m3_fp32_paged is not None
            ),
        )
        if use_e4m3_fp32 and self.flash_attn_grouped_e4m3_fp32_paged is None:
            logger.warning_once(
                "E4M3 grouped FP32 requires Flash-V100 precision revision 4; "
                "the E4M3 scalar fallback also requires this revision for "
                "FP32 partial storage. Rebuild the extension and restart workers.",
                scope="process",
            )
        self.spec_attention.initialize_verify_abi(
            _ops._flash_attn_grouped_verify_max_query_tokens,
            _ops._flash_attn_grouped_verify_request_major_abi_version,
        )
        self.fp8_e5m2_paged_kv_to_fp16 = _ops.get_fp8_e5m2_paged_kv_bridge_op()
        self.fp8_e4m3_paged_kv_to_fp16 = (
            _ops.get_sm70_v37_e4m3_bridge_op() if self.kv_codec is FP8_E4M3 else None
        )
        self.int8_pth_paged_kv_to_fp16 = (
            _ops.get_sm70_v37_int8_pth_bridge_op()
            if self.kv_codec is INT8_PER_TOKEN_HEAD and is_sm70
            else None
        )
        self.sm70_reshape_and_cache_int8_pth = (
            _ops.get_sm70_reshape_and_cache_int8_pth_op()
            if self.kv_codec is INT8_PER_TOKEN_HEAD and is_sm70
            else None
        )
        # V100 FA2 kernels consume fp16 Q. FP8 KV cache support is implemented
        # as storage compression only, with K/V dequantized inside FA2 kernels.
        self.supports_quant_query_input = False
        self.use_flash_v100 = self.flash_attn_func is not None
        self.use_flash_v100_decode = self.flash_attn_decode_paged is not None
        self._flash_decode_paged_kwargs = {
            name
            for name in (
                "window_size",
                "max_seq_len_hint",
                "workspace_seq_capacity_hint",
                "active_num_partitions",
                "partition_size_hint",
                "anchor_lens",
                "anchored_window",
            )
            if self.flash_attn_decode_paged is not None
            and _ops.callable_accepts_keyword(self.flash_attn_decode_paged, name)
        }
        self._flash_prefill_paged_supports_anchor = (
            self.flash_attn_prefill_paged is not None
            and _ops.callable_accepts_keyword(
                self.flash_attn_prefill_paged, "anchor_lens"
            )
        )
        self.flash_attn_prefill_paged = self.spec_attention.configure_prefill(
            self.flash_attn_prefill_paged
        )

    def configure_kv_cache_workspace(self, vllm_config, kv_cache_spec):
        self._prefix_kv_block_size = kv_cache_spec.block_size
        self.configure_fp8_bridge_workspace(vllm_config, kv_cache_spec.block_size)

    def configure_fp8_bridge_workspace(self, engine, block_size):
        """Bind the resolved KV-group page envelope before profiling/capture."""
        options = engine.attention_config.flash_v100.options
        if (
            options.value("fp8_bridge_head_groups") is not None
            or self.kv_codec not in (FP8_E4M3, FP8_E5M2, INT8_PER_TOKEN_HEAD)
            or self.head_size != 256
            or not self.use_fp8_prefill_bridge
            or not self.use_flash_v100_prefill_paged
            or block_size is None
        ):
            return
        budget = options.value("fp8_bridge_workspace_bytes")
        if budget is None:
            from vllm.runtime_resources import runtime_resources_for

            requested = runtime_resources_for(engine).get("gpu_memory_budget_bytes")
            if requested is None:
                logger.warning_once(
                    "FP8 bridge workspace: no GPU memory snapshot at init; "
                    "skipping automatic budgeting. Set fp8_bridge_workspace_"
                    "bytes or fp8_bridge_head_groups to enable.",
                    scope="process",
                )
                return
            # Allocate 1/32 of the GPU memory budget (~410-461 MiB on 16 GB
            # V100, ~850-922 MiB on 32 GB V100) for the shared FP16 prefill
            # bridge. Never cap below 1 KV head @ 256K (~280 MiB), otherwise
            # head_groups drops to 0 and all long-context prefills silently
            # collapse onto slow Triton unified_attention (3x-15x slower).
            budget = requested // 32
        self.fp8_bridge_workspace_plan = _config.Fp8BridgeWorkspacePlan.build(
            budget_bytes=budget,
            max_model_len=engine.model_config.max_model_len,
            max_query_tokens=engine.scheduler_config.max_num_batched_tokens,
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            head_size=self.head_size,
        )
        self.fp8_bridge_head_groups = self.fp8_bridge_workspace_plan.head_groups
        if self.fp8_bridge_head_groups == 0:
            logger.warning_once(
                "FLASH_ATTN_V100 %s prefill bridge disabled because "
                "fp8_bridge_workspace_bytes=%d MiB is smaller than one KV-head "
                "group for max_model_len=%d (will fall back to slow paged/Triton "
                "prefill). Pass --attention-config "
                '\'{"flash_v100":{"fp8_bridge_workspace_bytes":335544320}}\' '
                "or reduce --max-model-len to re-enable.",
                self.kv_cache_dtype,
                budget >> 20,
                engine.model_config.max_model_len,
                scope="process",
            )

    def _initialize_prefill_policy(self):
        paged_prefill_enable = _config.options().value("enable_paged_prefill")
        paged_prefill_disable = _config.options().value("disable_paged_prefill")
        self.use_flash_v100_prefill_paged = (
            self.flash_attn_prefill_paged is not None
            and paged_prefill_enable
            and not paged_prefill_disable
        )
        self.use_fp8_prefill_bridge = (
            self.fp8_e4m3_paged_kv_to_fp16 is not None
            if self.kv_codec is FP8_E4M3
            else self.int8_pth_paged_kv_to_fp16 is not None
            if self.kv_codec is INT8_PER_TOKEN_HEAD
            else self.fp8_e5m2_paged_kv_to_fp16 is not None
        ) and _config.options().value("fp8_prefill_bridge")
        self.fp8_bridge_workspace_plan = None
        groups = _config.options().value("fp8_bridge_head_groups")
        if groups is None:
            from vllm.config import get_current_vllm_config_or_none

            engine = get_current_vllm_config_or_none()
            # A cache-group hook refines this provisional page envelope before
            # profiling and final KV initialization. A genuinely deferred page
            # remains unsplit until that hook receives its resolved spec.
            self.fp8_bridge_head_groups = 1
            if engine is not None:
                self.configure_fp8_bridge_workspace(
                    engine, engine.cache_config.block_size
                )
            groups = self.fp8_bridge_head_groups
        else:
            # Preserve forced unsplit behavior for old zero/negative inputs.
            groups = max(1, groups)
        self.fp8_bridge_head_groups = groups
        self.use_flash_v100_prefill_splitkv = (
            self.flash_attn_prefill_paged_splitkv is not None
            and _config.options().value("prefill_split_kv")
            and self.use_flash_v100_prefill_paged
        )
        self.use_flash_v100_prefill_bfla = (
            self.flash_attn_prefill_paged_bfla is not None
            and _config.options().value("bfla_prefill")
            and self.use_flash_v100_prefill_paged
        )
        self.use_flash_v100_prefill_contig_dense = (
            self.flash_attn_func is not None
            and self.use_flash_v100_prefill_paged
            and _config.options().value("prefill_contig_dense")
        )
        self.prefill_contig_dense_min_q = _config.options().value(
            "prefill_contig_dense_min_q"
        )
        self.prefill_contig_dense_min_kv = _config.options().value(
            "prefill_contig_dense_min_kv"
        )
        self.prefill_contig_dense_allow_copy = _config.options().value(
            "prefill_contig_dense_allow_copy"
        )
        self.use_flash_v100_prefill_gather_dense = (
            self.use_flash_v100_prefill_paged
            and _config.options().value("prefill_gather_dense")
        )
        self.prefill_gather_dense_min_q = _config.options().value(
            "prefill_gather_dense_min_q"
        )
        self.prefill_gather_dense_min_kv = _config.options().value(
            "prefill_gather_dense_min_kv"
        )
        self.prefill_split_kv_tokens = _config.options().value(
            "prefill_split_kv_tokens"
        )
        self.prefill_split_kv_min_q = _config.options().value("prefill_split_kv_min_q")
        self.prefill_split_kv_max_q = _config.options().value("prefill_split_kv_max_q")
        self.prefill_split_kv_min_kv = _config.options().value(
            "prefill_split_kv_min_kv"
        )
        self.prefill_bfla_min_q = _config.options().value("bfla_min_q")
        self.prefill_bfla_min_kv = _config.options().value("bfla_min_kv")
        self.prefill_bfla_mask_block_n = _config.options().value("bfla_mask_block_n")
        self.use_prefill_paged_cache = _config.options().value(
            "prefill_use_paged_cache"
        )
        # Explicit diagnostic fallback only. The production migration target is
        # a complete Flash-V100 backend, so selected Flash routes should not
        # hide Flash prefill issues behind Triton by default.
        self.use_triton_prefill = _config.options().value("prefill_use_triton")
        self.allow_triton_fallback = _config.options().value("allow_triton_fallback")
        self.smallq_decode_max_query_len = int(
            cast(int, flash_v100_policy().smallq_max_q)
        )
        self.smallq_decode_max_model_len = _config.options().value(
            "smallq_decode_max_model_len"
        )

    def _initialize_decode_policy(self):
        self.use_decode_dense_reference = _config.options().value(
            "decode_dense_reference"
        )
        self.use_decode_dense_cache = _config.options().value("decode_dense_cache")
        # Classified quality rule: long q=1 scalar paged decode is a Type-B
        # reduction-order path, not a Type-A layout bug. Keep it as the
        # production Flash decode default so an explicit FLASH_ATTN_V100
        # selection does not silently become Triton during CUDA graph capture.
        decode_paged_prefill_env = _config.options().value("decode_use_paged_prefill")
        self.use_decode_paged_prefill = decode_paged_prefill_env
        decode_bhmd_out_env = _config.options().value("decode_use_bhmd_out")
        self.use_decode_paged_prefill_bhmd_out = decode_bhmd_out_env
        self.use_decode_wmma_wrapper = _config.options().value(
            "decode_use_wmma_wrapper"
        )
        self.use_decode_xqa = _config.options().value("decode_use_xqa")
        self.use_smallq_decode_xqa = self.use_decode_xqa and _config.options().value(
            "smallq_decode_use_xqa"
        )
        self.decode_strategy = _routing.resolve_decode_strategy(
            self.kv_codec,
            self.flash_attn_decode_paged_xqa,
            enabled=self.use_decode_xqa
            and self.head_size == 256
            and self.num_heads == 6 * self.num_kv_heads,
        )
        self.spec_attention.configure_verifier(self.flash_attn_grouped_verify_paged)
        decode_scalar_paged_env = _config.options().value("decode_use_scalar_paged")
        self.use_decode_scalar_paged = decode_scalar_paged_env
        self.compare_bhmd_out_dir = _config.trace().flash_v100.value(
            "compare_bhmd_out_dir"
        )
        self.compare_bhmd_out_max_calls = _config.trace().flash_v100.value(
            "compare_bhmd_out_max_calls"
        )
        self._compare_bhmd_out_calls = 0
        self.compare_triton_out_dir = _config.trace().flash_v100.value(
            "compare_triton_out_dir"
        )
        self.compare_triton_out_max_calls = _config.trace().flash_v100.value(
            "compare_triton_out_max_calls"
        )
        self.compare_triton_tensor_dump_dir = _config.trace().flash_v100.value(
            "compare_triton_tensor_dump_dir"
        )
        self.compare_triton_tensor_dump_max_tokens = _config.trace().flash_v100.value(
            "compare_triton_tensor_dump_max_tokens"
        )
        self._compare_triton_out_calls = 0
        self.workspace = _decode.V100Workspace()

    def __init__(self, *args, **kwargs):
        self.prefix_anchored_decode_window = kwargs.pop(
            "prefix_anchored_decode_window", None
        )
        super().__init__(*args, **kwargs)
        _routing.log_kv_dtype_contract(self.kv_cache_dtype)
        self.kv_cache_dtype = _routing.normalize_flash_v100_kv_cache_dtype(
            self.kv_cache_dtype
        )
        self._initialize_native_ops()

        self._initialize_prefill_policy()

        self._initialize_decode_policy()

        # Long-prefix prefill workspaces are sized by the engine contract, not
        # by the profiling batch; keep it for profile_sm70_long_prefix_workspaces.
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        self._prefix_max_model_len = (
            cfg.model_config.max_model_len
            if cfg is not None and cfg.model_config is not None
            else None
        )
        self._prefix_kv_block_size = (
            cfg.cache_config.block_size if cfg is not None else None
        )

        if self.prefix_anchored_decode_window is not None:
            if (
                self.prefix_anchored_decode_window <= 0
                or self.attn_type != AttentionType.DECODER
                or self.kv_codec is not FP16
            ):
                raise ValueError(
                    "prefix-anchored SWA requires a positive window, causal "
                    "decoder attention, and an fp16 KV cache"
                )
            if self.use_triton_prefill:
                raise ValueError(
                    "prefix-anchored SWA cannot use the Triton prefill fallback"
                )
            if (
                not self.use_flash_v100_decode
                or not self.use_decode_scalar_paged
                or not {"anchor_lens", "anchored_window"}
                <= self._flash_decode_paged_kwargs
            ):
                raise RuntimeError(
                    "prefix-anchored SWA requires the masked scalar paged "
                    "decode extension"
                )
            if (
                not self.use_flash_v100_prefill_paged
                or not self._flash_prefill_paged_supports_anchor
            ):
                raise RuntimeError(
                    "prefix-anchored SWA requires the masked paged prefill extension"
                )

            # Select the only two routes that carry the anchored mask once at
            # construction time. The default-off hot path therefore retains
            # its existing route predicates without extra metadata parsing.
            self.smallq_decode_max_query_len = 0
            self.use_decode_paged_prefill = False
            self.use_decode_dense_cache = False
            self.use_decode_dense_reference = False
            self.use_decode_xqa = False
            self.use_smallq_decode_xqa = False
            self.use_flash_v100_prefill_splitkv = False
            self.use_flash_v100_prefill_bfla = False
            self.use_flash_v100_prefill_contig_dense = False
            self.use_flash_v100_prefill_gather_dense = False

        self.config = _config.V100AttnConfig.take_legacy_attributes(vars(self))

    _small_tensor_list = staticmethod(_debug_compare.small_tensor_list)

    _layer_debug_info = staticmethod(_debug_compare._layer_debug_info)

    _tensor_compare_stats = staticmethod(_debug_compare.tensor_compare_stats)

    @property
    def kv_codec(self) -> KVCodec | None:
        """Storage codec of this layer's KV cache."""
        return resolve_kv_codec(self.kv_cache_dtype)

    def _xqa_kv_codec(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
    ) -> KVCodec | None:
        """The codec when the XQA operator reads this cache natively."""
        codec = self.kv_codec
        if codec not in (FP16, FP8_E4M3, FP8_E5M2) or not codec.stores(
            key_cache, value_cache
        ):
            return None
        # Feature contracts can require a separate native FP32 verifier route.
        if _feature.reject_xqa(codec, attn_metadata):
            return None
        return codec

    def _supports_flash_v100_path(self) -> bool:
        """Check whether current layer/config can run Flash V100 safely."""
        supported_kv_dtype = (
            self.kv_codec is INT8_PER_TOKEN_HEAD
            or not _routing.uses_fp8_kv_cache(self.kv_cache_dtype)
            or self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2")
        )
        return (
            self.use_flash_v100
            and self.attn_type == AttentionType.DECODER
            and self.alibi_slopes is None
            and self.logits_soft_cap == 0
            and self.sinks is None
            and supported_kv_dtype
        )

    def _supports_int8_pth_path(self) -> bool:
        return (
            self.head_size == 256
            and self.num_heads == 6 * self.num_kv_heads
            and not self._flash_v100_has_sliding_window()
            and self.prefix_anchored_decode_window is None
            and self.flash_attn_grouped_e4m3_fp32_paged is not None
            and self.int8_pth_paged_kv_to_fp16 is not None
        )

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if (
            self.kv_codec is INT8_PER_TOKEN_HEAD
            and self.sm70_reshape_and_cache_int8_pth is not None
            and self.attn_type
            not in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER)
            and key.is_cuda
            and key.dtype == torch.float16
            and value.dtype == torch.float16
            and key.shape == value.shape
            and key.shape[-1] == self.head_size
            and self.head_size % 8 == 0
            and self.head_size <= 512
        ):
            self._ensure_scale_caches(kv_cache)
            self.sm70_reshape_and_cache_int8_pth(
                key,
                value,
                self._key_cache_view,
                self._value_cache_view,
                self._k_scale_cache,
                self._v_scale_cache,
                slot_mapping,
            )
            return
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

    def _flash_v100_has_sliding_window(self) -> bool:
        sliding_window = self.sliding_window
        if sliding_window is None:
            return False
        return tuple(sliding_window) != (-1, -1)

    def _flash_v100_window_size(self, causal: bool) -> tuple[int, int]:
        if not self._flash_v100_has_sliding_window():
            return (-1, -1)
        left, right = tuple(self.sliding_window)
        left = int(left)
        right = int(right)
        if not causal and left >= 0 and right == 0:
            right = left
        return (left, right)

    def _new_decode_executor(self) -> _decode.DecodeExecutor:
        policy = self._policy()
        config = _decode.DecodeConfig(
            cast(_config.V100AttnConfig, policy),
            getattr(self, "scale", 1.0),
            self.kv_cache_dtype,
            getattr(self, "attn_type", AttentionType.DECODER),
            getattr(self, "sliding_window", None),
        )
        ops = _decode.DecodeOps(
            dense=getattr(self, "flash_attn_func", None),
            paged=getattr(self, "flash_attn_decode_paged", None),
            xqa=getattr(self, "flash_attn_decode_paged_xqa", None),
            wmma=getattr(self, "flash_attn_decode_paged_wmma", None),
            prefill=getattr(self, "flash_attn_prefill_paged", None),
            prefill_bhmd=getattr(self, "flash_attn_prefill_paged_bhmd", None),
            paged_keywords=getattr(self, "_flash_decode_paged_kwargs", set()),
            scalar_tail=getattr(self, "_sm70_scalar_tail_attention", None),
            reject_xqa=_feature.reject_xqa,
            reserve_bhmd_compare=self._reserve_bhmd_compare_call,
            write_bhmd_compare=self._write_bhmd_compare_report,
            compare_bhmd=self._maybe_compare_bhmd_out,
            compare_triton=self._maybe_compare_triton_output,
            triton_forward=super().forward,
            profile_trace=_debug.sm70_profile_trace,
            draft_debug_enabled=_debug.draft_graph_debug_enabled,
            draft_debug_log=_debug.draft_graph_debug_log,
            format_debug=_debug.format_tensor_debug,
            scalar_override=vars(self).get("_call_flash_attn_decode_paged"),
        )
        workspace = getattr(self, "workspace", None)
        if workspace is None:
            workspace = _decode.V100Workspace()
        return _decode.DecodeExecutor(config, ops, workspace)

    def _call_flash_attn_decode_paged(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        softmax_scale: float,
        out: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: float,
        v_scale: float,
        window_size: tuple[int, int] = (-1, -1),
        max_seq_len_hint: int | None = None,
        workspace_seq_capacity_hint: int | None = None,
        active_num_partitions: int | None = None,
        partition_size_hint: int | None = None,
        anchor_lens: torch.Tensor | None = None,
        anchored_window: int = 0,
    ) -> None:
        return self._new_decode_executor()._call_flash_attn_decode_paged(
            query,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            softmax_scale=softmax_scale,
            out=out,
            kv_cache_dtype=kv_cache_dtype,
            k_scale=k_scale,
            v_scale=v_scale,
            window_size=window_size,
            max_seq_len_hint=max_seq_len_hint,
            workspace_seq_capacity_hint=workspace_seq_capacity_hint,
            active_num_partitions=active_num_partitions,
            partition_size_hint=partition_size_hint,
            anchor_lens=anchor_lens,
            anchored_window=anchored_window,
        )

    def _new_comparison_executor(self):
        return _debug_compare.ComparisonExecutor(
            self._policy(),
            getattr(self, "scale", 1.0),
            getattr(self, "kv_cache_dtype", "auto"),
            _debug_compare.ComparisonOps(
                triton_forward=super().forward,
                paged_bhmd=getattr(self, "flash_attn_prefill_paged_bhmd", None),
            ),
            self.comparison_state,
            {
                name: vars(self)[name]
                for name in (
                    *_debug_compare.LEGACY_METHODS,
                    *_debug_compare.STATIC_METHODS,
                )
                if name in vars(self)
            },
        )

    def _run_prefill_paged_call(self, *, route: str, **kwargs):
        return _prefill.PrefillExecutor.run_paged_call(
            self._new_prefill_executor(), route=route, **kwargs
        )

    def _new_prefill_executor(self):
        policy = self._policy()
        settings = _prefill.PrefillConfig(
            cast(_config.V100AttnConfig, policy),
            getattr(self, "scale", 1.0),
            getattr(self, "kv_cache_dtype", "auto"),
        )
        native: dict[str, Any] = {
            field: getattr(self, legacy_name, None)
            for legacy_name, field in _prefill.OPERATOR_FIELDS.items()
            if field != "supports_anchor"
        }
        callbacks: dict[str, Any] = {
            field: getattr(self, legacy_name, None)
            for field, legacy_name in _feature.PREFILL_CALLBACK_FIELDS.items()
        }
        ops = _prefill.PrefillDriverOps(
            **native,
            supports_anchor=getattr(
                self, "_flash_prefill_paged_supports_anchor", False
            ),
            **_feature.prefill_dependencies(self.spec_attention),
            **callbacks,
            triton_forward=super().forward,
            compare_triton=self._maybe_compare_triton_output,
            small_query_enabled=self._small_query_decode_enabled,
            capture_prefix_kind=_feature.capture_prefix_kind,
            record_capture_prefix=_feature.record_capture_prefix,
            record_capture_layout=_feature.record_capture_layout,
        )
        overrides = {
            name: vars(self)[name]
            for name in _prefill.LEGACY_METHODS
            if name in vars(self)
        }
        if (
            type(self)._run_prefill_paged_call
            is not FlashAttnV100Impl._run_prefill_paged_call
        ):
            overrides.setdefault(
                "_run_prefill_paged_call", self._run_prefill_paged_call
            )
        return _prefill.PrefillExecutor(
            settings,
            ops,
            getattr(self, "workspace", None) or _decode.V100Workspace(),
            overrides,
        )

    def _new_verification_executor(self) -> _verify.VerificationExecutor:
        policy = self._policy()
        limits: dict[str, Any] = {
            name: getattr(self, legacy_name, default)
            for name, (
                legacy_name,
                default,
            ) in _feature.VERIFICATION_CONFIG_FIELDS.items()
        }
        config = _verify.VerificationConfig(
            policy=cast(_config.V100AttnConfig, policy),
            scale=getattr(self, "scale", 1.0),
            kv_cache_dtype=getattr(self, "kv_cache_dtype", "auto"),
            alibi_slopes=getattr(self, "alibi_slopes", None),
            logits_soft_cap=getattr(self, "logits_soft_cap", 0.0),
            **limits,
        )
        ops = _verify.VerificationOps(
            parent_ids_cpu=_masks.parent_ids_cpu,
            draft_debug_enabled=_debug.draft_graph_debug_enabled,
            metadata_debug_log=_debug.graph_metadata_debug_log,
            format_debug=_debug.format_tensor_debug,
            grouped=getattr(self, "flash_attn_grouped_verify_paged", None),
            fp16_grouped=getattr(self, "flash_attn_grouped_fp16_fp32_paged", None),
            e4m3_grouped=getattr(self, "flash_attn_grouped_e4m3_fp32_paged", None),
            xqa=getattr(self, "flash_attn_decode_paged_xqa", None),
            window_size=getattr(self, "_flash_v100_window_size", None),
            layer_info=getattr(self, "_layer_debug_info", None),
            xqa_codec=getattr(self, "_xqa_kv_codec", None),
            decode=getattr(self, "_call_flash_attn_decode_paged", None),
            **_feature.verification_dependencies(),
            **{
                name: vars(self).get(legacy_name)
                for name, legacy_name in _feature.VERIFICATION_OVERRIDES.items()
            },
        )
        return _verify.VerificationExecutor(config, ops)

    def _anchored_swa_params(
        self, attn_metadata: TritonAttentionMetadata
    ) -> tuple[torch.Tensor | None, int]:
        return self._new_decode_executor()._anchored_swa_params(attn_metadata)

    def _observe_forward(
        self,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        is_prefill,
        is_capturing,
        layer_name,
    ):
        if _debug.draft_graph_debug_enabled():
            _debug.draft_graph_debug_log(
                "forward:enter",
                "layer=%s is_prefill=%s is_capturing=%s max_query_len=%s "
                "max_seq_len=%s num_actual_tokens=%s %s %s %s %s %s %s",
                layer_name,
                is_prefill,
                is_capturing,
                int(attn_metadata.max_query_len),
                int(attn_metadata.max_seq_len),
                int(attn_metadata.num_actual_tokens),
                _debug.format_tensor_debug(query, "query"),
                _debug.format_tensor_debug(output, "output"),
                _debug.format_tensor_debug(
                    getattr(attn_metadata, "query_start_loc", None),
                    "attn_qsl",
                ),
                _debug.format_tensor_debug(
                    getattr(attn_metadata, "seq_lens", None),
                    "attn_seq",
                ),
                _debug.format_tensor_debug(
                    getattr(attn_metadata, "block_table", None),
                    "attn_bt",
                ),
                _debug.format_tensor_debug(
                    getattr(attn_metadata, "smallq_decode_seq_lens", None),
                    "smallq_seq",
                ),
            )
        _debug.sm70_profile_trace(
            "forward enter layer=%s q_shape=%s k_shape=%s v_shape=%s "
            "kv_shape=%s is_prefill=%s is_capturing=%s max_query_len=%s "
            "max_seq_len=%s num_actual_tokens=%s use_decode_scalar=%s "
            "use_decode_paged_prefill=%s use_prefill_paged=%s "
            "use_triton_prefill=%s",
            layer_name,
            tuple(query.shape),
            tuple(key.shape),
            tuple(value.shape),
            tuple(kv_cache.shape) if hasattr(kv_cache, "shape") else None,
            is_prefill,
            is_capturing,
            int(attn_metadata.max_query_len),
            int(attn_metadata.max_seq_len),
            int(attn_metadata.num_actual_tokens),
            self.use_decode_scalar_paged,
            self.use_decode_paged_prefill,
            self.use_flash_v100_prefill_paged,
            self.use_triton_prefill,
        )

    def _unsupported_layer_message(
        self, layer_info: dict, flash_ops_available: bool
    ) -> str:
        return (
            "FLASH_ATTN_V100 cannot run this layer/config because a required "
            "Flash op is unavailable or the attention features/KV cache dtype "
            "are unsupported. Select TRITON_ATTN for a full Triton route, or "
            "set VLLM_FLASH_V100_ALLOW_TRITON_FALLBACK=1 for explicit "
            "diagnostic fallback. "
            f"Details: layer={layer_info.get('layer_name')!r}, "
            f"flash_ops_available={flash_ops_available}, "
            f"attn_type={self.attn_type!r}, "
            f"has_alibi={self.alibi_slopes is not None}, "
            f"logits_soft_cap={self.logits_soft_cap!r}, "
            f"has_sinks={self.sinks is not None}, "
            f"kv_cache_dtype={self.kv_cache_dtype!r}."
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flash-V100 prefill and CUDA-graph-safe paged decode forward."""
        if attn_metadata is None:
            assert output is not None
            if (
                self.attn_type == AttentionType.DECODER
                and self.sliding_window == (-1, -1)
                and self.alibi_slopes is None
                and not self.logits_soft_cap
                and self.sinks is None
                and abs(self.scale - 0.0625) <= 1.0e-8
            ):
                _dense_prefill.profile_sm70_prefill_workspace(query, self.num_kv_heads)
                _dense_prefill.profile_sm70_long_prefix_workspaces(
                    query,
                    num_kv_heads=self.num_kv_heads,
                    max_model_len=self._prefix_max_model_len,
                    kv_block_size=self._prefix_kv_block_size,
                    fp8_bridge=self.use_fp8_prefill_bridge,
                    fp8_bridge_plan=self.fp8_bridge_workspace_plan,
                )
            _routing.record_route(
                _routing.ROUTE_SPECS["metadata_none_zero_output"].name
            )
            return output.fill_(0)

        _feature.validate_contract(self._contract_validator(), layer, attn_metadata)

        int8_fallback = (
            self.kv_codec is INT8_PER_TOKEN_HEAD and not self._supports_int8_pth_path()
        )
        supports_flash = self._supports_flash_v100_path()
        if int8_fallback or not supports_flash:
            if not supports_flash:
                layer_info = self._layer_debug_info(layer)
                feature_fallback = _feature.fallback_kind(layer_info)
                message = self._unsupported_layer_message(
                    layer_info, self.use_flash_v100
                )
                _feature.unsupported(
                    self._policy(), layer_info, message, feature_fallback
                )
            return super().forward(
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

        assert output is not None
        is_prefill = attn_metadata.max_query_len > 1
        is_capturing = _routing.is_cuda_graph_capturing(query)
        layer_name = self._layer_debug_info(layer).get("layer_name")
        self._observe_forward(
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            is_prefill,
            is_capturing,
            layer_name,
        )

        if is_prefill:
            return self._forward_prefill(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
                is_capturing,
                layer_name,
            )

        return self._forward_decode(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            is_capturing,
            layer_name,
        )

    def _forward_prefill(
        self,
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
        return self._new_prefill_executor().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            is_capturing,
            layer_name,
        )

    def _forward_decode(
        self,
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
        return self._new_decode_executor().forward(
            _decode.DecodeRequest(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
                is_capturing,
                layer_name,
            )
        )

    def _flash_v100_decode_as_paged_prefill(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._new_decode_executor()._flash_v100_decode_as_paged_prefill(
            layer, query, kv_cache, attn_metadata, output
        )

    def _flash_v100_decode_dense_cache(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._new_decode_executor()._flash_v100_decode_dense_cache(
            layer, query, key, value, kv_cache, attn_metadata, output
        )

    def _flash_v100_decode_dense_reference(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._new_decode_executor()._flash_v100_decode_dense_reference(
            layer, query, kv_cache, attn_metadata, output
        )

    def _flash_v100_decode(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._new_decode_executor()._flash_v100_decode(
            layer, query, key, value, kv_cache, attn_metadata, output
        )


# Preserve the original __class__ cell semantics of the extracted super call.
_super_owner = FlashAttnV100Impl


# External method compatibility lives at the assembly boundary, not in an
# executor receiving a backend. Instance-level overrides retain Python binding.
def _verification_method(method):
    if method == "validate_contract":

        def validate(instance, layer, metadata):
            return _feature.validate_layer_contract(
                layer, metadata, instance._flash_v100_window_size
            )

        return validate

    def call(instance, *args, **kwargs):
        return getattr(instance._new_verification_executor(), method)(*args, **kwargs)

    return call


for _legacy_name, _method in _feature.VERIFICATION_METHODS.items():
    _compatibility_method = _verification_method(_method)
    setattr(FlashAttnV100Impl, _legacy_name, _compatibility_method)
    globals()[_legacy_name] = _compatibility_method


def _prefill_method(method):
    def call(instance, *args, **kwargs):
        return getattr(instance._new_prefill_executor(), method)(*args, **kwargs)

    return call


for _legacy_name in _prefill.LEGACY_METHODS:
    if _legacy_name in FlashAttnV100Impl.__dict__:
        continue
    _compatibility_method = _prefill_method(_legacy_name)
    setattr(FlashAttnV100Impl, _legacy_name, _compatibility_method)


def _comparison_method(method):
    def call(instance, *args, **kwargs):
        return getattr(instance._new_comparison_executor(), method)(*args, **kwargs)

    return call


for _legacy_name in _debug_compare.LEGACY_METHODS:
    _compatibility_method = _comparison_method(_legacy_name)
    setattr(FlashAttnV100Impl, _legacy_name, _compatibility_method)
