# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2025 The vLLM team.
# Copyright 2025 The Qwen Team.
# Copyright 2025 The HuggingFace Inc. team.
# All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen3.5 Series compatible with HuggingFace weights."""

import typing
from collections.abc import Callable, Iterable

import torch
from torch import nn

from vllm._sm70_27b_prefill_ops import has_sm70_27b_prefill_ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import (
    GemmaRMSNorm as Qwen3_5RMSNorm,
)
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
    _qwen_gdn_run_recurrent_core,
    _resolve_qwen_gdn_kv_cache_args,
    _sm70_compile_graph_slice_dim,
    _sm70_dump_gdn_projection_tensor,
    _sm70_gdn_qpn8_ba_dispatch_eligible,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
)
from vllm.transformers_utils.configs.qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    _encode_layer_name,
)

from .interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from .qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
from .qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextDecoderLayer,
    Qwen3NextModel,
    Qwen3NextSparseMoeBlock,
    QwenNextMixtureOfExperts,
)
from .qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    _merge_multimodal_embeddings,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


# Prefill chunks can have any length. Keep the row count out of the
# specialization, or every new length compiles a kernel while a request waits.
@triton.jit(do_not_specialize=["num_rows"])
def _sm70_qwen35_gdn_split_kernel(
    mixed_qkvz,
    mixed_ba,
    output,
    stride_qkvz_row: tl.int64,
    stride_ba_row: tl.int64,
    num_rows: tl.int64,
    qkv_size: tl.constexpr,
    z_size: tl.constexpr,
    ba_size: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    BLOCK_BA: tl.constexpr,
):
    row = tl.program_id(0)

    z_cols = tl.arange(0, BLOCK_Z)
    z_mask = z_cols < z_size
    z = tl.load(
        mixed_qkvz + row * stride_qkvz_row + qkv_size + z_cols,
        mask=z_mask,
    )
    tl.store(output + row * z_size + z_cols, z, mask=z_mask)

    ba_cols = tl.arange(0, BLOCK_BA)
    ba_mask = ba_cols < ba_size
    b = tl.load(mixed_ba + row * stride_ba_row + ba_cols, mask=ba_mask)
    a = tl.load(
        mixed_ba + row * stride_ba_row + ba_size + ba_cols,
        mask=ba_mask,
    )
    z_numel = num_rows * z_size
    ba_numel = num_rows * ba_size
    tl.store(output + z_numel + row * ba_size + ba_cols, b, mask=ba_mask)
    tl.store(
        output + z_numel + ba_numel + row * ba_size + ba_cols,
        a,
        mask=ba_mask,
    )


def _can_implement_sm70_combined_gdn_split(
    num_tokens: int,
    dtype: torch.dtype,
    qkv_size: int,
    z_size: int,
    ba_size: int,
) -> tuple[bool, str | None]:
    """The measured copy schedule depends on local tails, not model width or TP."""
    if num_tokens <= 0:
        return False, "query_rows"
    if dtype != torch.float16:
        return False, "dtype"
    if (
        ba_size <= 0
        or z_size != ba_size * 128
        or qkv_size * 3 != z_size * 5
        or triton.next_power_of_2(z_size) > 65536
    ):
        return False, "local_tail_layout"
    return True, None


def _sm70_materialize_qwen35_gdn_splits(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_size: int,
    z_size: int,
    ba_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize Qwen3.5 z/b/a tails with one bitwise copy kernel."""
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("mixed_qkvz and mixed_ba must both be rank two")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("mixed_qkvz and mixed_ba row counts must match")
    if mixed_qkvz.dtype != mixed_ba.dtype:
        raise ValueError("mixed_qkvz and mixed_ba dtypes must match")
    if mixed_qkvz.stride(1) != 1 or mixed_ba.stride(1) != 1:
        raise ValueError("mixed_qkvz and mixed_ba must be contiguous by row")
    if mixed_qkvz.shape[1] < qkv_size + z_size:
        raise ValueError("mixed_qkvz is narrower than qkv_size + z_size")
    if mixed_ba.shape[1] < 2 * ba_size:
        raise ValueError("mixed_ba is narrower than 2 * ba_size")

    num_rows = mixed_qkvz.shape[0]
    z_numel = num_rows * z_size
    ba_numel = num_rows * ba_size
    packed = torch.empty(
        z_numel + 2 * ba_numel,
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    _sm70_qwen35_gdn_split_kernel[(num_rows,)](
        mixed_qkvz,
        mixed_ba,
        packed,
        mixed_qkvz.stride(0),
        mixed_ba.stride(0),
        num_rows=num_rows,
        qkv_size=qkv_size,
        z_size=z_size,
        ba_size=ba_size,
        BLOCK_Z=triton.next_power_of_2(z_size),
        BLOCK_BA=triton.next_power_of_2(ba_size),
        num_warps=8,
        num_stages=1,
    )
    z = packed[:z_numel].view(num_rows, z_size)
    b = packed[z_numel : z_numel + ba_numel].view(num_rows, ba_size)
    a = packed[z_numel + ba_numel :].view(num_rows, ba_size)
    return z, b, a


def _parse_sm70_moe_dense_allowlist(policy=None) -> set[str] | None:
    from vllm.config.execution_policy import layer_policy

    policy = layer_policy() if policy is None else policy
    raw = policy.moe_dense_allowlist
    if raw is None:
        return None
    suffixes = {item.strip() for item in raw.split(",") if item.strip()}
    return suffixes or set()


def _uses_split_gdn_input_projections(
    quant_config: QuantizationConfig | None,
) -> bool:
    """Return True when qkv/z and b/a use different precisions."""
    if quant_config is not None:
        get_name = getattr(quant_config, "get_name", None)
        if callable(get_name) and get_name() == "bitsandbytes":
            # BitsAndBytes quantizes HF's 4 separate in_proj_* modules 1:1 and
            # does not support fused qkvzba parameter shapes (#428).
            return True

    ignored_modules: list[str] = []

    def add_ignored_modules(value: object) -> None:
        if not value:
            return
        if isinstance(value, str):
            ignored_modules.append(value)
            return
        try:
            ignored_modules.extend(str(module) for module in value)
        except TypeError:
            return

    for attr_name in (
        "modules_to_not_convert",
        "ignored_layers",
        "ignore",
        "exclude_modules",
    ):
        add_ignored_modules(getattr(quant_config, attr_name, None))
    for cfg_attr in ("config", "full_config"):
        raw_config = getattr(quant_config, cfg_attr, None)
        if isinstance(raw_config, dict):
            for key in (
                "ignore",
                "exclude_modules",
                "modules_to_not_convert",
                "ignored_layers",
            ):
                add_ignored_modules(raw_config.get(key))
    if any(
        module_name == "linear_attn"
        or module_name.endswith(".linear_attn")
        or module_name.endswith(".linear_attn.*")
        or ("in_proj_a" in module_name)
        or ("in_proj_b" in module_name)
        for module_name in ignored_modules
    ):
        return True

    # ModelOpt mixed checkpoints describe quantized modules positively in
    # ``quantized_layers`` instead of listing the unquantized b/a projections
    # in an ignore list. A fused qkv/z/b/a Linear would then allocate the b/a
    # rows in the qkv/z quant format and leave their scale slots uninitialized.
    # Compare algorithms per GDN layer and split whenever b/a is absent or
    # differs from the quantized qkv/z group.
    quantized_layers = getattr(quant_config, "quantized_layers", None)
    if not isinstance(quantized_layers, dict):
        return False

    per_layer: dict[str, dict[str, str]] = {}
    projection_names = {
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
    }
    marker = ".linear_attn."
    for module_name, layer_info in quantized_layers.items():
        if marker not in module_name or not isinstance(layer_info, dict):
            continue
        layer_prefix, projection_name = module_name.rsplit(marker, 1)
        if projection_name not in projection_names:
            continue
        quant_algo = str(layer_info.get("quant_algo", "")).upper()
        if quant_algo:
            per_layer.setdefault(layer_prefix, {})[projection_name] = quant_algo

    for projection_algos in per_layer.values():
        qkvz_algos = {
            projection_algos[name]
            for name in ("in_proj_qkv", "in_proj_z")
            if name in projection_algos
        }
        if not qkvz_algos:
            continue
        ba_algos = {
            projection_algos[name]
            for name in ("in_proj_b", "in_proj_a")
            if name in projection_algos
        }
        has_ba_pair = all(
            name in projection_algos for name in ("in_proj_b", "in_proj_a")
        )
        if not has_ba_pair or ba_algos != qkvz_algos:
            return True

    return False


def _get_default_sm70_dense_force_suffixes(tp_size: int) -> set[str]:
    # 0.0.3 enabled the SM70 f16 dense fast path for the narrow dense
    # Qwen3.5 projection pair. Keep the set intentionally small; broader
    # projection force-enables were not part of the accepted dense baseline.
    _ = tp_size
    return {"qkv_proj", "out_proj"}


def _mark_default_sm70_dense_modules(model: nn.Module, tp_size: int) -> None:
    suffixes = _get_default_sm70_dense_force_suffixes(tp_size)
    if not suffixes:
        return

    for module in model.modules():
        prefix = getattr(module, "prefix", "")
        if not prefix:
            continue
        if prefix.rsplit(".", 1)[-1] in suffixes:
            module._sm70_f16_force_enable = True


class Qwen3_5ProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen3_5Config)


class Qwen3_5MoeProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen3_5MoeConfig)


class Qwen3_5GatedDeltaNet(QwenGatedDeltaNetAttention):
    """Qwen3.5 GDN layout compatible with the 0.0.3 SM70 baseline.

    Some checkpoints keep q/k/v/z/b/a in one quantized projection, while
    mixed-precision Qwen3.5 checkpoints keep b/a in a separate unquantized
    projection. The 0.0.3 baseline supported both layouts, so this wrapper
    preserves the split/fused loader compatibility without forcing a layout
    that the checkpoint did not use.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_split_input_projections = _uses_split_gdn_input_projections(
            self.quant_config
        )
        if (
            self.use_split_input_projections
            and self.quant_config is not None
            and self.quant_config.get_name()
            in {"compressed-tensors", "fp8", "modelopt_fp4"}
        ):
            from vllm.config import get_current_vllm_config_or_none
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            cfg = get_current_vllm_config_or_none()
            qpn8_allowed = cfg is None or cfg.kernel_config.sm70_fp8.qpn8 is not False
            if qpn8_allowed:
                for proj in (self.in_proj_qkvz, self.out_proj):
                    if (
                        isinstance(
                            getattr(proj, "quant_method", None),
                            UnquantizedLinearMethod,
                        )
                        and getattr(proj, "bias", None) is None
                    ):
                        proj._sm70_gdn_mixed_qpn8 = True

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        output_sizes = [
            key_dim,
            key_dim,
            value_dim,
            value_dim,
        ]
        if not _uses_split_gdn_input_projections(quant_config):
            output_sizes.extend([self.num_v_heads, self.num_v_heads])
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear | None:
        if not _uses_split_gdn_input_projections(quant_config):
            return None
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[num_v_heads] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor | None,
    ):
        num_tokens = hidden_states.size(0)
        layer_name = _encode_layer_name(self.prefix)
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        ba_size = self.num_v_heads // self.tp_size

        hidden_states = _sm70_dump_gdn_projection_tensor(
            "gdn_hidden_states", layer_name, hidden_states
        )

        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            _sm70_gdn_projection_dump_requested,
        )
        from vllm.model_executor.layers.quantization.sm70_gdn_ba_verify import (
            apply_gdn_ba_verify,
        )

        zero_copy_spec_split = False
        fused_verify_projection = None
        if not _sm70_gdn_projection_dump_requested(layer_name):
            fused_verify_projection = apply_gdn_ba_verify(self, hidden_states)
        if fused_verify_projection is not None:
            mixed_qkv, z, b, a = fused_verify_projection
            z = z.reshape(num_tokens, -1, self.head_v_dim)
        elif _sm70_gdn_qpn8_ba_dispatch_eligible(
            self,
            hidden_states,
            layer_name,
        ):
            mixed_qkv = torch.empty(
                (num_tokens, qkv_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            z = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            b = torch.empty(
                (num_tokens, ba_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            a = torch.empty_like(b)
            qkvz_staging = torch.empty(
                (num_tokens, qkv_size + z_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            ba_staging = torch.empty(
                (num_tokens, ba_size * 2),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            assert self.in_proj_ba is not None
            # The workspace address is resolved inside the opaque op; an int
            # here would be baked into AOT artifacts as a stale address.
            torch.ops.vllm.sm70_fp8_qpn8_dispatch_ba_split(
                mixed_qkv,
                z,
                b,
                a,
                qkvz_staging,
                ba_staging,
                self.in_proj_qkvz.prefix,
                hidden_states,
                self.in_proj_qkvz.weight,
                self.in_proj_qkvz.weight_scale_inv,
                self.in_proj_ba.weight,
            )
        elif self.use_split_input_projections:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            assert self.in_proj_ba is not None
            ba, _ = self.in_proj_ba(hidden_states)
            mixed_qkvz = _sm70_dump_gdn_projection_tensor(
                "in_proj_qkvz", layer_name, mixed_qkvz
            )
            ba = _sm70_dump_gdn_projection_tensor("in_proj_ba", layer_name, ba)
            mixed_qkv = mixed_qkvz[..., :qkv_size]
            if self.enable_sm70_dflash2_fused_gdn_split:
                z, b, a = _sm70_materialize_qwen35_gdn_splits(
                    mixed_qkvz,
                    ba,
                    qkv_size,
                    z_size,
                    ba_size,
                )
            else:
                z = _sm70_compile_graph_slice_dim(mixed_qkvz, -1, qkv_size, z_size)
                b = ba[..., :ba_size]
                a = _sm70_compile_graph_slice_dim(ba, -1, ba_size, ba_size)
        else:
            self._sm70_conv1d_fused_done = False
            self._sm70_fused_norm_z = None
            self._sm70_norm_fused_done = False
            _lm = None
            _pure_spec = False
            _fused_norm_ok = False
            if (
                not torch.compiler.is_compiling()
                and 1 <= num_tokens <= 64
                and self.head_v_dim == 128
                and z_size % 128 == 0
                and not self.gdn_policy.projection.mixed_qkv_contiguous
                and getattr(self, "verification_update", None) is not None
            ):
                from vllm.forward_context import get_forward_context

                _am = get_forward_context().attn_metadata
                _lm = _am.get(self.prefix) if isinstance(_am, dict) else None
                _pure_spec = (
                    _lm is not None
                    and getattr(_lm, "num_prefills", 1) == 0
                    and getattr(_lm, "num_decodes", 1) == 0
                    and getattr(_lm, "num_spec_decodes", 0) > 0
                )
                _fused_norm_ok = (
                    _pure_spec
                    and self.norm.weight.shape == (128,)
                    and self.norm.weight.dtype in (torch.float16, torch.float32)
                    and self.norm.weight.is_contiguous()
                    and self.norm.group_size is None
                    and self.norm.norm_before_gate
                    and self.norm.activation in ("silu", "swish")
                    and int(_lm.num_spec_decodes) * (z_size // 128) <= 4096
                    and hasattr(torch.ops._C, "sm70_gdn_verify_gated_norm_out")
                )

            mixed_qkvzba = None
            _spec_batch = int(_lm.num_spec_decodes) if _lm is not None else 0
            _conv_batch_ok = (_spec_batch == 1 and 1 <= num_tokens <= 8) or (
                1 <= _spec_batch <= 8
                and 33 <= num_tokens <= 40
                and num_tokens % _spec_batch == 0
                and 1 <= (num_tokens // _spec_batch) <= 8
            )
            if (
                _fused_norm_ok
                and _lm is not None
                and _conv_batch_ok
                and getattr(_lm, "num_actual_tokens", num_tokens) == num_tokens
                and hidden_states.ndim == 2
                and hidden_states.dtype == torch.float16
                and hidden_states.size(1) == 5120
                and getattr(self.in_proj_qkvz, "sm70_nvfp4_qpn2_native", False)
                and getattr(self.in_proj_qkvz, "bias", None) is None
                and self.conv1d.bias is None
                and self.conv1d.weight.is_contiguous()
                and self.activation in ("silu", "swish")
                and not self.gqa_interleaved_layout
                and self.head_k_dim == 128
                and qkv_size % 32 == 0
                and self.conv1d.weight.shape == (qkv_size, 1, 4)
                and self.conv1d.weight.dtype == torch.float16
                and _lm.spec_sequence_masks is not None
                and _lm.ddtree_parent_ids is None
                and _lm.spec_query_start_loc is not None
                and _lm.spec_query_start_loc.dtype == torch.int32
                and _lm.spec_query_start_loc.numel() >= _spec_batch + 1
                and _lm.spec_query_start_loc.is_contiguous()
                and _lm.spec_state_indices_tensor is not None
                and _lm.spec_state_indices_tensor.dtype == torch.int32
                and _lm.spec_state_indices_tensor.ndim == 2
                and _lm.spec_state_indices_tensor.shape[0] >= _spec_batch
                and hasattr(torch.ops._C, "nvfp4_qpn2_gdn_in_conv1d_sm70_out")
            ):
                _slot_sel = _lm.spec_state_slot_selectors
                if _slot_sel is None or _slot_sel.numel() == 0:
                    _slot_sel = _lm.num_accepted_tokens
                _kv_cache = getattr(self, "kv_cache", None)
                if (
                    _slot_sel is not None
                    and _slot_sel.dtype == torch.int32
                    and _slot_sel.numel() >= _spec_batch
                    and _slot_sel.is_contiguous()
                    and _kv_cache is not None
                    and _kv_cache[0].numel() > 0
                ):
                    from vllm.model_executor.layers.mamba.mamba_utils import (
                        is_conv_state_dim_first,
                    )
                    from vllm.model_executor.layers.quantization import (
                        sm70_turbomind as _sm70_tm,
                    )
                    from vllm.model_executor.layers.quantization.utils import (
                        sm70_nvfp4_native as _sm70_nvfp4_native,
                    )

                    _conv_state = (
                        _kv_cache[0]
                        if is_conv_state_dim_first()
                        else _kv_cache[0].transpose(-1, -2)
                    )
                    _state = getattr(self.in_proj_qkvz, _sm70_tm.STATE_ATTR, None)
                    _logical_n = self.in_proj_qkvz.output_size_per_partition
                    _padded_n = int(
                        getattr(
                            self.in_proj_qkvz,
                            "sm70_nvfp4_qpn2_output_size",
                            _logical_n,
                        )
                    )
                    _max_tok = num_tokens // _spec_batch
                    if (
                        _state is not None
                        and _conv_state.dtype == torch.float16
                        and _conv_state.ndim == 3
                        and _conv_state.shape[1] == qkv_size
                        and _conv_state.shape[2] >= _max_tok + 2
                        and _padded_n % 32 == 0
                        and qkv_size <= _padded_n
                        and 0.0
                        < float(_state.global_scale)
                        <= 65504.0 / (16384.0 * 480.0)
                    ):
                        _x_2d = (
                            hidden_states
                            if hidden_states.is_contiguous()
                            else hidden_states.contiguous()
                        )
                        _sm70_nvfp4_native.drain_prefill_prefetcher(_x_2d.device)
                        _out_2d = torch.empty(
                            (num_tokens, _padded_n),
                            dtype=torch.float16,
                            device=hidden_states.device,
                        )
                        torch.ops._C.nvfp4_qpn2_gdn_in_conv1d_sm70_out(
                            _out_2d,
                            _x_2d,
                            _state.weight,
                            _state.scales,
                            float(_state.global_scale),
                            self.conv1d.weight.view(qkv_size, 4),
                            _conv_state,
                            _lm.spec_state_indices_tensor[:_spec_batch, 0],
                            _slot_sel[:_spec_batch],
                            _lm.spec_query_start_loc[: _spec_batch + 1],
                            qkv_size,
                        )
                        mixed_qkvzba = _out_2d[:, :_logical_n]
                        self._sm70_conv1d_fused_done = True
                        logger.info_once(
                            "SM70 fused NVFP4 GDN in_proj + causal conv1d route hit.",
                            scope="local",
                        )

            if mixed_qkvzba is None:
                mixed_qkvzba, _ = self.in_proj_qkvz(hidden_states)
            mixed_qkvzba = _sm70_dump_gdn_projection_tensor(
                "in_proj_qkvzba", layer_name, mixed_qkvzba
            )
            z_start = qkv_size
            ba_start = z_start + z_size
            a_start = ba_start + ba_size
            mixed_qkv = mixed_qkvzba[..., :qkv_size]
            if (
                _pure_spec
                and mixed_qkvzba.ndim == 2
                and mixed_qkvzba.dtype == torch.float16
                and mixed_qkvzba.stride(1) == 1
                and mixed_qkvzba.stride(0) % 4 == 0
                and mixed_qkvzba.data_ptr() % 8 == 0
                and z_start % 4 == 0
                and hasattr(torch.ops._C, "sm70_gdn_rmsnorm_gated_out")
            ):
                zero_copy_spec_split = True
            if zero_copy_spec_split:
                z = mixed_qkvzba[:, z_start:ba_start].as_strided(
                    (num_tokens, z_size // 128, 128),
                    (mixed_qkvzba.stride(0), 128, 1),
                )
                b = mixed_qkvzba[:, ba_start:a_start]
                a = mixed_qkvzba[:, a_start : a_start + ba_size]
                if _fused_norm_ok:
                    self._sm70_fused_norm_z = z
                    logger.info_once(
                        "SM70 fused GDN verify + gated RMSNorm route hit.",
                        scope="local",
                    )
                logger.info_once(
                    "SM70 zero-copy strided QKVZBA verifier split route hit.",
                    scope="local",
                )
            elif (
                self.enable_sm70_dflash2_fused_gdn_combined_split
                and _can_implement_sm70_combined_gdn_split(
                    num_tokens, mixed_qkvzba.dtype, qkv_size, z_size, ba_size
                )[0]
            ):
                # Any combined projection may have a padded QKVZBA allocation.
                # Copy its three tails together before convolution mutates QKV.
                z, b, a = _sm70_materialize_qwen35_gdn_splits(
                    mixed_qkvzba,
                    mixed_qkvzba[:, ba_start : a_start + ba_size],
                    qkv_size,
                    z_size,
                    ba_size,
                )
                logger.info_once(
                    "SM70 short-window combined QKVZBA split route hit.",
                    scope="local",
                )
            else:
                z = _sm70_compile_graph_slice_dim(mixed_qkvzba, -1, z_start, z_size)
                b = _sm70_compile_graph_slice_dim(mixed_qkvzba, -1, ba_start, ba_size)
                a = _sm70_compile_graph_slice_dim(mixed_qkvzba, -1, a_start, ba_size)

        mixed_qkv = _sm70_dump_gdn_projection_tensor(
            "split_mixed_qkv", layer_name, mixed_qkv
        )
        if self.gdn_policy.projection.mixed_qkv_contiguous:
            mixed_qkv = mixed_qkv.contiguous()
        z = _sm70_dump_gdn_projection_tensor("split_z", layer_name, z)
        if not zero_copy_spec_split:
            if (
                self.head_v_dim == 128
                and z.ndim == 2
                and z.dtype == torch.float16
                and has_sm70_27b_prefill_ops()
            ):
                z = z.view(z.size(0), -1, 128)
            else:
                z = z.contiguous().reshape(z.size(0), -1, self.head_v_dim)
            b = b.contiguous()
            a = a.contiguous()

        core_attn_out = self._allocate_core_attn_out(mixed_qkv, a, b, hidden_states)
        conv_state_cache, ssm_state_cache = _resolve_qwen_gdn_kv_cache_args(
            layer_name,
            core_attn_out,
        )
        core_attn_out = _qwen_gdn_run_recurrent_core(
            self,
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
            layer_name=layer_name,
            conv_state_cache=conv_state_cache,
            ssm_state_cache=ssm_state_cache,
        )
        return self._output_projection(core_attn_out, z, output, num_tokens)


class Qwen3_5DecoderLayer(Qwen3NextDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super(Qwen3NextDecoderLayer, self).__init__()

        config = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        self.sm70_dflash2_direct_attention_output = bool(
            current_platform.is_device_capability(70)
            and vllm_config.parallel_config.tensor_parallel_size in (2, 4)
            and model_config.dtype == torch.float16
            and config.hidden_size == 5120
            and config.model_type == "qwen3_5_text"
        )

        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
            # Make the collective visible beside the following Gemma norm.
            # The full GDN operator returns the local output projection; KV
            # cache mutations remain within that same operator boundary.
            self.sm70_gdn_outer_allreduce = bool(
                self.sm70_dflash2_direct_attention_output
                and self.linear_attn.out_proj.bias is None
            )
            if self.sm70_gdn_outer_allreduce:
                self.linear_attn.out_proj.reduce_results = False
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        # NOTE: Determine the MLP type based on the model type
        # Qwen3.5 use all layers for MLP / Qwen3.5-MoE use sparse MoE blocks
        if config.model_type == "qwen3_5_moe_text":
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
        elif config.model_type == "qwen3_5_text":
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            raise ValueError(f"Invalid model_type {config.model_type}")

        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Qwen3_5Model(Qwen3NextModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Qwen3NextModel, self).__init__()

        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = (
            vllm_config.model_config.hf_text_config
        )
        parallel_config = vllm_config.parallel_config

        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config

        self.vocab_size = config.vocab_size

        quant_config = vllm_config.quant_config
        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
            quant_config=(
                quant_config
                if quant_config is not None
                and quant_config.get_name() == "gguf"
                and vllm_config.kernel_config.sm70_gguf.embedding_storage == "original"
                and not config.tie_word_embeddings
                else None
            ),
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        def get_layer(prefix: str):
            return Qwen3_5DecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        self.is_pp_first_rank = get_pp_group().is_first_rank
        self.is_pp_last_rank = get_pp_group().is_last_rank

        if self.is_pp_last_rank:
            self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def load_fused_expert_weights(
        self,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        param = params_dict[name]
        weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
        loaded_local_expert = False
        for expert_id in range(num_experts):
            curr_expert_weight = loaded_weight[expert_id]
            success = weight_loader(
                param,
                curr_expert_weight,
                name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            )
            if success:
                loaded_local_expert = True

        return loaded_local_expert

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        has_split_ba_proj = any(
            ".linear_attn.in_proj_ba." in name for name in params_dict
        )
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            # GDN
            ("in_proj_qkvz", "in_proj_qkv", (0, 1, 2)),
            ("in_proj_qkvz", "in_proj_z", 3),
            # self attention
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            # mlp
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        if has_split_ba_proj:
            stacked_params_mapping.extend(
                [
                    ("in_proj_ba", "in_proj_b", 0),
                    ("in_proj_ba", "in_proj_a", 1),
                ]
            )
        else:
            stacked_params_mapping.extend(
                [
                    ("in_proj_qkvz", "in_proj_b", 4),
                    ("in_proj_qkvz", "in_proj_a", 5),
                ]
            )

        loaded_params: set[str] = set()
        expert_params_mapping = self.get_expert_mapping()
        is_fused_expert = False
        base_layer = (
            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
        )
        fused_expert_params_mapping = [
            (f"experts.{base_layer}w13_weight", "experts.gate_up_proj", 0, "w1"),
            (f"experts.{base_layer}w2_weight", "experts.down_proj", 0, "w2"),
        ]
        num_experts = (
            self.config.num_experts if hasattr(self.config, "num_experts") else 0
        )
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if name.startswith("mtp."):
                continue

            # Remapping the name of FP8 kv-scale.
            if name.endswith("scale"):
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if "experts.gate_up_proj" in name or "experts.down_proj" in name:
                    is_fused_expert = True
                    expert_params_mapping = fused_expert_params_mapping

                if weight_name not in name:
                    continue

                if "mlp.experts" in name:
                    continue

                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Skip layers on other devices.
                if is_pp_missing_parameter(name, self):
                    continue
                # name = apply_attn_prefix(name, params_dict)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    if is_fused_expert:
                        # qwen3.5 no need to transpose
                        # loaded_weight = loaded_weight.transpose(-1, -2)
                        if "experts.gate_up_proj" in name:
                            loaded_weight = loaded_weight.chunk(2, dim=-2)
                            success_w1 = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight[0],
                                "w1",
                                num_experts,
                            )
                            success_w3 = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight[1],
                                "w3",
                                num_experts,
                            )
                            success = success_w1 and success_w3
                        else:
                            # down_proj
                            success = self.load_fused_expert_weights(
                                name_mapped,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            )
                        if success:
                            name = name_mapped
                            break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if (
                            name_mapped.endswith(".bias")
                            or name_mapped.endswith("_bias")
                        ) and name_mapped not in params_dict:
                            continue
                        param = params_dict[name_mapped]
                        weight_loader = param.weight_loader
                        success = weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        # We've checked that this is an expert weight
                        # However it's not mapped locally to this rank
                        # So we simply skip it
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        logger.warning_once(
                            f"Parameter {name} not found in params_dict, skip loading"
                        )
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params


class Qwen3_5HybridState(IsHybrid):
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()


class Qwen3_5ForCausalLMBase(
    nn.Module,
    HasInnerState,
    Qwen3_5HybridState,
    SupportsMRoPE,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
        # GDN fused projections.
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    # Maps PEFT lm_head LoRA targets onto vLLM embedding wrappers.
    embedding_modules = {"lm_head": "output_embeddings"}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        scheduler_config = vllm_config.scheduler_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3.5 currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self._sm70_target_head: nn.Module | None = None
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        if mm_features:
            raise ValueError("The Qwen3.5 text model does not accept multimodal inputs")
        positions = torch.arange(len(input_tokens), dtype=torch.long, device="cpu")
        return positions.unsqueeze(0).expand(3, -1), 0

    def prepare_loaded_linear_weights(self) -> None:
        self._sm70_target_head = None
        if self.vllm_config.kernel_config.sm70_mtp_bounded_target_head:
            from vllm.model_executor.models.qwen3_5_mtp_bounded_head import (
                prepare_mtp_bounded_target_head,
            )

            self._sm70_target_head = prepare_mtp_bounded_target_head(
                self.lm_head, self.vllm_config
            )

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self._sm70_target_head or self.lm_head
        return self.logits_processor.get_top_tokens(head, hidden_states)

    def get_topk_tokens_and_logits(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head = self._sm70_target_head or self.lm_head
        return self.logits_processor.get_topk_tokens_and_logits(
            head,
            hidden_states,
            top_k,
        )

    def get_topk_tokens_and_logits_with_fallback(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        head = self._sm70_target_head or self.lm_head
        return self.logits_processor.get_topk_tokens_and_logits_with_fallback(
            head, hidden_states, top_k
        )

    def get_compact_target_probe_with_fallback(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        head = self._sm70_target_head or self.lm_head
        return self.logits_processor.get_compact_target_probe_with_fallback(
            head, hidden_states, top_k
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights)


class Qwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _mark_default_sm70_dense_modules(
            self, vllm_config.parallel_config.tensor_parallel_size
        )


class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase, QwenNextMixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Qwen3.5 MoE variants have not accepted the generic dense FP16
        # TurboMind path for all projections. Keep the 0.0.3 safety default:
        # forbid it unless an explicit MoE-only suffix allowlist is provided.
        allowlist = _parse_sm70_moe_dense_allowlist(
            vllm_config.kernel_config.layer_execution
        )
        for module in self.modules():
            module._sm70_f16_forbidden = True
            if allowlist:
                module_prefix = getattr(module, "prefix", "")
                if module_prefix and module_prefix.rsplit(".", 1)[-1] in allowlist:
                    module._sm70_f16_forbidden = False
        if vllm_config.kernel_config.layer_execution.dense_f16 or allowlist is not None:
            logger.info_once(
                "SM70 dense fp16 fast path is disabled for Qwen3.5 MoE "
                "modules except VLLM_SM70_MOE_DENSE_ALLOWLIST=%s.",
                ",".join(sorted(allowlist)) if allowlist else "",
                scope="local",
            )

        # set MoE hyperparameters
        self.set_moe_parameters()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


########################################################
# Qwen3_5-Dense
########################################################


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5ForConditionalGeneration(
    Qwen3VLForConditionalGeneration, Qwen3_5HybridState
):
    # Qwen3.5 does not support multimodal pruning (EVS).
    supports_multimodal_pruning = False

    packed_modules_mapping = Qwen3VLForConditionalGeneration.packed_modules_mapping | {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # protocols have not __init__ method, so we need to use nn.Module.__init__
        nn.Module.__init__(self)
        config: Qwen3_5Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        # Qwen3.5 does not support multimodal pruning (EVS) or DeepStack.
        self.is_multimodal_pruning_enabled = False
        self.use_deepstack = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal)

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def recompute_mrope_positions(self, *args, **kwargs):
        raise NotImplementedError(
            "Qwen3.5 does not support multimodal pruning (EVS). "
            "recompute_mrope_positions should never be called."
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Run forward pass for Qwen3.5.

        Args:
            input_ids: Flattened (concatenated) input_ids corresponding to a
                batch.
            positions: Flattened (concatenated) position ids corresponding to a
                batch.
                **NOTE**: If mrope is enabled (default setting for Qwen3VL
                opensource models), the shape will be `(3, seq_len)`,
                otherwise it will be `(seq_len,).
            intermediate_tensors: Intermediate tensors from previous pipeline
                stages.
            inputs_embeds: Pre-computed input embeddings.
            **kwargs: Additional keyword arguments including:
                - pixel_values: Pixel values to be fed to a model.
                    `None` if no images are passed.
                - image_grid_thw: Tensor `(n_images, 3)` of image 3D grid in
                    LLM. `None` if no images are passed.
                - pixel_values_videos: Pixel values of videos to be fed to a
                    model. `None` if no videos are passed.
                - video_grid_thw: Tensor `(n_videos, 3)` of video 3D grid in
                    LLM. `None` if no videos are passed.
        """

        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return hidden_states

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_top_tokens(hidden_states)

    def prepare_loaded_linear_weights(self) -> None:
        self.language_model.prepare_loaded_linear_weights()

    def get_topk_tokens_and_logits(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_topk_tokens_and_logits(
            hidden_states,
            top_k,
        )

    def get_topk_tokens_and_logits_with_fallback(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        return self.language_model.get_topk_tokens_and_logits_with_fallback(
            hidden_states, top_k
        )

    def get_compact_target_probe_with_fallback(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        return self.language_model.get_compact_target_probe_with_fallback(
            hidden_states, top_k
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["mtp."],
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


########################################################
# Qwen3_5-MoE
########################################################


class Qwen3_5_MoeMixtureOfExperts(MixtureOfExperts):
    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.language_model.model.layers:
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_moe_parameters(self):
        self.expert_weights = []

        self.moe_layers = []
        example_moe = None
        for layer in self.language_model.model.layers:
            if isinstance(layer, Qwen3_5DecoderLayer) and isinstance(
                layer.mlp, Qwen3NextSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_moe is None:
            raise RuntimeError(
                "No Qwen3_5 layer found in the language_model.model.layers."
            )

        # Set MoE hyperparameters
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeForConditionalGeneration(
    Qwen3_5ForConditionalGeneration, Qwen3_5_MoeMixtureOfExperts
):
    # For MoE LoRA weights loading
    is_3d_moe_weight: bool = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # protocols have not __init__ method, so we need to use nn.Module.__init__
        nn.Module.__init__(self)
        config: Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        # Qwen3.5 does not support multimodal pruning (EVS) or DeepStack.
        self.is_multimodal_pruning_enabled = False
        self.use_deepstack = False

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        # set MoE hyperparameters
        self.set_moe_parameters()
