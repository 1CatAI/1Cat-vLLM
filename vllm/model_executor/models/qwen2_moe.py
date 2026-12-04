# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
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
"""Inference-only Qwen2MoE model compatible with HuggingFace weights."""

from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen2MoeConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.sm70_decode_graph import (
    is_sm70_decode_graph_compiling,
    use_sm70_decode_graph_semantics,
)
from vllm.config import CacheConfig, VllmConfig
from vllm.config.execution_policy import layer_policy
from vllm.config.sm70_runtime import capture_runtime_trace
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoE,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .interfaces import SupportsLoRA, SupportsPP
from .utils import (
    AutoWeightsLoader,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)

_SM70_FUSED_SHARED_GATE_MAX_TOKENS = 16
# One gate block per row: concurrent MTP4 verification up to 16 requests.
_SM70_BATCH_SHARED_GATE_MAX_TOKENS = 80


def _sm70_dump_qwen_mlp_tensor(
    label: str,
    layer_idx: int | None,
    tensor: torch.Tensor,
) -> torch.Tensor:
    if layer_idx is None:
        return tensor
    # This diagnostic piggybacks on qwen3_next's graph-buffer dump path. It is
    # intentionally env-gated so normal model execution is unchanged.
    if not capture_runtime_trace().qwen_mlp_internals:
        return tensor
    from vllm.model_executor.models.qwen3_next import _sm70_dump_qwen_layer_tensor

    return _sm70_dump_qwen_layer_tensor(label, layer_idx, "mlp", tensor)


def _sm70_force_shared_expert_silu_custom_op(prefix: str) -> bool:
    if ".shared_expert" not in prefix:
        return False
    if not current_platform.is_cuda():
        return False
    try:
        return current_platform.is_device_capability((7, 0))
    except RuntimeError:
        return False


def _sm70_fused_shared_expert_gate_shape_supported(
    x: torch.Tensor,
    out: torch.Tensor,
    max_tokens: int = _SM70_FUSED_SHARED_GATE_MAX_TOKENS,
) -> bool:
    """Shared shape gate for the fused gate kernels (row bound per kernel)."""
    return bool(
        x.ndim == 2
        and out.ndim == 2
        and 0 < x.shape[0] <= max_tokens
        and out.shape[0] == x.shape[0]
        and x.shape[1] in (2048, 2560)
        and out.shape[1] == x.shape[1]
        and x.is_contiguous()
        and out.is_contiguous()
        and x.dtype == torch.float16
        and out.dtype == torch.float16
    )


def _sm70_fused_shared_expert_gate_module_supported(
    gate_up_proj: torch.nn.Module,
    down_proj: torch.nn.Module,
) -> bool:
    """Match the local TP projection shape used by the native gate kernel."""
    k_down = int(getattr(down_proj, "input_size_per_partition", 0))
    hidden_in = int(getattr(gate_up_proj, "input_size_per_partition", 0))
    hidden_out = int(getattr(down_proj, "output_size_per_partition", 0))
    valid_pair = (hidden_in == 2560 and k_down in (160, 320, 640)) or (
        hidden_in == 2048 and k_down in (128, 256, 512)
    )
    return bool(
        valid_pair
        and hidden_out == hidden_in
        and tuple(getattr(gate_up_proj, "output_partition_sizes", ()))
        == (k_down, k_down)
    )


class Qwen2MoeMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        expert_gate: torch.nn.Linear | None = None,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = extract_layer_index(prefix)
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul(
            enforce_enable=_sm70_force_shared_expert_silu_custom_op(prefix)
        )
        self.expert_gate = expert_gate
        self._sm70_exact_shared_expert_gate = (
            layer_policy().value("shared_gate_fusion")
            and expert_gate is not None
            and prefix.endswith(".mlp.shared_expert")
            and _sm70_fused_shared_expert_gate_module_supported(
                self.gate_up_proj,
                self.down_proj,
            )
            and not reduce_results
            and _sm70_force_shared_expert_silu_custom_op(prefix)
        )
        if self._sm70_exact_shared_expert_gate:
            logger.info_once(
                "SM70 Qwen3Next exact single-token shared-expert gate enabled."
            )
        self._sm70_batch_shared_expert_gate = False
        if self._sm70_exact_shared_expert_gate and layer_policy().batch_fastpath:
            from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import (
                _batch_runtime_contract,
            )

            self._sm70_batch_shared_expert_gate = _batch_runtime_contract()

    def forward(self, x):
        from vllm.model_executor.layers.quantization.gguf_dense_hmma import (
            maybe_apply_shared_expert,
        )

        segment_out = maybe_apply_shared_expert(self, x)
        if segment_out is not None:
            return segment_out
        x = _sm70_dump_qwen_mlp_tensor("mlp_input", self.layer_idx, x)
        fused_act = getattr(self.gate_up_proj, "forward_fused_silu_and_mul", None)
        out = fused_act(x) if fused_act is not None else None
        if (
            out is None
            and not is_sm70_decode_graph_compiling()
            and self.expert_gate is not None
            and (
                self._sm70_exact_shared_expert_gate
                or (
                    not getattr(self.down_proj, "reduce_results", False)
                    or get_tensor_model_parallel_world_size() == 1
                )
            )
            and type(getattr(self.down_proj, "quant_method", None))
            is UnquantizedLinearMethod
            and getattr(self.gate_up_proj, "bias", None) is None
            and getattr(self.down_proj, "bias", None) is None
            and getattr(self.expert_gate, "bias", None) is None
            and not torch.backends.cuda.matmul.allow_fp16_accumulation
            and not capture_runtime_trace().qwen_mlp_internals
            and x.ndim == 2
            and x.shape[0] > 64
            and x.shape[1] in (2048, 2560)
            and x.is_cuda
            and x.dtype == torch.float16
        ):
            gu_w = getattr(self.gate_up_proj, "weight", None)
            dn_w = getattr(self.down_proj, "weight", None)
            gt_w = getattr(self.expert_gate, "weight", None)
            h_dim = int(x.shape[1])
            if (
                isinstance(gu_w, torch.Tensor)
                and isinstance(dn_w, torch.Tensor)
                and isinstance(gt_w, torch.Tensor)
                and gu_w.ndim == dn_w.ndim == gt_w.ndim == 2
                and gu_w.shape[1] == h_dim
                and (gu_w.shape[0] & 1) == 0
                and dn_w.shape == (h_dim, gu_w.shape[0] // 2)
                and gt_w.shape == (1, h_dim)
                and gu_w.dtype == dn_w.dtype == gt_w.dtype == torch.float16
            ):
                from vllm._sm70_flashnext_prefill_ops import (
                    has_sm70_flashnext_prefill_ops,
                )

                if has_sm70_flashnext_prefill_ops():
                    return torch.ops.vllm.qwen38_fn_shared_expert_prefill(
                        x,
                        gu_w,
                        dn_w,
                        gt_w,
                        bool(self._sm70_batch_shared_expert_gate),
                        bool(getattr(self, "_fn_defer_gate_to_moe", False)),
                    )
        if out is None:
            gate_up, _ = self.gate_up_proj(x)
            gate_up = _sm70_dump_qwen_mlp_tensor("mlp_gate_up", self.layer_idx, gate_up)
            out = self.act_fn(gate_up)
        out = _sm70_dump_qwen_mlp_tensor("mlp_silu_out", self.layer_idx, out)
        used_exact_gate = False
        down_weight = getattr(self.down_proj, "weight", None)
        gate_weight = (
            getattr(self.expert_gate, "weight", None)
            if self.expert_gate is not None
            else None
        )
        if (
            self._sm70_exact_shared_expert_gate
            and type(getattr(self.down_proj, "quant_method", None))
            is UnquantizedLinearMethod
            and getattr(self.down_proj, "bias", None) is None
            and isinstance(down_weight, torch.Tensor)
            and isinstance(gate_weight, torch.Tensor)
            and not torch.backends.cuda.matmul.allow_fp16_accumulation
            and not capture_runtime_trace().qwen_mlp_internals
            and x.ndim == 2
            and out.ndim == 2
            and (
                (x.shape[1] == 2560 and out.shape[1] in (160, 320, 640))
                or (x.shape[1] == 2048 and out.shape[1] in (128, 256, 512))
            )
            and down_weight.shape == (x.shape[1], out.shape[1])
            and gate_weight.shape == (1, x.shape[1])
            and x.is_cuda
            and out.is_cuda
            and down_weight.is_cuda
            and gate_weight.is_cuda
            and x.dtype
            == out.dtype
            == down_weight.dtype
            == gate_weight.dtype
            == torch.float16
        ):
            from vllm import _sm70_ops as sm70_ops

            if sm70_ops.has_qwen38_shared_down_gated():
                import vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv  # noqa: F401

                out = torch.ops.vllm.qwen38_sm70_shared_down_gated(
                    x,
                    out,
                    down_weight,
                    gate_weight,
                    bool(
                        self._sm70_batch_shared_expert_gate
                        and use_sm70_decode_graph_semantics()
                    ),
                )
                used_exact_gate = True
        if not used_exact_gate:
            out, _ = self.down_proj(out)
            out = _sm70_dump_qwen_mlp_tensor("mlp_down_out", self.layer_idx, out)

        if (
            not used_exact_gate
            and self._sm70_exact_shared_expert_gate
            and (
                x.shape[0] == 1
                or (
                    self._sm70_batch_shared_expert_gate
                    and use_sm70_decode_graph_semantics()
                    and x.shape[0] <= _SM70_BATCH_SHARED_GATE_MAX_TOKENS
                )
            )
            and _sm70_fused_shared_expert_gate_shape_supported(
                x, out, _SM70_BATCH_SHARED_GATE_MAX_TOKENS
            )
        ):
            from vllm import _sm70_ops as sm70_ops

            assert self.expert_gate is not None
            gate_weight = self.expert_gate.weight
            if (
                x.shape[1] == 2048
                and x.shape[0] <= 64
                and gate_weight.dtype == torch.float16
                and gate_weight.is_contiguous()
                and x.data_ptr() % 16 == 0
                and out.data_ptr() % 16 == 0
                and gate_weight.data_ptr() % 16 == 0
                and hasattr(torch.ops._C, "qwen38_shared_gate_dot_mul_sm70_out")
            ):
                torch.ops._C.qwen38_shared_gate_dot_mul_sm70_out(out, x, gate_weight)
                used_exact_gate = True
            elif x.shape[1] == 2560 and sm70_ops.has_qwen38_shared_gate_exact():
                if (
                    gate_weight.dtype != torch.float16
                    or not gate_weight.is_contiguous()
                ):
                    raise RuntimeError(
                        "SM70 Qwen3.8 exact shared-expert gate requires a "
                        "contiguous FP16 gate weight."
                    )
                logger.info_once("SM70 Qwen3.8 exact shared-expert gate path enabled.")
                sm70_ops.qwen38_shared_gate_exact_out(out, x, gate_weight)
                used_exact_gate = True
        if (
            self.expert_gate is not None
            and not used_exact_gate
            and x.shape[0] > 1
            and not capture_runtime_trace().qwen_mlp_internals
            and x.is_cuda
            and out.is_cuda
            and x.ndim == 2
            and out.ndim == 2
            and x.shape[1] == 2560
            and out.shape == x.shape
            and x.dtype == out.dtype == torch.float16
            and getattr(self.expert_gate, "bias", None) is None
            and isinstance(getattr(self.expert_gate, "weight", None), torch.Tensor)
            and self.expert_gate.weight.shape == (1, 2560)
            and self.expert_gate.weight.dtype == torch.float16
            and self.expert_gate.weight.is_cuda
        ):
            from vllm._sm70_flashnext_prefill_ops import (
                has_sm70_flashnext_prefill_ops,
            )

            if has_sm70_flashnext_prefill_ops():
                out = torch.ops.vllm.qwen38_fn_shared_gate_dot_mul(
                    out.contiguous(),
                    x.contiguous(),
                    self.expert_gate.weight.contiguous(),
                )
                out = _sm70_dump_qwen_mlp_tensor(
                    "mlp_after_expert_gate", self.layer_idx, out
                )
                used_exact_gate = True
        if self.expert_gate is not None and not used_exact_gate:
            expert_gate = self.expert_gate(x)[0]
            expert_gate = _sm70_dump_qwen_mlp_tensor(
                "mlp_expert_gate", self.layer_idx, expert_gate
            )
            used_batch_epilogue = False
            if (
                self._sm70_batch_shared_expert_gate
                and use_sm70_decode_graph_semantics()
                and x.shape[0] > 1
                and _sm70_fused_shared_expert_gate_shape_supported(x, out)
            ):
                from vllm import _sm70_ops as sm70_ops

                if sm70_ops.has_qwen38_shared_gate_sigmoid_mul():
                    sm70_ops.qwen38_shared_gate_sigmoid_mul_out(out, expert_gate)
                    used_batch_epilogue = True
                    logger.info_once(
                        "SM70 Qwen3.8 batch shared-expert sigmoid/multiply "
                        "fusion enabled (linear unchanged)."
                    )
            if not used_batch_epilogue and (
                getattr(self.gate_up_proj, "_sm70_mtp_prepare_shared_batch", False)
                and use_sm70_decode_graph_semantics()
            ):
                out = torch.ops.vllm.qwen38_sm70_shared_gate_mul(expert_gate, out)
                used_batch_epilogue = True
            if (
                not used_batch_epilogue
                and x.shape[0] > 1
                and out.is_cuda
                and out.ndim == 2
                and out.shape[1] == 2560
                and out.dtype == torch.float16
                and expert_gate.ndim == 2
                and expert_gate.shape[1] == 1
                and expert_gate.dtype == torch.float16
            ):
                from vllm._sm70_flashnext_prefill_ops import (
                    has_sm70_flashnext_prefill_ops,
                )

                if has_sm70_flashnext_prefill_ops():
                    out = torch.ops.vllm.qwen38_fn_shared_gate_mul(
                        out.contiguous(), expert_gate.contiguous()
                    )
                    used_batch_epilogue = True
            if not used_batch_epilogue:
                expert_gate = F.sigmoid(expert_gate)
                expert_gate = _sm70_dump_qwen_mlp_tensor(
                    "mlp_expert_gate_sigmoid", self.layer_idx, expert_gate
                )
                out = expert_gate * out
            out = _sm70_dump_qwen_mlp_tensor(
                "mlp_after_expert_gate", self.layer_idx, out
            )

        if used_exact_gate:
            out = _sm70_dump_qwen_mlp_tensor(
                "mlp_after_expert_gate", self.layer_idx, out
            )

        return out


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config: Qwen2MoeConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )

        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )

        if config.shared_expert_intermediate_size > 0:
            self.shared_expert = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                prefix=f"{prefix}.shared_expert",
            )
        else:
            self.shared_expert = None

        self.experts = FusedMoE(
            shared_experts=self.shared_expert,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)

        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )

        return final_hidden_states.view(orig_shape)


class Qwen2MoeAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict[str, Any] | None = None,
        max_position_embeddings: int = 8192,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        dual_chunk_attention_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings
        self.dual_chunk_attention_config = dual_chunk_attention_config

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            **{
                "layer_idx": extract_layer_index(prefix),
                "dual_chunk_attention_config": dual_chunk_attention_config,
            }
            if dual_chunk_attention_config
            else {},
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen2MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2MoeConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_parameters=config.rope_parameters,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            dual_chunk_attention_config=dual_chunk_attention_config,
        )

        # Note: Qwen/Qwen2-57B-A14B-Instruct does not have
        # `mlp_only_layers` in the config.
        layer_idx = extract_layer_index(prefix)
        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        if (layer_idx not in mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen2MoeSparseMoeBlock(
                config=config, quant_config=quant_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> torch.Tensor:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class Qwen2MoeModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.vocab_size = config.vocab_size
        self.config = config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Qwen2MoeDecoderLayer(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        expert_params_mapping = self.get_expert_mapping()
        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if (
                    name.endswith(".bias") or name.endswith("_bias")
                ) and name not in params_dict:
                    continue
                # Skip layers on other devices.
                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)

                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias") or name.endswith("_bias")
                    ) and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias") or name.endswith("_bias")
                    ) and name not in params_dict:
                        continue
                    # Skip layers on other devices.
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Remapping the name of FP8 kv-scale.
                    if name.endswith("kv_scale"):
                        remapped_kv_scale_name = name.replace(
                            ".kv_scale", ".attn.kv_scale"
                        )
                        if remapped_kv_scale_name not in params_dict:
                            logger.warning_once(
                                "Found kv_scale in the checkpoint (e.g. %s), but not found the expected name in the model (e.g. %s). kv_scale is not loaded.",  #  noqa: E501
                                name,
                                remapped_kv_scale_name,
                            )
                            continue
                        else:
                            name = remapped_kv_scale_name
                    # GGUF: make sure that shared_expert_gate is a 2D tensor.
                    if (
                        "mlp.shared_expert_gate" in name
                        and len(loaded_weight.shape) == 1
                    ):
                        loaded_weight = loaded_weight[None, :]
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class Qwen2MoeForCausalLM(nn.Module, SupportsPP, SupportsLoRA):
    fall_back_to_pt_during_load = False
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ]
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        # Only perform the following mapping when Qwen2MoeMLP exists
        if (
            getattr(config, "mlp_only_layers", [])
            or config.shared_expert_intermediate_size > 0
        ):
            self.packed_modules_mapping["gate_up_proj"] = ["gate_proj", "up_proj"]

        self.model = Qwen2MoeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
