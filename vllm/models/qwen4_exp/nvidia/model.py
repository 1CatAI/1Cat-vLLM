# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

import copy
from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch
from torch import nn

from vllm._sm70_flashnext_prefill_ops import maybe_fused_moe_router_shared_prefill
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.config.compilation import DynamicShapesType
from vllm.config.execution_policy import communication_policy, graph_policy
from vllm.config.sm70_sparse import sparse_policy
from vllm.distributed import get_pp_group, tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.ple_offload_layer import is_offload_process
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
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
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..config import Qwen4ExpConfig
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .sm70_fp16_gemv import enable_qwen38_sm70_fp16_gemv
from .sm70_fp16_hc import enable_qwen38_sm70_fp16_fused_hc

try:
    from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
except ModuleNotFoundError as exc:
    # The Blackwell-only CuTe DSL helper is absent from the 1Cat SM70 tree.
    if exc.name != "vllm.model_executor.kernels.linear.cute_dsl":
        raise

    def enable_qwen4_exp_low_latency_gemm(
        module: nn.Module, dtype: torch.dtype
    ) -> None:
        del module, dtype


from ..common.ple import is_ple_checkpoint_shard
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention

logger = init_logger(__name__)


@torch.compiler.assume_constant_result
def cublas_fp16_accumulation() -> bool:
    """The process-wide cuBLAS FP16-accumulation flag, constant under Dynamo
    (whose tracer cannot call its C getter)."""
    return bool(torch.backends.cuda.matmul.allow_fp16_accumulation)


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen4Exp ModelOpt-FP4."""

    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's invalid-until-loaded ``k_scale``/``v_scale`` slots.
    """

    scale_suffixes = {
        "k_proj.k_scale": "k_scale",
        "k_proj.output_scale": "k_scale",
        "attn.k_scale": "k_scale",
        "attn._k_scale": "k_scale",
        "k_scale": "k_scale",
        "_k_scale": "k_scale",
        "v_proj.v_scale": "v_scale",
        "v_proj.output_scale": "v_scale",
        "attn.v_scale": "v_scale",
        "attn._v_scale": "v_scale",
        "v_scale": "v_scale",
        "_v_scale": "v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]


def _validate_qsa_e4m3_scale_load(
    required_scales: set[str], loaded: set[str], cache_dtype: str
) -> set[str]:
    if cache_dtype not in ("fp8", "fp8_e4m3"):
        return set()
    missing_scales = sorted(required_scales - loaded)
    if not missing_scales:
        return set()
    if sparse_policy().value("qsa_strict_scales"):
        raise ValueError(
            "QSA E4M3 scale overlay is incomplete; refusing to start. "
            f"Loaded {len(required_scales) - len(missing_scales)}/"
            f"{len(required_scales)} local K/V scales. Missing: "
            + ", ".join(missing_scales)
        )
    # An uncalibrated checkpoint has no k_scale/v_scale at all; the loader
    # already ignores them by design. Serve it on the module's 1.0 defaults
    # rather than refusing, and say plainly what that costs. Set
    # VLLM_QWEN4EXP_QSA_E4M3_STRICT_SCALES=1 to keep the old hard failure.
    logger.warning_once(
        "QSA E4M3 scale overlay is incomplete: %d/%d local K/V scales loaded. "
        "Falling back to unit scales for the missing layers, which can "
        "saturate FP8 E4M3 values that a calibrated overlay would rescale. "
        "Missing: %s",
        len(required_scales) - len(missing_scales),
        len(required_scales),
        ", ".join(missing_scales[:8]) + (" ..." if len(missing_scales) > 8 else ""),
    )
    return set(missing_scales)


def _finalize_qsa_e4m3_scale_load(
    model: nn.Module,
    loaded: set[str],
    cache_dtype: str,
    *,
    require_calibrated_speculative_draft: bool = False,
    require_calibrated_target: bool = False,
) -> None:
    if cache_dtype not in ("fp8", "fp8_e4m3"):
        return
    # The dedicated PLE process builds the complete model structure on meta but
    # intentionally streams only the PLE subtree from the checkpoint. It never
    # executes QSA forward; the GPU workers own and validate the main KV cache.
    if is_offload_process():
        return
    qsa_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpQSAAttention)
    }
    required_scales = {
        f"{name}.{kind}_scale" for name in qsa_modules for kind in ("k", "v")
    }
    missing_scales = required_scales - loaded
    if require_calibrated_target and missing_scales:
        raise ValueError(
            "Automatically selected QSA E4M3 requires complete calibrated "
            "K/V scales; refusing to start. Missing: "
            + ", ".join(sorted(missing_scales))
        )
    if require_calibrated_speculative_draft and missing_scales:
        raise ValueError(
            "QSA E4M3 speculative draft scale overlay is incomplete; refusing "
            "to use unit scales after qualification showed invalid proposals. "
            "Provide calibrated draft K/V scales or keep the draft cache in "
            "FP16. Loaded "
            f"{len(required_scales) - len(missing_scales)}/"
            f"{len(required_scales)} draft K/V scales. Missing: "
            + ", ".join(sorted(missing_scales))
        )
    missing_scales = _validate_qsa_e4m3_scale_load(required_scales, loaded, cache_dtype)
    if not missing_scales:
        logger.info_once(
            "QSA E4M3 calibrated scale gate passed: loaded %d/%d K/V scales.",
            len(required_scales),
            len(required_scales),
        )
    for name, module in qsa_modules.items():
        uncovered = any(f"{name}.{kind}_scale" in missing_scales for kind in ("k", "v"))
        if uncovered:
            module.adopt_default_kv_scales()
        else:
            module.validate_loaded_kv_scales()


# The checkpoint keeps down and injection projections separate; runtime packs
# them into adjacent logical shards of one MergedColumnParallelLinear.
_HC_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
    }
)

_QWEN3_5_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
        ".mlp.up_proj": (".mlp.gate_up_proj", 1),
        ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
        ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
        ".in_proj_z": (".in_proj_qkvz", 3),
        ".in_proj_b": (".in_proj_ba", 0),
        ".in_proj_a": (".in_proj_ba", 1),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        # Qwen3Next loads expert tensors manually in this private tree, so its
        # FusedMoE does not receive the mapping required by AutoWeightsLoader.
        # Qwen4Exp uses recursive loading and must attach that mapping here.
        self.experts.expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.n_routed_experts,
            num_redundant_experts=self.n_redundant_experts,
            include_fused=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        fused_name = getattr(self, "_sm70_hcx_fused_moe_name", None)
        if fused_name is not None and not self.is_sequence_parallel:
            from vllm.compilation.sm70_decode_graph import (
                use_sm70_decode_graph_semantics,
            )

            if use_sm70_decode_graph_semantics():
                return torch.ops.vllm.qwen38_sm70_fused_moe_decode(
                    hidden_states.view(-1, hidden_states.shape[-1]),
                    fused_name,
                )
        return super().forward(hidden_states)

    def forward_partials(
        self, hidden_states: torch.Tensor, *, hc_sequence_parallel: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Leave large HC-prefill contributions separate until the row owner."""
        fused_name = getattr(self, "_sm70_hcx_fused_moe_name", None)
        # The row owner consumes the routed and shared planes (or their
        # prestaged IPC slot). The decode op returns a single summed plane.
        if (
            fused_name is not None
            and not self.is_sequence_parallel
            and not hc_sequence_parallel
        ):
            from vllm.compilation.sm70_decode_graph import (
                use_sm70_decode_graph_semantics,
            )

            if use_sm70_decode_graph_semantics():
                return (
                    torch.ops.vllm.qwen38_sm70_fused_moe_decode(
                        hidden_states.view(-1, hidden_states.shape[-1]),
                        fused_name,
                    ),
                    None,
                )
        if self.experts.is_internal_router:
            router_logits = hidden_states
        else:
            router_logits = maybe_fused_moe_router_shared_prefill(
                hidden_states, self.gate, self.shared_expert
            )
            if router_logits is None:
                if not torch.compiler.is_compiling():
                    from vllm._sm70_flashnext_prefill_ops import (
                        wait_hc_ag_peers_if_needed,
                    )

                    wait_hc_ag_peers_if_needed(hidden_states)
                router_logits = self.gate(hidden_states)[0]
        return self.experts.forward_partials(hidden_states, router_logits)


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        dcp_local_indices_buffer: torch.Tensor | None = None,
        dcp_partial_output_buffer: torch.Tensor | None = None,
        dcp_partial_lse_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type == "full_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                    dcp_local_indices_buffer=dcp_local_indices_buffer,
                    dcp_partial_output_buffer=dcp_partial_output_buffer,
                    dcp_partial_lse_buffer=dcp_partial_lse_buffer,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        num_experts = getattr(config, "num_experts", 0) or 0
        absolute_layer_id = self.layer_idx + 1
        is_moe_layer = self.layer_idx not in mlp_only_layers and (
            num_experts > 0 and absolute_layer_id % config.decoder_sparse_step == 0
        )
        if is_moe_layer:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=model_config.dtype,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor
        | tuple[torch.Tensor, torch.Tensor | None]
        | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        hc_sequence_parallel: bool = False,
        aux_out: list[torch.Tensor] | None = None,
        aux_tap_mode: str | None = None,
        ple_prefetch_token: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor | None],
        torch.Tensor,
    ]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            from .ple_layer import snapshot_ple_diagnostic

            diagnostic = self.ple._sm70_hcx_diagnostics
            hidden_states = snapshot_ple_diagnostic(
                hidden_states, self.ple.prefix + ":00_before_combine", diagnostic
            )
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                combine = (
                    attn_hc.sequence_parallel_combine
                    if hc_sequence_parallel
                    else attn_hc.combine
                )
                hidden_states = combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            hidden_states = snapshot_ple_diagnostic(
                hidden_states, self.ple.prefix + ":01_after_combine", diagnostic
            )

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            ple_output = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                **({"hc_sequence_parallel": True} if hc_sequence_parallel else {}),
                **(
                    {"prefetch_token": ple_prefetch_token}
                    if ple_prefetch_token is not None
                    else {}
                ),
            )
            hidden_states = hidden_states + ple_output
            hidden_states = snapshot_ple_diagnostic(
                hidden_states, self.ple.prefix + ":09_after_add", diagnostic
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            combine_and_mix = (
                attn_hc.sequence_parallel_combine_and_mix
                if hc_sequence_parallel
                else attn_hc.combine_and_mix
            )
            hidden_states, block_input, injection = combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            mix = attn_hc.sequence_parallel_mix if hc_sequence_parallel else attn_hc.mix
            hidden_states, block_input, injection = mix(hidden_states)

        if hc_sequence_parallel:
            block_input = block_input[: positions.shape[-1]]
        if aux_out is not None and aux_tap_mode != "mlp_input":
            if aux_tap_mode == "block_input":
                if hc_sequence_parallel:
                    from .sm70_hc_prefill_peer import hc_sequence_snapshot

                    # Subsequent layers reuse the peer gather bank. Consume the
                    # owned copy here as well so the copy precedes that reuse.
                    block_input = hc_sequence_snapshot(block_input)
                aux_out.append(block_input)
            else:
                if aux_tap_mode == "hc_sum":
                    tapped = hidden_states.view(
                        -1, self.config.hc_count, self.config.hidden_size
                    ).sum(dim=1)
                elif aux_tap_mode == "stream0":
                    tapped = hidden_states[:, : self.config.hidden_size]
                elif aux_tap_mode == "hc_norm_mean":
                    tapped = (
                        attn_hc.hc_norm(hidden_states)
                        .view(-1, self.config.hc_count, self.config.hidden_size)
                        .mean(dim=1)
                    )
                else:
                    tapped = hidden_states.view(
                        -1, self.config.hc_count, self.config.hidden_size
                    ).mean(dim=1)
                if hc_sequence_parallel:
                    tapped = tensor_model_parallel_all_gather(tapped, dim=0)[
                        : positions.shape[-1]
                    ]
                aux_out.append(tapped)
        if self.layer_type == "linear_attention":
            use_direct_attention_output = (
                (hc_sequence_parallel or communication_policy().long_prefill_norm)
                and torch.compiler.is_compiling()
            ) or (
                hc_sequence_parallel
                and getattr(self.linear_attn, "output_projection_override", None)
                is not None
            )
            attn_buffer = (
                None if use_direct_attention_output else torch.empty_like(block_input)
            )
            projected_attn_out = self.linear_attn(
                hidden_states=block_input,
                output=attn_buffer,
            )
            if use_direct_attention_output:
                if projected_attn_out is None:
                    raise RuntimeError(
                        "SM70 TP4 fused prefill requires a direct GDN output"
                    )
                attn_out = projected_attn_out
            else:
                assert attn_buffer is not None
                attn_out = attn_buffer
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
                output=None,
                **(
                    {"hc_sequence_parallel": True}
                    if hc_sequence_parallel
                    and isinstance(self.self_attn, Qwen4ExpQSAAttention)
                    else {}
                ),
            )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        mlp_mix = (
            mlp_hc.sequence_parallel_combine_and_mix
            if hc_sequence_parallel
            else mlp_hc.combine_and_mix
        )
        hidden_states, block_input, injection = mlp_mix(
            hidden_states, attn_out, injection
        )
        if hc_sequence_parallel:
            block_input = block_input[: positions.shape[-1]]
        if aux_out is not None and aux_tap_mode == "mlp_input":
            if hc_sequence_parallel:
                from .sm70_hc_prefill_peer import hc_sequence_snapshot

                block_input = hc_sequence_snapshot(block_input)
            aux_out.append(block_input)
        mlp_out = (
            self.mlp.forward_partials(
                block_input, hc_sequence_parallel=hc_sequence_parallel
            )
            if (
                isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                and (
                    getattr(self.mlp_hyper_connection, "_partial_inputs", False)
                    or (
                        hc_sequence_parallel
                        and getattr(
                            self.mlp_hyper_connection, "_prefill_seq_partial", False
                        )
                    )
                )
                and not getattr(
                    getattr(self.mlp.experts, "runner", None),
                    "_fused_output_is_reduced",
                    False,
                )
            )
            else self.mlp(block_input)
        )
        return hidden_states, mlp_out, injection


def enable_sm70_hcx(
    model: nn.Module,
    device: torch.device,
    *,
    fuse_output_projection: bool = True,
    diagnostic: bool = False,
    local_schedule: bool = False,
) -> bool:
    """Leave supported small-M outputs partial; retain larger-batch reductions."""
    from .sm70_hcx import (
        get_hcx_runtime,
        pack_output_projection,
        register_fused_moe_block,
        register_moe_runner,
        register_output_projection,
    )

    runtime = get_hcx_runtime(device)
    runtime.diagnostic = diagnostic
    runtime.local_schedule = local_schedule
    status: dict[str, Any] = dict(
        enabled=False,
        reason=runtime.reason,
        scope="hc_operator_capability",
        min_m=1,
        max_m=8,
        prepared_modules=0,
        deferred_projections=0,
        output_projection_policy="fused" if fuse_output_projection else "separate",
        local_schedule=bool(local_schedule and runtime.enabled and runtime.full),
        large_m_policy="original_projection_and_reduction",
    )
    model.sm70_hcx_status = status
    if not runtime.enabled:
        logger.info_once("SM70 HCX not admitted: %s.", runtime.reason)
        return False
    layers = [
        layer for layer in model.layers if isinstance(layer, Qwen4ExpDecoderLayer)
    ]
    # A dense FFN already reduces its output. Keep its following HC on the
    # original path, rather than changing the dense FFN's reduction policy.
    previous_moe = False
    modules = []
    for layer in layers:
        modules.append(layer.mlp_hyper_connection)
        if previous_moe:
            modules.append(layer.attn_hyper_connection)
        previous_moe = isinstance(layer.mlp, Qwen4ExpSparseMoeBlock)
    for module in modules:
        down = getattr(module.input_mix_weight_down_block_inject, "weight", None)
        up = getattr(module.input_mix_weight_up, "weight", None)
        norm = module.hc_norm.weight
        if not (
            isinstance(down, torch.Tensor)
            and isinstance(up, torch.Tensor)
            and down.dtype == up.dtype == norm.dtype == torch.float16
            and (
                (
                    tuple(down.shape) == (336, 10240)
                    and tuple(up.shape) == (10240, 320)
                    and norm.numel() in (2560, 10240)
                )
                or (
                    tuple(down.shape) == (272, 8192)
                    and tuple(up.shape) == (8192, 256)
                    and norm.numel() in (2048, 8192)
                )
            )
        ):
            status["reason"] = "requires_fp16_dense_hc_weights_and_norm"
            logger.info_once("SM70 HCX not admitted: %s.", status["reason"])
            return False
    previous_moe = False
    prev_layer = None
    for layer in layers:
        attention = (
            layer.linear_attn.out_proj
            if layer.layer_type == "linear_attention"
            else layer.self_attn.o_proj
        )
        attention.reduce_results = False
        planes = (
            pack_output_projection(
                attention,
                allow_h2048_qpn8=bool(runtime.full and runtime.local_schedule),
            )
            if fuse_output_projection
            else None
        )
        width = getattr(attention, "input_size_per_partition", None)
        if planes is not None and planes[0] != width:
            logger.info_once(
                "SM70 HCX o-proj fusion skipped: packed K %d != shard K %s.",
                planes[0],
                width,
            )
            planes = None
        if planes is not None and planes[0] > attention.output_size:
            planes = None
        prefix = f"layer{layer.layer_idx}"
        register_output_projection(prefix, attention, defer=planes is not None)
        attention_module = (
            layer.linear_attn
            if layer.layer_type == "linear_attention"
            else layer.self_attn
        )
        from functools import partial

        from .sm70_hcx import (
            partial_moe_output,
            partial_projection,
            partial_projection_out,
        )

        attention_module.output_projection_override = partial(
            partial_projection, prefix
        )
        attention_module.output_projection_out_override = partial(
            partial_projection_out, prefix
        )
        # QSA still owns its model-specific projection dispatch.
        attention_module.sm70_hcx_projection_name = prefix
        if planes is not None:
            layer.mlp_hyper_connection._hcx_oproj = (attention, *planes)
            status["deferred_projections"] += 1
        if isinstance(layer.mlp, Qwen4ExpSparseMoeBlock):
            runner = layer.mlp.experts.runner
            runner.output_transform = partial(partial_moe_output, prefix)
            layer.mlp.sm70_hcx_packed_outputs = True
            layer.mlp.experts._hc_prefill_peer_consumer = True
            register_moe_runner(prefix, runner)
            if not diagnostic:
                register_fused_moe_block(prefix, layer.mlp)
                layer.mlp._sm70_hcx_fused_moe_name = prefix
        if previous_moe:
            layer.attn_hyper_connection._hcx_moe_payload = True
            # PLE layers call attn_hc.combine() then attn_hc.mix() separately
            # rather than combine_and_mix(), so keep 5D sharded HC storage
            # instead of packing 6D _hcx_down weights that bypass _sharded_hc_project.
            layer.attn_hyper_connection.enable_partial_inputs(
                prefix + ".attn", None if layer.ple is not None else runtime
            )
            if (
                layer.ple is None
                and prev_layer is not None
                and getattr(layer.attn_hyper_connection, "_hcx_1hop", None) is not None
            ):
                prev_layer.mlp._sm70_hcx_direct_push_rt = runtime
            status["prepared_modules"] += 1
        layer.attn_hyper_connection._defer_ag_peers_min_m = 12288
        layer.mlp_hyper_connection.enable_partial_inputs(prefix + ".mlp", runtime)
        layer.mlp_hyper_connection._defer_ag_peers_min_m = (
            2048 if isinstance(layer.mlp, Qwen4ExpSparseMoeBlock) else 0
        )
        status["prepared_modules"] += 1
        previous_moe = isinstance(layer.mlp, Qwen4ExpSparseMoeBlock)
        prev_layer = layer
    if previous_moe and model.hyper_connection_mixer is not None:
        model.hyper_connection_mixer._hcx_moe_payload = True
        model.hyper_connection_mixer.enable_partial_inputs("final", runtime)
        if (
            prev_layer is not None
            and getattr(model.hyper_connection_mixer, "_hcx_1hop", None) is not None
        ):
            prev_layer.mlp._sm70_hcx_direct_push_rt = runtime
    status.update(enabled=True, reason=None)
    logger.info_once("SM70 HCX loaded operator capability: %s.", str(status))
    return True


def attach_sm70_hcx_qpn8_oproj(model: nn.Module) -> int:
    """Attach H=2048 QPN8 output projections to HCX after weight prep completes.

    ``enable_sm70_hcx`` runs during ``load_weights``, before
    ``process_weights_after_loading`` (block-FP8 QPN8) and
    ``prepare_qwen4_sm70_qpn8_inputs`` (row-group INT8 QPN8) populate the packed
    output-projection buffers. Re-scan eligible layers once those buffers exist.
    """
    status = getattr(model, "sm70_hcx_status", None)
    if (
        not isinstance(status, dict)
        or not status.get("enabled")
        or status.get("output_projection_policy") != "fused"
    ):
        return 0
    from .sm70_hcx import (
        current_hcx_runtime,
        pack_output_projection,
        register_output_projection,
    )

    runtime = current_hcx_runtime()
    if runtime is None or not (
        runtime.enabled and runtime.full and runtime.local_schedule
    ):
        return 0
    attached = 0
    for layer in model.layers:
        if not isinstance(layer, Qwen4ExpDecoderLayer):
            continue
        if getattr(layer.mlp_hyper_connection, "_hcx_oproj", None) is not None:
            continue
        attention = (
            layer.linear_attn.out_proj
            if layer.layer_type == "linear_attention"
            else layer.self_attn.o_proj
        )
        planes = pack_output_projection(attention, allow_h2048_qpn8=True)
        width = getattr(attention, "input_size_per_partition", None)
        if planes is None or planes[0] != width or planes[0] > attention.output_size:
            continue
        prefix = f"layer{layer.layer_idx}"
        register_output_projection(prefix, attention, defer=True)
        layer.mlp_hyper_connection._hcx_oproj = (attention, *planes)
        status["deferred_projections"] = int(status.get("deferred_projections", 0)) + 1
        attached += 1
    if attached:
        logger.info_once(
            "SM70 HCX attached %d deferred H=2048 QPN8 output projections "
            "(total deferred=%d).",
            attached,
            status["deferred_projections"],
        )
    return attached


def enable_sm70_ll_partial_hc(model: nn.Module) -> bool:
    """Wire TP4 full-mesh LL fused allreduce_combine_norm for HC4 H=2048."""
    from functools import partial

    from .sm70_hcx import (
        get_ll_allreduce_comm,
        partial_moe_output,
        partial_projection,
        partial_projection_out,
        register_fused_moe_block,
        register_moe_runner,
        register_output_projection,
    )

    comm = get_ll_allreduce_comm()
    if comm is None:
        return False
    layers = [
        layer for layer in model.layers if isinstance(layer, Qwen4ExpDecoderLayer)
    ]
    if not layers:
        return False
    previous_moe = False
    modules = []
    for layer in layers:
        modules.append(layer.mlp_hyper_connection)
        if previous_moe:
            modules.append(layer.attn_hyper_connection)
        previous_moe = isinstance(layer.mlp, Qwen4ExpSparseMoeBlock)
    for module in modules:
        down = getattr(module.input_mix_weight_down_block_inject, "weight", None)
        up = getattr(module.input_mix_weight_up, "weight", None)
        norm = module.hc_norm.weight
        if not (
            isinstance(down, torch.Tensor)
            and isinstance(up, torch.Tensor)
            and down.dtype == up.dtype == norm.dtype == torch.float16
            and tuple(down.shape) == (272, 8192)
            and tuple(up.shape) == (8192, 256)
            and norm.numel() in (2048, 8192)
        ):
            return False
    previous_moe = False
    prepared = 0
    for layer in layers:
        attention = (
            layer.linear_attn.out_proj
            if layer.layer_type == "linear_attention"
            else layer.self_attn.o_proj
        )
        attention.reduce_results = False
        prefix = f"layer{layer.layer_idx}"
        register_output_projection(prefix, attention, defer=False)
        attention_module = (
            layer.linear_attn
            if layer.layer_type == "linear_attention"
            else layer.self_attn
        )
        attention_module.output_projection_override = partial(
            partial_projection, prefix
        )
        attention_module.output_projection_out_override = partial(
            partial_projection_out, prefix
        )
        attention_module.sm70_hcx_projection_name = prefix
        if isinstance(layer.mlp, Qwen4ExpSparseMoeBlock):
            runner = layer.mlp.experts.runner
            runner.output_transform = partial(partial_moe_output, prefix)
            layer.mlp.sm70_hcx_packed_outputs = True
            layer.mlp.experts._hc_prefill_peer_consumer = True
            register_moe_runner(prefix, runner)
            register_fused_moe_block(prefix, layer.mlp)
            layer.mlp._sm70_hcx_fused_moe_name = prefix
        if previous_moe:
            layer.attn_hyper_connection._hcx_moe_payload = True
            layer.attn_hyper_connection.enable_partial_inputs(prefix + ".attn", None)
            prepared += 1
        layer.mlp_hyper_connection.enable_partial_inputs(prefix + ".mlp", None)
        prepared += 1
        previous_moe = isinstance(layer.mlp, Qwen4ExpSparseMoeBlock)
    if previous_moe and model.hyper_connection_mixer is not None:
        model.hyper_connection_mixer._hcx_moe_payload = True
        model.hyper_connection_mixer.enable_partial_inputs("final", None)
    logger.info_once(
        "SM70 TP4 LL fused allreduce+combine+norm enabled for %d HC4 H=2048 modules.",
        prepared,
    )
    return True


def _enable_qwen4_prefill_sequence_partials(model: nn.Module) -> bool:
    """Defer TP all-reduce into ReduceScatter during HC sequence-parallel prefill.

    Unlike ``enable_sm70_hcx``, decode paths (``hc_sequence_parallel=False``)
    retain their unmodified all-reduce and MoE execution paths.
    """
    from functools import partial

    from .sm70_hcx import (
        partial_projection,
        partial_projection_out,
        register_output_projection,
    )

    layers = [
        layer for layer in model.layers if isinstance(layer, Qwen4ExpDecoderLayer)
    ]
    if not layers:
        return False
    is_h2048 = int(getattr(layers[0].config, "hidden_size", 0) or 0) == 2048
    previous_moe = False
    for layer in layers:
        already_partial = getattr(layer.mlp_hyper_connection, "_partial_inputs", False)
        if not already_partial:
            attention = (
                layer.linear_attn.out_proj
                if layer.layer_type == "linear_attention"
                else layer.self_attn.o_proj
            )
            attention.reduce_results = False
            prefix = f"qwen4_sp_layer{layer.layer_idx}"
            register_output_projection(
                prefix, attention, defer=False, prefill_only=True
            )
            attention_module = (
                layer.linear_attn
                if layer.layer_type == "linear_attention"
                else layer.self_attn
            )
            attention_module.output_projection_override = partial(
                partial_projection, prefix
            )
            attention_module.output_projection_out_override = partial(
                partial_projection_out, prefix
            )
            attention_module.sm70_hcx_projection_name = prefix
            layer.mlp_hyper_connection._prefill_seq_partial = True
            if previous_moe:
                layer.attn_hyper_connection._prefill_seq_partial = True
        if is_h2048 and layer.layer_type in ("linear_attention", "full_attention"):
            layer.attn_hyper_connection._defer_ag_peers_min_m = 2048
        if isinstance(layer.mlp, Qwen4ExpSparseMoeBlock):
            layer.mlp.experts._hc_prefill_peer_consumer = True
            if layer.mlp.shared_expert is not None:
                from vllm._sm70_flashnext_prefill_ops import (
                    has_sm70_flashnext_prefill_ops,
                )

                qm = getattr(layer.mlp.experts, "quant_method", None)
                fe = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
                if (
                    hasattr(fe, "maybe_apply_prefill_with_shared")
                    and has_sm70_flashnext_prefill_ops()
                ):
                    layer.mlp.shared_expert._fn_defer_gate_to_moe = True
            if is_h2048:
                layer.mlp_hyper_connection._defer_ag_peers_min_m = 2048
            previous_moe = True
        else:
            previous_moe = False
    if (
        previous_moe
        and model.hyper_connection_mixer is not None
        and not getattr(model.hyper_connection_mixer, "_partial_inputs", False)
    ):
        model.hyper_connection_mixer._prefill_seq_partial = True
    logger.info_once(
        "SM70 Qwen4-35B prefill sequence-parallel partials enabled (%d layers).",
        len(layers),
    )
    return True


def _maybe_fuse_sm70_side_projections(model: nn.Module) -> None:
    from vllm.model_executor.layers.quantization.sm70_dmv13_projection import (
        attach,
        drop_prepacked,
        prepack,
    )

    candidates = []
    for layer in model.layers:
        if not isinstance(layer, Qwen4ExpDecoderLayer):
            continue
        if layer.layer_type == "linear_attention":
            if layer.linear_attn.in_proj_ba is not None:
                candidates.append(layer.linear_attn.in_proj_qkvz)
        else:
            candidates.append(layer.self_attn.qkv_proj)
    prepack(candidates)
    fused = 0
    for layer in model.layers:
        if not isinstance(layer, Qwen4ExpDecoderLayer):
            continue
        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn
            if gdn.in_proj_ba is not None and attach(
                gdn.in_proj_qkvz, gdn.in_proj_ba, "sm70_side_projection"
            ):
                gdn.input_projection_override = gdn.in_proj_qkvz.sm70_side_projection
                fused += 1
        else:
            attn = layer.self_attn
            if attach(
                attn.qkv_proj, attn.indexer.index_qk_proj, "sm70_side_projection"
            ):
                attn.sm70_side_projection = attn.qkv_proj.sm70_side_projection
                fused += 1
    drop_prepacked()
    logger.info_once("SM70 fused side projections attached to %d layers.", fused)


def _maybe_enable_sm70_peer_paths(vllm_config: VllmConfig, model: nn.Module) -> None:
    if vllm_config.kernel_config.sm70_fused_side_projections:
        _maybe_fuse_sm70_side_projections(model)
    kernel_config = vllm_config.kernel_config
    if not kernel_config.sm70_hcx and kernel_config.hc_ll_shard:
        enable_sm70_ll_partial_hc(model)
    if kernel_config.sm70_hcx or kernel_config.sm70_top1x:
        device = next(model.parameters()).device
        from .sm70_hcx import get_hcx_runtime

        runtime = get_hcx_runtime(device)
        runtime.top1_enabled = bool(kernel_config.sm70_top1x and runtime.enabled)
        if kernel_config.sm70_hcx:
            enable_sm70_hcx(
                model,
                device,
                fuse_output_projection=kernel_config.sm70_hcx_output_projection,
                diagnostic=kernel_config.sm70_hcx_diagnostics,
                local_schedule=bool(kernel_config.sm70_hcx_local_schedule),
            )
            kernel_config.collective_kernel_selections["hcx:target"] = (
                model.sm70_hcx_status
            )
    if kernel_config.layer_execution.hc_prefill_sequence_parallel:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() in (2, 4):
            _enable_qwen4_prefill_sequence_partials(model)


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Required by the LoRA manager for MoE models; mapping is attached in
        # Qwen4ExpSparseMoeBlock.__init__.
        moe_layers = getattr(self, "moe_layers", None)
        return moe_layers[0].expert_mapping if moe_layers else []

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


def _hc_sequence_rows(value: torch.Tensor) -> torch.Tensor:
    from .sm70_hc_prefill_peer import hc_sequence_shard_rows

    return hc_sequence_shard_rows(value)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module):
    hf_to_vllm_mapper = _QWEN3_5_WEIGHTS_MAPPER | _HC_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self._kv_cache_dtype = vllm_config.cache_config.cache_dtype
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "full_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        topk_indices_buffer: torch.Tensor | None = None
        dcp_local_indices_buffer: torch.Tensor | None = None
        dcp_partial_output_buffer: torch.Tensor | None = None
        dcp_partial_lse_buffer: torch.Tensor | None = None
        if self._qsa_layer_ids:
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                int(config.indexer_budget) + int(config.indexer_compress_ratio) - 1,
                dtype=torch.int32,
            )
            # QSA layers execute serially and consume their selected indices
            # before the next layer overwrites them, so one model-level
            # workspace is sufficient for every QSA layer.
            self.topk_indices_buffer = topk_indices_buffer
            if vllm_config.parallel_config.decode_context_parallel_size == 2:
                max_tokens, width = topk_indices_buffer.shape
                max_capture = max(
                    vllm_config.compilation_config.cudagraph_capture_sizes or [0]
                )
                dcp_persist_tokens = min(max_tokens, max(512, max_capture))
                dcp_local_indices_buffer = torch.empty(
                    dcp_persist_tokens, width, dtype=torch.int32
                )
                gathered_heads = (
                    int(config.num_attention_heads)
                    // vllm_config.parallel_config.tensor_parallel_size
                    * 2
                )
                dcp_partial_output_buffer = torch.empty(
                    max(dcp_persist_tokens, 128),
                    gathered_heads,
                    int(config.head_dim),
                    dtype=torch.float16,
                )
                dcp_partial_lse_buffer = torch.empty(
                    dcp_persist_tokens, gathered_heads, dtype=torch.float32
                )
                self.dcp_local_indices_buffer = dcp_local_indices_buffer
                self.dcp_partial_output_buffer = dcp_partial_output_buffer
                self.dcp_partial_lse_buffer = dcp_partial_lse_buffer
                if vllm_config.parallel_config.dcp_comm_backend == "a2a":
                    from vllm.v1.attention.ops.dcp_alltoall import (
                        prealloc_dcp_a2a_workspace,
                    )

                    # The QSA A2A fallback exchanges FP32 partial results.
                    # Reserve its largest batch before collectives can be in flight.
                    prealloc_dcp_a2a_workspace(
                        max_tokens,
                        2,
                        gathered_heads // 2,
                        int(config.head_dim),
                        torch.float32,
                        dcp_partial_output_buffer.device,
                    )
        embedding_quant = (
            vllm_config.quant_config
            if vllm_config.model_config.quantization == "gguf"
            and vllm_config.kernel_config.sm70_gguf.embedding_storage == "original"
            else None
        )
        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
            quant_config=embedding_quant,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
                dcp_local_indices_buffer=dcp_local_indices_buffer,
                dcp_partial_output_buffer=dcp_partial_output_buffer,
                dcp_partial_lse_buffer=dcp_partial_lse_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=vllm_config.model_config.dtype,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self._aux_tap_mode: str = "block_input"
        self._aux_layer_offset: int = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        hc_sequence_parallel: bool = False,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if hc_sequence_parallel:
                hidden_states = _hc_sequence_rows(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []
        aux_layers = self.aux_hidden_state_layers
        tap_mode = self._aux_tap_mode
        layer_offset = self._aux_layer_offset
        effective_aux_layers = (
            tuple(idx + layer_offset for idx in aux_layers)
            if aux_layers and layer_offset
            else aux_layers
        )
        from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

        ple_prefetch_token: torch.Tensor | None = None
        ple_prefetch_layer_idx = -1
        if (
            not hc_sequence_parallel
            and use_sm70_decode_graph_semantics()
            and self.start_layer == 0
            and self.end_layer >= 2
            and input_ids is not None
            and query_start_loc is not None
            and ngram_context is not None
            and not is_offload_process()
            and current_platform.is_device_capability((7, 0))
        ):
            layer1_ple = getattr(self.layers[1], "ple", None)
            if (
                layer1_ple is not None
                and getattr(self.layers[0], "ple", None) is None
                and layer1_ple._supports_sm70_ple_prefetch()
            ):
                ple_prefetch_token = torch.ops.vllm.qwen4_exp_ple_prefetch_start(
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    layer1_ple.prefix,
                )
                ple_prefetch_layer_idx = 1
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            want_aux = bool(
                effective_aux_layers
                and (
                    (layer_idx + 1 in effective_aux_layers)
                    if tap_mode == "mlp_input"
                    else (layer_idx in effective_aux_layers)
                )
            )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                hc_sequence_parallel=hc_sequence_parallel,
                aux_out=aux_hidden_states if want_aux else None,
                aux_tap_mode=tap_mode if want_aux else None,
                ple_prefetch_token=(
                    ple_prefetch_token if layer_idx == ple_prefetch_layer_idx else None
                ),
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        final_mix = (
            final_mixer.sequence_parallel_combine_and_mix
            if hc_sequence_parallel
            else final_mixer.combine_and_mix
        )
        multi_hidden, sample_hidden_states, _ = final_mix(
            hidden_states, block_output, injection
        )
        if hc_sequence_parallel and sample_hidden_states is not None:
            sample_hidden_states = sample_hidden_states[: positions.shape[-1]]
        if self._mtp_hidden_buffer is not None:
            if hc_sequence_parallel:
                from .sm70_hc_prefill_peer import hc_sequence_gather_into

                hc_sequence_gather_into(
                    self._mtp_hidden_buffer, multi_hidden, positions.shape[-1]
                )
            else:
                # Capture the pre-final-mixer multi-stream hidden state for
                # the drafter; decode keeps its original copy and graph.
                num_tokens = multi_hidden.shape[0]
                self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if (
            effective_aux_layers
            and self.end_layer in effective_aux_layers
            and tap_mode != "mlp_input"
        ):
            if tap_mode == "block_input":
                aux_hidden_states.append(sample_hidden_states)
            else:
                if tap_mode == "hc_sum":
                    tapped = multi_hidden.view(
                        -1, self.config.hc_count, self.config.hidden_size
                    ).sum(dim=1)
                elif tap_mode == "stream0":
                    tapped = multi_hidden[:, : self.config.hidden_size]
                elif tap_mode == "hc_norm_mean":
                    tapped = (
                        final_mixer.hc_norm(multi_hidden)
                        .view(-1, self.config.hc_count, self.config.hidden_size)
                        .mean(dim=1)
                    )
                else:
                    tapped = multi_hidden.view(
                        -1, self.config.hc_count, self.config.hidden_size
                    ).mean(dim=1)
                if hc_sequence_parallel:
                    tapped = tensor_model_parallel_all_gather(tapped, dim=0)[
                        : positions.shape[-1]
                    ]
                aux_hidden_states.append(tapped)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = [
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        ]
        if not get_pp_group().is_last_rank:
            # The final hyper-connection mixer only exists on the last
            # pipeline rank (see __init__); other ranks must skip its
            # checkpoint tensors instead of failing the load.
            skip_substrs.append("hyper_connection_mixer.")
        loader = AutoWeightsLoader(
            self,
            skip_substrs=skip_substrs,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=self.hf_to_vllm_mapper,
        )
        return loaded


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class _Qwen4ExpDecodeGraphModel(nn.Module):
    """Second compiled view of a Qwen4Exp backbone with shared parameters."""

    def __init__(
        self,
        *,
        target_model: Qwen4ExpModel,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        # This is a non-owning view. Registering the target as a child would
        # duplicate every checkpoint key and runtime-state traversal.
        object.__setattr__(self, "_target_model", target_model)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._target_model.forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class _Qwen4ExpPrefillSequenceModel(nn.Module):
    """Independent compiled prefill view; weights/state keep their old owner."""

    def __init__(self, *, target_model: Qwen4ExpModel, vllm_config: VllmConfig):
        super().__init__()
        object.__setattr__(self, "_target_model", target_model)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._target_model.forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            hc_sequence_parallel=True,
        )


def _make_qwen38_decode_compile_config(vllm_config: VllmConfig) -> VllmConfig:
    """Build a small-shape compiler config without copying model state."""
    decode_config = copy.copy(vllm_config)
    decode_config.scheduler_config = copy.copy(vllm_config.scheduler_config)
    decode_config.compilation_config = copy.copy(vllm_config.compilation_config)

    compilation_config = decode_config.compilation_config
    compilation_config.compilation_time = 0.0
    capture_sizes = compilation_config.cudagraph_capture_sizes or [1]
    max_decode_tokens = max(capture_sizes)
    decode_config.scheduler_config.max_num_batched_tokens = max_decode_tokens
    compilation_config.compile_ranges_endpoints = [max_decode_tokens]
    compilation_config.compile_sizes = []
    compilation_config.cache_dir = ""
    compilation_config.local_cache_dir = ""
    compilation_config.traced_files = set()
    return decode_config


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    embedding_modules = {"lm_head": "output_embeddings"}
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self._qsa_scale_gate_at_this_level = prefix == ""
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4Exp currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=(
                self.quant_config
                if self.quant_config is not None
                and self.quant_config.get_name() == "gguf"
                else None
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        enable_qwen38_sm70_fp16_gemv(self, self.model_config.dtype, self.vllm_config)
        enable_qwen38_sm70_fp16_fused_hc(
            self, self.model_config.dtype, self.vllm_config
        )
        object.__setattr__(self, "_sm70_decode_graph_model", None)
        object.__setattr__(self, "_hc_prefill_sequence_model", None)
        object.__setattr__(self, "_sm70_target_head", None)
        _hc_sp_common = bool(
            self.vllm_config.kernel_config.layer_execution.hc_prefill_sequence_parallel
            and not is_offload_process()
            and current_platform.is_device_capability(70)
            and self.model_config.dtype == torch.float16
            and self.model_config.quantization
            in (
                "compressed-tensors",
                "fp8",
                "gguf",
                "modelopt",
                "modelopt_fp4",
                "modelopt_mixed",
            )
            and not self.vllm_config.kernel_config.sm70_hcx_diagnostics
            and self.vllm_config.lora_config is None
            and self.vllm_config.compilation_config.dynamic_shapes_config.type
            == DynamicShapesType.BACKED
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and self.vllm_config.parallel_config.decode_context_parallel_size in (1, 2)
            and self.vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        _hc_sp_qwen38 = bool(
            (config.hc_count, config.hidden_size, config.hc_lowrank) == (4, 2560, 320)
            and self.vllm_config.kernel_config.hc_weight_storage == "sharded"
            and self.vllm_config.kernel_config.sm70_hcx
            and self.vllm_config.parallel_config.tensor_parallel_size == 4
        )
        _hc_sp_qwen4_35b = bool(
            (config.hc_count, config.hidden_size, config.hc_lowrank) == (4, 2048, 256)
            and self.vllm_config.parallel_config.tensor_parallel_size in (2, 4)
        )
        self._hc_prefill_sequence_qualified = bool(
            _hc_sp_common and (_hc_sp_qwen38 or _hc_sp_qwen4_35b)
        )

    def prepare_loaded_linear_weights(self) -> None:
        """Prepare dense routes discovered by checkpoint format loaders."""
        previous = {
            module: getattr(module, "quant_method", None) for module in self.modules()
        }
        enable_qwen38_sm70_fp16_gemv(self, self.model_config.dtype, self.vllm_config)
        enable_qwen38_sm70_fp16_fused_hc(
            self, self.model_config.dtype, self.vllm_config
        )
        for module in self.modules():
            method = getattr(module, "quant_method", None)
            if method is not None and method is not previous.get(module):
                method.process_weights_after_loading(module)
        from vllm._sm70_flashnext_prefill_ops import prepack_shared_expert_weights

        prepack_shared_expert_weights(self.model)
        from vllm.model_executor.layers.quantization.sm70_dmv13_projection import (
            share_prepared_banks,
        )

        shared_banks = sum(share_prepared_banks(module) for module in self.modules())
        logger.info("Shared resident GGUF planes in %d fused projections", shared_banks)
        from .ple_layer import prepare_sm70_ple_storage
        from .sm70_fp16_gemv import prepare_qwen4_sm70_qpn8_inputs
        from .sm70_fp16_hc import prepare_sharded_hc_storage

        prepare_sharded_hc_storage(self, self.vllm_config)
        prepare_qwen4_sm70_qpn8_inputs(self, self.vllm_config)
        attach_sm70_hcx_qpn8_oproj(self.model)
        prepare_sm70_ple_storage(self, self.vllm_config)
        if self.vllm_config.kernel_config.sm70_mtp_bounded_target_head:
            from vllm.model_executor.models.qwen3_5_mtp_bounded_head import (
                prepare_mtp_bounded_target_head,
            )

            object.__setattr__(
                self,
                "_sm70_target_head",
                prepare_mtp_bounded_target_head(self.lm_head, self.vllm_config),
            )
        if self.vllm_config.kernel_config.hc_weight_storage == "sharded":
            # Return released replicated-bank pages before native IPC allocation
            # and draft construction. This is a loading boundary only.
            torch.accelerator.empty_cache()
        if self._hc_prefill_sequence_qualified:
            if self.config.hidden_size == 2048:
                _enable_qwen4_prefill_sequence_partials(self.model)
            from .sm70_hc_prefill_peer import prepare_hc_prefill_peer_runtime

            hc_device = self.model.layers[
                self.model.start_layer
            ].attn_hyper_connection.hc_norm.weight.device
            prepare_hc_prefill_peer_runtime(self.vllm_config, hc_device)

    def prepare_sm70_decode_graph_model(self) -> bool:
        """Create the shared-weight decode compiler just before graph capture.

        Capture runs outside a forward context and without a current config,
        so read this engine's resolved policy instead of a standalone one.
        """
        if not graph_policy(self.vllm_config).dual_compile:
            return False
        if self._sm70_decode_graph_model is None:
            decode_config = _make_qwen38_decode_compile_config(self.vllm_config)
            with set_current_vllm_config(decode_config):
                decode_model = _Qwen4ExpDecodeGraphModel(
                    target_model=self.model,
                    vllm_config=decode_config,
                )
            object.__setattr__(self, "_sm70_decode_graph_model", decode_model)
            logger.info_once(
                "Prepared shared-weight SM70 Qwen3.8 decode compiler for token "
                "range [1, %d]; large prefill keeps its independent graph.",
                decode_config.scheduler_config.max_num_batched_tokens,
            )
        return True

    def get_specialized_compilation_time(self) -> float:
        model = self._sm70_decode_graph_model
        if model is None:
            return 0.0
        return model.vllm_config.compilation_config.compilation_time

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        backbone = self.model
        if graph_policy().dual_compile and is_sm70_decode_graph_compiling():
            decode_backbone = self._sm70_decode_graph_model
            if decode_backbone is None:
                raise RuntimeError(
                    "SM70 Qwen3.8 decode graph compiler was not prepared"
                )
            backbone = decode_backbone
        sequence_parallel = self._use_hc_prefill_sequence_rows(
            input_ids, inputs_embeds, intermediate_tensors, kwargs
        )
        if sequence_parallel:
            logger.info_once(
                "Using qualified TP4 HC prefill row owners with FP32 partial "
                "communication; decode keeps its existing GEMM policy."
            )
            if self._hc_prefill_sequence_model is None:
                config = copy.copy(self.vllm_config)
                config.compilation_config = copy.copy(config.compilation_config)
                config.compilation_config.cache_dir = ""
                config.compilation_config.local_cache_dir = ""
                config.compilation_config.traced_files = set()
                with set_current_vllm_config(config):
                    view = _Qwen4ExpPrefillSequenceModel(
                        target_model=self.model, vllm_config=config
                    )
                object.__setattr__(self, "_hc_prefill_sequence_model", view)
            backbone = self._hc_prefill_sequence_model
        from .sm70_hcx import (
            hc_prefill_sequence_parallel_active,
            hc_prefill_sequence_parallel_context,
        )

        if not sequence_parallel and not hc_prefill_sequence_parallel_active():
            return backbone(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **kwargs,
            )
        with hc_prefill_sequence_parallel_context(sequence_parallel):
            return backbone(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **kwargs,
            )

    def _use_hc_prefill_sequence_rows(
        self, input_ids, inputs_embeds, intermediate_tensors, kwargs
    ) -> bool:
        rows = (
            input_ids.shape[0]
            if input_ids is not None
            else inputs_embeds.shape[0]
            if inputs_embeds is not None
            else 0
        )
        return bool(
            getattr(self, "_hc_prefill_sequence_qualified", False)
            and 320 <= rows <= 16384
            and intermediate_tensors is None
            and kwargs.get("deepstack_input_embeds") is None
            and (inputs_embeds is None or inputs_embeds.dtype == torch.float16)
            and not cublas_fp16_accumulation()
            and is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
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
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_kv_block_size_multiple(cls, vllm_config: VllmConfig) -> int:
        """Each DCP rank holds ``block_size // dcp`` slots of the sharded main
        K/V, so the block size must keep that share kernel-block aligned."""
        return vllm_config.parallel_config.decode_context_parallel_size

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = (
            self._sm70_target_head
            if self._sm70_target_head is not None
            else self.lm_head
        )
        return self.logits_processor.get_top_tokens(head, hidden_states)

    def get_topk_tokens_and_logits(self, hidden_states: torch.Tensor, top_k: int):
        head = (
            self._sm70_target_head
            if self._sm70_target_head is not None
            else self.lm_head
        )
        return self.logits_processor.get_topk_tokens_and_logits(
            head, hidden_states, top_k
        )

    def get_topk_tokens_and_logits_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ):
        head = (
            self._sm70_target_head
            if self._sm70_target_head is not None
            else self.lm_head
        )
        return self.logits_processor.get_topk_tokens_and_logits_with_fallback(
            head, hidden_states, top_k
        )

    def get_compact_target_probe_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ):
        head = (
            self._sm70_target_head
            if self._sm70_target_head is not None
            else self.lm_head
        )
        return self.logits_processor.get_compact_target_probe_with_fallback(
            head, hidden_states, top_k
        )

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def map_checkpoint_weight(self, name: str) -> bool:
        # Under direct I/O the PLE table (47 GiB for Flash-Next) would be read
        # whole into anonymous memory, though each rank uses only its rows and
        # the disk tier serves the rest from the mapped checkpoint.
        return is_ple_checkpoint_shard(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if self._qsa_scale_gate_at_this_level:
            _finalize_qsa_e4m3_scale_load(
                self,
                loaded,
                self.model._kv_cache_dtype,
                require_calibrated_target=(
                    self.vllm_config.kernel_config.qsa_auto_e4m3_active
                ),
            )
            from vllm._sm70_flashnext_prefill_ops import prepack_shared_expert_weights

            prepack_shared_expert_weights(self.model)
        _maybe_enable_sm70_peer_paths(self.vllm_config, self.model)
        return loaded


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    SupportsEagle3,
    HasInnerState,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    embedding_modules = {"lm_head": "output_embeddings"}
    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            self.video_pruning_rate = multimodal_config.video_pruning_rate
            self.is_multimodal_pruning_enabled = (
                multimodal_config.is_multimodal_pruning_enabled()
            )

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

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
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.language_model.get_eagle3_aux_hidden_state_layers()

    def prepare_loaded_linear_weights(self) -> None:
        self.language_model.prepare_loaded_linear_weights()

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_top_tokens(hidden_states)

    def get_topk_tokens_and_logits(self, hidden_states: torch.Tensor, top_k: int):
        return self.language_model.get_topk_tokens_and_logits(hidden_states, top_k)

    def get_topk_tokens_and_logits_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ):
        return self.language_model.get_topk_tokens_and_logits_with_fallback(
            hidden_states, top_k
        )

    def get_compact_target_probe_with_fallback(
        self, hidden_states: torch.Tensor, top_k: int
    ):
        return self.language_model.get_compact_target_probe_with_fallback(
            hidden_states, top_k
        )

    def prepare_sm70_decode_graph_model(self) -> bool:
        """Forward decode compiler setup to the wrapped language model."""
        return self.language_model.prepare_sm70_decode_graph_model()

    def get_specialized_compilation_time(self) -> float:
        return self.language_model.get_specialized_compilation_time()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def map_checkpoint_weight(self, name: str) -> bool:
        # Under direct I/O the PLE table (47 GiB for Flash-Next) would be read
        # whole into anonymous memory, though each rank uses only its rows and
        # the disk tier serves the rest from the mapped checkpoint.
        return is_ple_checkpoint_shard(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["visual."] if self.language_model_only else None,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        _finalize_qsa_e4m3_scale_load(
            self,
            loaded,
            self.language_model.model._kv_cache_dtype,
            require_calibrated_target=(
                self.language_model.vllm_config.kernel_config.qsa_auto_e4m3_active
            ),
        )
        from vllm._sm70_flashnext_prefill_ops import prepack_shared_expert_weights

        prepack_shared_expert_weights(self.language_model.model)
        _maybe_enable_sm70_peer_paths(
            self.language_model.vllm_config, self.language_model.model
        )
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(  # type: ignore[override]
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)

    @classmethod
    def get_kv_block_size_multiple(cls, vllm_config: VllmConfig) -> int:
        return Qwen4ExpForCausalLM.get_kv_block_size_multiple(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
