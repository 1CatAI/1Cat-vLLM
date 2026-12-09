# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp MTP (Multi-Token Predictor) model.

The MTP draft model reuses the Qwen4Exp backbone (PLE/HC/MoE) but:
  - drops all multi-modal handling (text-only),
  - forces PLE off while keeping the main model's HC stream count,
  - fuses the backbone hidden and the new-token embedding via
    ``residual_linear_shared`` (fc_embedding + shared fc_hidden) instead of
    the ``Linear(2H, H)`` + repeat used by other MTP variants,
  - emits TWO hidden streams per step (scheme A): a single stream [T, H]
    (final-mixer collapsed, fed to the LM head) and a pre-final-mixer
    multi stream [T, hc_count*H] (fed to the next draft step).
"""

import copy
from collections.abc import Iterable

import regex as re
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling
from vllm.config import (
    CUDAGraphMode,
    SpeculativeConfig,
    VllmConfig,
    replace,
    set_current_vllm_config,
)
from vllm.config.compilation import DynamicShapesType
from vllm.config.execution_policy import graph_policy
from vllm.distributed import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.ple_offload_layer import is_offload_process
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    get_draft_quant_config,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.runtime_resources import share_runtime_resources
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)

from .hyperconnection import GatedResidual, HyperConnectionConfig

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


from .model import (
    _HC_WEIGHTS_MAPPER,
    _QWEN3_5_WEIGHTS_MAPPER,
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
    _hc_sequence_rows,
    _make_qwen38_decode_compile_config,
    cublas_fp16_accumulation,
)
from .sm70_fp16_gemv import enable_qwen38_sm70_fp16_gemv
from .sm70_fp16_hc import enable_qwen38_sm70_fp16_fused_hc

logger = init_logger(__name__)


_MTP_TOKEN_AXES = {
    "input_ids": 0,
    "positions": -1,
    "hidden_states": 0,
    "inputs_embeds": 0,
}


def _hc_mtp_prefill_sequence_qualified(vllm_config, config):
    parallel = vllm_config.parallel_config
    return bool(
        vllm_config.kernel_config.layer_execution.hc_mtp_prefill_sequence_parallel
        and vllm_config.kernel_config.sm70_mtp_q8_0_experts
        and not vllm_config.kernel_config.sm70_mtp_draft_qpn8
        and not is_offload_process()
        and current_platform.is_device_capability(70)
        and vllm_config.model_config.dtype == torch.float16
        and (config.hc_count, config.hidden_size, config.hc_lowrank) == (4, 2560, 320)
        and vllm_config.kernel_config.hc_weight_storage == "sharded"
        and not vllm_config.kernel_config.sm70_hcx_diagnostics
        and vllm_config.lora_config is None
        and vllm_config.scheduler_config.max_num_seqs == 1
        and vllm_config.compilation_config.dynamic_shapes_config.type
        == DynamicShapesType.BACKED
        and (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.decode_context_parallel_size,
            parallel.prefill_context_parallel_size,
        )
        == (4, 1, 1, 1)
    )


def _make_mtp_prefill_fallback_config(vllm_config, *, qualified):
    if not qualified:
        return vllm_config
    # The row view handles the large startup batch, so the fallback can first
    # compile at M1. BACKED tracing specializes that singleton. Keep this one
    # owner's token axes unbacked; decode views retain their original config.
    config = copy.copy(vllm_config)
    config.compilation_config = copy.copy(vllm_config.compilation_config)
    config.compilation_config.dynamic_shapes_config = copy.copy(
        vllm_config.compilation_config.dynamic_shapes_config
    )
    config.compilation_config.dynamic_shapes_config.type = DynamicShapesType.UNBACKED
    config.compilation_config.cache_dir = ""
    config.compilation_config.local_cache_dir = ""
    config.compilation_config.traced_files = set()
    return config


def _mtp_token_shape_invariants(
    self,
    input_ids,
    positions,
    hidden_states=None,
    intermediate_tensors=None,
    inputs_embeds=None,
    spec_step_idx=0,
    hc_sequence_parallel=False,
):
    # A fallback can first compile on a singleton after the row-owned prefill
    # view handles startup's large batch. Keep that singleton dynamic; guards
    # are removed from the loaded AOT callable.
    if hidden_states is not None:
        torch._check(positions.size(-1) == hidden_states.size(0))
        if input_ids is not None:
            torch._check(input_ids.size(0) == hidden_states.size(0))
        if inputs_embeds is not None:
            torch._check(inputs_embeds.size(0) == hidden_states.size(0))


def _remap_ignored_layers(
    ignored_layers: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    remapped: list[str] = []
    for name in ignored_layers:
        if name.startswith("mtp."):
            new_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(mtp_start_layer_idx + int(m.group(0))),
                name,
            )
            remapped.append(new_name)
        else:
            remapped.append(name)
    return remapped


def _remap_quantized_layers(
    quantized_layers: dict[str, dict],
    mtp_start_layer_idx: int,
) -> dict[str, dict]:
    """Map checkpoint MTP layer indices to standalone draft indices."""
    return {
        _remap_ignored_layers([name], mtp_start_layer_idx)[0]: layer_info
        for name, layer_info in quantized_layers.items()
    }


def _remap_mtp_weight_name(name: str) -> str | None:
    """Map Qwen4Exp checkpoint paths into the standalone draft model."""

    for checkpoint_prefix in (
        "model.language_model.",
        "language_model.",
    ):
        if name.startswith(checkpoint_prefix):
            name = name.removeprefix(checkpoint_prefix)
            break

    if name.startswith("embed_tokens."):
        name = f"model.{name}"
    if name.startswith("model.mtp."):
        name = name.removeprefix("model.")
    if name.startswith("mtp.shared_head.head."):
        return name.replace("mtp.shared_head.head.", "lm_head.", 1)
    if name.startswith("model.shared_head.head."):
        return name.replace("model.shared_head.head.", "lm_head.", 1)
    if name.startswith("shared_head.head."):
        return name.replace("shared_head.head.", "lm_head.", 1)
    if name.startswith("model.lm_head."):
        return name.removeprefix("model.")
    if name.startswith("mtp."):
        return name.replace("mtp.", "model.", 1)
    if name.startswith("model.embed_tokens.") or name.startswith("lm_head."):
        return name
    return None


def _validate_mtp_expert_weights_loaded(
    model: nn.Module,
    loaded_weights: set[str],
) -> None:
    """Reject a silently incomplete Qwen4Exp MTP routed-expert load."""

    required_suffixes = (
        ".mlp.experts.w13_weight",
        ".mlp.experts.w2_weight",
    )
    required = {
        name for name, _ in model.named_parameters() if name.endswith(required_suffixes)
    }
    missing = required - loaded_weights
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise ValueError(
            "Qwen4Exp MTP routed-expert checkpoint weights were not loaded: "
            f"{missing_names}. Check fused/per-expert checkpoint mappings."
        )


def _mtp_fp8_experts_supported(
    draft_vllm_config: VllmConfig,
    draft_quant_config: QuantizationConfig,
    speculative_config: SpeculativeConfig,
    exact_sm70: bool,
    online_fp8: bool,
) -> bool:
    """Whether the SM70 FP8 MTP expert method can serve this draft.

    Checkpoint FP8 experts are allowed under pipeline parallelism: the V2
    runner builds the speculator only on the last pipeline rank, so the
    drafter is stage-local and the FP8 expert padding follows that stage's
    tensor-parallel size. Online conversion keeps the single-stage limit
    until it is validated under pipeline parallelism as well.
    """
    return (
        exact_sm70
        and (
            not online_fp8
            or draft_vllm_config.parallel_config.pipeline_parallel_size == 1
        )
        and draft_vllm_config.model_config.dtype == torch.float16
        and draft_quant_config.get_name()
        in ("awq", "modelopt_fp4", "modelopt_mixed", "fp8")
        and not draft_vllm_config.parallel_config.enable_expert_parallel
        and speculative_config.rejection_sample_method == "standard"
    )


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
) -> tuple[VllmConfig, set[str]]:
    """Return the draft config and the checkpoint FP8 expert prefixes."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        raise ValueError("speculative_config.draft_model_config must be set")

    draft_quant_config = get_draft_quant_config(vllm_config)

    # inject packed and ignored modules to the quantization config of draft model
    if draft_quant_config is not None:
        configure_quant_config(draft_quant_config, Qwen4ExpMTP)
        ignored_layers = getattr(draft_quant_config, "ignored_layers", None)
        if ignored_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "ignored_layers",
                _remap_ignored_layers(ignored_layers, mtp_start_layer_idx),
            )
        exclude_modules = getattr(draft_quant_config, "exclude_modules", None)
        if exclude_modules:
            setattr(  # noqa: B010
                draft_quant_config,
                "exclude_modules",
                _remap_ignored_layers(exclude_modules, mtp_start_layer_idx),
            )
        quantized_layers = getattr(draft_quant_config, "quantized_layers", None)
        if quantized_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "quantized_layers",
                _remap_quantized_layers(quantized_layers, mtp_start_layer_idx),
            )

    draft_vllm_config = share_runtime_resources(
        replace(
            vllm_config,
            model_config=speculative_config.draft_model_config,
            is_speculative_draft=True,
        ),
        vllm_config,
    )
    # VllmConfig post-init derives the target quant config, so restore the
    # independently resolved draft quant config after replacement.
    from vllm.model_executor.layers.quantization.sm70_turbomind import (
        is_exact_sm70_cuda_platform,
    )

    from .mtp_fp8_experts import MTPExpertFp8Config, checkpoint_fp8_prefixes

    online_fp8 = getattr(speculative_config, "mtp_expert_quantization", None) == "fp8"
    checkpoint_prefixes = set()
    if draft_quant_config is not None and is_exact_sm70_cuda_platform():
        config = draft_vllm_config.model_config.hf_text_config
        prefixes = {
            f"mtp.layers.{mtp_start_layer_idx + index}.mlp.experts"
            for index in range(getattr(config, "mtp_num_hidden_layers", 1))
        }
        checkpoint_prefixes = checkpoint_fp8_prefixes(draft_quant_config, prefixes)
    if online_fp8 or checkpoint_prefixes:
        if draft_quant_config is None or not _mtp_fp8_experts_supported(
            draft_vllm_config,
            draft_quant_config,
            speculative_config,
            is_exact_sm70_cuda_platform(),
            online_fp8,
        ):
            raise ValueError(
                "MTP FP8 experts require SM70, FP16, an AWQ/ModelOpt/FP8 draft "
                "checkpoint, no expert parallelism, standard rejection sampling, "
                "and pipeline-parallel size 1 for online conversion"
            )
        draft_quant_config = MTPExpertFp8Config(
            draft_quant_config,
            checkpoint_prefixes,
            quantize_unquantized=online_fp8,
        )
    if draft_vllm_config.kernel_config.sm70_mtp_lossless_storage:
        from .mtp_lossless_experts import MTPLosslessConfig

        if (
            draft_quant_config is not None
            or not is_exact_sm70_cuda_platform()
            or draft_vllm_config.model_config.dtype != torch.float16
            or draft_vllm_config.parallel_config.tensor_parallel_size != 4
            or draft_vllm_config.parallel_config.enable_expert_parallel
        ):
            raise ValueError(
                "Lossless MTP storage requires unquantized FP16, SM70, TP4"
            )
        draft_quant_config = MTPLosslessConfig()
    if draft_vllm_config.kernel_config.sm70_mtp_q8_0_experts:
        from .mtp_q8_experts import MTPQ80Config

        # EXL3 checkpoints keep MTP routed experts unquantized FP16; they do not
        # have EXL3 Hadamard constraints and can run TP-only Q8_0 even when the
        # target backbone uses EP4.
        if (
            draft_vllm_config.parallel_config.enable_expert_parallel
            and draft_quant_config is not None
            and draft_quant_config.get_name() == "exl3"
            and draft_vllm_config.parallel_config.data_parallel_size == 1
            and draft_vllm_config.parallel_config.pipeline_parallel_size == 1
        ):
            draft_vllm_config = share_runtime_resources(
                replace(
                    draft_vllm_config,
                    parallel_config=replace(
                        draft_vllm_config.parallel_config,
                        enable_expert_parallel=False,
                    ),
                ),
                vllm_config,
            )
        if (
            draft_vllm_config.kernel_config.sm70_mtp_lossless_storage
            or online_fp8
            or draft_vllm_config.model_config.dtype != torch.float16
            or draft_vllm_config.parallel_config.enable_expert_parallel
        ):
            raise ValueError(
                "Q8_0 MTP experts require an FP16 draft without EP "
                "and exclude sm70_mtp_lossless_storage and online FP8"
            )
        draft_quant_config = MTPQ80Config(draft_quant_config)
    draft_vllm_config.quant_config = draft_quant_config
    return draft_vllm_config, checkpoint_prefixes


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    },
)
class Qwen4ExpMultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = _QWEN3_5_WEIGHTS_MAPPER | _HC_WEIGHTS_MAPPER

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        share_target_embed_tokens: bool = False,
    ) -> None:
        super().__init__()

        model_config = vllm_config.model_config
        config: Qwen4ExpTextConfig = model_config.hf_text_config

        self.config = config
        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count

        self.embed_tokens = (
            PPMissingLayer()
            if share_target_embed_tokens
            else VocabParallelEmbedding(self.vocab_size, self.hidden_size)
        )
        draft_vllm_config, checkpoint_prefixes = _make_draft_vllm_config(
            vllm_config,
            self.mtp_start_layer_idx,
        )
        self.fp8_mtp_checkpoint_prefixes = {
            f"model.layers.{int(name.split('.')[2]) - self.mtp_start_layer_idx}"
            ".mlp.experts"
            for name in checkpoint_prefixes
        }
        self.fp8_mtp_tp_size = draft_vllm_config.parallel_config.tensor_parallel_size
        # Phase 2: the drafter shares the target cache_config; remember the main
        # KV cache dtype so load_weights can finalize the draft QSA E4M3 scales.
        self._kv_cache_dtype = draft_vllm_config.cache_config.cache_dtype
        with set_current_vllm_config(draft_vllm_config, prefix=prefix):
            # residual_linear_shared fusion: fc_embedding projects the token
            # embedding, fc_hidden (shared across HC branches) projects the
            # backbone hidden; the embedding is added as a residual to every
            # branch (see mtp_residual_linear_shared.md).
            self.fc_embedding = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_embedding",
            )
            self.fc_hidden = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_hidden",
            )
            self.layers = nn.ModuleList(
                Qwen4ExpDecoderLayer(
                    draft_vllm_config,
                    layer_type="full_attention",
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                )
                for idx in range(self.num_mtp_layers)
            )

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        # HC final mixer collapses the multi stream into [T, H] for the LM head.
        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=model_config.dtype,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )

    def _iter_qsa_attentions(self):
        """Yield MTP attention modules that own a QSA indexer."""

        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if (
                attention is not None
                and getattr(attention, "indexer", None) is not None
            ):
                yield attention

    def set_skip_topk(self, skip: bool) -> None:
        """Select on MTP step 0 and reuse its QSA indices on later steps."""

        for attention in self._iter_qsa_attentions():
            attention.indexer.skip_topk = skip

    def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
        """Keep each request's target-aligned step-0 sparse-index row."""

        num_rows = row_indices.numel()
        for attention in self._iter_qsa_attentions():
            buffer = attention.topk_indices_buffer
            selected = buffer.index_select(0, row_indices)
            buffer[:num_rows].copy_(selected)

    def adopt_target_topk_indices(self, target: torch.Tensor) -> int:
        """Use the target's QSA top-k workspace instead of a private one.

        MTP step 0 always selects its own indices and later steps only reuse
        them within the same proposal, never across a target forward, so the
        target's serially reused [max_tokens, width] buffer can be shared.
        Returns the bytes released.
        """
        released = 0
        for attention in self._iter_qsa_attentions():
            own = attention.topk_indices_buffer
            if (
                own is not target
                and own.dtype == target.dtype
                and own.device == target.device
                and own.shape[1] == target.shape[1]
                and own.shape[0] <= target.shape[0]
            ):
                released += own.numel() * own.element_size()
                attention.topk_indices_buffer = target
        return released

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        hc_sequence_parallel: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        if torch.compiler.is_compiling():
            _mtp_token_shape_invariants(
                self, input_ids, positions, hidden_states, inputs_embeds=inputs_embeds
            )
        hc_count = self.hc_count
        hidden_size = self.hidden_size

        # The drafter is stage-local, so this module is always a complete
        # model: gpu_model_runner returns the IntermediateTensors on every
        # non-final pipeline rank before speculation is reached, and the
        # weights here are replicated rather than partitioned (embed_tokens,
        # fc_embedding, fc_hidden and every MTP layer are built on all ranks).
        # Branching on the TARGET model's pipeline position sent the final
        # rank into the "receive from the previous stage" path and asserted on
        # intermediate tensors that nobody sends -- with the fullgraph AOT
        # compile of 1.5.0 that is a hard compile error, so no k > 0 boots at
        # all under pipeline parallelism.
        assert hidden_states is not None
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        from .sm70_mtp_fc import maybe_combine_fc, maybe_sequence_rows_fc

        combined = (
            maybe_sequence_rows_fc(self, inputs_embeds, hidden_states)
            if hc_sequence_parallel
            else maybe_combine_fc(self, inputs_embeds, hidden_states)
        )
        fc_sequence_rows = hc_sequence_parallel and combined is not None
        if combined is not None:
            hidden_states = combined
        else:
            num_tokens = hidden_states.shape[0]
            if (
                inputs_embeds.is_cuda
                and hidden_states.is_cuda
                and inputs_embeds.dim() == 2
                and hidden_states.dim() == 2
                and isinstance(self.pre_fc_norm_embedding, GemmaRMSNorm)
                and isinstance(self.pre_fc_norm_hidden, GemmaRMSNorm)
            ):
                from vllm.kernels.triton.fused_pre_fc_norms import (
                    fused_pre_fc_norms_split,
                )

                inputs_embeds, hidden_flat = fused_pre_fc_norms_split(
                    inputs_embeds,
                    hidden_states,
                    self.pre_fc_norm_embedding.weight,
                    self.pre_fc_norm_hidden.weight,
                    self.pre_fc_norm_embedding.variance_epsilon,
                    self.pre_fc_norm_hidden.variance_epsilon,
                )
                inputs_embeds = self.fc_embedding(inputs_embeds)
                hidden_states = self.fc_hidden(
                    hidden_flat.view(num_tokens, hc_count, hidden_size)
                )
            else:
                # Embedding branch: pre-norm -> fc_embedding -> [T, H].
                inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
                inputs_embeds = self.fc_embedding(inputs_embeds)

                # Backbone hidden is multi-stream [T, hc_count*H] (scheme A:
                # the main model truly emits the pre-final-mixer multi stream
                # on the first step; subsequent steps reuse the prior draft
                # step's multi stream).
                hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
                hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(
                    num_tokens, hc_count, hidden_size
                )
                hidden_states = self.fc_hidden(hidden_states)
            # Add the embedding residual to every branch, then fold back
            # to [T, hc_count*H] (HC outer, HS inner) for the HC decoder.
            hidden_states = inputs_embeds.unsqueeze(-2) + hidden_states
            hidden_states = hidden_states.flatten(-2)

        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        if hc_sequence_parallel and not fc_sequence_rows:
            hidden_states = _hc_sequence_rows(hidden_states)
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=None,
            prev_injection=None,
            positions=positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
            hc_sequence_parallel=hc_sequence_parallel,
        )
        # Last PP rank finalize. Keep both:
        #   (A) sample_hidden_states [T, H]  -> single stream for the LM head
        #   (B) multi_hidden [T, hc_count*H] -> pre-final-mixer multi stream
        #       for the next draft step (zero extra compute, just kept).
        final_mix = (
            self.hyper_connection_mixer.sequence_parallel_combine_and_mix
            if hc_sequence_parallel
            else self.hyper_connection_mixer.combine_and_mix
        )
        multi_hidden, sample_hidden_states, _ = final_mix(
            hidden_states, block_output, injection
        )
        if hc_sequence_parallel:
            # The proposer owns full-row outputs. Keep padded rows internal;
            # neither output aliases the target's hidden-state buffer.
            sample_hidden_states = sample_hidden_states[: positions.shape[-1]]
            multi_hidden = get_tp_group().all_gather(multi_hidden, dim=0)[
                : positions.shape[-1]
            ]
        return sample_hidden_states, multi_hidden

    def _combine_fc_eager(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        from .sm70_mtp_fc import maybe_combine_fc

        combined = maybe_combine_fc(
            self, inputs_embeds, hidden_states, allow_eager=True
        )
        if combined is not None:
            return combined
        num_tokens = hidden_states.shape[0]
        if (
            inputs_embeds.is_cuda
            and hidden_states.is_cuda
            and inputs_embeds.dim() == 2
            and hidden_states.dim() == 2
            and isinstance(self.pre_fc_norm_embedding, GemmaRMSNorm)
            and isinstance(self.pre_fc_norm_hidden, GemmaRMSNorm)
        ):
            from vllm.kernels.triton.fused_pre_fc_norms import (
                fused_pre_fc_norms_split,
            )

            inputs_embeds, hidden_flat = fused_pre_fc_norms_split(
                inputs_embeds,
                hidden_states,
                self.pre_fc_norm_embedding.weight,
                self.pre_fc_norm_hidden.weight,
                self.pre_fc_norm_embedding.variance_epsilon,
                self.pre_fc_norm_hidden.variance_epsilon,
            )
            inputs_embeds = self.fc_embedding(inputs_embeds)
            hidden_states = self.fc_hidden(
                hidden_flat.view(num_tokens, self.hc_count, self.hidden_size)
            )
            hidden_states = inputs_embeds.unsqueeze(-2) + hidden_states
            return hidden_states.flatten(-2)
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        inputs_embeds = self.fc_embedding(inputs_embeds)
        hidden_states = hidden_states.view(num_tokens, self.hc_count, self.hidden_size)
        hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(
            num_tokens, self.hc_count, self.hidden_size
        )
        hidden_states = self.fc_hidden(hidden_states)
        hidden_states = inputs_embeds.unsqueeze(-2) + hidden_states
        return hidden_states.flatten(-2)

    def can_prefill_shortcut(self) -> bool:
        if self.num_mtp_layers != 1:
            return False
        layer = self.layers[0]
        return bool(
            layer.ple is None
            and layer.layer_type == "full_attention"
            and hasattr(layer.self_attn, "forward_kv_only")
        )

    def _combine_fc_sequence_rows_chunked(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        row_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_tokens = input_ids.shape[0]
        tp = get_tp_group()
        rk = tp.rank_in_group
        local_rows = (num_tokens + 3) // 4
        r_lo = rk * local_rows
        r_hi = min(num_tokens, (rk + 1) * local_rows)
        combined_loc = hidden_states.new_zeros(
            (local_rows, self.hc_count * self.hidden_size)
        )
        hidden_sel = None
        if row_indices is not None:
            emb_sel = self.embed_input_ids(input_ids.index_select(0, row_indices))
            hidden_sel = self._combine_fc_eager(
                emb_sel, hidden_states.index_select(0, row_indices)
            )
            del emb_sel
        chunk_sz = 4096
        for c0 in range(0, num_tokens, chunk_sz):
            c1 = min(num_tokens, c0 + chunk_sz)
            emb_c = self.embed_input_ids(input_ids[c0:c1])
            comb_c = self._combine_fc_eager(emb_c, hidden_states[c0:c1])
            o0 = max(c0, r_lo)
            o1 = min(c1, r_hi)
            if o0 < o1:
                combined_loc[o0 - r_lo : o1 - r_lo].copy_(comb_c[o0 - c0 : o1 - c0])
            del emb_c, comb_c
        return combined_loc, hidden_sel

    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> bool:
        if not self.can_prefill_shortcut():
            return False
        layer = self.layers[0]
        num_tokens = input_ids.shape[0]
        if num_tokens >= 320 and get_tp_group().world_size == 4:
            from .sm70_hc_prefill_peer import (
                hc_sequence_allgather_rows,
                hc_sequence_shard_rows,
            )

            if num_tokens >= 4096:
                combined_loc, _ = self._combine_fc_sequence_rows_chunked(
                    input_ids, hidden_states
                )
            else:
                inputs_embeds = self.embed_input_ids(input_ids)
                combined_hidden = self._combine_fc_eager(inputs_embeds, hidden_states)
                combined_loc = hc_sequence_shard_rows(combined_hidden)
                del combined_hidden
            if hasattr(layer.attn_hyper_connection, "hc_shard_down"):
                _, block_input, _ = layer.attn_hyper_connection.sequence_parallel_mix(
                    combined_loc
                )
                block_input = block_input[:num_tokens]
            else:
                _, local_block, _ = layer.attn_hyper_connection.mix(combined_loc)
                block_input = hc_sequence_allgather_rows(local_block, num_tokens)
            del combined_loc
        else:
            inputs_embeds = self.embed_input_ids(input_ids)
            combined_hidden = self._combine_fc_eager(inputs_embeds, hidden_states)
            _, block_input, _ = layer.attn_hyper_connection.mix(combined_hidden)
        layer.self_attn.forward_kv_only(positions=positions, hidden_states=block_input)
        return True

    def forward_last_rows(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        row_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.can_prefill_shortcut():
            return None
        layer = self.layers[0]
        if not hasattr(layer.self_attn, "forward_last_rows"):
            return None
        from .model import Qwen4ExpSparseMoeBlock

        num_tokens = input_ids.shape[0]
        hidden_sel_pre: torch.Tensor | None = None
        combined_hidden: torch.Tensor | None = None
        if num_tokens >= 320 and get_tp_group().world_size == 4:
            from .sm70_hc_prefill_peer import (
                hc_sequence_allgather_rows,
                hc_sequence_shard_rows,
            )

            if num_tokens >= 4096:
                combined_loc, hidden_sel_pre = self._combine_fc_sequence_rows_chunked(
                    input_ids, hidden_states, row_indices=row_indices
                )
            else:
                inputs_embeds = self.embed_input_ids(input_ids)
                combined_hidden = self._combine_fc_eager(inputs_embeds, hidden_states)
                combined_loc = hc_sequence_shard_rows(combined_hidden)
            if hasattr(layer.attn_hyper_connection, "hc_shard_down"):
                _, block_input, local_inj = (
                    layer.attn_hyper_connection.sequence_parallel_mix(combined_loc)
                )
                block_input = block_input[:num_tokens]
            else:
                _, local_block, local_inj = layer.attn_hyper_connection.mix(
                    combined_loc
                )
                block_input = hc_sequence_allgather_rows(local_block, num_tokens)
            del combined_loc
            injection = hc_sequence_allgather_rows(local_inj, num_tokens)
        else:
            inputs_embeds = self.embed_input_ids(input_ids)
            combined_hidden = self._combine_fc_eager(inputs_embeds, hidden_states)
            combined_hidden, block_input, injection = layer.attn_hyper_connection.mix(
                combined_hidden
            )
        attn_out_sel = layer.self_attn.forward_last_rows(
            positions=positions,
            hidden_states=block_input,
            row_indices=row_indices,
        )
        if attn_out_sel is None:
            return None
        if hidden_sel_pre is not None:
            hidden_sel = hidden_sel_pre
        else:
            assert combined_hidden is not None
            hidden_sel = combined_hidden.index_select(0, row_indices)
        inj_sel = injection.index_select(0, row_indices)
        hidden_sel, block_in_sel, inj_sel = layer.mlp_hyper_connection.combine_and_mix(
            hidden_sel, attn_out_sel, inj_sel
        )
        mlp_out_sel = (
            layer.mlp.forward_partials(block_in_sel)
            if (
                isinstance(layer.mlp, Qwen4ExpSparseMoeBlock)
                and getattr(layer.mlp_hyper_connection, "_partial_inputs", False)
                and not getattr(
                    getattr(layer.mlp.experts, "runner", None),
                    "_fused_output_is_reduced",
                    False,
                )
            )
            else layer.mlp(block_in_sel)
        )
        multi_sel, sample_sel, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden_sel, mlp_out_sel, inj_sel
        )
        return sample_sel, multi_sel

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        loader = AutoWeightsLoader(
            self,
            skip_substrs=["hyper_connection_mixer.block_inject_weight"],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class _Qwen4ExpMTPDecodeGraphModel(nn.Module):
    """Small-shape compiled view sharing all drafter parameters and state."""

    def __init__(
        self,
        *,
        target_model: Qwen4ExpMultiTokenPredictor,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_target_model", target_model)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        return self._target_model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class _Qwen4ExpMTPPrefillSequenceModel(nn.Module):
    """Borrow the drafter's weights/state for a separate row-owned prefill."""

    def __init__(self, *, target_model, vllm_config: VllmConfig):
        super().__init__()
        object.__setattr__(self, "_target_model", target_model)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        return self._target_model.forward(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx,
            hc_sequence_parallel=True,
        )


@support_torch_compile(
    # As on the target, selection between the two compiled backbones must
    # remain outside the first, prefill-specialized compiled wrapper.
    enable_if=lambda cfg: not graph_policy().dual_compile,
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    },
)
class Qwen4ExpMTP(nn.Module, SupportsPP, Qwen4ExpMixtureOfExperts):
    # A BF16-named shard may contain only KV scales, with the MTP body in
    # ordinary shards. Select the full checkpoint, including compact BF16
    # layouts; skip_checkpoint_weight filters target tensors before reading
    # them in the standard mapped/direct safetensors iterator.
    allow_patterns_overrides = [
        "*.safetensors",
        "*.bin",
        "*.pt",
    ]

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

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4ExpMTP currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )

        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        speculative = vllm_config.speculative_config
        self.share_target_io_weights = bool(
            speculative is not None
            and speculative.method == "mtp"
            and get_pp_group().is_last_rank
        )
        self._hc_prefill_sequence_qualified = _hc_mtp_prefill_sequence_qualified(
            vllm_config, config
        )
        predictor_config = _make_mtp_prefill_fallback_config(
            vllm_config, qualified=self._hc_prefill_sequence_qualified
        )
        # The compiler wrapper also binds the current configuration during
        # construction. Keep that binding equivalent to the explicit input.
        with set_current_vllm_config(predictor_config):
            self.model = Qwen4ExpMultiTokenPredictor(
                vllm_config=predictor_config,
                prefix=maybe_prefix(prefix, "mtp"),
                share_target_embed_tokens=self.share_target_io_weights,
            )

            if get_pp_group().is_last_rank:
                if self.share_target_io_weights:
                    self.lm_head = PPMissingLayer()
                elif config.tie_word_embeddings:
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        config.vocab_size,
                        config.hidden_size,
                        prefix=maybe_prefix(prefix, "lm_head"),
                    )
            else:
                self.lm_head = PPMissingLayer()

            self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        if vllm_config.kernel_config.sm70_mtp_draft_qpn8:
            from vllm.model_executor.layers.quantization.sm70_mtp_draft_qpn8 import (
                mark_mtp_draft_qpn8,
            )

            mark_mtp_draft_qpn8(self.model)
        enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)
        config_dtype = vllm_config.model_config.dtype
        enable_qwen38_sm70_fp16_gemv(self, config_dtype, vllm_config)
        enable_qwen38_sm70_fp16_fused_hc(self, config_dtype, vllm_config)
        object.__setattr__(self, "_sm70_decode_graph_model", None)
        object.__setattr__(self, "_hc_prefill_sequence_model", None)
        self._sm70_draft_head = None

    def prepare_loaded_linear_weights(self) -> None:
        from .sm70_fp16_hc import prepare_sharded_hc_storage

        prepare_sharded_hc_storage(self, self.vllm_config)
        if self.vllm_config.kernel_config.hc_weight_storage == "sharded":
            torch.accelerator.empty_cache()

    def prepare_sm70_draft_head(self) -> None:
        # Called after checkpoint loading and target-head sharing, before KV
        # allocation and warmup consume the startup quantization workspace.
        if self._sm70_draft_head is None:
            from .sm70_mtp_head import prepare_mtp_qpn8_head

            kernel_config = self.vllm_config.kernel_config
            self._sm70_draft_head = prepare_mtp_qpn8_head(
                self.lm_head,
                kernel_config.sm70_draft_hot_vocab,
                kernel_config.sm70_draft_hot_vocab_ids,
            )

    def prepare_sm70_decode_graph_model(self) -> bool:
        # Retain the fallback for callers that do not use the Eagle loader.
        self.prepare_sm70_draft_head()
        if not graph_policy(self.vllm_config).dual_compile:
            return False
        if self._sm70_decode_graph_model is None:
            decode_config = _make_qwen38_decode_compile_config(self.vllm_config)
            with set_current_vllm_config(decode_config):
                decode_model = _Qwen4ExpMTPDecodeGraphModel(
                    target_model=self.model, vllm_config=decode_config
                )
            object.__setattr__(self, "_sm70_decode_graph_model", decode_model)
            logger.info_once(
                "Prepared shared-weight SM70 Qwen3.8 MTP decode compiler; "
                "supported draft shapes reuse the common FP16 GEMV/HC routes."
            )
        return True

    def get_specialized_compilation_time(self) -> float:
        model = self._sm70_decode_graph_model
        if model is None:
            return 0.0
        return model.vllm_config.compilation_config.compilation_time

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def _use_hc_prefill_sequence_rows(self, positions, hidden_states, intermediate):
        return bool(
            getattr(self, "_hc_prefill_sequence_qualified", False)
            and 320 <= positions.shape[-1] <= 16384
            and hidden_states is not None
            and hidden_states.dtype == torch.float16
            and hidden_states.shape == (positions.shape[-1], 10240)
            and intermediate is None
            and not cublas_fp16_accumulation()
            and is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        backbone = self.model
        if graph_policy().dual_compile and is_sm70_decode_graph_compiling():
            backbone = self._sm70_decode_graph_model
            if backbone is None:
                raise RuntimeError("SM70 Qwen3.8 MTP decode compiler was not prepared")
            if inputs_embeds is None:
                assert input_ids is not None
                # Keep the unchanged vocabulary lookup outside the compiled
                # backbone. Combo-kernel benchmarking otherwise synthesizes a
                # full 304-MiB TP vocabulary shard during graph startup. The
                # outer CUDA graph still captures lookup and its TP reduction.
                inputs_embeds = self.model.embed_input_ids(input_ids)
        if self._use_hc_prefill_sequence_rows(
            positions, hidden_states, intermediate_tensors
        ):
            logger.info_once(
                "Using qualified TP4 Q8_0 MTP HC prefill row owners; "
                "attention/expert reductions and decode are unchanged."
            )
            if self._hc_prefill_sequence_model is None:
                config = copy.copy(self.vllm_config)
                config.compilation_config = copy.copy(config.compilation_config)
                config.compilation_config.cache_dir = ""
                config.compilation_config.local_cache_dir = ""
                config.compilation_config.traced_files = set()
                with set_current_vllm_config(config):
                    view = _Qwen4ExpMTPPrefillSequenceModel(
                        target_model=self.model, vllm_config=config
                    )
                object.__setattr__(self, "_hc_prefill_sequence_model", view)
            backbone = self._hc_prefill_sequence_model
        # Draft row stages keep the original replicated producer reductions;
        # they must not inherit the target's partial-producer context. The
        # speculator applies that context outside this compiled forward.
        return backbone(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def draft_forward_context(self):
        """Context the uncompiled speculator enters around this forward.

        Draft row stages keep the original replicated producer reductions, so
        they must not inherit the target's partial-producer context. Setting
        the ContextVar inside the compiled forward is not traceable by Dynamo,
        so the speculator applies it here instead.
        """
        from .sm70_hcx import hc_prefill_sequence_parallel_context

        return hc_prefill_sequence_parallel_context(False)

    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> bool:
        return self.model.forward_kv_only(input_ids, positions, hidden_states)

    def forward_last_rows(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        row_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.model.forward_last_rows(
            input_ids, positions, hidden_states, row_indices
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        head = (
            self._sm70_draft_head if self._sm70_draft_head is not None else self.lm_head
        )
        return self.logits_processor(head, hidden_states)

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        head = (
            self._sm70_draft_head if self._sm70_draft_head is not None else self.lm_head
        )
        return self.logits_processor.get_top_tokens(head, hidden_states)

    def skip_checkpoint_weight(self, name: str) -> bool:
        # The drafter ships inside its target's checkpoint; without this the
        # loader reads the whole target again only for load_weights to drop
        # everything but the MTP tensors.
        remapped = _remap_mtp_weight_name(name)
        return remapped is None or (
            getattr(self, "share_target_io_weights", False)
            and remapped.startswith(("model.embed_tokens.", "lm_head."))
        )

    def adopt_target_buffers(self, target_model: nn.Module) -> None:
        """Share serially reused target workspaces after both are built."""
        target = next(
            (
                buffer
                for module in target_model.modules()
                if isinstance(
                    buffer := getattr(module, "topk_indices_buffer", None),
                    torch.Tensor,
                )
            ),
            None,
        )
        if target is not None and hasattr(self.model, "adopt_target_topk_indices"):
            released = self.model.adopt_target_topk_indices(target)
            if released:
                logger.info(
                    "MTP shares the target QSA top-k workspace (%.1f MiB).",
                    released / 2**20,
                )
        # Identical RoPE tables (the draft's text RoPE and the target's
        # interleaved MRoPE share theta and length) are kept once.
        target_tables = [
            module.cos_sin_cache
            for module in target_model.modules()
            if isinstance(getattr(module, "cos_sin_cache", None), torch.Tensor)
        ]
        shared = 0
        for module in self.modules():
            own = getattr(module, "cos_sin_cache", None)
            if not isinstance(own, torch.Tensor):
                continue
            for table in target_tables:
                if (
                    table is not own
                    and table.shape == own.shape
                    and table.dtype == own.dtype
                    and table.device == own.device
                    and torch.equal(table, own)
                ):
                    module.cos_sin_cache = table
                    shared += own.numel() * own.element_size()
                    break
        if shared:
            logger.info("MTP shares %.1f MiB of target RoPE tables.", shared / 2**20)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names():
            for name, weight in weights:
                remapped_name = _remap_mtp_weight_name(name)
                if remapped_name is not None and not self.skip_checkpoint_weight(name):
                    yield remapped_name, weight

        loader = AutoWeightsLoader(
            self,
            skip_substrs=["hyper_connection_mixer.block_inject_weight"],
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        from .mtp_fp8_checkpoint import prepare_mtp_fp8_checkpoint

        loaded_weights = loader.load_weights(
            prepare_mtp_fp8_checkpoint(
                remap_weight_names(),
                self.model.fp8_mtp_checkpoint_prefixes,
                tp_size=self.model.fp8_mtp_tp_size,
                num_experts=self.model.config.num_experts,
            )
        )
        _validate_mtp_expert_weights_loaded(self, loaded_weights)
        # Phase 2: an E4M3 main KV cache makes the drafter's QSA layer E4M3 too.
        # Finalize its calibrated k/v scales strictly from the checkpoint (no
        # runtime fallback; missing names are listed). No-op for FP16/BF16 caches
        # and on the PLE offload process (is_offload_process()).
        from .model import _finalize_qsa_e4m3_scale_load

        _finalize_qsa_e4m3_scale_load(
            self,
            loaded_weights,
            self.model._kv_cache_dtype,
            require_calibrated_speculative_draft=True,
        )
        return loaded_weights


__all__ = ["Qwen4ExpMTP", "Qwen4ExpMultiTokenPredictor"]
