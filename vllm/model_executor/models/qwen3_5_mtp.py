# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3_5 MTP model."""

import copy
import typing
from collections.abc import Callable, Iterable

import regex as re
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.execution_policy import layer_policy
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
from vllm.model_executor.models.qwen3_next import QwenNextMixtureOfExperts
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig
from vllm.transformers_utils.configs.qwen3_5_moe import Qwen3_5MoeTextConfig

from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
    _require_is_multimodal,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    _merge_multimodal_embeddings,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)

logger = init_logger(__name__)

_SM70_MTP_DENSE_F16_SUFFIXES = {
    "fc",
    "qkv_proj",
    "o_proj",
    "out_proj",
    "gate_up_proj",
    "down_proj",
}


def _parse_sm70_mtp_dense_f16_allowlist(policy=None) -> set[str]:
    policy = layer_policy() if policy is None else policy
    raw = policy.mtp_dense_allowlist
    if raw is None:
        return set(_SM70_MTP_DENSE_F16_SUFFIXES)
    lowered = raw.strip().lower()
    if lowered in {"", "0", "false", "off", "none"}:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _mark_sm70_mtp_dense_f16_modules(model: nn.Module, policy=None) -> None:
    policy = layer_policy() if policy is None else policy
    if not policy.value("mtp_dense_fastpath"):
        return

    suffixes = _parse_sm70_mtp_dense_f16_allowlist(policy)
    if not suffixes:
        return

    marked: set[str] = set()
    for module in model.modules():
        prefix = getattr(module, "prefix", "")
        if not prefix:
            continue
        suffix = prefix.rsplit(".", 1)[-1]
        if suffix not in suffixes:
            continue
        module._sm70_f16_force_enable = True
        module._sm70_f16_forbidden = False
        marked.add(suffix)

    if marked:
        logger.info_once(
            "SM70 MTP draft dense fp16 TurboMind fast path requested for %s.",
            ",".join(sorted(marked)),
            scope="local",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class Qwen3_5MultiTokenPredictor(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        share_target_embed_tokens: bool = False,
    ):
        super().__init__()

        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config

        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = model_config.hf_text_config

        self.config = config
        self._runtime_trace = vllm_config.observability_config.runtime_trace

        self.vocab_size = config.vocab_size

        if self._runtime_trace.value("mtp_load"):
            logger.warning(
                "Qwen3_5MultiTokenPredictor init quant_config=%s",
                type(quant_config).__name__ if quant_config is not None else "None",
            )

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.embed_tokens = (
            PPMissingLayer()
            if share_target_embed_tokens
            else VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        )

        # Workaround: mtp.fc is stored as BF16 in NVFP4 checkpoints but is
        # missing from hf_quant_config.json exclude_modules. Force unquantized.
        # Ref: https://github.com/vllm-project/vllm/pull/38650
        # Ref: https://github.com/NVIDIA/Model-Optimizer/pull/1124
        fc_quant = (
            None
            if (quant_config and quant_config.get_name() == "modelopt_fp4")
            else quant_config
        )
        if fc_quant is not None:
            fc_method = fc_quant.get_quant_method(
                nn.Linear(1, 1, bias=False, device="meta"),
                prefix=f"{prefix}.fc",
            )
            if fc_method is None or isinstance(fc_method, UnquantizedLinearMethod):
                fc_quant = None
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        self._fc_input_sharded = bool(
            fc_quant is None
            and current_platform.is_device_capability(70)
            and tp_size >= 2
            and tp_size % 2 == 0
            and self.config.hidden_size % (tp_size // 2) == 0
        )
        self._fc_tp_rank = tp_rank
        self._fc_tp_size = tp_size
        if self._fc_input_sharded:
            self.register_buffer(
                "_fc_use_embed",
                torch.tensor(tp_rank < (tp_size // 2), dtype=torch.bool),
                persistent=False,
            )
            self.fc = RowParallelLinear(
                self.config.hidden_size * 2,
                self.config.hidden_size,
                input_is_parallel=True,
                bias=False,
                return_bias=False,
                quant_config=fc_quant,
                prefix=f"{prefix}.fc",
            )
        else:
            self.fc = ColumnParallelLinear(
                self.config.hidden_size * 2,
                self.config.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=fc_quant,
                prefix=f"{prefix}.fc",
            )

        self.layers = torch.nn.ModuleList(
            Qwen3_5DecoderLayer(
                vllm_config,
                layer_type="full_attention",
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        _mark_sm70_mtp_dense_f16_modules(self, layer_policy(vllm_config))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # The drafter is stage-local, so this module is always a complete
        # model: gpu_model_runner returns the IntermediateTensors on every
        # non-final pipeline rank before speculation is reached, and the MTP
        # layers here are replicated rather than partitioned. Branching on the
        # TARGET model's pipeline position sent the final rank into the
        # "receive from the previous stage" path and asserted on intermediate
        # tensors that nobody sends.
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
        if getattr(self, "_fc_input_sharded", False):
            half = self._fc_tp_size // 2
            # Keep both inputs live in a rank-symmetric FX graph so compiler
            # dead-code elimination and allreduce-RMSNorm fusion emit identical
            # collective sequences on every TP worker.
            fc_src = torch.where(self._fc_use_embed, inputs_embeds, hidden_states)
            norm = (
                self.pre_fc_norm_embedding
                if self._fc_tp_rank < half
                else self.pre_fc_norm_hidden
            )
            fc_in = norm(fc_src)
            if half > 1:
                shard_idx = self._fc_tp_rank % half
                width = fc_in.shape[-1] // half
                fc_in = fc_in[
                    ..., shard_idx * width : (shard_idx + 1) * width
                ].contiguous()
            hidden_states = self.fc(fc_in)
        else:
            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            hidden_states = self.fc(hidden_states)

        current_step_idx = spec_step_idx % self.num_mtp_layers
        hidden_states, residual = self.layers[current_step_idx](
            positions=positions,
            hidden_states=hidden_states,
            residual=None,
        )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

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
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts
            if hasattr(self.config, "num_experts")
            else 0,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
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
        if self._runtime_trace.value("mtp_load"):
            logger.warning(
                "Qwen3_5MultiTokenPredictor loaded %d tensors into %d params",
                len(loaded_params),
                len(params_dict),
            )
            if self._runtime_trace.value("mtp_load_verbose"):
                missing_params = sorted(set(params_dict.keys()) - loaded_params)
                if missing_params:
                    logger.warning(
                        "Qwen3_5MultiTokenPredictor missing params (%d): %s",
                        len(missing_params),
                        ", ".join(missing_params),
                    )
                loaded_param_names = sorted(loaded_params)
                if loaded_param_names:
                    logger.warning(
                        "Qwen3_5MultiTokenPredictor loaded params (%d): %s",
                        len(loaded_param_names),
                        ", ".join(loaded_param_names),
                    )
        return loaded_params


def _mixed_target_has_nvfp4_mlp(config: dict, num_layers: int) -> bool:
    """Recognize a mixed checkpoint with native NVFP4 text MLPs throughout."""
    if num_layers <= 0:
        return False
    # ModelOpt declares codecs per tensor. Compressed-tensors declares them
    # per group. Avoid inferring text weight precision from the head or vision.
    targets = {
        name
        for name, spec in (config.get("quantized_layers") or {}).items()
        if spec.get("quant_algo") in {"NVFP4", "W4A16_NVFP4"}
        and spec.get("group_size", 16) == 16
    }
    for group in (config.get("config_groups") or {}).values():
        weights = group.get("weights") or {}
        if (
            group.get("format") == "nvfp4-pack-quantized"
            and weights.get("group_size", 16) == 16
        ):
            targets.update(group.get("targets") or ())
    projections = set()
    for name in targets:
        match = re.fullmatch(
            r"(?:(?:model|language_model|text_model)\.)*layers\.(\d+)\.mlp\."
            r"(gate_proj|up_proj|down_proj)",
            name,
        )
        if match and int(match[1]) < num_layers:
            projections.add((int(match[1]), match[2]))
    return len(projections) == 3 * num_layers


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class Qwen3_5MTP(nn.Module, SupportsMultiModal, SupportsPP):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    @staticmethod
    def _mtp_quant_disabled_in_hf_config(*hf_configs: object) -> bool:
        for cfg in hf_configs:
            if cfg is None:
                continue
            quant_cfg = getattr(cfg, "quantization_config", None)
            if quant_cfg is None:
                continue

            for key in ("modules_to_not_convert", "ignore"):
                entries = (
                    quant_cfg.get(key)
                    if isinstance(quant_cfg, dict)
                    else getattr(quant_cfg, key, None)
                )
                if not entries:
                    continue
                for entry in entries:
                    pattern = str(entry)
                    if pattern in ("mtp", "model.mtp"):
                        return True
                    if pattern.startswith("re:"):
                        expr = pattern[3:]
                        if re.search(expr, "model.mtp.fc") and re.search(
                            expr, "model.mtp.layers.0.mlp.down_proj"
                        ):
                            return True

        return False

    @staticmethod
    def _target_uses_nvfp4(vllm_config: VllmConfig) -> bool:
        if not vllm_config.kernel_config.sm70_nvfp4.qpn2:
            return False
        quant_config = vllm_config.quant_config
        if quant_config is not None:
            name = quant_config.get_name()
            if name == "modelopt_fp4":
                return True
            if (
                name == "compressed-tensors"
                and getattr(quant_config, "quant_format", None)
                == "nvfp4-pack-quantized"
            ):
                return True
        for cfg in (
            vllm_config.model_config.hf_text_config,
            vllm_config.model_config.hf_config,
        ):
            quant_cfg = getattr(cfg, "quantization_config", None)
            if quant_cfg is None:
                continue
            fmt = (
                quant_cfg.get("format")
                if isinstance(quant_cfg, dict)
                else getattr(quant_cfg, "format", None)
            )
            algo = (
                quant_cfg.get("quant_algo")
                if isinstance(quant_cfg, dict)
                else getattr(quant_cfg, "quant_algo", None)
            )
            if (
                isinstance(quant_cfg, dict)
                and (fmt == "mixed-precision" or algo == "MIXED_PRECISION")
                and _mixed_target_has_nvfp4_mlp(
                    quant_cfg,
                    getattr(
                        vllm_config.model_config.hf_text_config, "num_hidden_layers", 0
                    ),
                )
            ):
                return True
            if fmt == "nvfp4-pack-quantized" or str(algo).upper() == "NVFP4":
                return True
        return False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3_5MTP currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )

        self.quant_config = vllm_config.quant_config
        policy = layer_policy(vllm_config)
        self.share_target_io_weights = policy.mtp_share_io_weights
        mtp_vllm_config = vllm_config
        keep_quant = policy.mtp_keep_quant
        if (
            self.quant_config is not None
            and not keep_quant
            and self._mtp_quant_disabled_in_hf_config(
                config,
                vllm_config.model_config.hf_config,
            )
        ):
            # Qwen3.5/Qwen3.6 AWQ checkpoints commonly keep the MTP branch in
            # full precision (`modules_to_not_convert` includes "mtp"). Build
            # that branch unquantized so loader params match checkpoint tensors.
            self.quant_config = None
            mtp_vllm_config = copy.copy(vllm_config)
            mtp_vllm_config.quant_config = None
            logger.info(
                "Qwen3_5MTP: disabling quantization for MTP branch based on "
                "config.quantization_config.modules_to_not_convert."
            )

        super().__init__()
        self.config = config
        # The target's embedding only lives on the first pipeline rank, and
        # load_eagle_model skips embedding sharing under PP. A shared (missing)
        # embedding would stay a PPMissingLayer on the drafter's rank, so the
        # drafter builds and loads its own copy there.
        self.model = Qwen3_5MultiTokenPredictor(
            vllm_config=mtp_vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
            share_target_embed_tokens=(
                self.share_target_io_weights and get_pp_group().world_size == 1
            ),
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
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        if vllm_config.kernel_config.sm70_mtp_draft_qpn8:
            from vllm.model_executor.layers.quantization.sm70_mtp_draft_qpn8 import (
                mark_mtp_draft_qpn8,
            )

            mark_mtp_draft_qpn8(
                self.model,
                prefer_nvfp4=self._target_uses_nvfp4(vllm_config),
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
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
            self.model.embed_input_ids,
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

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        spec_step_idx = int(kwargs.get("spec_step_idx", 0))
        hidden_states = self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def prepare_sm70_draft_head(self) -> None:
        # Called by the Eagle loader after the target head is shared and
        # before KV allocation, so the hot pack is resident before sizing.
        hot = self.vllm_config.kernel_config.sm70_draft_hot_vocab
        logger.info_once("SM70 MTP draft head preparation: hot vocabulary %d.", hot)
        if getattr(self, "_sm70_draft_head", None) is not None:
            return
        if hot <= 0:
            if self.vllm_config.kernel_config.sm70_mtp_refined_head:
                from vllm.model_executor.models.qwen3_5_mtp_refined_head import (
                    prepare_mtp_refined_head,
                )

                self._sm70_draft_head = prepare_mtp_refined_head(
                    self.lm_head, self.vllm_config
                )
            return
        from vllm.model_executor.models.qwen3_5_mtp_sm70_head import (
            prepare_mtp_hot_qpn8_head,
        )

        self._sm70_draft_head = prepare_mtp_hot_qpn8_head(
            self.lm_head,
            hot,
            self.vllm_config.kernel_config.sm70_draft_hot_vocab_ids,
        )

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        head = getattr(self, "_sm70_draft_head", None) or self.lm_head
        return self.logits_processor.get_top_tokens(head, hidden_states)

    @staticmethod
    def _draft_weight_name(name: str) -> str | None:
        """The drafter's name for a checkpoint tensor, None for the target's."""
        if name.startswith("mtp."):
            return name.replace("mtp.", "model.")
        if "embed_tokens" in name:
            return name.replace("language_model.", "")
        if "lm_head" in name:
            return name
        return None

    def skip_checkpoint_weight(self, name: str) -> bool:
        # The drafter ships inside its target's checkpoint; without this the
        # loader reads the whole target again only for load_weights to drop
        # everything but mtp.* (47 s for the 27B under direct I/O).
        return self._draft_weight_name(name) is None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names(weights):
            for name, weight in weights:
                draft_name = self._draft_weight_name(name)
                if draft_name is not None:
                    yield draft_name, weight

        loader = AutoWeightsLoader(self)
        return loader.load_weights(remap_weight_names(weights))


class Qwen3_5MoeMTP(Qwen3_5MTP, QwenNextMixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.set_moe_parameters()
