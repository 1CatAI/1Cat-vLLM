# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import math
import weakref
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm import _sm70_ops as sm70_ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.config.sm70_runtime import capture_runtime_trace
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.transformers_utils.repo_utils import get_hf_file_bytes
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

from .dflash_sm70 import dflash_layered_rms_norm_sm70
from .qwen2 import Qwen2MLP as Qwen3MLP
from .qwen3 import Qwen3ForCausalLM
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
    process_eagle_weight,
)

logger = init_logger(__name__)


_SLIDING_ATTENTION = "sliding_attention"

_SCALED_FP8_SCALES_CACHE: dict[
    tuple[int, int, int | None, float], torch.Tensor | None
] = {}


def _get_lossless_scaled_fp8_scales(
    scales: torch.Tensor, input_scale: float
) -> torch.Tensor | None:
    key = (id(scales), scales.data_ptr(), scales.device.index, input_scale)
    if key in _SCALED_FP8_SCALES_CACHE:
        return _SCALED_FP8_SCALES_CACHE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    if (
        input_scale <= 0.0
        or not math.isfinite(input_scale)
        or math.frexp(input_scale)[0] != 0.5
        or scales.dtype != torch.float16
    ):
        _SCALED_FP8_SCALES_CACHE[key] = None
        weakref.finalize(scales, _SCALED_FP8_SCALES_CACHE.pop, key, None)
        return None
    scaled = (scales.float() / input_scale).to(torch.float16)
    reconstructed = (scaled.float() * input_scale).to(torch.float16)
    result = scaled if bool(torch.equal(reconstructed, scales)) else None
    _SCALED_FP8_SCALES_CACHE[key] = result
    weakref.finalize(scales, _SCALED_FP8_SCALES_CACHE.pop, key, None)
    return result


def _dflash2_scaled_fp8_m8_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    split: int,
    input_scale: float,
) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    rows = x_c.shape[0]
    output = x_c.new_empty((rows, weight.shape[0]))
    if 0 < rows <= 64 and rows % 8 == 0:
        scaled_scales = _get_lossless_scaled_fp8_scales(scales, input_scale)
        if scaled_scales is not None:
            src_x = x_c
            use_scales = scaled_scales
        else:
            src_x = x_c / input_scale
            use_scales = scales
        if (
            rows > 32
            and src_x.shape[1] >= 256
            and src_x.shape[1] % 256 == 0
            and weight.shape[0] % 32 == 0
            and hasattr(torch.ops._C, "sm70_qpn8_m64_gemm_out")
        ):
            torch.ops._C.sm70_qpn8_m64_gemm_out(output, src_x, codes, use_scales)
            return output
        step = 32
        for start in range(0, rows, step):
            end = min(start + step, rows)
            chunk_rows = end - start
            chunk_split = 16 if (chunk_rows > 16 and split < 12) else split
            nacc = 1 if chunk_rows <= 8 else 2
            sm70_ops.fp8_qpn8_gemm_sm70_out(
                output[start:end],
                src_x[start:end],
                codes,
                use_scales,
                chunk_split,
                nacc,
                True,
                False,
            )
    else:
        torch.mm(x_c / input_scale, weight.t(), out=output)
    return output


def _dflash2_scaled_fp8_m8_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    split: int,
    input_scale: float,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="sm70_dflash2_scaled_fp8_m8_dispatch",
    op_func=_dflash2_scaled_fp8_m8_dispatch,
    fake_impl=_dflash2_scaled_fp8_m8_dispatch_fake,
)


def _dflash_context_projection_dtype(projection: nn.Module) -> torch.dtype | None:
    method = getattr(projection, "quant_method", None)
    kernel = getattr(method, "kernel", None)
    dtype = getattr(kernel, "input_dtype", None)
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return dtype
    weight = getattr(projection, "weight", None)
    if weight is not None and weight.is_floating_point():
        return weight.dtype
    # Packed weights have no floating weight parameter. Their quantization
    # method declares the projection operand dtype independently of storage.
    dtype = getattr(method, "params_dtype", None)
    return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else None


def _dflash_layer_causal(config: Qwen3Config, layer_idx: int) -> bool:
    """Resolve explicit causality before falling back to legacy layer defaults."""
    is_causal = getattr(config, "is_causal", None)
    if is_causal is not None:
        return bool(is_causal)
    override = (getattr(config, "dflash_config", None) or {}).get("causal")
    if override is not None:
        return bool(override)
    layer_types = getattr(config, "layer_types", None)
    return bool(layer_types) and layer_types[layer_idx] == _SLIDING_ATTENTION


def dflash_has_any_non_causal(config: Qwen3Config) -> bool:
    """Whether the draft needs a non-causal-capable backend, resolved from config
    (config mirror of the model's ``get_draft_attn_causal``, usable pre-build)."""
    return not all(
        _dflash_layer_causal(config, i) for i in range(config.num_hidden_layers)
    )


def _get_dflash_fc_input_size(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    config = spec_config.draft_model_config.hf_config
    aux_layers = get_eagle3_aux_layers_from_config(spec_config)
    num_features_to_use = len(aux_layers) if aux_layers else config.num_hidden_layers
    target_hidden_size = (
        getattr(config, "target_hidden_size", None) or config.hidden_size
    )
    return target_hidden_size * num_features_to_use


def _resolve_layer_attention(
    config: Qwen3Config, layer_idx: int
) -> tuple[int | None, bool]:
    """Resolve ``(sliding_window, causal)`` for one DFlash draft layer.

    +----------------------+-------------------------+--------------------------------+
    | Config               | ``layer_type``          | *``causal``                    |
    +======================+=========================+================================+
    | ``layer_types``      | SWA if ``use_swa``      | True if ``layer_types[i]=SWA`` |
    |                      | else ``layer_types[i]`` | else False                     |
    +----------------------+-------------------------+--------------------------------+
    | ``layer_types=None`` | SWA                     | False                          |
    | + ``use_swa=True``   |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    | ``layer_types=None`` | Full                    | False                          |
    | + ``use_swa=False``  |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    * If ``dflash_config.causal`` is set, its value overrides ``causal`` for all layers.

    This is to support a varied ecosystem of checkpoints, including:
    - XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash (sets "use_swa", assumes non-causal)
    - z-lab/gemma-4-31B-it-DFlash (has mixed layer types, assumes causal only for SWA)
    - z-lab/Qwen3.5-9B-DFlash ("standard" DFlash, all full attn, assumes non-causal)
    """
    dflash_config = getattr(config, "dflash_config", None) or {}
    layer_types = getattr(config, "layer_types", None)
    use_swa = dflash_config.get("use_swa", False)

    any_sliding = False
    if layer_types is not None:
        num_sliding = sum(lt == _SLIDING_ATTENTION for lt in layer_types)
        any_sliding = num_sliding > 0
        # Mixed sliding/full attention needs multiple KV groups (V2 runner only).
        if (
            0 < num_sliding < len(layer_types)
            and not get_current_vllm_config().use_v2_model_runner
        ):
            raise NotImplementedError(
                "DFlash drafters with mixed sliding/full attention require "
                "the V2 model runner; relaunch with "
                "VLLM_USE_V2_MODEL_RUNNER=1."
            )

    # ``use_swa`` forces SWA on every layer, even an all-full ``layer_types``.
    if layer_types is None or (use_swa and not any_sliding):
        is_sliding = use_swa
    else:
        is_sliding = layer_types[layer_idx] == _SLIDING_ATTENTION

    sliding_window = None
    if is_sliding:
        sliding_window = dflash_config.get(
            "swa_window_size", getattr(config, "sliding_window", None)
        )
        if sliding_window is None:
            raise ValueError(
                "DFlash sliding attention requires a window size configured in "
                "dflash_config.swa_window_size or the top-level sliding_window."
            )

    return sliding_window, _dflash_layer_causal(config, layer_idx)


class DFlashQwen3Attention(nn.Module):
    """Attention for DFlash speculative decoding.

    Context KVs are pre-inserted into the KV cache before the forward pass.
    This layer handles only query tokens via standard attention.
    Adapted from Qwen3Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        attention_bias: bool = False,
        add_swa_attention_sink_bias: bool = False,
        sliding_window: int | None = None,
        causal: bool = False,
        is_neox_style: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,  # DFlash has o_proj bias when using attention bias
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            is_neox_style=is_neox_style,
            rope_parameters=rope_parameters,
        )
        self.is_neox_style = bool(is_neox_style)
        logger.info_once(
            "DFlash draft RoPE layout resolved from its own config: neox=%s.",
            self.is_neox_style,
        )

        self.attention_sink_bias = (
            torch.nn.Parameter(torch.empty(self.num_heads), requires_grad=False)
            if add_swa_attention_sink_bias
            else None
        )

        self.sliding_window = sliding_window
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
            sinks=self.attention_sink_bias,
        )
        # The in-tree FlashAttention-V100 backend uses this marker to select
        # its DFlash-compatible non-causal paged-prefill fallback.
        self.attn.is_dflash_draft_attn = True
        self.attn.dflash_expected_causal = causal
        self.attn.dflash_expected_sliding_window = sliding_window
        self.attn.dflash_rope_is_neox_style = self.is_neox_style
        self.causal = causal
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """DFlash attention assumes that the KV cache is already populated
        with the context K/V from the target model's hidden states. This forward op
        computes attention for the query tokens only.
        See also: precompute_and_store_context_kv"""
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        fused_prep = getattr(self, "_sm70_dflash2_qk_rope", False)
        if fused_prep:
            q = torch.empty_like(q)
            k = torch.empty_like(k)
            torch.ops.vllm.sm70_dflash2_qk_norm_rope_cache(
                qkv,
                q,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_norm.variance_epsilon,
                self.attn.layer_name,
            )
        else:
            # Per-head RMSNorm
            q_shape, k_shape = q.shape, k.shape
            q = self.q_norm(
                q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
            ).view(q_shape)
            k = self.k_norm(
                k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
            ).view(k_shape)

            q, k = self.rotary_emb(positions, q, k)
        paged_gqa_win = (
            getattr(self, "_sm70_dflash2_paged_gqa", None) if fused_prep else None
        )
        if paged_gqa_win is not None:
            win_l, win_r = paged_gqa_win
            attn_output = torch.empty_like(q)
            torch.ops.vllm.sm70_dflash2_paged_gqa_m8(
                q,
                k,
                v,
                attn_output,
                float(self.scaling),
                bool(self.causal),
                int(win_l),
                int(win_r),
                self.attn.layer_name,
            )
        else:
            attn_output = self.attn(q, k, v, kv_cache_updated=fused_prep)
        output_input_scale = getattr(self, "output_input_scale", 1.0)
        if output_input_scale != 1.0:
            o_proj = self.o_proj
            fp8_codes = getattr(o_proj, "_sm70_dflash2_fp8_codes", None)
            if (
                fp8_codes is not None
                and o_proj.bias is None
                and o_proj.input_is_parallel
                and not envs.VLLM_BATCH_INVARIANT
                and not getattr(o_proj, "_sm70_f16_prepared", False)
                and attn_output.ndim == 2
                and attn_output.dtype == torch.float16
                and attn_output.shape[1] == o_proj.weight.shape[1]
            ):
                output = torch.ops.vllm.sm70_dflash2_scaled_fp8_m8_dispatch(
                    attn_output,
                    o_proj.weight,
                    fp8_codes,
                    o_proj._sm70_dflash2_fp8_scales,
                    o_proj._sm70_dflash2_fp8_split,
                    float(output_input_scale),
                )
                if o_proj.reduce_results and o_proj.tp_size > 1:
                    output = tensor_model_parallel_all_reduce(output)
                return output
            attn_output = attn_output / output_input_scale
        output, _ = self.o_proj(attn_output)
        return output


class DFlashQwen3DecoderLayer(nn.Module):
    attention_cls = DFlashQwen3Attention

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: Qwen3Config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        attn_type = AttentionType.DECODER

        # DFlash drafts store the sink-bias flag inside dflash_config; fall back
        # to the top-level attribute used by other (e.g. MiMo) configs.
        dflash_config = getattr(config, "dflash_config", None) or {}
        add_swa_attention_sink_bias = dflash_config.get(
            "attention_sink_bias",
            getattr(config, "add_swa_attention_sink_bias", False),
        )

        # Resolve this layer's attention mode (full vs sliding window, causal vs
        # non-causal) from the draft config.
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)

        # RoPE layout. The rotation applies to the draft's own Q/K, so this is
        # fixed by how the head was distilled, not by the target. A mismatch is
        # silent and collapses acceptance, so an interleaved-trained checkpoint
        # must declare it; released DFlash checkpoints otherwise use neox.
        is_neox_style = getattr(config, "is_neox_style", True)

        self.self_attn = self.attention_cls(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            add_swa_attention_sink_bias=add_swa_attention_sink_bias,
            sliding_window=sliding_window,
            causal=causal,
            is_neox_style=is_neox_style,
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def _has_dense_qkv_weight(attn: nn.Module) -> bool:
    """True when ``attn.qkv_proj.weight`` is the plain ``[N, K]`` matrix.

    Quantized checkpoints keep packed codes under the same attribute name, so
    slicing rows out of it silently yields a differently shaped tensor.
    """
    return isinstance(
        getattr(attn.qkv_proj, "quant_method", None), UnquantizedLinearMethod
    )


@support_torch_compile
class DFlashQwen3Model(nn.Module):
    decoder_layer_cls = DFlashQwen3DecoderLayer

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "midlayer.": "layers.0.",
            # Muse-Glimmer-30B-assistant names the aux-hidden-state encoder
            # `encoder.fc` / `encoder.output_norm_enc`; this head calls them
            # `fc` / `hidden_norm`. Same tensors and shapes, different names.
            "encoder.output_norm_enc.": "hidden_norm.",
            "encoder.fc.": "fc.",
        },
    )

    def _make_context_projection(
        self,
        *,
        vllm_config: VllmConfig,
        input_size: int,
        output_size: int,
        prefix: str,
    ) -> nn.Module:
        return ReplicatedLinear(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=prefix,
            return_bias=False,
        )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)

        drafter_config = getattr(self.config, "eagle_config", {})
        drafter_config.update(getattr(self.config, "dflash_config", {}))

        if drafter_config is not None and "use_aux_hidden_state" in drafter_config:
            self.use_aux_hidden_state = drafter_config["use_aux_hidden_state"]
        else:
            self.use_aux_hidden_state = True

        current_vllm_config = get_current_vllm_config()

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        # Masked query slots are fed to the draft as `mask_token_id`. Most DFlash
        # checkpoints will have the mask embedding in the vocabulary embedding table
        # at that slot id. Some checkpoints (XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash) ship
        # with a separate mask embedding tensor to use instead. When present, we load it
        # and substitute it for embed_tokens[mask_token_id] when computing embeddings.
        self.mask_token_id = drafter_config.get("mask_token_id")
        self.mask_embedding = nn.Parameter(
            torch.zeros(self.config.hidden_size, dtype=vllm_config.model_config.dtype),
            requires_grad=False,
        )
        self.has_separate_mask_embedding = False

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    current_vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    cache_config=current_vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        if self.use_aux_hidden_state:
            self.fc = self._make_context_projection(
                vllm_config=vllm_config,
                input_size=_get_dflash_fc_input_size(vllm_config),
                output_size=self.config.hidden_size,
                prefix=maybe_prefix(prefix, "fc"),
            )
        self.hidden_norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_tokens(input_ids)
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            # Replace masked slots with the dedicated mask embedding.
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds

    def _build_context_kv_buffers(
        self,
        layers_attn: list[nn.Module],
        has_bias: bool,
    ) -> None:
        self._hidden_norm_weight = self.hidden_norm.weight.data

        # KV projection weights: [num_layers * 2 * kv_size, hidden_size].
        # Only a plain nn.Linear keeps that matrix in `.weight`; a quantized
        # draft checkpoint stores packed codes there instead (NVFP4 packs two
        # values per byte, so the tensor is [N, K // 2]), and the dense rows
        # are reachable only through the quantization method. That method is
        # not usable yet -- this builder runs at the end of load_weights,
        # before process_weights_after_loading -- so defer the fusion to the
        # first projection instead. See _fuse_dense_kv_weight.
        self._context_kv_attn_layers = layers_attn
        if all(_has_dense_qkv_weight(a) for a in layers_attn):
            kv_weights = [a.qkv_proj.weight[a.q_size :] for a in layers_attn]
            self._fused_kv_weight: torch.Tensor | None = torch.cat(kv_weights, dim=0)
        else:
            self._fused_kv_weight = None
        if has_bias:
            kv_biases = [a.qkv_proj.bias[a.q_size :] for a in layers_attn]
            self._fused_kv_bias: torch.Tensor | None = torch.cat(kv_biases, dim=0)
        else:
            self._fused_kv_bias = None
        self._sm70_fused_kv_m8_packed: torch.Tensor | None = None
        self._sm70_fused_kv_m8_geom: tuple[int, int] | None = None
        self._sm70_fused_kv_m8_checked = False
        if (
            self._fused_kv_weight is not None
            and self._fused_kv_bias is None
            and hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out")
        ):
            self._sm70_fused_kv_m8_checked = True
            from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                pack_dflash2_fp16_m8_weight,
            )

            packed_info = pack_dflash2_fp16_m8_weight(self._fused_kv_weight)
            if packed_info is not None:
                self._sm70_fused_kv_m8_packed, self._sm70_fused_kv_m8_geom = packed_info
                logger.info_once(
                    "SM70 DFlash2 FP16 M8 context KV layout prepared: N%d/K%d, "
                    "tile=%d, warps=%d.",
                    self._fused_kv_weight.shape[0],
                    self._fused_kv_weight.shape[1],
                    self._sm70_fused_kv_m8_geom[0],
                    self._sm70_fused_kv_m8_geom[1],
                )

        # K-norm weights stacked into one contiguous [num_layers, head_dim]
        # tensor so the per-layer K-norm runs as a single grouped kernel.
        self._k_norm_weights = torch.stack(
            [a.k_norm.weight.data for a in layers_attn], dim=0
        ).contiguous()
        if (
            capture_runtime_trace().dflash.value("context_kv")
            and get_tensor_model_parallel_rank() == 0
        ):
            row_diffs = (
                self._k_norm_weights.float()
                .sub(self._k_norm_weights[0].float())
                .abs()
                .amax(dim=-1)
                .tolist()
            )
            logger.warning(
                "DFlash loaded context K-norm weight diagnostics: shape=%s "
                "max_diff_from_layer0=%s",
                tuple(self._k_norm_weights.shape),
                row_diffs,
            )
        # The grouped call below relies on the stable-ABI RMSNorm extension
        # selecting one weight row per outer (layer) index. Older binaries
        # silently accepted the 2-D tensor but applied row zero to every
        # layer, which severely lowers DFlash acceptance without affecting
        # target-only output quality. Verify the loaded binary once before
        # trusting its grouped result.
        self._batched_k_norm_runtime_verified: bool | None = None
        self._sm70_context_k_debugged = False

    def _build_fused_kv_buffers(self) -> None:
        """Build fused weight buffers for precompute_and_store_context_kv.

        Must be called after weights are loaded. Stacks the KV-projection
        weights, K-norm weights, and RoPE parameters from every attention
        layer so that precompute_and_store_context_kv can run one fused
        GEMM for all layers at once. Also aliases the weight of the hidden_norm.
        """
        layers_attn = [layer.self_attn for layer in self.layers]
        attn0 = layers_attn[0]
        has_bias = attn0.qkv_proj.bias is not None

        self._build_context_kv_buffers(layers_attn, has_bias)

        # RoPE parameters
        self._rope_head_size = attn0.rotary_emb.head_size
        self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
        self._rope_is_neox = attn0.rotary_emb.is_neox_style
        # Validation that RoPE params are the same across all layers
        for attn in layers_attn[1:]:
            assert (
                attn.rotary_emb.head_size == self._rope_head_size
                and attn.rotary_emb.is_neox_style == self._rope_is_neox
            ), "All layers must have the same RoPE parameters for DFlash precomputation"

        # Layer metadata
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._rms_norm_eps = attn0.q_norm.variance_epsilon
        # Validation that all layers have the same attention config
        for attn in layers_attn[1:]:
            assert (
                attn.kv_size == self._kv_size
                and attn.head_dim == self._head_dim
                and attn.num_kv_heads == self._num_kv_heads
                and attn.q_norm.variance_epsilon == self._rms_norm_eps
            ), "All layers must have the same attn config for DFlash precomputation"

        # References to inner Attention layers for direct cache writes
        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

    def _fuse_dense_kv_weight(self, dtype: torch.dtype, device: torch.device) -> None:
        """Build the fused context K/V matrix for a quantized draft head.

        Feeding an identity matrix through the layer's own quantization
        method returns the dense transposed weight, whatever the packing is,
        so this needs no knowledge of NVFP4/FP8/marlin layouts. Runs once, on
        the first context projection, when process_weights_after_loading has
        completed. The per-step decode path keeps using the quantized
        weights; only this prefill-time fusion is materialized dense.
        """
        rows = []
        for attn in self._context_kv_attn_layers:
            qkv = attn.qkv_proj
            eye = torch.eye(qkv.input_size_per_partition, dtype=dtype, device=device)
            weight_t = qkv.quant_method.apply(qkv, eye, None)
            rows.append(weight_t.t()[attn.q_size :].contiguous())
            del eye, weight_t
        self._fused_kv_weight = torch.cat(rows, dim=0)

    def _project_context_kv(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._fused_kv_weight is None:
            self._fuse_dense_kv_weight(context_states.dtype, context_states.device)
        # --- Fused KV projection (one GEMM for all layers) ---
        normed_context_states = self._normalize_context_states(context_states)
        packed_kv = getattr(self, "_sm70_fused_kv_m8_packed", None)
        if (
            packed_kv is None
            and not getattr(self, "_sm70_fused_kv_m8_checked", False)
            and self._fused_kv_bias is None
            and not torch.cuda.is_current_stream_capturing()
            and hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out")
        ):
            self._sm70_fused_kv_m8_checked = True
            from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                pack_dflash2_fp16_m8_weight,
            )

            packed_info = pack_dflash2_fp16_m8_weight(self._fused_kv_weight)
            if packed_info is not None:
                packed_kv, self._sm70_fused_kv_m8_geom = packed_info
                self._sm70_fused_kv_m8_packed = packed_kv
        if (
            packed_kv is not None
            and self._fused_kv_bias is None
            and normed_context_states.ndim == 2
            and normed_context_states.dtype == torch.float16
            and normed_context_states.is_contiguous()
            and 1 <= normed_context_states.shape[0] <= 64
        ):
            all_kv_flat = normed_context_states.new_empty(
                (normed_context_states.shape[0], self._fused_kv_weight.shape[0])
            )
            tile, warps = self._sm70_fused_kv_m8_geom
            cublas_route = False
            from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                dflash2_fp16_m8_cublas_route,
            )

            cublas_route = dflash2_fp16_m8_cublas_route(
                all_kv_flat,
                normed_context_states,
                self._fused_kv_weight,
            )
            if not cublas_route:
                torch.ops._C.sm70_dflash2_fp16_dispatch_out(
                    all_kv_flat,
                    normed_context_states,
                    packed_kv,
                    self._fused_kv_weight,
                    tile,
                    warps,
                )
        else:
            all_kv_flat = F.linear(
                normed_context_states, self._fused_kv_weight, self._fused_kv_bias
            )
        # Single contiguous copy that separates K/V and transposes to
        # layer-major layout.  Result: [2, L, num_ctx, nkv, hd] contiguous.
        # Indexing dim-0 gives contiguous [L, num_ctx, nkv, hd] for K and V.
        all_kv = (
            all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
            .permute(2, 1, 0, 3, 4)
            .contiguous()
        )
        all_k = all_kv[0]  # [L, num_ctx, nkv, hd], contiguous
        all_v = all_kv[1]  # [L, num_ctx, nkv, hd], contiguous
        return all_k, all_v

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        normed_context_states = torch.empty_like(context_states)
        ops.rms_norm(
            normed_context_states,
            context_states,
            self._hidden_norm_weight,
            self._rms_norm_eps,
        )
        return normed_context_states

    def _normalize_context_k_per_layer(self, all_k: torch.Tensor) -> torch.Tensor:
        """Reference path that works with pre-batched-weight RMSNorm binaries."""
        all_k_normed = torch.empty_like(all_k)
        for layer_idx in range(all_k.shape[0]):
            ops.rms_norm(
                all_k_normed[layer_idx],
                all_k[layer_idx],
                self._k_norm_weights[layer_idx],
                self._rms_norm_eps,
            )
        return all_k_normed

    def _verify_batched_context_k_norm_runtime(
        self, dtype: torch.dtype, device: torch.device
    ) -> bool:
        """Check the loaded stable extension with nonzero per-layer inputs."""
        num_layers, hidden_size = self._k_norm_weights.shape
        probe = torch.ones(
            (num_layers, 1, 1, hidden_size),
            dtype=dtype,
            device=device,
        )
        grouped = torch.empty_like(probe)
        ops.rms_norm(
            grouped,
            probe,
            self._k_norm_weights,
            self._rms_norm_eps,
        )
        per_layer = self._normalize_context_k_per_layer(probe)
        return torch.equal(grouped, per_layer)

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        # --- Grouped RMSNorm K across all layers ([L, num_ctx, nkv, hd]) ---
        # The weight is selected per layer by the outermost (layer) index.
        if (
            all_k.is_cuda
            and current_platform.is_cuda()
            and current_platform.is_device_capability(70)
        ):
            logger.info_once(
                "Using the fused per-layer DFlash context K RMSNorm fast path on SM70."
            )
            grouped = dflash_layered_rms_norm_sm70(
                all_k, self._k_norm_weights, self._rms_norm_eps
            )
            if (
                capture_runtime_trace().dflash.value("context_kv")
                and not self._sm70_context_k_debugged
                and get_tensor_model_parallel_rank() == 0
                and bool(torch.count_nonzero(all_k).item())
            ):
                reference = self._normalize_context_k_per_layer(all_k)
                diff = grouped.float().sub(reference.float()).abs()
                logger.warning(
                    "DFlash fused SM70 context K-norm diagnostics: "
                    "input_shape=%s max_diff=%.9g mean_diff=%.9g",
                    tuple(all_k.shape),
                    float(diff.max().item()),
                    float(diff.mean().item()),
                )
                self._sm70_context_k_debugged = True
            return grouped

        runtime_verified = getattr(self, "_batched_k_norm_runtime_verified", None)
        if runtime_verified is None:
            # This one-time comparison is normally consumed by model profiling
            # or warmup. Use synthetic nonzero inputs so an all-zero dummy run
            # cannot falsely approve a stale binary. The equality check
            # deliberately synchronizes once: silently using the wrong K
            # weights is a much larger failure than a cold startup fence.
            runtime_verified = self._verify_batched_context_k_norm_runtime(
                all_k.dtype, all_k.device
            )
            self._batched_k_norm_runtime_verified = runtime_verified
            if not runtime_verified:
                logger.warning_once(
                    "The loaded stable-ABI RMSNorm extension does not preserve "
                    "DFlash per-layer batched weights. Falling back to the "
                    "bitwise per-layer path; rebuild the vLLM stable extension "
                    "to restore the grouped K-normalization fast path."
                )

        if not runtime_verified:
            return self._normalize_context_k_per_layer(all_k)

        grouped = torch.empty_like(all_k)
        ops.rms_norm(
            grouped,
            all_k,
            self._k_norm_weights,
            self._rms_norm_eps,
        )
        return grouped

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | dict[str, torch.Tensor] | None
        ) = None,
    ) -> None:
        """Precompute K/V for context states write them into each layer's KV cache.

        Input context states are projected to K/V, normed, and have RoPE applied.
        Since the context shape is different than the query shape, we can't rely on the
        regular forward pass to apply torch.compile and CUDA graphs to this section.
        As such, this function is optimized to minimize the number of torch ops present:
        we use fused vLLM kernels for RMSNorm and RoPE, fuse the GEMM into one
        large projection, and avoid cloning buffers (with .contiguous()) where possible.

        When context_slot_mapping is None (e.g. during dummy_run) only
        the computation runs, and no K/V is written to cache.
        """
        all_k, all_v = self.compute_context_kv(context_states, context_positions)
        self.store_context_kv(all_k, all_v, context_slot_mapping)

    def compute_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project context without modifying the KV cache."""
        if not hasattr(self, "_num_attn_layers"):
            logger.warning_once(
                "DFlash buffer initialization was skipped. If dummy weights are not "
                "in use, this may indicate an error in weight loading."
            )
            self._build_fused_kv_buffers()

        num_ctx = context_states.shape[0]
        L = self._num_attn_layers
        kv = self._kv_size
        hd = self._head_dim
        nkv = self._num_kv_heads

        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)
        all_k_normed = self._normalize_context_k(all_k)

        # --- Fused RoPE across all layers ---
        # View as [L * num_ctx, kv] so RoPE sees one big batch (no copy).
        # In-place RoPE: pass K as the "query" arg with key=None.
        all_k_flat = all_k_normed.view(L * num_ctx, kv)
        positions_repeated = context_positions.repeat(L)
        cos_sin_cache = self._rope_cos_sin_cache
        if cos_sin_cache.dtype != all_k_flat.dtype:
            cos_sin_cache = cos_sin_cache.to(dtype=all_k_flat.dtype)
        ops.rotary_embedding(
            positions_repeated,
            all_k_flat,
            None,
            self._rope_head_size,
            cos_sin_cache,
            self._rope_is_neox,
        )

        all_k_final = all_k_flat.view(L, num_ctx, nkv, hd)
        return all_k_final, all_v

    def store_context_kv(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | dict[str, torch.Tensor] | None
        ),
    ) -> None:
        """Write only the accepted, resident context slots."""
        if context_slot_mapping is None:
            return
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i in range(self._num_attn_layers):
            attn = self._attn_layers[i]
            if isinstance(context_slot_mapping, dict):
                slot_mapping = context_slot_mapping[attn.layer_name]
            else:
                slot_mapping = (
                    context_slot_mapping[i] if per_layer else context_slot_mapping
                )
            if slot_mapping is None:
                continue  # dummy run: skip cache ops
            kv_cache = attn.kv_cache
            attn.impl.do_kv_cache_update(
                attn,
                all_k[i],
                all_v[i],
                kv_cache,
                slot_mapping,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        hidden_states = input_embeds

        residual = None
        if (
            len(self.layers) > 0
            and hasattr(self.norm, "residual_scale")
            and all(
                getattr(layer, "_sm70_fused_ar_conv_norm", False)
                or getattr(layer, "_sm70_fused_conv_norm", False)
                for layer in self.layers
            )
        ):
            num_layers = len(self.layers)
            for idx, layer in enumerate(self.layers):
                next_norm = (
                    self.layers[idx + 1].input_layernorm
                    if idx + 1 < num_layers
                    else self.norm
                )
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    next_norm=next_norm,
                )
            return hidden_states
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def _preprocess(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        for name, loaded_weight in weights:
            if "attention_sink_bias" in name:
                # Sink bias is per-head; shard it across TP ranks like the
                # attention heads themselves.
                heads_per_rank = loaded_weight.shape[0] // tp_size
                loaded_weight = loaded_weight.narrow(
                    0, tp_rank * heads_per_rank, heads_per_rank
                )
            yield name, loaded_weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # onecat's current AutoWeightsLoader predates stacked mapper metadata,
        # so preserve the upstream naming contract while passing shard ids
        # directly to the existing linear weight loaders.
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in self._preprocess(weights):
            mapped_name = self.hf_to_vllm_mapper._map_name(name)
            if mapped_name is None:
                continue
            name = mapped_name
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            if "scale" in name:
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class DFlashQwen3ForCausalLM(Qwen3ForCausalLM):
    model_cls = DFlashQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self._sampling_policy = vllm_config.speculative_config.sampling_policy
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size, scale=logit_scale
        )
        target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != target_vocab_size:
            self.draft_id_to_target_id = nn.Parameter(
                torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                requires_grad=False,
            )
        else:
            self.draft_id_to_target_id = None

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: NestedTensors | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def get_draft_attn_causal(self) -> list[bool]:
        """Per-layer attention causality, aligned with
        get_draft_kv_cache_layer_names."""
        return [layer.self_attn.causal for layer in self.model.layers]

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if self.draft_id_to_target_id is None:
            return logits

        base = torch.arange(self.config.draft_vocab_size, device=logits.device)
        targets = base + self.draft_id_to_target_id
        logits_new = logits.new_full(
            (logits.shape[0], self.config.vocab_size),
            float("-inf"),
        )
        logits_new[:, targets] = logits
        return logits_new

    def get_topk_tokens_and_logprobs(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Compatibility adapter for the retained V1 DDTree proposer.

        MRV2 DFlash does not use this method. Keeping the adapter on the
        official model avoids retaining the removed experimental flat-DFlash
        implementation solely for DDTree payload construction.
        """
        if self.draft_id_to_target_id is not None:
            return None
        return self.logits_processor.get_topk_tokens_and_logprobs(
            self.lm_head,
            hidden_states,
            top_k,
        )

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | dict[str, torch.Tensor] | None
        ) = None,
    ) -> None:
        """Precompute projected + RoPE'd K/V and write to cache."""
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def get_aux_hidden_state_dtype(self) -> torch.dtype | None:
        if (
            not self._sampling_policy.compact_aux_hidden
            or not self.model.use_aux_hidden_state
        ):
            return None
        return _dflash_context_projection_dtype(self.model.fc)

    _AUX_PROJECTION_TILE_ROWS = 2048

    def combine_aux_hidden_states(
        self,
        aux_hidden_states: list[torch.Tensor],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        projection_dtype = self.get_aux_hidden_state_dtype()
        first = aux_hidden_states[0]
        if (
            self.model.use_aux_hidden_state
            and first.ndim == 2
            and first.shape[0] > self._AUX_PROJECTION_TILE_ROWS
            and not (first.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            num_rows = out.shape[0] if out is not None else first.shape[0]
            if num_rows > self._AUX_PROJECTION_TILE_ROWS:
                tile = self._AUX_PROJECTION_TILE_ROWS
                total_aux_dim = sum(hidden.shape[-1] for hidden in aux_hidden_states)
                strip_dtype = (
                    projection_dtype if projection_dtype is not None else first.dtype
                )
                strip_buf = torch.empty(
                    (tile, total_aux_dim), dtype=strip_dtype, device=first.device
                )
                if out is None:
                    out_dtype = (
                        _dflash_context_projection_dtype(self.model.fc) or strip_dtype
                    )
                    out = torch.empty(
                        (num_rows, self.config.hidden_size),
                        dtype=out_dtype,
                        device=first.device,
                    )
                for start in range(0, num_rows, tile):
                    end = min(start + tile, num_rows)
                    cur_strip = strip_buf[: end - start]
                    torch.cat(
                        [hidden[start:end] for hidden in aux_hidden_states],
                        dim=-1,
                        out=cur_strip,
                    )
                    self.combine_hidden_states(cur_strip, out=out[start:end])
                return out

        if projection_dtype is not None:
            # The projection already casts its concatenated input to this dtype.
            # Copy/cast directly into the final buffer to avoid keeping a full
            # FP32 concatenation alongside the FP16 projection input. The
            # projection's arithmetic stays unchanged.
            shape = (
                *first.shape[:-1],
                sum(hidden.shape[-1] for hidden in aux_hidden_states),
            )
            combined = torch.empty(shape, dtype=projection_dtype, device=first.device)
            torch.cat(aux_hidden_states, dim=-1, out=combined)
        else:
            combined = torch.cat(aux_hidden_states, dim=-1)
        return self.combine_hidden_states(combined, out=out)

    def combine_hidden_states(
        self,
        hidden_states: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.model.use_aux_hidden_state:
            if out is not None and out.data_ptr() != hidden_states.data_ptr():
                out.copy_(hidden_states[: out.shape[0]])
                return out
            return hidden_states
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DFlash drafter expects {expected} concatenated aux hidden "
                f"features but received {hidden_states.shape[-1]}. This usually "
                "means the draft model's target_layer_ids reference layers that "
                "do not exist in the target model (incompatible draft/target pair)."
            )
        # AWQ target paths can surface fp32 auxiliary states even when the
        # draft projection is initialized in fp16. Match the FC weight dtype
        # before dispatching the linear kernel.
        projection_dtype = _dflash_context_projection_dtype(self.model.fc)
        if projection_dtype is not None and hidden_states.dtype != projection_dtype:
            hidden_states = hidden_states.to(dtype=projection_dtype)
        result = self.model.fc(hidden_states)
        if needs_squeeze:
            result = result.squeeze(0)
        if out is not None:
            out.copy_(result)
            return out
        return result

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        model_weights = {}
        includes_draft_id_mapping = False
        includes_embed_tokens = False
        for name, loaded_weight in weights:
            assert "mask_hidden" not in name, (
                "DFlash embeds masked slots via mask_token_id (optionally "
                "overridden by a mask_embedding.pt file); it should not ship a "
                "mask_hidden weight."
            )
            if "t2d" in name:
                continue
            if "d2t" in name:
                name = name.replace("d2t", "draft_id_to_target_id")
                includes_draft_id_mapping = True
            elif "lm_head" not in name:
                name = "model." + name
            if "embed_tokens" in name:
                includes_embed_tokens = True
            model_weights[name] = loaded_weight
            process_eagle_weight(self, name)

        # Route the separately-trained mask embedding (if shipped) through the
        # standard weight loader alongside the rest of the draft weights.
        mask_embedding = self._read_mask_embedding()
        if mask_embedding is not None:
            model_weights["model.mask_embedding"] = mask_embedding
            self.model.has_separate_mask_embedding = True

        skip_substrs = []
        if not includes_draft_id_mapping:
            skip_substrs.append("draft_id_to_target_id")
        if not includes_embed_tokens:
            skip_substrs.append("embed_tokens")
        if not self.model.use_aux_hidden_state:
            skip_substrs.append("fc.")
        if not self.model.has_separate_mask_embedding:
            skip_substrs.append("mask_embedding")
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=None,
            skip_substrs=skip_substrs,
        )
        loader.load_weights(model_weights.items())
        # Missing draft weights are supplied by load_dflash_model's target
        # sharing step. Drop their uninitialized placeholders before the
        # generic post-loader prepares quantized/packed LM-head copies.
        # A full TP1 vocabulary otherwise adds several GiB of transient state.
        if not getattr(self, "has_own_embed_tokens", False):
            del self.model.embed_tokens
        if not getattr(self, "has_own_lm_head", False):
            del self.lm_head
        self.model._build_fused_kv_buffers()

    def _read_mask_embedding(self) -> torch.Tensor | None:
        """Checks for an override mask embedding in `mask_embedding.pt` and returns it.

        Some checkpoints ship a separately-trained mask embedding for the mask token,
        which we use to overwrite the embedding for `mask_token_id`. This helper
        checks for the file, loads the pytorch tensor, and returns the embedding to use.

        Returns None if the override file is not present.
        """
        mask_token_id = self.model.mask_token_id
        if mask_token_id is None:
            return None

        MASK_EMBEDDING_FILENAME = "mask_embedding.pt"
        source = Path(getattr(self, "_gguf_model_path", self.draft_model_config.model))
        if source.is_file() or source.is_dir():
            directory = source.parent if source.is_file() else source
            override = directory / MASK_EMBEDDING_FILENAME
            data = override.read_bytes() if override.is_file() else None
        else:
            data = get_hf_file_bytes(
                MASK_EMBEDDING_FILENAME,
                self.draft_model_config.model,
                self.draft_model_config.revision,
            )
        if data is None:
            return None

        state = torch.load(io.BytesIO(data), weights_only=True)
        if isinstance(state, dict):
            if state.get("mask_token_id", mask_token_id) != mask_token_id:
                raise ValueError(
                    f"{MASK_EMBEDDING_FILENAME} mask_token_id does not match "
                    f"dflash_config.mask_token_id ({mask_token_id}). "
                    f"Got {state.get('mask_token_id')}."
                )
            state = state["embedding"]

        logger.info(
            "Loaded DFlash mask embedding for mask_token_id %s from %s",
            mask_token_id,
            MASK_EMBEDDING_FILENAME,
        )
        return state.reshape(-1)
