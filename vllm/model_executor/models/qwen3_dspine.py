# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpine draft model, driven by the DFlash2 selector engine.

DSpine: "Draft in Parallel, Condition Through Depth: Adjacent Causal Injection
for Speculative Decoding" (https://arxiv.org/abs/2609.36173). Adapted from the
upstream vLLM implementation (vllm-project/vllm#67094) onto 1Cat's DFlash stack:

* Decoder layers reuse 1Cat's range-preserving BF16 arithmetic (FP32 residual,
  BF16 RNE, scaled FP16 GEMMs) so a BF16-trained draft does not overflow FP16
  on Volta. Adjacent causal injection runs in FP32 between layers with BF16
  rounding at the same points upstream casts to the BF16 model dtype.
* The 1Cat DFlash2 speculator calls ``model.candidate_selector(...)`` to get a
  [reqs, steps, K(pred), K(succ)] lattice and walks it. DSpine's transition
  scores (exact last-write refinement) have exactly that layout, so the stock
  selector walk, sparse rejection and CUDA graphs drive DSpine unchanged.
* The draft forward returns ``cat(normed_hidden, unit_rms(final_pre_injection))``.
  Transition scoring only needs the final pre-injection state up to scale
  (every use is RMS-normalised), so the unit-RMS copy is FP16-safe.
* DSpine is block-causal, so serving the b16 checkpoint with a narrower block
  (1 + num_speculative_tokens, e.g. 8) is exact truncation. Wider blocks than
  the trained one are rejected.
* Checkpoint settings are mapped onto dflash_config at config time by
  ``vllm.model_executor.models.dspine_config.normalize_dspine_config``.
* Only the range-preserving BF16 path (devices below SM80) is implemented;
  other devices are rejected when the draft is built.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import VllmConfig
from vllm.config.sm70_dflash2 import capture_sm70_dflash2_config, sm70_dflash2_enabled
from vllm.config.speculative import get_dflash_model_draft_tokens
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.dflash_sm70 import (
    DFLASH_SM70_WIDE_OUTPUT_SCALE,
    DFlashSM70MLP,
    DFlashSM70RMSNorm,
)
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3Model,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    _use_sm70_bf16_emulation,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

logger = init_logger(__name__)

_BRIDGE_VERSION_KEYS = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
)
_BRIDGE_TERMINAL = "selected_prefix_bridge.out.weight"


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a vLLM linear on a 2-D view (SM70 GEMM paths assume [M, K])."""
    out = layer(x.reshape(-1, x.shape[-1]))
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _rms(states: torch.Tensor) -> torch.Tensor:
    return (
        states.float()
        .square()
        .mean(-1, keepdim=True)
        .clamp_min(torch.finfo(torch.float32).tiny)
        .sqrt()
    )


def map_dspine_bridge_weights(
    weights: Iterable[tuple[str, torch.Tensor]], num_layers: int
) -> list[tuple[str, torch.Tensor]]:
    """Map Tencent's stacked bridge tensors onto per-layer injection params.

    Version markers must equal 1 and the disabled terminal projection must be
    all zero; both are validated and dropped. Other names pass through.
    """
    aliases = {
        "codebook": "transfer_codebook",
        "read_weight": f"injection.readouts.{num_layers - 1}.weight",
        "gate.weight": "injection.receiver_gate.weight",
        "gate.bias": "injection.gate_bias",
        "predecessor_gate.weight": "injection.predecessor_gate.weight",
        "prev.weight": "injection.message.weight",
    }
    metadata: dict[str, torch.Tensor] = {}
    mapped: list[tuple[str, torch.Tensor]] = []
    for name, weight in weights:
        if name in _BRIDGE_VERSION_KEYS or name == _BRIDGE_TERMINAL:
            metadata[name] = weight
            continue
        if not name.startswith("selected_prefix_bridge."):
            mapped.append((name, weight))
            continue
        key = name.removeprefix("selected_prefix_bridge.")
        if key in ("early_read_weights", "feature_write_weights"):
            read = key == "early_read_weights"
            count = num_layers - int(read)
            if weight.ndim != 3 or weight.shape[0] != count:
                raise ValueError(f"Invalid DSpine layer stack: {name}")
            module = "readouts" if read else "writes"
            for index, tensor in enumerate(weight):
                mapped.append((f"injection.{module}.{index}.weight", tensor))
        elif key in aliases:
            mapped.append((aliases[key], weight))
        else:
            raise ValueError(f"Unexpected DSpine bridge tensor: {name}")
    for key in _BRIDGE_VERSION_KEYS[2:] + (_BRIDGE_TERMINAL,):
        if key not in metadata:
            raise ValueError(f"Missing DSpine bridge metadata: {key}")
    for key in _BRIDGE_VERSION_KEYS:
        if key in metadata and int(metadata[key].item()) != 1:
            raise ValueError(f"Unsupported DSpine checkpoint version: {key}")
    if metadata[_BRIDGE_TERMINAL].count_nonzero().item():
        raise ValueError("DSpine requires a zero terminal projection")
    return mapped


class AdjacentCausalInjection(nn.Module):
    """Adjacent injection with FP32 state, FP16 GEMMs and BF16 rounding points."""

    def __init__(
        self,
        *,
        hidden_size: int,
        transfer_dim: int,
        message_dim: int,
        num_layers: int,
        block_size: int,
        params_dtype: torch.dtype,
        eps: float,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.transfer_dim = transfer_dim
        self.num_layers = num_layers
        self.block_size = block_size
        self.eps = eps
        self.feature_scale = math.sqrt(transfer_dim)

        def linear(input_size, output_size, name):
            return ReplicatedLinear(
                input_size,
                output_size,
                bias=False,
                params_dtype=params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, name),
                return_bias=False,
            )

        self.readouts = nn.ModuleList(
            linear(hidden_size, transfer_dim, f"readouts.{i}")
            for i in range(num_layers)
        )
        self.writes = nn.ModuleList(
            linear(message_dim, hidden_size, f"writes.{i}") for i in range(num_layers)
        )
        self.message = linear(transfer_dim, message_dim, "message")
        self.receiver_gate = linear(transfer_dim, message_dim, "receiver_gate")
        self.predecessor_gate = linear(transfer_dim, message_dim, "predecessor_gate")
        self.gate_bias = nn.Parameter(
            torch.empty(message_dim, dtype=params_dtype), requires_grad=False
        )
        self._refine_weights: dict[str, torch.Tensor] | None = None

    def project(self, layer_idx: int, states: torch.Tensor) -> torch.Tensor:
        """Unit-direction readout features, returned in the GEMM dtype (FP16)."""
        gemm_dtype = self.readouts[layer_idx].weight.dtype
        normalized = states.float() / (_rms(states) + self.eps)
        projected = _linear(self.readouts[layer_idx], normalized.to(gemm_dtype)).float()
        features = (
            self.feature_scale
            * projected
            / (projected.norm(dim=-1, keepdim=True) + self.eps)
        )
        return features.to(gemm_dtype)

    def token_features(self, codebook: torch.Tensor, token_ids: torch.Tensor):
        ids = token_ids.long()
        valid = (ids >= 0) & (ids < codebook.shape[0])
        safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
        features = codebook[safe_ids].float() * self.feature_scale
        return torch.where(valid.unsqueeze(-1), features, 0.0).to(codebook.dtype)

    def _fp32_weights(self, final_layer_idx: int) -> dict[str, torch.Tensor]:
        # Exact-sender refinement runs its predecessor path in FP32. Cache the
        # FP32 copies once (after weights are loaded) instead of per step.
        if self._refine_weights is None:
            self._refine_weights = {
                "predecessor_gate": self.predecessor_gate.weight.float(),
                "message": self.message.weight.float(),
                "write": self.writes[final_layer_idx].weight.float(),
            }
        return self._refine_weights

    def write(
        self, layer_idx, receiver_states, receiver_features, predecessor_features
    ):
        """Non-refine write: FP32 state in, BF16-rounded FP32 state out."""
        gate = torch.sigmoid(
            _linear(self.receiver_gate, receiver_features).float()
            + _linear(self.predecessor_gate, predecessor_features).float()
            + self.gate_bias.float()
        )
        message = _linear(self.message, predecessor_features).float()
        gated = (gate * message).to(self.writes[layer_idx].weight.dtype)
        update = _linear(self.writes[layer_idx], gated).float()
        return _bf16_round(receiver_states + _rms(receiver_states) * update)

    def refine(self, layer_idx, receiver_states, receiver_features, exact_features):
        """Exact last-write refinement in FP32 (receiver gate GEMM in FP16)."""
        w = self._fp32_weights(layer_idx)
        gate = torch.sigmoid(
            _linear(self.receiver_gate, receiver_features).float()
            + F.linear(exact_features, w["predecessor_gate"])
            + self.gate_bias.float()
        )
        message = F.linear(exact_features, w["message"])
        update = F.linear(gate * message, w["write"])
        return receiver_states + _rms(receiver_states) * update

    def forward(self, layer_idx: int, states: torch.Tensor, anchor_features):
        """states: FP32 [T, H] pre-injection; T is a multiple of block_size."""
        blocks = states.reshape(-1, self.block_size, self.hidden_size)
        features = self.project(layer_idx, blocks)
        predecessor = torch.cat((anchor_features[:, None, :], features[:, 1:-1]), dim=1)
        successors = self.write(layer_idx, blocks[:, 1:], features[:, 1:], predecessor)
        return torch.cat((blocks[:, :1], successors), dim=1).reshape_as(states)


class _TransitionScorer:
    """Stands in for DFlash2's CandidateSelector (plain object, not a Module,
    so the model -> scorer -> model reference does not recurse in .modules())."""

    def __init__(self, causal_lm: DSpineQwen3ForCausalLM, top_k: int) -> None:
        self._lm = causal_lm
        self.top_k = top_k
        self._qpn8_inv_perm: torch.Tensor | None = None

    def _get_qpn8_inv_perm(self, device: torch.device) -> torch.Tensor:
        if self._qpn8_inv_perm is None or self._qpn8_inv_perm.device != device:
            self._qpn8_inv_perm = torch.tensor(
                (0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15),
                device=device,
                dtype=torch.long,
            )
        return self._qpn8_inv_perm

    def __call__(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        lm = self._lm
        model = lm.model
        hidden = model.config.hidden_size
        unit_final = hidden_states[..., hidden:]  # [R, B, H] unit-RMS pre-injection
        injection = model.injection
        final_idx = injection.num_layers - 1
        top_k = candidate_ids.shape[-1]

        predecessor_ids = torch.cat(
            (
                anchor_token_ids[:, None, None].expand(-1, 1, top_k),
                candidate_ids[:, :-1],
            ),
            dim=1,
        ).long()
        receiver_features = injection.project(final_idx, unit_final)
        cb_size = model.transfer_codebook.shape[0]
        pred_valid = (predecessor_ids >= 0) & (predecessor_ids < cb_size)
        safe_pred = torch.where(
            pred_valid, predecessor_ids, torch.zeros_like(predecessor_ids)
        )
        exact_features = (
            model.transfer_codebook[safe_pred].float() * injection.feature_scale
        )
        exact_features = torch.where(pred_valid.unsqueeze(-1), exact_features, 0.0)
        refined = injection.refine(
            final_idx,
            unit_final.float()[:, :, None, :],
            receiver_features[:, :, None, :],
            exact_features,
        )
        norm = model.norm
        norm_weight = _bf16_round(norm.weight.float())
        normalized = (
            refined
            / (refined.square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
            * norm_weight
        )

        lm_head = lm.lm_head
        ids = candidate_ids.long()
        weight = getattr(lm_head, "weight", None)
        quant_method = getattr(lm_head, "quant_method", None)
        unquantized_row_gather = (
            (
                quant_method is None
                or isinstance(
                    quant_method,
                    (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
                )
            )
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.shape[1] == hidden
        )
        weight_scale = getattr(lm_head, "weight_scale", None)
        weight_scale_inv = getattr(lm_head, "weight_scale_inv", None)
        fp8_row_gather = (
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and isinstance(weight_scale, torch.Tensor)
            and (weight.shape[0] == hidden or weight.shape[1] == hidden)
            and weight_scale.numel()
            in (1, weight.shape[0] if weight.shape[1] == hidden else weight.shape[1])
        )
        sm70_fp8_qpn8_gather = (
            bool(getattr(lm_head, "sm70_fp8_qpn8", False))
            and not bool(getattr(lm_head, "sm70_int8_qpn8", False))
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.dtype == torch.uint8
            and weight.is_contiguous()
            and weight.shape[0] == hidden
            and weight.shape[0] % 16 == 0
            and weight.shape[1] > 0
            and weight.shape[1] % 32 == 0
            and isinstance(weight_scale_inv, torch.Tensor)
            and weight_scale_inv.dtype == torch.float16
            and (
                (
                    bool(getattr(lm_head, "sm70_fp8_channel_scale", False))
                    and weight_scale_inv.numel() == weight.shape[1]
                )
                or (
                    not bool(getattr(lm_head, "sm70_fp8_channel_scale", False))
                    and weight.shape[0] % 128 == 0
                    and weight_scale_inv.shape
                    == (weight.shape[0] // 128, weight.shape[1] // 32)
                )
            )
        )
        if sm70_fp8_qpn8_gather:
            # SM70 QPN8 packs [V_local, H] FP8 E4M3FN bytes into contiguous
            # [V_local // 32, H // 16, 32, 16] tiles with a fixed inner-16
            # physical permutation and FP16 scales pre-multiplied by 256.
            # Gathering only the candidate columns avoids a full-vocab GEMM.
            bsz, steps, k_pred, _ = normalized.shape
            k_succ = ids.shape[-1]
            local_vocab = weight.shape[1]
            if lm_head.tp_size > 1:
                shard = lm_head.shard_indices
                start = shard.org_vocab_start_index
                end = min(shard.org_vocab_end_index, start + local_vocab)
                owned = (ids >= start) & (ids < end)
                local_ids = torch.where(owned, ids - start, torch.zeros_like(ids))
            else:
                owned = (ids >= 0) & (ids < local_vocab)
                local_ids = torch.where(owned, ids, torch.zeros_like(ids))

            flat_ids = local_ids.reshape(-1)
            tile = flat_ids >> 5
            col_in_tile = flat_ids & 31
            lane = (
                (col_in_tile & 3)
                | (((col_in_tile >> 3) & 3) << 2)
                | (((col_in_tile >> 2) & 1) << 4)
            )
            codes_4d = weight.view(local_vocab // 32, hidden // 16, 32, 16)
            raw_u16 = codes_4d[tile, :, lane, :].to(torch.int16)
            # Match fp8x8_to_half2x4_fast: E4M3 byte -> FP16(value / 256).
            w_phys = (
                (((raw_u16 & 0x80) << 8) | ((raw_u16 & 0x7F) << 7))
                .view(torch.float16)
                .float()
            )
            if bool(getattr(lm_head, "sm70_fp8_channel_scale", False)):
                sc = weight_scale_inv.reshape(-1)[flat_ids].float().view(-1, 1, 1)
                w_phys = (w_phys * sc).reshape(bsz * steps, k_succ, hidden)
            else:
                sc = weight_scale_inv[:, tile].t().float().unsqueeze(-1)
                w_phys = (w_phys.reshape(-1, hidden // 128, 128) * sc).reshape(
                    bsz * steps, k_succ, hidden
                )
            inv_perm = self._get_qpn8_inv_perm(normalized.device)
            norm_phys = (
                normalized.reshape(bsz * steps, k_pred, hidden // 16, 16)
                .index_select(-1, inv_perm)
                .reshape(bsz * steps, k_pred, hidden)
            )
            scores = torch.bmm(norm_phys, w_phys.transpose(1, 2)).view(
                bsz, steps, k_pred, k_succ
            )
            scores = scores * owned.unsqueeze(-2)
            if lm_head.tp_size > 1:
                scores = tensor_model_parallel_all_reduce(scores)
        elif unquantized_row_gather or fp8_row_gather:
            w_rows = weight if weight.shape[1] == hidden else weight.t()
            scale_flat = (
                weight_scale.reshape(-1)
                if fp8_row_gather and weight_scale is not None
                else None
            )
            per_channel_scale = (
                scale_flat is not None and scale_flat.numel() == w_rows.shape[0]
            )
            if lm_head.tp_size > 1:
                shard = lm_head.shard_indices
                start = shard.org_vocab_start_index
                end = min(shard.org_vocab_end_index, start + w_rows.shape[0])
                owned = (ids >= start) & (ids < end)
                local = torch.where(owned, ids - start, torch.zeros_like(ids))
                successor = w_rows[local].float()
                if scale_flat is not None:
                    scale = (
                        scale_flat[local].float().unsqueeze(-1)
                        if per_channel_scale
                        else scale_flat.float()
                    )
                    successor = successor * scale
                scores = torch.einsum("bnkh,bnjh->bnkj", normalized, successor)
                scores = scores * owned.unsqueeze(-2)
                scores = tensor_model_parallel_all_reduce(scores)
            else:
                local_vocab = w_rows.shape[0]
                owned = (ids >= 0) & (ids < local_vocab)
                safe_ids = torch.where(owned, ids, torch.zeros_like(ids))
                successor = w_rows[safe_ids].float()
                if scale_flat is not None:
                    scale = (
                        scale_flat[safe_ids].float().unsqueeze(-1)
                        if per_channel_scale
                        else scale_flat.float()
                    )
                    successor = successor * scale
                scores = torch.einsum("bnkh,bnjh->bnkj", normalized, successor)
                scores = scores * owned.unsqueeze(-2)
        else:
            # Quantized target LM heads (e.g. CompressedTensors / NVFP4 / FP8)
            # do not expose raw [V_local, H] rows for direct indexing; project
            # through quant_method.apply and gather candidate logits cleanly.
            bsz, steps, k_pred, _ = normalized.shape
            k_succ = ids.shape[-1]
            flat_norm = normalized.to(hidden_states.dtype).reshape(
                bsz * steps * k_pred, hidden
            )
            flat_logits = lm_head.quant_method.apply(lm_head, flat_norm, bias=None)
            logits = flat_logits.view(bsz, steps, k_pred, -1)
            if lm_head.tp_size > 1:
                shard = lm_head.shard_indices
                start = shard.org_vocab_start_index
                end = min(shard.org_vocab_end_index, start + logits.shape[-1])
                owned = (ids >= start) & (ids < end)
                local = torch.where(owned, ids - start, torch.zeros_like(ids))
                gather_idx = local.unsqueeze(-2).expand(bsz, steps, k_pred, k_succ)
                scores = torch.gather(logits, dim=-1, index=gather_idx).float()
                scores = scores * owned.unsqueeze(-2)
                scores = tensor_model_parallel_all_reduce(scores)
            else:
                local_vocab = logits.shape[-1]
                owned = (ids >= 0) & (ids < local_vocab)
                safe_ids = torch.where(owned, ids, torch.zeros_like(ids))
                gather_idx = safe_ids.unsqueeze(-2).expand(bsz, steps, k_pred, k_succ)
                scores = torch.gather(logits, dim=-1, index=gather_idx).float()
                scores = scores * owned.unsqueeze(-2)
        return scores


class DSpineDecoderLayer(DFlashQwen3DecoderLayer):
    """Plain DFlash decoder layer with 1Cat's SM70 BF16 emulation (no convs)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        if not _use_sm70_bf16_emulation(config):
            raise ValueError(
                "DSpine is implemented only on the range-preserving BF16 draft "
                "path (devices below SM80 with a BF16 checkpoint and "
                "VLLM_SM70_DFLASH2_BF16_EMULATION enabled)."
            )
        runtime_dtype = vllm_config.model_config.dtype
        if runtime_dtype != torch.float16:
            raise ValueError(
                f"DSpine on SM70 needs FP16 transport, got {runtime_dtype}"
            )
        self.use_sm70_bf16_emulation = True
        self.self_attn.output_input_scale = DFLASH_SM70_WIDE_OUTPUT_SCALE
        self.mlp = DFlashSM70MLP(self.mlp)
        self.input_layernorm = DFlashSM70RMSNorm(
            config.hidden_size, config.rms_norm_eps, runtime_dtype
        )
        self.post_attention_layernorm = DFlashSM70RMSNorm(
            config.hidden_size, config.rms_norm_eps, runtime_dtype
        )
        tp = get_tensor_model_parallel_world_size()
        draft_tokens = get_dflash_model_draft_tokens(vllm_config.speculative_config)
        is_sm70 = current_platform.is_device_capability(
            70, device_id=torch.accelerator.current_device_index()
        )
        attn = self.self_attn
        attn._sm70_dflash2_qk_rope = bool(
            config.hidden_size == 5120
            and draft_tokens in (7, 15)
            and tp in (2, 4)
            and is_sm70
            and (attn.q_size, attn.kv_size) in {(1024, 256), (2048, 512)}
            and attn.head_dim == 128
            and attn.is_neox_style
            and attn.rotary_emb.rotary_dim == 128
            and attn.attn.attn_backend.get_name() == "FLASH_ATTN_V100"
        )
        if attn._sm70_dflash2_qk_rope:
            from vllm.model_executor.layers.attention import (  # noqa: F401
                sm70_dflash2_qk_rope,
            )

            logger.info_once("DSpine: SM70 fused Q/K norm, RoPE and KV publication.")
        if tp in (2, 4) and is_sm70:
            for projection in (
                attn.qkv_proj,
                attn.o_proj,
                self.mlp.gate_up_proj,
                self.mlp.down_proj,
            ):
                if isinstance(projection.quant_method, UnquantizedLinearMethod):
                    projection._sm70_dflash2_fp16_m8 = True
                    projection._sm70_dflash2_fp8_m8 = draft_tokens in (7, 15)


@ignore_torch_compile
class DSpineQwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DSpineDecoderLayer

    def _make_context_projection(
        self, *, vllm_config: VllmConfig, input_size: int, output_size: int, prefix: str
    ) -> nn.Module:
        # Same TP-sharded target-hidden projection DFlash2 uses on SM70.
        from vllm.model_executor.layers.quantization.gguf import GGUFConfig

        use_sharded_fc = (
            sm70_dflash2_enabled(
                "sharded_context_fc", capture_sm70_dflash2_config(vllm_config)
            )
            and (self.quant_config is None or isinstance(self.quant_config, GGUFConfig))
            and current_platform.is_cuda()
            and current_platform.is_device_capability(70)
            and vllm_config.parallel_config.tensor_parallel_size in (2, 4)
            and output_size % vllm_config.parallel_config.tensor_parallel_size == 0
            and (input_size, output_size) in {(25600, 5120), (20480, 4096)}
        )
        if not use_sharded_fc:
            return super()._make_context_projection(
                vllm_config=vllm_config,
                input_size=input_size,
                output_size=output_size,
                prefix=prefix,
            )
        projection = ColumnParallelLinear(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=True,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=prefix,
            return_bias=False,
        )
        projection._sm70_f16_force_enable = True
        projection._sm70_f16_max_m = 64
        return projection

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix=""):
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        draft_config = self.config.dflash_config
        runtime_dtype = vllm_config.model_config.dtype
        self.hidden_norm = DFlashSM70RMSNorm(
            self.config.hidden_size,
            self.config.rms_norm_eps,
            runtime_dtype,
            residual_scale=1.0,
        )
        self.norm = DFlashSM70RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps, runtime_dtype
        )
        self.block_size = 1 + get_dflash_model_draft_tokens(
            vllm_config.speculative_config
        )
        trained_block = int(draft_config["block_size"])
        if self.block_size > trained_block:
            raise ValueError(
                f"DSpine serves at most its trained block ({trained_block}); got "
                f"1 + num_speculative_tokens = {self.block_size}."
            )
        transfer_dim = int(draft_config["transfer_dim"])
        self.injection = AdjacentCausalInjection(
            hidden_size=self.config.hidden_size,
            transfer_dim=transfer_dim,
            message_dim=int(draft_config["message_dim"]),
            num_layers=len(self.layers),
            block_size=self.block_size,
            params_dtype=runtime_dtype,
            eps=float(draft_config.get("transfer_space_eps", 1e-6)),
            prefix=maybe_prefix(prefix, "injection"),
        )
        self.transfer_codebook = nn.Parameter(
            torch.empty(self.config.vocab_size, transfer_dim, dtype=runtime_dtype),
            requires_grad=False,
        )
        self._last_input_ids: torch.Tensor | None = None
        logger.info(
            "DSpine draft: served block=%d (trained %d), %d layers, "
            "transfer_dim=%d, transition_top_k=%s.",
            self.block_size,
            trained_block,
            len(self.layers),
            transfer_dim,
            draft_config.get("transition_top_k"),
        )

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(context_states)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # The speculator embeds outside forward (input_ids=None there). Keep a
        # view of the persistent input buffer so forward can read anchors; it
        # is the same static buffer under CUDA graph capture and replay.
        self._last_input_ids = input_ids
        return super().embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids is None:
            input_ids = self._last_input_ids
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        num_tokens = input_embeds.shape[0]
        assert input_ids is not None and input_ids.shape[0] >= num_tokens
        block = self.block_size
        num_full = (num_tokens // block) * block
        anchor_features = self.injection.token_features(
            self.transfer_codebook, input_ids[:num_full:block]
        )
        last = len(self.layers) - 1
        hidden_states = input_embeds
        residual = None
        final_pre = None
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, residual = layer(
                positions=positions, hidden_states=hidden_states, residual=residual
            )
            state = _bf16_round(
                hidden_states.float() * DFLASH_SM70_WIDE_OUTPUT_SCALE + residual.float()
            )
            if layer_idx == last:
                final_pre = state
            if num_full == num_tokens:
                state = self.injection(layer_idx, state, anchor_features)
            elif num_full > 0:
                state = torch.cat(
                    (
                        self.injection(layer_idx, state[:num_full], anchor_features),
                        state[num_full:],
                    )
                )
            residual = state.contiguous()
            hidden_states = torch.zeros_like(hidden_states)
        normed, _ = self.norm(hidden_states, residual)
        unit_final = (final_pre / _rms(final_pre)).to(normed.dtype)
        return torch.cat((normed, unit_final), dim=-1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        num_layers = self.injection.num_layers
        mapped = map_dspine_bridge_weights(weights, num_layers)
        loaded = super().load_weights(mapped)
        required = {"transfer_codebook"} | {
            f"injection.{n}" for n, _ in self.injection.named_parameters()
        }
        if missing := required - loaded:
            raise ValueError(f"Missing DSpine weights: {sorted(missing)}")
        self.injection._refine_weights = None
        self.injection._fp32_weights(num_layers - 1)
        return loaded


class DSpineQwen3ForCausalLM(DFlash2Qwen3ForCausalLM):
    model_cls = DSpineQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.config.draft_vocab_size != vllm_config.model_config.get_vocab_size():
            raise ValueError("DSpine requires the full target vocabulary.")
        top_k = int(self.config.dflash_config["transition_top_k"])
        self.model.candidate_selector = _TransitionScorer(self, top_k)

    def compute_candidates(self, hidden_states: torch.Tensor):
        hidden = self.config.hidden_size
        if hidden_states.shape[-1] == 2 * hidden:
            hidden_states = hidden_states[..., :hidden].contiguous()
        return super().compute_candidates(hidden_states)


EntryClass = DSpineQwen3ForCausalLM
