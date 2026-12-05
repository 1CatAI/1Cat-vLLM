# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrated QSA cache admission without loading model weights."""

import json
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open


def calibrated_qsa_checkpoint_reason(model_config) -> str | None:
    text = model_config.hf_text_config
    layer_types = getattr(text, "layer_types", None)
    if not layer_types:
        return "checkpoint does not describe QSA cache owners"
    owners = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    if not owners:
        return "checkpoint has no full-attention cache owners"
    model = getattr(model_config, "model", None)
    if not isinstance(model, str):
        return "calibrated checkpoint index is not locally available"
    root = Path(model)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return "calibrated checkpoint index is not locally available"
    try:
        weight_map = json.loads(index.read_text())["weight_map"]
        required = {}
        for owner in owners:
            for kind in ("k", "v"):
                suffix = f".layers.{owner}.self_attn.{kind}_scale"
                matches = [name for name in weight_map if name.endswith(suffix)]
                if len(matches) != 1:
                    return "checkpoint index lacks complete unambiguous QSA K/V scales"
                required[matches[0]] = weight_map[matches[0]]
        for filename in set(required.values()):
            path = root / filename
            if not path.resolve().is_relative_to(root.resolve()):
                return "QSA scale shard lies outside the checkpoint"
            with safe_open(path, framework="pt", device="cpu") as shard:
                for name, owner_file in required.items():
                    if owner_file != filename:
                        continue
                    tensor = shard.get_tensor(name)
                    if tensor.dtype != torch.float32 or tensor.numel() != 1:
                        return "QSA calibration requires scalar FP32 scales"
                    if not torch.isfinite(tensor).all() or tensor.item() <= 0:
                        return "QSA calibration scales must be finite and positive"
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        return "QSA calibration metadata or scale shard is invalid"
    return None


def resolve_qsa_auto_int8(cfg) -> bool:
    """Default SM70 QSA main KV cache to per-token-head INT8 when cache_dtype='auto'.

    Per-token-head INT8 retains the 1-byte/element KV capacity of E4M3 while
    providing ~7-bit per-vector dynamic range (vs 3-bit per-tensor FP8),
    dispatching to the native SM70 CUDA QSA INT8 kernel and remaining
    compatible with both HostQSAKV and speculative decoding.
    """
    from vllm.platforms import current_platform

    policy = cfg.kernel_config
    model = cfg.model_config
    if model is None or not getattr(model.hf_text_config, "indexer_n_heads", None):
        return False
    if cfg.cache_config.cache_dtype != "auto":
        return False
    if cfg.cache_config.calculate_kv_scales:
        return False
    if cfg.parallel_config.prefill_context_parallel_size != 1:
        return False
    if not current_platform.is_cuda() or not current_platform.is_device_capability(70):
        return False
    if model.dtype != torch.float16:
        return False
    cfg.cache_config.cache_dtype = "int8_per_token_head"
    cfg.cache_config.cache_dtype_from_checkpoint = False
    policy.qsa_auto_e4m3_active = False
    policy.qsa_auto_e4m3_reason = "defaulting SM70 QSA KV cache to int8_per_token_head"
    return True


def resolve_qsa_auto_e4m3(cfg) -> bool:
    policy = cfg.kernel_config
    policy.qsa_auto_e4m3_active = False
    model = cfg.model_config
    reason = None
    if not policy.qsa_auto_e4m3:
        reason = "disabled by KernelConfig"
    elif model is None or not getattr(model.hf_text_config, "indexer_n_heads", None):
        reason = "no QSA selector metadata"
    elif cfg.cache_config.cache_dtype != "auto":
        reason = "explicit KV dtype takes precedence"
    elif cfg.speculative_config is not None:
        reason = "automatic calibrated storage is qualified without speculation"
    elif cfg.cache_config.calculate_kv_scales:
        reason = "runtime scale calculation takes precedence"
    elif cfg.parallel_config.prefill_context_parallel_size != 1:
        reason = "QSA does not support prefill context parallelism"
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_e4m3_capability_reason

        reason = qsa_e4m3_capability_reason(model.dtype)
        if reason is None:
            reason = calibrated_qsa_checkpoint_reason(model)
    policy.qsa_auto_e4m3_reason = reason
    policy.qsa_auto_e4m3_active = reason is None
    if reason is None:
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        cfg.cache_config.cache_dtype_from_checkpoint = False
    return policy.qsa_auto_e4m3_active


def resolve_qsa_host_kv(cfg) -> bool:
    """Admit per-vector host storage independently of draft cache precision."""
    from vllm.platforms import current_platform

    policy = cfg.kernel_config
    model = cfg.model_config
    hf = getattr(model, "hf_text_config", None) if model is not None else None

    # GLM5next exposes the QSA selector metadata as index_n_heads /
    # index_kpool / index_topk with qk_nope_head_dim (head_dim unset); the
    # qwen4_exp names are indexer_n_heads / indexer_compress_ratio /
    # indexer_budget / head_dim. Normalize before gating.
    idx_heads = getattr(hf, "indexer_n_heads", None)
    compress = getattr(hf, "indexer_compress_ratio", None)
    budget = getattr(hf, "indexer_budget", None)
    hdim = getattr(hf, "head_dim", None)
    if hf is not None:
        if idx_heads is None:
            idx_heads = getattr(hf, "index_n_heads", None)
        if compress is None:
            compress = getattr(hf, "index_kpool", None)
        if budget is None:
            budget = getattr(hf, "index_topk", None)
        if not hdim:
            hdim = getattr(hf, "qk_nope_head_dim", None)

    reason = None
    if not policy.qsa_host_kv:
        reason = "disabled by KernelConfig"
    elif model is None or not idx_heads:
        reason = "no QSA selector metadata"
    elif not current_platform.is_cuda() or not current_platform.is_device_capability(
        70
    ):
        reason = "requires SM70 CUDA"
    elif model.dtype != torch.float16:
        reason = "host staging requires FP16 activations"
    elif hdim != 256:
        reason = "host staging requires D256"
    elif compress != 4 or (budget or 0) % 4:
        reason = "host staging requires complete four-token selector pages"
    elif model.get_num_kv_heads(cfg.parallel_config) != 1 and not getattr(
        hf, "kv_lora_rank", None
    ):
        # MLA latent KV is one shared head per layer per rank, so the raw
        # num_key_value_heads/TP gate does not apply.
        reason = "host writer requires one TP-local KV head"
    elif cfg.parallel_config.decode_context_parallel_size not in (1, 2) or (
        cfg.parallel_config.prefill_context_parallel_size != 1
    ):
        reason = "host QSA storage requires DCP1/DCP2 and PCP1"
    elif (
        cfg.cache_config.block_size // cfg.parallel_config.decode_context_parallel_size
    ) % 4:
        reason = "host QSA DCP local block size must be a multiple of 4"
    elif cfg.cache_config.cache_dtype not in (
        "auto",
        "float16",
        "int8",
        "int8_per_token_head",
    ):
        reason = "host KV uses separate per-vector scales; keep draft KV FP16 or INT8"
    elif cfg.cache_config.kv_offloading_size is not None:
        reason = "active host storage cannot share a prefix-offloading connector"
    elif getattr(getattr(cfg, "kv_transfer_config", None), "kv_connector", None):
        reason = "active host storage is not qualified with KV transfer connectors"
    policy.qsa_host_kv_reason = reason
    policy.qsa_host_kv_active = reason is None
    return policy.qsa_host_kv_active
