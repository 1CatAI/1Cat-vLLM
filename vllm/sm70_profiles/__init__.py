# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packaged SM70 serving profiles, auto-profile, admission, and Studio synergy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .profile import PROFILE_NAME, load_profile, profile_argv


def studio_capabilities() -> dict[str, Any]:
    """Capability descriptor consumed by 1Cat Studio during runtime inspection.

    Allows 1Cat Studio and 1Cat-vLLM to coordinate cleanly without hardcoding
    per-model environment variables or brittle kernel-config recipes.
    """
    return {
        "schema_version": "1cat-studio-bridge/v1",
        "zero_env_auto_profile": True,
        "preflight_admission": True,
        "companion_studio_launcher": True,
        "status_endpoint": "/v1/1cat/status",
        "status_schema_version": "1cat-status/v1",
        "acceleration_endpoint": "/v1/sm70/acceleration",
        "studio_redirect_endpoint": "/ui",
        "disable_studio_flag": "--disable-studio",
        "studio_managed_env": "ONECAT_STUDIO_MANAGED",
        "studio_attach_env": "ONECAT_STUDIO_ATTACH_PORT",
        "supported_auto_families": [
            "qwen38_27b",
            "qwen38_flash_next",
            "inkling2",
            "generic_sm70",
        ],
    }


def preflight_estimate(
    model_path: str,
    *,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    draft_model_path: str | None = None,
    enforce_eager: bool = False,
) -> dict[str, Any]:
    """Fast (<100 ms) dry-run SM70 auto-profile + preflight admission preview.

    Designed for 1Cat Studio's launch modal so users see real-time green/yellow/red
    VRAM, physical RAM (swap excluded), foreign GPU PIDs, and recommended TP
    BEFORE clicking Start.
    """
    from vllm.config.kernel import KernelConfig
    from vllm.sm70_profiles.admission import run_sm70_preflight_admission
    from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
    from vllm.sm70_profiles.hardware import probe_hardware

    hw = probe_hardware(include_native_ops=False)
    cfg_data: dict[str, Any] = {}
    cfg_file = Path(model_path) / "config.json"
    if cfg_file.is_file():
        try:
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            cfg_data = {}
    text_data = cfg_data.get("text_config") or cfg_data
    text_cfg = SimpleNamespace(
        model_type=text_data.get("model_type", ""),
        hidden_size=text_data.get("hidden_size", 0),
        head_dim=text_data.get("head_dim", 256),
        num_hidden_layers=text_data.get("num_hidden_layers", 32),
        num_key_value_heads=text_data.get("num_key_value_heads", 2),
        layer_types=text_data.get("layer_types") or [],
    )
    model_cfg = SimpleNamespace(
        model=model_path,
        architectures=cfg_data.get("architectures") or [],
        is_moe=bool(
            text_data.get("num_experts")
            or text_data.get("n_routed_experts")
            or text_data.get("num_local_experts")
        ),
        max_model_len=text_data.get("max_position_embeddings", 32768),
        hf_text_config=text_cfg,
    )
    engine_args = SimpleNamespace(
        model=model_path,
        dtype="half",
        attention_backend=None,
        kv_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode="none",
        mamba_ssm_cache_dtype="auto",
        block_size=None,
        mamba_block_size=None,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        data_parallel_size_local=None,
        decode_context_parallel_size=1,
        disable_custom_all_reduce=False,
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
        enforce_eager=enforce_eager,
        speculative_config={"model": draft_model_path} if draft_model_path else None,
        kernel_config=KernelConfig(),
    )
    auto_rep = resolve_sm70_auto_profile(
        engine_args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw,
        argv=[],
    )
    adm_rep = run_sm70_preflight_admission(
        engine_args,
        model_cfg,
        hardware=hw,
        mode="warn",
    )
    return {
        "hardware": hw.to_dict(),
        "auto_profile": auto_rep.to_dict(),
        "admission": adm_rep.to_dict(),
    }


__all__ = [
    "PROFILE_NAME",
    "load_profile",
    "preflight_estimate",
    "profile_argv",
    "studio_capabilities",
]
