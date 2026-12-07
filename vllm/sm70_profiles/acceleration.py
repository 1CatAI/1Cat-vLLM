# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configured route capabilities, not a claim that a request hit a kernel."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from typing import TYPE_CHECKING, Any, cast

from vllm import envs
from vllm.config.execution_policy import graph_policy, layer_policy
from vllm.envs_metadata import EnvVar
from vllm.logger import init_logger
from vllm.utils.mem_utils import loaded_cuda_model_storage as loaded_cuda_model_storage

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _json_default(value: Any) -> Any:
    # Parsed diagnostic filters (e.g. selected steps) are frozensets.
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def linear_policy_report(kernel_config) -> dict[str, Any]:
    """Discover migrated policies from KernelConfig, without a parallel registry."""
    return {
        field.name: {
            "scope": "configured_policy",
            "status": "runtime_guarded",
            "configuration": json.loads(
                json.dumps(asdict(value), default=_json_default)
            ),
        }
        for field in fields(kernel_config)
        if field.name.startswith("sm70_")
        and is_dataclass(value := getattr(kernel_config, field.name))
        and not isinstance(value, type)
    }


def loaded_linear_kernels(model) -> dict[str, Any]:
    """Read final instances, including a QPN4 workspace fallback after selection."""
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearKernel,
    )
    from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearKernel
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        ScaledMMLinearKernel,
    )

    result: dict[str, Any] = {}
    for name, layer in model.named_modules():
        for holder in (
            getattr(layer, "scheme", None),
            getattr(layer, "quant_method", None),
        ):
            if holder is None:
                continue
            if (admission := getattr(holder, "native_admission", None)) is not None:
                result[f"GGUF:{name}"] = {
                    "kernel": type(holder).__name__,
                    "layers": [name],
                    "operator_admission": admission,
                    "scope": "prepared_gguf_operator_capability",
                }
            kernels = [
                getattr(holder, attribute, None)
                for attribute in (
                    "kernel",
                    "fp8_linear",
                    "sm70_kernel",
                    "linear_kernel",
                )
            ]
            kernels.extend(
                projection.kernel
                for projection in getattr(holder, "canonical_projections", ())
            )
            for kernel in kernels:
                if not isinstance(
                    kernel, (MPLinearKernel, NvFp4LinearKernel, ScaledMMLinearKernel)
                ):
                    continue
                config = kernel.config
                shape = getattr(config, "weight_shape", None)
                if shape is None:
                    shape = getattr(config, "partition_weight_shape", None)
                key = f"{type(kernel).__name__}:{shape}"
                row = result.setdefault(
                    key,
                    {
                        "kernel": type(kernel).__name__,
                        "local_weight_shape": list(shape)
                        if shape is not None
                        else None,
                        "layers": [],
                        "scope": "prepared_layer_kernel",
                    },
                )
                if name not in row["layers"]:
                    row["layers"].append(name)
                capability = getattr(kernel, "capability", None)
                if capability is not None and is_dataclass(capability):
                    row["operator_admission"] = asdict(capability)
                capabilities = getattr(kernel, "operator_capabilities", ())
                if capabilities:
                    row["operator_candidates"] = [asdict(c) for c in capabilities]
    return result


def loaded_gguf_layers(model) -> dict[str, Any]:
    """Report prepared GGUF storage and missing accelerators beside other routes.

    This is preparation/capability evidence, not per-request kernel-hit evidence.
    """
    import torch

    result = {}
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        if type(method).__name__ not in (
            "GGUFLinearMethod",
            "GGUFEmbeddingMethod",
            "GGUFMoEMethod",
            "GGUFNativeMoEMethod",
        ):
            continue
        descriptor = getattr(layer, "qweight_type", None)
        types = list(getattr(descriptor, "shard_weight_type", {}).values())
        if descriptor is not None and not types:
            types = [getattr(descriptor, "weight_type", None)]
        if not types:
            types = list(getattr(method, "weight_types", {}).values())
        layout = getattr(method, "layout", None)
        candidates = getattr(method, "native_admission", {}).get(
            "canonical_projections", ()
        )
        result[name] = {
            "method": type(method).__name__,
            "weight_types": types,
            "layout": type(layout).__name__ if layout is not None else None,
            "separate_projection_storage": hasattr(layer, "gguf_shard_weights")
            or hasattr(layer, "gguf_tm_projections"),
            "native_operators": {
                op: hasattr(torch.ops._C, op)
                for op in ("ggml_dequantize", "ggml_mul_mat_vec_a8", "ggml_mul_mat_a8")
            },
            "storage_fallback_reason": getattr(method, "fallback_reason", None),
            "temporary_projection": getattr(method, "native_admission", {}).get(
                "temporary_projection"
            ),
            "projection_planes": getattr(method, "native_admission", {}).get(
                "projection_planes"
            ),
            "gated_pair": getattr(method, "native_admission", {}).get("gated_pair"),
            "mixed_gated_pair": getattr(method, "native_admission", {}).get(
                "mixed_gated_pair"
            ),
            "qkvz_projection": getattr(method, "native_admission", {}).get(
                "qkvz_projection"
            ),
            "qkv_projection": getattr(method, "native_admission", {}).get(
                "qkv_projection"
            ),
            "small_output_projection": getattr(method, "native_admission", {}).get(
                "small_output_projection"
            ),
            "single_projection": getattr(method, "native_admission", {}).get(
                "single_projection"
            ),
            "original_expert_projections": getattr(method, "native_admission", {}).get(
                "projections"
            ),
            "original_prefill_projections": getattr(method, "native_admission", {}).get(
                "prefill_projections"
            ),
            "small_m_dp4a": getattr(method, "native_admission", {}).get("small_m_dp4a"),
            "canonical_projections": [
                projection.admission()
                for projection in getattr(method, "canonical_projections", ())
            ],
            "acceleration_fallback_reason": (
                None
                if getattr(method, "canonical_projections", ())
                or getattr(method, "dp4a_admitted", False)
                else next(
                    (p["reason"] for p in candidates if p.get("reason")),
                    "gguf_turbomind_repack_not_integrated",
                )
            ),
            "scope": "prepared_gguf_storage_and_operator_capability",
        }
    return result


def loaded_qsa_cache_storage(forward_context: Mapping[str, Any]) -> dict[str, int]:
    """Read actual QSA cache backing, deduplicating shared staging buffers."""
    seen = set()
    totals = {"hot_bytes": 0, "workspace_bytes": 0, "device_history_bytes": 0}
    for module in forward_context.values():
        state = getattr(module, "host_kv", None)
        if state is None:
            continue
        categories = {
            "hot_bytes": [
                getattr(state, key)
                for key in (
                    "hot_values",
                    "tags",
                    "stamps",
                    "hands",
                    "page_slots",
                    "epoch",
                    "_stats",
                )
            ],
            "workspace_bytes": [
                getattr(state, key)
                for key in (
                    "staging",
                    "remapped",
                    "requests",
                    "positions",
                    "lengths",
                    "initial",
                    "resolved",
                )
            ]
            + list(state.device_history_workspace or ()),
            "device_history_bytes": [state.history, state.scales]
            if state.device_reference
            else [],
        }
        for category, tensors in categories.items():
            for tensor in tensors:
                storage = tensor.untyped_storage()
                identity = (str(tensor.device), storage.data_ptr())
                if storage.nbytes() and identity not in seen:
                    seen.add(identity)
                    totals[category] += storage.nbytes()
    return totals


def loaded_sm70_preparations(model) -> dict[str, Any]:
    """Read existing preparation flags and packed buffers; never select a route."""
    variants = {}
    packed_buffers = []
    storages = set()
    packed_bytes = 0
    for name, layer in model.named_modules():
        flags = {
            key: value
            for key, value in vars(layer).items()
            if key.startswith(("_sm70_", "enable_sm70_")) and isinstance(value, bool)
        }
        buffers = []
        for key, buffer in layer.named_buffers(recurse=False):
            if not key.startswith("_sm70_") or "packed" not in key:
                continue
            buffers.append(key)
            if buffer.is_cuda:
                storage = buffer.untyped_storage()
                identity = (str(buffer.device), storage.data_ptr())
                if identity not in storages:
                    storages.add(identity)
                    packed_bytes += storage.nbytes()
                packed_buffers.append(
                    {"layer": name, "buffer": key, "bytes": storage.nbytes()}
                )
        if flags or buffers:
            method = getattr(layer, "quant_method", None)
            variants[name] = {
                "method": type(method).__name__ if method is not None else None,
                "flags": flags,
                "reasons": {
                    key: value
                    for key, value in vars(layer).items()
                    if key.startswith("_sm70_")
                    and key.endswith("_reason")
                    and isinstance(value, str)
                },
                "prepared_buffers": buffers,
                "scope": "prepared_runtime_guards",
            }
    return {
        "variants": variants,
        "packed_buffers": packed_buffers,
        "packed_buffer_bytes": packed_bytes,
        "scope": "resident_cuda_packed_buffers_excluding_allocator_overhead",
    }


async def collect_worker_reports(engine_client, cfg) -> None:
    """Fetch loaded decisions once; startup and HTTP then read the same table."""
    report = getattr(cfg, "sm70_acceleration_report", None)
    if not report or not report.get("sm70"):
        return
    if "worker_routes" in report or "worker_report_reason" in report:
        return
    rpc = getattr(engine_client, "collective_rpc", None)
    if rpc is None:
        report["worker_report_reason"] = "executor_has_no_collective_rpc"
        return
    try:
        report["worker_routes"] = await rpc("get_sm70_acceleration_report", timeout=30)
    except Exception as exc:
        report["worker_report_reason"] = f"{type(exc).__name__}: {exc}"
        logger.warning("SM70 loaded-route report unavailable: %s", exc)
        return
    logger.info("SM70 loaded acceleration route report received.")
    logger.debug("SM70 loaded acceleration routes: %s", report["worker_routes"])


def _row(reason: str | None = None, **values: Any) -> dict[str, Any]:
    return {"enabled": reason is None, "reason": reason, **values}


def _switches(defaults: dict[str, str], cfg) -> dict[str, Any]:
    from vllm.config.policy_defaults import effective_runtime_values

    effective = effective_runtime_values(cfg)
    return {name: effective.get(name) for name in defaults}


def _switches_match(values: dict[str, Any], defaults: dict[str, str]) -> bool:
    return all(
        value is not None
        and (
            int(value) >= int(defaults[name])
            if int(defaults[name]) > 1
            else str(int(value) if isinstance(value, bool) else value) == defaults[name]
        )
        for name, value in values.items()
    )


def _is_sm70(cfg: VllmConfig) -> bool:
    from vllm.config.vllm import _participating_cuda_device_ids
    from vllm.platforms import current_platform

    devices = _participating_cuda_device_ids(cfg)
    return bool(devices) and all(
        current_platform.is_device_capability((7, 0), device_id=i) for i in devices
    )


def _flash_next_batch_report(cfg: VllmConfig) -> dict[str, Any]:
    """Explain qualified defaults and packed-copy cost, without claiming hits."""
    from vllm.config.policy_defaults import effective_runtime_values

    effective = effective_runtime_values(cfg)
    values = {
        name: effective.get(name)
        for name, getter in envs.environment_variables.items()
        if "Flash-Next qualified batch"
        in cast(EnvVar, getter).metadata.acceleration_paths
    }
    controls = {
        name: {
            "enabled": bool(values[name]),
            "reason": None if values[name] else "user_override",
            "description": cast(EnvVar, getter).metadata.description,
        }
        for name, getter in envs.environment_variables.items()
        if "Flash-Next qualified batch"
        in cast(EnvVar, getter).metadata.acceleration_paths
    }
    from vllm.model_executor.models.config import sm70_flash_next_batch_qualified

    if not sm70_flash_next_batch_qualified(
        cfg
    ) and cfg.kernel_config.gdn.projection.sources.get("input_batch") not in (
        "typed",
        "VLLM_SM70_QWEN38_GDN_INPUT_BATCH",
    ):
        controls["VLLM_SM70_QWEN38_GDN_INPUT_BATCH"].update(
            enabled=False, reason="speculation_not_quality_qualified"
        )
    norm = cfg.kernel_config.sm70_rmsnorm_gated_exact
    if norm is not None:
        controls["VLLM_SM70_RMSNORM_GATED_EXACT"].update(
            enabled=bool(norm), reason=None if norm else "resolved_policy_disabled"
        )
    text = cfg.model_config.hf_text_config
    tp = cfg.parallel_config.tensor_parallel_size
    layers = int(getattr(text, "num_hidden_layers", 0))
    draft_layers = (
        int(getattr(text, "mtp_num_hidden_layers", 0))
        if getattr(cfg.speculative_config, "method", None) == "mtp"
        else 0
    )
    # These are sizes of existing packed buffers, not another admission gate.
    # Different local geometries are checked by their weight loaders; omit an
    # estimate rather than assuming that they allocate the TP4 reference packs.
    reference_layout = (
        sm70_flash_next_batch_qualified(cfg)
        and tp == 4
        and getattr(text, "hidden_size", None) == 2560
        and getattr(text, "hc_count", None) == 4
        and getattr(text, "hc_lowrank", None) == 320
    )
    copies: dict[str, int] = {}
    if reference_layout:
        batch = layer_policy(cfg).batch_fastpath
        gdn_layers = list(getattr(text, "layer_types", ())).count("linear_attention")
        if batch or values["VLLM_SM70_QWEN38_GDN_INPUT_BATCH"]:
            copies["gdn_input"] = gdn_layers * (4096 + 32) * 2560 * 2
        if batch or (draft_layers and layer_policy(cfg).hc_mtp_batch):
            copies["hc_target"] = layers * 2 * (96 * 10240 + 2560 * 320) * 2
            copies["hc_draft"] = draft_layers * 2 * (96 * 10240 + 2560 * 320) * 2
        if draft_layers and values["VLLM_SM70_MTP_ROUTER_BATCH"]:
            copies["router"] = (layers + draft_layers) * 512 * 2560 * 2
        if draft_layers and values["VLLM_SM70_MTP_SHARED_BATCH"]:
            copies["shared_expert"] = (layers + draft_layers) * 320 * 2560 * 2
    return {
        "scope": "configured_capabilities",
        "status": "runtime_guarded",
        "controls": controls,
        "packed_weight_memory": {
            "scope": "estimated_additional_bytes_per_rank",
            "reason": None
            if reference_layout
            else "estimate_requires_qualified_reference_layout",
            "components": copies,
            "total_bytes": sum(copies.values()) if reference_layout else None,
            "excludes": "allocator overhead, graphs, temporary workspaces and KV cache",
            "precision_policy_note": (
                "Router/shared estimates require FP16 accumulation disabled; "
                "shared packs also require FP16 reduced-precision reductions. "
                "Router partials remain FP32. Inspect sm70_preparations for "
                "actual packed bytes and per-layer precision rejection reasons."
            ),
            "capacity_note": (
                "Packed weights reduce memory available to KV and graph/workspace "
                "peaks. An explicit KV byte budget does not shrink automatically. "
                "The TP4 reference added about 1.25 GiB/rank at load; C4 with "
                "1.5 GiB KV and prefill budget 8192 exhausted memory, while the "
                "matched budget-4096 profile completed. Reserve peak headroom "
                "or disable the packed-copy controls below."
            ),
            "mitigation": (
                "Set QWEN38_BATCH_FASTPATH, QWEN38_GDN_INPUT_BATCH, MTP_HC_BATCH, "
                "MTP_ROUTER_BATCH and MTP_SHARED_BATCH to 0 (VLLM_SM70_ prefix) "
                "to remove the corresponding packed copies."
            ),
        },
    }


def _native_capabilities(page_size: int, policy) -> dict[str, bool]:
    import torch

    # Register FA2 operators before probing availability.
    import vllm.vllm_flash_attn._vllm_fa2_C  # noqa: F401

    # isort: split
    # Keep the companion import stable with and without extracted build files.
    from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda

    # isort: split
    from flash_attn_v100 import (  # type: ignore[attr-defined]
        flash_attn_grouped_e4m3_fp32_available,
    )

    # isort: split
    from vllm.v1.attention.backends.flash_v100.ops import (
        _get_sm70_d256_gqa_architecture_q4096_op,
        _get_sm70_d256_gqa_architecture_q8192_op,
    )
    from vllm.v1.attention.ops.sm70_grouped_long import (
        BUILTIN_MANIFEST,
        builtin_long_attention,
        long_attention_enabled,
        long_attention_page_supported,
    )
    from vllm.v1.attention.ops.sm70_grouped_scalar import (
        scalar_tail_attention_available,
    )

    return {
        "fp16_grouped": hasattr(torch.ops._vllm_fa2_C, "sm70_grouped_fp16_fwd"),
        "fp16_kv_heads": hasattr(
            torch.ops._vllm_fa2_C, "sm70_grouped_fp16_kv_heads_revision"
        ),
        "fp16_short_splits": hasattr(
            torch.ops._vllm_fa2_C, "sm70_grouped_fp16_short_split_revision"
        ),
        "grouped_fp32": bool(flash_attn_grouped_e4m3_fp32_available()),
        "int8_grouped": hasattr(torch.ops._vllm_fa2_C, "sm70_grouped_int8_pth_fwd"),
        "long_operator": builtin_long_attention() is not None,
        "long_enabled": long_attention_enabled(policy),
        "page_supported": long_attention_page_supported(page_size, BUILTIN_MANIFEST),
        "scalar": scalar_tail_attention_available(),
        "int8_scalar": hasattr(torch.ops._vllm_fa2_C, "sm70_scalar_int8_pth_fwd"),
        "q8000": _get_sm70_d256_gqa_architecture_q8192_op() is not None,
        "q4096": _get_sm70_d256_gqa_architecture_q4096_op() is not None,
        "bm32_aligned_pages": (
            getattr(flash_attn_v100_cuda, "paged_prefill_bm32_page_alignment", 0) == 16
        ),
    }


def _dflash_reason(cfg: VllmConfig) -> str | None:
    from vllm.config.vllm import _is_sm70_dflash2_verifier_contract

    if _is_sm70_dflash2_verifier_contract(
        cfg.model_config, cfg.speculative_config, cfg.parallel_config
    ):
        return None
    spec = cfg.speculative_config
    if spec is None:
        return "contract_mismatch:method=None≠dflash"
    if spec.method != "dflash":
        return f"contract_mismatch:method={spec.method}≠dflash"
    if spec.num_speculative_tokens != 7:
        return (
            f"contract_mismatch:num_speculative_tokens={spec.num_speculative_tokens}≠7"
        )
    draft = getattr(spec, "draft_model_config", None)
    draft_hf = getattr(draft, "hf_config", None)
    draft_config = getattr(draft_hf, "dflash_config", None)
    selector = None
    if isinstance(draft_config, Mapping):
        selector = draft_config.get("selector_top_k")
    text = getattr(cfg.model_config, "hf_text_config", None)
    requirements = (
        ("dtype", cfg.model_config.dtype, "torch.float16"),
        ("hidden_size", getattr(text, "hidden_size", None), 5120),
        ("num_attention_heads", getattr(text, "num_attention_heads", None), 24),
        ("num_key_value_heads", getattr(text, "num_key_value_heads", None), 4),
        ("head_dim", getattr(text, "head_dim", None), 256),
        ("selector_top_k", selector, 16),
        ("pipeline_parallel_size", cfg.parallel_config.pipeline_parallel_size, 1),
    )
    for name, actual, expected in requirements:
        if str(actual) != str(expected):
            return f"contract_mismatch:{name}={actual}≠{expected}"
    return "contract_mismatch:dflash2_verifier=False≠True"


def _bm32_paged_prefill_report(cfg, native: Mapping[str, bool]) -> dict[str, Any]:
    import torch

    page = int(cfg.cache_config.block_size or 0)
    head_dim = getattr(cfg.model_config.hf_text_config, "head_dim", None)
    reason = (
        "kv_dtype"
        if cfg.cache_config.cache_dtype not in ("auto", "float16")
        or cfg.model_config.dtype != torch.float16
        else "head_dim"
        if head_dim != 256
        else "page_alignment"
        if page < 16 or page % 16
        else "user_override"
        if not cfg.attention_config.flash_v100.options.value("prefill_d256_low_smem")
        or not cfg.attention_config.flash_v100.options.value("prefill_d256_bm32_phase")
        else "operator_missing:aligned_bm32_paged_prefill"
        if not native.get("bm32_aligned_pages", False)
        else None
    )
    return _row(
        reason,
        scope="configured_native_capability",
        block_size=page,
        head_dim=head_dim,
        runtime_guards="Flash-V100; at least 32 query rows; no sparse mask, "
        "sliding window or anchored window",
    )


def build_report(cfg: VllmConfig) -> dict[str, Any]:
    if cfg.model_config is None:
        # PLE/component processes create a config without a target model.
        # They must not probe target operators or enforce a serving profile.
        return {
            "profile": None,
            "sm70": _is_sm70(cfg),
            "scope": "component_config",
            "expected_acceleration": [],
            "paths": {},
        }
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.config.sm70_runtime import (
        _SM70_BATCH_LAYOUT_MIN_DEVICE_BYTES,
        _min_participating_device_bytes,
    )
    from vllm.config.vllm import (
        _SM70_BATCH_GEMM_DEFAULTS,
        _SM70_DFLASH2_VERIFIER_DEFAULTS,
        _is_sm70_qwen38_decode_compile_contract,
    )

    from .profile import load_profile

    sm70 = _is_sm70(cfg)
    release_profile = (
        _dflash_reason(cfg) is None
        and not cfg.kernel_config.sm70_awq.resolved
        and not cfg.kernel_config.sm70_fp8.resolved
    ) or cfg.observability_config.runtime_trace.require_profile_acceleration
    paths: dict[str, dict[str, Any]] = {}
    report = {
        "profile": "qwen38_27b_nvfp4_dflash2" if release_profile else None,
        "sm70": sm70,
        "scope": "configured_capabilities",
        "expected_acceleration": load_profile()["expected_acceleration"]
        if release_profile
        else [],
        "paths": paths,
    }
    report["linear_kernel_policies"] = linear_policy_report(cfg.kernel_config)
    report["linear_kernel_selections"] = cfg.kernel_config.linear_kernel_selections
    report["moe_kernel_selections"] = cfg.kernel_config.moe_kernel_selections
    report["collective_kernel_selections"] = (
        cfg.kernel_config.collective_kernel_selections
    )
    report["ple_disk_cascade"] = {
        "enabled": cfg.kernel_config.ple_disk_cascade_active,
        "reason": cfg.kernel_config.ple_disk_cascade_reason,
        "scope": "configuration_capability",
    }
    report["qsa_auto_e4m3"] = {
        "enabled": cfg.kernel_config.qsa_auto_e4m3_active,
        "reason": cfg.kernel_config.qsa_auto_e4m3_reason,
        "scope": "calibrated_cache_storage",
    }
    report["qsa_host_kv"] = {
        "enabled": cfg.kernel_config.qsa_host_kv_active,
        "reason": cfg.kernel_config.qsa_host_kv_reason,
        "scope": "active_attention_history",
        "host_dtype": (
            cfg.kernel_config.qsa_host_kv_draft_dtype
            if getattr(cfg, "is_speculative_draft", False)
            else cfg.kernel_config.qsa_host_kv_dtype
        ),
        "history_storage": (
            "device_reference"
            if cfg.kernel_config.qsa_host_kv_device_reference
            else "host"
        ),
        "hot_tokens_per_layer": cfg.kernel_config.qsa_host_kv_hot_tokens,
        "attention_staging_dtype": "float16",
        "recurrent_state_storage": "device",
        "compressed_indexer_history_storage": (
            "host"
            if cfg.kernel_config.qsa_host_indexer_history
            and cfg.kernel_config.qsa_host_kv_active
            and not cfg.kernel_config.qsa_host_kv_device_reference
            else "device"
        ),
    }
    device_history_reason = None
    if not cfg.kernel_config.sm70_qsa_device_history:
        device_history_reason = "user_override"
    elif getattr(cfg, "is_speculative_draft", False):
        device_history_reason = "speculative_draft_unqualified"
    elif not cfg.kernel_config.qsa_host_kv_active:
        device_history_reason = "qsa_history_inactive"
    elif not cfg.kernel_config.qsa_host_kv_device_reference:
        device_history_reason = "history_on_host"
    elif not sm70:
        device_history_reason = "requires_SM70"
    elif importlib.util.find_spec("vllm._sm70_qsa_device_C") is None:
        device_history_reason = "native_extension_unavailable"
    report["qsa_device_history"] = {
        "enabled": device_history_reason is None,
        "reason": device_history_reason,
        "scope": "configured_native_capability",
        "runtime_guards": (
            "device INT8/E4M3/FP16 history; FP16 query; M1..40, H6, D256; width<=4096"
        ),
        "arithmetic": "FP16 QK operands; FP32 accumulation, softmax, PV and merge",
        "fallback": "protected hot-page reader",
    }
    shared_key_reason = None
    if not cfg.kernel_config.sm70_qsa_shared_key:
        shared_key_reason = "user_override"
    elif not sm70:
        shared_key_reason = "requires_SM70"
    elif importlib.util.find_spec("vllm._sm70_qsa_indexer_C") is None:
        shared_key_reason = "native_extension_unavailable"
    report["qsa_shared_key_indexer"] = {
        "enabled": shared_key_reason is None,
        "reason": shared_key_reason,
        "scope": "configured_native_capability",
        "runtime_guards": "one request; M2..8, H4, D128; FP16 Q and indexer K",
        "arithmetic": "FP16 MMA inputs; FP32 accumulation and scores",
        "fallback": "paged Triton indexer; multiple requests and other shapes",
    }
    sparse_policy = cfg.kernel_config.sm70_sparse
    report["sparse_kernel_policy"] = {
        "scope": "indexed_sparse_attention",
        "status": "runtime_guarded" if sparse_policy.reason is None else "fallback",
        "reason": sparse_policy.reason,
        "configuration": asdict(sparse_policy),
        "decode_fallback": "retain configured paged QK-D for low query/index workloads",
        "indexer_graph_fallback": (
            "paged indexer for unbounded full graphs or rejected key layouts"
        ),
        "layout": "packed 448 FP8 + 64 RoPE decode; FP16 dense prefill",
    }
    report["ple_result_transports"] = cfg.kernel_config.ple_result_transports
    report["ple_pinned_decoders"] = cfg.kernel_config.ple_pinned_decoders
    report["ple_input_preparations"] = cfg.kernel_config.ple_input_preparations
    # Configuration policy is resolved once per engine. Actual kernel selection
    # still needs each loaded layer's local layout and native capabilities.
    policy = getattr(cfg.kernel_config, "sm70_nvfp4", None)
    if policy is not None:
        report["linear_kernel_policy"] = {
            "scope": "ct_nvfp4_linear",
            "status": "runtime_guarded",
            "configuration": json.loads(
                json.dumps(asdict(policy), default=_json_default)
            ),
            "qpn2_reason": (
                "configuration_not_resolved"
                if not policy.resolved
                else "disabled_by_configuration_or_legacy_override"
                if not policy.qpn2
                else None
            ),
            "default_qualification_reason": (
                None
                if policy.qualified
                else "draft_selector_state_contract_not_quality_qualified"
            ),
        }
    from vllm.config.policy_defaults import runtime_policy_report

    report["runtime_policies"] = runtime_policy_report(cfg)
    if not sm70:
        names = set(load_profile()["expected_acceleration"]) | {
            "qwen38_decode",
            "e4m3_grouped_fp32",
            "fp16_grouped_fp32",
            "long_context",
            "scalar_tail",
            "q8000_prefill",
            "compile_graph",
            "compile_cache",
            "bm32_paged_prefill",
        }
        paths.update({name: _row("not_applicable") for name in sorted(names)})
        return report

    tp = cfg.parallel_config.tensor_parallel_size
    paths["profile_hardware"] = _row(
        "not_applicable"
        if not release_profile
        else None
        if tp == 4
        else f"contract_mismatch:tensor_parallel_size={tp}≠4",
        tp=tp,
    )
    batch_gemm_defaults = dict(_SM70_BATCH_GEMM_DEFAULTS)
    try:
        min_device_bytes = _min_participating_device_bytes(cfg)
    except Exception:
        min_device_bytes = None
    if (
        min_device_bytes is not None
        and min_device_bytes < _SM70_BATCH_LAYOUT_MIN_DEVICE_BYTES
    ):
        batch_gemm_defaults["VLLM_SM70_BATCH_GEMM_LAYOUTS"] = "0"
    for name, defaults, reason in (
        ("dflash2_verifier", _SM70_DFLASH2_VERIFIER_DEFAULTS, _dflash_reason(cfg)),
        ("batch_gemm", batch_gemm_defaults, None),
    ):
        if name == "dflash2_verifier":
            from vllm.config.sm70_dflash2 import (
                SM70_DFLASH2_LEGACY_FIELDS,
                capture_sm70_dflash2_config,
            )

            policy = capture_sm70_dflash2_config(cfg)
            if policy is None or not policy.resolved:
                reason = reason or "policy_unresolved"
            values = {
                alias: getattr(policy, field) if policy is not None else None
                for alias, field in SM70_DFLASH2_LEGACY_FIELDS.items()
            }
        else:
            values = _switches(defaults, cfg)
        paths[name] = _row(
            reason
            or (
                None
                if _switches_match(
                    {key: value for key, value in values.items() if key in defaults},
                    defaults,
                )
                else "user_override"
            ),
            switches=values,
        )

    decode_names = (
        "VLLM_SM70_QWEN38_FP16_GEMV",
        "VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16",
        "VLLM_SM70_QWEN38_FUSED_HC_FP16",
        "VLLM_QWEN3NEXT_ENABLE_SHARED_MOE_OVERLAP",
        "VLLM_SM70_MOE_ADD_ALLREDUCE",
    )
    decode_values = _switches(dict.fromkeys(decode_names, ""), cfg)
    decode_contract = _is_sm70_qwen38_decode_compile_contract(
        cfg.model_config, cfg.speculative_config, cfg.parallel_config
    )
    if decode_contract:
        report["profile"] = "qwen4exp_fp16_decode"
        report["expected_acceleration"] = [
            "qwen38_decode",
            "batch_gemm",
            "compile_graph",
        ]
        report["flash_next_batch"] = _flash_next_batch_report(cfg)
    paths["qwen38_decode"] = _row(
        "not_applicable"
        if not decode_contract
        else (
            None
            if all(decode_values[name] for name in decode_names[:3])
            else "user_override"
        ),
        switches=decode_values,
    )

    attention_options = cfg.attention_config.flash_v100.options
    page_size = int(cfg.cache_config.block_size or 0)
    try:
        native = _native_capabilities(
            page_size, cfg.attention_config.flash_v100.options
        )
    except (ImportError, AttributeError, RuntimeError, OSError) as exc:
        native = dict.fromkeys(
            (
                "grouped_fp32",
                "fp16_grouped",
                "long_operator",
                "long_enabled",
                "page_supported",
                "scalar",
                "q8000",
            ),
            False,
        )
        report["operator_probe_error"] = type(exc).__name__ + ": " + str(exc)
    dtype = cfg.cache_config.cache_dtype
    text = cfg.model_config.hf_text_config
    full_heads = getattr(text, "num_attention_heads", 0)
    kv_heads = getattr(text, "num_key_value_heads", 0)
    fp16_shape = (
        str(cfg.model_config.dtype) == "torch.float16"
        and tp > 0
        and kv_heads > 0
        and kv_heads % tp == 0
        and full_heads == 6 * kv_heads
        and getattr(text, "head_dim", 0) == 256
    )
    fp16_reason = (
        "not_applicable"
        if dtype not in ("auto", "float16", "bfloat16") or not fp16_shape
        else "operator_missing:sm70_grouped_fp16_fwd"
        if not native.get("fp16_grouped", False)
        else "operator_missing:sm70_grouped_fp16_kv_heads_revision"
        if kv_heads > tp and not native.get("fp16_kv_heads", True)
        else None
    )
    paths["fp16_grouped_fp32"] = _row(
        fp16_reason,
        kv_cache_dtype=dtype,
        runtime_guards="FP16 operands; local Q/KV ratio=6:1, D=256; 16-aligned page; "
        "causal full context; B1..4 q2..8; "
        "served-window capacity requires the FP16 context revision",
        arithmetic="FP32 probability/PV/numerator/max/sum",
        short_context_splits=_row(
            fp16_reason
            or (
                "disabled_by_policy"
                if not cfg.kernel_config.sm70_fp16_grouped_short_splits
                else "operator_missing:sm70_grouped_fp16_short_split_revision"
                if not native.get("fp16_short_splits", False)
                else None
            ),
            runtime_guards="FP16 q8/B1 at device context 129..2048; K64 elsewhere",
        ),
    )
    if release_profile and dtype in ("auto", "float16", "bfloat16") and fp16_shape:
        report["expected_acceleration"] = [
            name
            for name in cast(list[str], report["expected_acceleration"])
            if name not in ("e4m3_grouped_fp32", "long_context", "scalar_tail")
        ] + ["fp16_grouped_fp32"]
    paths["bm32_paged_prefill"] = _bm32_paged_prefill_report(cfg, native)
    is_int8_kv = dtype in ("int8", "int8_per_token_head")
    grouped_reason = (
        "kv_dtype"
        if dtype not in ("fp8_e4m3", "int8", "int8_per_token_head")
        else (
            "user_override"
            if not cfg.attention_config.flash_v100.options.value("e4m3_grouped_fp32")
            else (
                None
                if (
                    native.get("int8_grouped", native["grouped_fp32"])
                    if is_int8_kv
                    else native["grouped_fp32"]
                )
                else (
                    "operator_missing:sm70_grouped_int8_pth_fwd"
                    if is_int8_kv
                    else "operator_missing:grouped_e4m3_fp32_revision4"
                )
            )
        )
    )
    paths["e4m3_grouped_fp32"] = _row(
        grouped_reason,
        kv_cache_dtype=dtype,
        switches={
            "VLLM_FLASH_V100_E4M3_GROUPED_FP32": attention_options.value(
                "e4m3_grouped_fp32"
            )
        },
    )
    long_reason = grouped_reason or (
        "operator_missing:sm70_grouped_int8_pth_fwd"
        if is_int8_kv and not native.get("int8_grouped", native["long_operator"])
        else "operator_missing:sm70_grouped_long_fwd"
        if not is_int8_kv and not native["long_operator"]
        else (
            "user_override"
            if not native["long_enabled"]
            else (None if native["page_supported"] else "page_size")
        )
    )
    paths["long_context"] = _row(long_reason, block_size=page_size)
    paths["scalar_tail"] = _row(
        long_reason
        or (
            "user_override"
            if (
                not cfg.attention_config.flash_v100.options.value("tail_cudagraphs")
                or graph_policy(cfg).decode_partition_size
            )
            else (
                "page_size"
                if page_size < (16 if is_int8_kv else 1024)
                else (
                    None
                    if (
                        native.get("int8_scalar", native["scalar"])
                        if is_int8_kv
                        else native["scalar"]
                    )
                    else (
                        "operator_missing:sm70_scalar_int8_pth_fwd"
                        if is_int8_kv
                        else "operator_missing:sm70_scalar_attention_fwd"
                    )
                )
            )
        ),
        block_size=page_size,
        switches={
            "VLLM_SM70_DFLASH2_TAIL_CUDAGRAPHS": attention_options.value(
                "tail_cudagraphs"
            ),
            "VLLM_FLASH_V100_DECODE_PARTITION_SIZE": (
                graph_policy(cfg).decode_partition_size
            ),
        },
    )
    budget = cfg.scheduler_config.max_num_batched_tokens
    # 4096-token chunks (4000..4096 after the speculative slots) take the
    # native Q4096 specialization; budgets of 8000+ the Q8000/Q8192 ones.
    chunk = getattr(cfg.scheduler_config, "max_num_scheduled_tokens", None) or budget
    q4096_chunk = 4000 <= min(chunk, budget) <= 4096
    q8000_reason: str | None
    if budget < 8000 and not q4096_chunk:
        q8000_reason = "budget<8000"
    elif cfg.attention_config.flash_v100.options.value("prefill_d256_gqa_v37"):
        q8000_reason = "user_override"
    elif budget < 8000:
        q8000_reason = (
            None
            if native.get("q4096", False)
            else "operator_missing:sm70_d256_gqa_architecture_q4096_fwd"
        )
    else:
        q8000_reason = (
            None
            if native["q8000"]
            else "operator_missing:sm70_d256_gqa_architecture_q8192_fwd"
        )
    paths["q8000_prefill"] = _row(
        q8000_reason,
        max_num_batched_tokens=budget,
        switches={
            "VLLM_FLASH_V100_PREFILL_D256_GQA_V37": (
                cfg.attention_config.flash_v100.options.value("prefill_d256_gqa_v37")
            )
        },
    )
    compilation = cfg.compilation_config
    graph = (
        not cfg.model_config.enforce_eager
        and compilation.mode not in (None, CompilationMode.NONE)
        and compilation.cudagraph_mode != CUDAGraphMode.NONE
    )
    paths["compile_graph"] = _row(
        None if graph else "user_override",
        mode=getattr(compilation.mode, "name", None),
        cudagraph_mode=getattr(compilation.cudagraph_mode, "name", None),
    )
    from torch._inductor import config as inductor_config

    startup = getattr(cfg, "runtime_default_sources", {}).get(
        "VLLM_DISABLE_COMPILE_CACHE", []
    )
    cache_disabled = bool(int(startup[-1]["raw"])) if startup else None
    cache_config = compilation.inductor_compile_config
    cache_reason = None
    if cache_disabled:
        cache_reason = "compile_cache_disabled"
    elif cfg.model_config.enforce_eager or compilation.mode in (
        None,
        CompilationMode.NONE,
    ):
        cache_reason = "compilation_disabled"
    elif inductor_config.force_disable_caches or cache_config.get(
        "force_disable_caches", False
    ):
        cache_reason = "inductor_cache_disabled"
    paths["compile_cache"] = _row(
        cache_reason,
        mode=getattr(compilation.mode, "name", None),
        switches={
            "VLLM_DISABLE_COMPILE_CACHE": cache_disabled,
            "VLLM_USE_AOT_COMPILE": graph_policy(cfg).aot_compile,
            "force_disable_caches": cache_config.get("force_disable_caches", False),
            "torch_force_disable_caches": inductor_config.force_disable_caches,
        },
    )
    return report


def log_and_validate(cfg: VllmConfig) -> dict[str, Any]:
    report = build_report(cfg)
    if getattr(cfg, "is_speculative_draft", False):
        report["scope"] = "internal_draft_config"
        report["expected_acceleration"] = []
    # Diagnostic state must not become part of additional_config's compile hash.
    cfg.sm70_acceleration_report = report
    failures = []
    if (
        report["sm70"]
        or cfg.observability_config.runtime_trace.require_profile_acceleration
    ):
        for name in report["expected_acceleration"]:
            row = report["paths"][name]
            if not row["enabled"]:
                failures.append(f"{name}: {row['reason']}")
                logger.warning(
                    "SM70 profile acceleration is disabled: %s (%s). "
                    "Compare final CLI overrides with the release profile; "
                    "for operator_missing, reinstall the complete SM70 wheel.",
                    name,
                    row["reason"],
                )
        logger.info(
            "SM70 acceleration status: profile=%s sm70=%s scope=%s failures=%d",
            report.get("profile"),
            report.get("sm70"),
            report.get("scope"),
            len(failures),
        )
        logger.debug("SM70 acceleration report: %s", report)
    report["expected_failures"] = failures
    if cfg.observability_config.runtime_trace.require_profile_acceleration and failures:
        raise ValueError(
            "SM70 profile acceleration requirement failed: " + "; ".join(failures)
        )
    return report


def loaded_native_workspace(config) -> dict | None:
    """Read scratch allocations under the worker's native resource owner."""
    import torch

    from vllm._sm70.runtime import bind_native_runtime
    from vllm.config import set_current_vllm_config

    query = getattr(torch.ops._C, "sm70_gemm_workspace_storage", None)
    if query is None:
        return None
    with set_current_vllm_config(config):
        owner = bind_native_runtime()
        if owner is None:
            return None
        with owner.activate():
            streams, partials, total = query()
    return {
        "streams": streams,
        "partials_bytes_per_stream": partials,
        "total_bytes": total,
    }
