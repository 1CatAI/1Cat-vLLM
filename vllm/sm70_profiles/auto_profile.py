# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-environment-variable SM70 auto-profile & compatibility degradation.

When running on Volta (SM70 / Tesla V100), ``SM70AutoProfileResolver`` fills
in the release-verified defaults for any parameter the user left unset, while
strictly preserving every explicit CLI flag, programmatic config override, or
environment variable.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vllm.logger import init_logger
from vllm.sm70_profiles.hardware import HardwareSnapshot, probe_hardware

logger = init_logger(__name__)

_GIB = 1024**3
_DEFAULT_BLOCK_SIZE = 2048


def _cpu_supports_mwaitx() -> bool:
    """Return True only on AMD CPUs with hardware mwaitx support (#852).

    On Intel CPUs without mwaitx, csrc/spinloop.cpp falls back to a tight
    Python-callback loop that thrashes the GIL against WorkerAsyncOutputCopy.
    """
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "AuthenticAMD" in cpuinfo and "mwaitx" in cpuinfo


@dataclass
class SM70AutoProfileReport:
    enabled: bool = False
    family: str = "generic_sm70"
    vram_tier: str = "unknown"
    host_ram_tier: str = "unknown"
    interconnect: str = "unknown"
    applied_defaults: dict[str, Any] = field(default_factory=dict)
    applied_env_defaults: dict[str, str] = field(default_factory=dict)
    degradations: list[str] = field(default_factory=list)
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_explicit_cli_flags(
    argv: list[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Return (explicit_cli_option_names, explicit_kernel_config_keys)."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    flags: set[str] = set()
    kernel_keys: set[str] = set()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            name, sep, inline_val = tok[2:].partition("=")
            norm = name.replace("-", "_")
            flags.add(norm)
            if norm.startswith("no_"):
                flags.add(norm[3:])
            if norm == "kernel_config":
                raw_kc = (
                    inline_val
                    if sep
                    else (tokens[i + 1] if i + 1 < len(tokens) else "")
                )
                if raw_kc:
                    try:
                        parsed = json.loads(raw_kc)
                        if isinstance(parsed, dict):
                            kernel_keys.update(str(k) for k in parsed)
                    except (ValueError, TypeError):
                        pass
            if not sep and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                i += 1
        elif tok == "-tp":
            flags.add("tensor_parallel_size")
            i += 1
        elif tok == "-pp":
            flags.add("pipeline_parallel_size")
            i += 1
        elif tok == "-dp":
            flags.add("data_parallel_size")
            i += 1
        elif tok == "-dcp":
            flags.add("decode_context_parallel_size")
            i += 1
        i += 1
    return flags, kernel_keys


def detect_sm70_model_family(model_config: Any) -> str:
    """Classify the model into a known SM70 acceleration family."""
    architectures = set(getattr(model_config, "architectures", ()) or ())
    text = getattr(model_config, "hf_text_config", None)
    model_type = str(getattr(text, "model_type", "") or "").lower()
    model_name = str(getattr(model_config, "model", "") or "").lower()

    if architectures & {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
    } or ("qwen4_exp" in model_type or "qwen4_moe" in model_type):
        return "qwen38_flash_next"

    layer_types = getattr(text, "layer_types", None) or []
    has_linear_attn = any(lt == "linear_attention" for lt in layer_types)
    hidden_size = int(getattr(text, "hidden_size", 0) or 0)
    is_moe = bool(getattr(model_config, "is_moe", False))

    if "inkling" in model_name or any("inkling" in a.lower() for a in architectures):
        return "inkling2"

    if has_linear_attn and not is_moe:
        if "qwen" in model_type or "qwen" in model_name or hidden_size >= 4096:
            return "qwen38_27b"
        return "hybrid_dense_sm70"

    if has_linear_attn and is_moe:
        return "hybrid_moe_sm70"

    return "generic_sm70"


_QWEN4_MOE_ARCHITECTURES = frozenset(
    {
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
    }
)


def is_qwen4_moe_model(model_config: Any) -> bool:
    """True when the target is Qwen4-MoE rather than Qwen4Exp/Flash-Next."""
    architectures = set(getattr(model_config, "architectures", ()) or ())
    if architectures & _QWEN4_MOE_ARCHITECTURES:
        return True
    text = getattr(model_config, "hf_text_config", None)
    model_type = str(getattr(text, "model_type", "") or "").lower()
    return "qwen4_moe" in model_type


def _model_vocab_size(model_config: Any) -> int:
    text = getattr(model_config, "hf_text_config", None)
    for candidate in (
        getattr(text, "vocab_size", None),
        getattr(model_config, "vocab_size", None),
    ):
        try:
            value = int(candidate or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0


def _infer_draft_method(draft_model_path: str) -> str | None:
    """Best-effort inference of speculative method from a local draft config.json."""
    try:
        cfg_path = Path(draft_model_path) / "config.json"
        if not cfg_path.is_file():
            return None
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    archs = " ".join(str(a).lower() for a in (data.get("architectures") or []))
    model_type = str(data.get("model_type") or "").lower()
    name_low = draft_model_path.lower()
    if "dflash" in archs or "dflash" in model_type or "dflash" in name_low:
        return "dflash"
    if "dspark" in archs or "dspark" in model_type or "dspark" in name_low:
        return "dspark"
    if (
        "mtp" in archs
        or "mtp" in model_type
        or "mtp" in name_low
        or int(data.get("mtp_num_hidden_layers") or 0) > 0
    ):
        return "mtp"
    return None


def _classify_host_ram_tier(usable_gib: float) -> str:
    if usable_gib <= 0:
        return "unknown"
    # Full QSA host KV pool (768 history blocks, ~19 GiB) + 4 workers (~7 GiB)
    # fits comfortably on >=64 GiB physical RAM hosts (>=40 GiB usable).
    if usable_gib >= 40.0:
        return "high"
    if usable_gib >= 24.0:
        return "medium"
    return "compact"


def _set_env_default(
    env_name: str,
    value: str,
    report: SM70AutoProfileReport,
) -> None:
    if env_name not in os.environ:
        os.environ[env_name] = value
        report.applied_env_defaults[env_name] = value


def resolve_sm70_auto_profile(
    engine_args: Any,
    model_config: Any,
    *,
    usage_context: Any = None,
    hardware: HardwareSnapshot | None = None,
    argv: list[str] | None = None,
) -> SM70AutoProfileReport:
    """Apply zero-env-var SM70 optimal defaults to ``engine_args`` in-place.

    Explicit CLI flags, non-default programmatic arguments, and explicit
    environment variables ALWAYS win.
    """
    from vllm import envs
    from vllm.config import CacheConfig

    report = SM70AutoProfileReport()
    if not envs.VLLM_SM70_AUTO_PROFILE:
        report.skipped_reason = "disabled_by_env"
        return report

    hw = hardware if hardware is not None else probe_hardware(include_native_ops=False)
    if not hw.is_sm70:
        report.skipped_reason = "non_sm70_hardware"
        return report

    explicit_flags, explicit_kc_keys = _extract_explicit_cli_flags(argv)
    kc = getattr(engine_args, "kernel_config", None)
    if kc is not None:
        explicit_kc_keys |= set(getattr(kc, "model_fields_set", ()) or ())

    family = detect_sm70_model_family(model_config)
    vram_tier = hw.vram_tier
    host_ram_tier = _classify_host_ram_tier(hw.host_memory.usable_gib)
    is_server = getattr(usage_context, "name", None) == "OPENAI_API_SERVER"
    tp = int(getattr(engine_args, "tensor_parallel_size", 1) or 1)

    report.enabled = True
    report.family = family
    report.vram_tier = vram_tier
    report.host_ram_tier = host_ram_tier
    report.interconnect = hw.interconnect

    def _can_set(field_name: str, current_val: Any, default_val: Any) -> bool:
        return field_name not in explicit_flags and current_val == default_val

    def _apply(field_name: str, new_val: Any) -> None:
        setattr(engine_args, field_name, new_val)
        report.applied_defaults[field_name] = new_val

    def _apply_kc(kc_field: str, new_val: Any, default_val: Any) -> None:
        if kc is None or kc_field in explicit_kc_keys:
            return
        if getattr(kc, kc_field, None) == default_val:
            setattr(kc, kc_field, new_val)
            report.applied_defaults[f"kernel_config.{kc_field}"] = new_val

    # 1. Global SM70 baseline (zero env vars required).
    attn_cfg_backend = getattr(
        getattr(engine_args, "attention_config", None), "backend", None
    )
    if (
        getattr(engine_args, "attention_backend", None) is None
        and attn_cfg_backend is None
        and "attention_backend" not in explicit_flags
    ):
        _apply("attention_backend", "FLASH_ATTN_V100")

    # Prevent OpenMP thread storms across TP workers and keep GPU enumeration
    # aligned with PCI BDF / NVLink topology without requiring shell exports.
    _set_env_default("OMP_NUM_THREADS", "1", report)
    _set_env_default("CUDA_DEVICE_ORDER", "PCI_BUS_ID", report)

    if tp > 1 and _cpu_supports_mwaitx():
        # Only auto-enable VLLM_USE_SPINLOOP_EXT on AMD CPUs with mwaitx.
        # On Intel CPUs without mwaitx, the spinloop extension falls back to a
        # tight Python-callback loop that thrashes the GIL against
        # WorkerAsyncOutputCopy under async_scheduling (#852).
        _set_env_default("VLLM_USE_SPINLOOP_EXT", "1", report)

    # Note: CUDA_DISABLE_PERF_BOOST=1 is intentionally NOT auto-set on SM70,
    # because under bursty CUDA-graph speculative decode on driver >= 580 it
    # holds V100 SM clocks throttled at 975-1140 MHz (+40-65% round latency).
    # Users wanting idle power saving can export CUDA_DISABLE_PERF_BOOST=1.

    # Interconnect compatibility guard: PCIe-only hosts without NVLink/P2P must
    # not attempt NVLink-only low-latency P2P push/allreduce paths.
    if tp > 1 and hw.interconnect == "pcie_no_p2p":
        if _can_set(
            "disable_custom_all_reduce",
            getattr(engine_args, "disable_custom_all_reduce", False),
            False,
        ):
            _apply("disable_custom_all_reduce", True)
            report.degradations.append(
                "pcie_no_p2p: disabled custom P2P all-reduce (using safe NCCL ring)"
            )
        if (
            kc is not None
            and "hc_ll_shard" not in explicit_kc_keys
            and getattr(kc, "hc_ll_shard", True)
        ):
            kc.hc_ll_shard = False
            report.applied_defaults["kernel_config.hc_ll_shard"] = False
            report.degradations.append(
                "pcie_no_p2p: disabled NVLink hc_ll_shard push path"
            )

    # 2. Auto-enable native MTP4 on Qwen3.8-27B servers when embedded MTP layers
    # exist and the user has not explicitly configured/disabled speculation.
    spec_cfg = getattr(engine_args, "speculative_config", None)
    has_spec_cli = bool(
        getattr(engine_args, "spec_method", None)
        or getattr(engine_args, "spec_model", None)
        or getattr(engine_args, "spec_tokens", None)
        or (explicit_flags & {"spec_method", "spec_model", "spec_tokens"})
    )
    mtp_opt_out = (
        os.getenv("VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS", "").strip().lower()
        in ("0", "false", "no", "off")
        or os.getenv("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", "").strip().lower()
        in ("1", "true", "yes", "on")
        or os.getenv("VLLM_1CAT_DISABLE_QWEN35_MTP_DEFAULTS", "").strip().lower()
        in ("1", "true", "yes", "on")
    )
    _text_cfg_spec = getattr(model_config, "hf_text_config", None)
    _is_qwen4_moe_spec = is_qwen4_moe_model(model_config)
    if (
        spec_cfg is None
        and not has_spec_cli
        and family == "qwen38_27b"
        and not getattr(model_config, "is_moe", False)
        and is_server
        and not mtp_opt_out
        and "speculative_config" not in explicit_flags
    ):
        text_cfg = _text_cfg_spec
        mtp_layers = int(
            getattr(text_cfg, "mtp_num_hidden_layers", 0)
            or getattr(text_cfg, "num_nextn_predict_layers", 0)
            or 0
        )
        if mtp_layers > 0:
            spec_cfg = {
                "method": "mtp",
                "num_speculative_tokens": 4,
                "draft_sample_method": "greedy",
                "attention_backend": "FLASH_ATTN_V100",
                "use_local_argmax_reduction": True,
            }
            engine_args.speculative_config = spec_cfg
            report.applied_defaults["speculative_config"] = "mtp4"
    elif (
        spec_cfg is None
        and not has_spec_cli
        and family == "qwen38_flash_next"
        and _is_qwen4_moe_spec
        and is_server
        and not mtp_opt_out
        and "speculative_config" not in explicit_flags
    ):
        # Native Qwen4-MoE MTP plus the SM70 greedy/local-argmax and
        # 147456-id hot-vocab defaults produced deterministic garbage
        # (#1741). Require an explicit --speculative-config.
        text_cfg = _text_cfg_spec
        mtp_layers = int(
            getattr(text_cfg, "mtp_num_hidden_layers", 0)
            or getattr(text_cfg, "num_nextn_predict_layers", 0)
            or 0
        )
        if mtp_layers > 0:
            report.degradations.append(
                "qwen4_moe: skipped auto MTP4; pass --speculative-config to opt in"
            )
    elif (
        spec_cfg is None
        and family == "inkling2"
        and is_server
        and not mtp_opt_out
        and not has_spec_cli
        and "speculative_config" not in explicit_flags
    ):
        text_cfg = getattr(model_config, "hf_text_config", None)
        hf_cfg = getattr(model_config, "hf_config", None)
        mtp_cfg = getattr(text_cfg, "mtp_config", None) or getattr(
            hf_cfg, "mtp_config", None
        )
        if mtp_cfg:
            block_sz = (
                int(mtp_cfg.get("block_size", 8))
                if isinstance(mtp_cfg, dict)
                else int(getattr(mtp_cfg, "block_size", 8) or 8)
            )
            num_spec = max(1, block_sz - 1)
            spec_cfg = {
                "method": "dspark",
                "num_speculative_tokens": num_spec,
                "draft_sample_method": "probabilistic",
            }
            engine_args.speculative_config = spec_cfg
            report.applied_defaults["speculative_config"] = f"dspark{num_spec}"

    # 2b. Complete partial --speculative-config cleanly (e.g. only {"model": "..."}).
    if isinstance(spec_cfg, dict):
        if "method" not in spec_cfg and isinstance(spec_cfg.get("model"), str):
            inferred = _infer_draft_method(spec_cfg["model"])
            if inferred is not None:
                spec_cfg["method"] = inferred
                report.applied_defaults["speculative_config.method"] = inferred

        spec_method = spec_cfg.get("method")
        if spec_method == "dspark":
            if "num_speculative_tokens" not in spec_cfg:
                spec_cfg["num_speculative_tokens"] = 7
                report.applied_defaults["speculative_config.num_speculative_tokens"] = 7
            if "draft_sample_method" not in spec_cfg:
                spec_cfg["draft_sample_method"] = "probabilistic"
                report.applied_defaults["speculative_config.draft_sample_method"] = (
                    "probabilistic"
                )
        elif spec_method == "dflash":
            if "num_speculative_tokens" not in spec_cfg:
                spec_cfg["num_speculative_tokens"] = 7
                report.applied_defaults["speculative_config.num_speculative_tokens"] = 7
            if "kv_cache_dtype" not in spec_cfg:
                spec_cfg["kv_cache_dtype"] = "auto"
                report.applied_defaults["speculative_config.kv_cache_dtype"] = "auto"
            if "attention_backend" not in spec_cfg:
                spec_cfg["attention_backend"] = "FLASH_ATTN_V100"
                report.applied_defaults["speculative_config.attention_backend"] = (
                    "FLASH_ATTN_V100"
                )
            if "draft_sample_method" not in spec_cfg:
                spec_cfg["draft_sample_method"] = "probabilistic"
                report.applied_defaults["speculative_config.draft_sample_method"] = (
                    "probabilistic"
                )
            if "enforce_eager" not in spec_cfg:
                spec_cfg["enforce_eager"] = False
                report.applied_defaults["speculative_config.enforce_eager"] = False
        elif spec_method == "mtp":
            if "num_speculative_tokens" not in spec_cfg:
                default_k = (
                    4
                    if _is_qwen4_moe_spec
                    else (5 if family == "qwen38_flash_next" else 4)
                )
                spec_cfg["num_speculative_tokens"] = default_k
                report.applied_defaults["speculative_config.num_speculative_tokens"] = (
                    default_k
                )
            if "draft_sample_method" not in spec_cfg:
                spec_cfg["draft_sample_method"] = "greedy"
                report.applied_defaults["speculative_config.draft_sample_method"] = (
                    "greedy"
                )
            if "attention_backend" not in spec_cfg:
                spec_cfg["attention_backend"] = "FLASH_ATTN_V100"
                report.applied_defaults["speculative_config.attention_backend"] = (
                    "FLASH_ATTN_V100"
                )

    # 3. Family-specific release-verified optimal defaults.
    if family == "qwen38_27b":
        if _can_set(
            "kv_cache_dtype", getattr(engine_args, "kv_cache_dtype", "auto"), "auto"
        ):
            _apply("kv_cache_dtype", "int8_per_token_head")

        if _can_set(
            "enable_prefix_caching",
            getattr(engine_args, "enable_prefix_caching", None),
            None,
        ):
            _apply("enable_prefix_caching", True)

        if getattr(engine_args, "enable_prefix_caching", False) and _can_set(
            "mamba_cache_mode",
            getattr(engine_args, "mamba_cache_mode", CacheConfig.mamba_cache_mode),
            CacheConfig.mamba_cache_mode,
        ):
            _apply("mamba_cache_mode", "align")

        if (
            getattr(engine_args, "enable_prefix_caching", False)
            and getattr(engine_args, "mamba_cache_mode", None) == "align"
            and _can_set(
                "partial_prefix_cache",
                getattr(
                    engine_args,
                    "partial_prefix_cache",
                    CacheConfig.partial_prefix_cache,
                ),
                CacheConfig.partial_prefix_cache,
            )
        ):
            _apply("partial_prefix_cache", True)

        if (
            getattr(engine_args, "block_size", None) is None
            and getattr(engine_args, "mamba_block_size", None) is None
            and "block_size" not in explicit_flags
            and "mamba_block_size" not in explicit_flags
            and getattr(engine_args, "mamba_cache_mode", None) == "align"
        ):
            # Compact Qwen4-35B-A3B on 16 GiB cards with DFlash2 needs finer
            # 1024-token blocks so KV pools stay deep enough for C=8 without
            # starving concurrent requests.
            _text_bs = getattr(model_config, "hf_text_config", None)
            _hid_bs = int(getattr(_text_bs, "hidden_size", 0) or 0)
            _spec_bs = getattr(engine_args, "speculative_config", None)
            _is_df_bs = isinstance(_spec_bs, dict) and _spec_bs.get("method") in (
                "dflash",
                "dflash2",
            )
            _target_bs = (
                1024
                if (vram_tier in ("16gb", "32gb") and 0 < _hid_bs <= 2048)
                else _DEFAULT_BLOCK_SIZE
            )
            _apply("block_size", _target_bs)
            _apply("mamba_block_size", _target_bs)
            engine_args._auto_hybrid_mamba_block_size = True

        target_batched = 2048 if vram_tier == "16gb" else 4096
        if getattr(
            engine_args, "enable_chunked_prefill", None
        ) is not False and _can_set(
            "max_num_batched_tokens",
            getattr(engine_args, "max_num_batched_tokens", None),
            None,
        ):
            _apply("max_num_batched_tokens", target_batched)

        if _can_set("max_num_seqs", getattr(engine_args, "max_num_seqs", None), None):
            target_seqs = (
                (4 if vram_tier == "16gb" else 8)
                if is_server
                else (8 if vram_tier == "16gb" else 16)
            )
            _apply("max_num_seqs", target_seqs)

        if (
            is_server
            and not getattr(
                getattr(engine_args, "reasoning_config", None), "reasoning_parser", ""
            )
            and _can_set(
                "reasoning_parser", getattr(engine_args, "reasoning_parser", ""), ""
            )
        ):
            _apply("reasoning_parser", "qwen3")

        # Leave headroom for DFlash2 draft model + CUDA graph pools when default util.
        if isinstance(spec_cfg, dict) and spec_cfg.get("method") in (
            "dflash",
            "dflash2",
        ):
            raw_util = CacheConfig.gpu_memory_utilization
            default_util = getattr(raw_util, "default", raw_util)
            if _can_set(
                "gpu_memory_utilization",
                getattr(engine_args, "gpu_memory_utilization", default_util),
                default_util,
            ):
                _apply("gpu_memory_utilization", 0.80 if vram_tier == "16gb" else 0.85)
        if vram_tier == "16gb":
            report.degradations.append(
                "vram_16gb: scaled max_num_batched_tokens=2048, max_num_seqs=4"
            )

    elif family == "qwen38_flash_next":
        # Qwen3.8-Flash-Next (Qwen4Exp): host-authoritative QSA KV + sharded HC
        # + spawn worker + tiered host-RAM/VRAM sizing, all zero-env-var!
        _set_env_default("VLLM_WORKER_MULTIPROC_METHOD", "spawn", report)

        if _can_set(
            "kv_cache_dtype", getattr(engine_args, "kv_cache_dtype", "auto"), "auto"
        ):
            _apply("kv_cache_dtype", "float16")

        if _can_set(
            "mamba_ssm_cache_dtype",
            getattr(engine_args, "mamba_ssm_cache_dtype", "auto"),
            "auto",
        ):
            _apply("mamba_ssm_cache_dtype", "float32")

        if _can_set(
            "enable_prefix_caching",
            getattr(engine_args, "enable_prefix_caching", None),
            None,
        ):
            _apply("enable_prefix_caching", True)

        if getattr(engine_args, "enable_prefix_caching", False) and _can_set(
            "mamba_cache_mode",
            getattr(engine_args, "mamba_cache_mode", CacheConfig.mamba_cache_mode),
            CacheConfig.mamba_cache_mode,
        ):
            _apply("mamba_cache_mode", "align")

        if (
            getattr(engine_args, "enable_prefix_caching", False)
            and getattr(engine_args, "mamba_cache_mode", None) == "align"
            and _can_set(
                "partial_prefix_cache",
                getattr(
                    engine_args,
                    "partial_prefix_cache",
                    CacheConfig.partial_prefix_cache,
                ),
                CacheConfig.partial_prefix_cache,
            )
        ):
            _apply("partial_prefix_cache", True)

        if (
            getattr(engine_args, "block_size", None) is None
            and getattr(engine_args, "mamba_block_size", None) is None
            and "block_size" not in explicit_flags
            and "mamba_block_size" not in explicit_flags
            and getattr(engine_args, "mamba_cache_mode", None) == "align"
        ):
            # Compact Qwen4-35B-A3B on 16 GiB cards with DFlash2 needs finer
            # 1024-token blocks so KV pools stay deep enough for C=8 without
            # starving concurrent requests.
            _text_bs = getattr(model_config, "hf_text_config", None)
            _hid_bs = int(getattr(_text_bs, "hidden_size", 0) or 0)
            _spec_bs = getattr(engine_args, "speculative_config", None)
            _is_df_bs = isinstance(_spec_bs, dict) and _spec_bs.get("method") in (
                "dflash",
                "dflash2",
            )
            _target_bs = (
                1024
                if (vram_tier in ("16gb", "32gb") and 0 < _hid_bs <= 2048)
                else _DEFAULT_BLOCK_SIZE
            )
            _apply("block_size", _target_bs)
            _apply("mamba_block_size", _target_bs)
            engine_args._auto_hybrid_mamba_block_size = True

        text = getattr(model_config, "hf_text_config", None)
        hidden_size = int(getattr(text, "hidden_size", 0) or 0)
        hc_count = int(getattr(text, "hc_count", 0) or 0)
        hc_lowrank = int(getattr(text, "hc_lowrank", 0) or 0)
        is_sharded_hc_shape = (hc_count, hidden_size, hc_lowrank) in (
            (4, 2560, 320),
            (4, 2048, 256),
        )
        # Qwen4-35B-A3B (hidden_size <= 2048) has ~24.5 GiB total GPU weights
        # (~6.37 GiB/rank on TP4), so both 16 GiB and 32 GiB V100 cards have
        # abundant HBM2 VRAM for device QSA KV without host-KV PCIe overhead
        # or DCP2 allgather latency; host RAM stays dedicated to FP8 PLE.
        is_compact_qwen4_32gb = (
            vram_tier in ("16gb", "32gb") and 0 < hidden_size <= 2048
        )

        if (
            tp == 4
            and not is_compact_qwen4_32gb
            and _can_set(
                "decode_context_parallel_size",
                getattr(engine_args, "decode_context_parallel_size", 1),
                1,
            )
        ):
            _apply("decode_context_parallel_size", 2)

        is_compact_qwen4_tp4_nvlink = (
            is_compact_qwen4_32gb and hw.interconnect == "nvlink" and tp >= 4
        )
        target_batched = (
            8192
            if is_compact_qwen4_tp4_nvlink
            else (2048 if vram_tier == "16gb" else 8192)
        )
        if getattr(
            engine_args, "enable_chunked_prefill", None
        ) is not False and _can_set(
            "max_num_batched_tokens",
            getattr(engine_args, "max_num_batched_tokens", None),
            None,
        ):
            _apply("max_num_batched_tokens", target_batched)

        if _can_set("max_num_seqs", getattr(engine_args, "max_num_seqs", None), None):
            if is_compact_qwen4_tp4_nvlink:
                target_seqs = 8 if is_server else 16
            else:
                target_seqs = (
                    (4 if vram_tier == "16gb" else 8)
                    if is_server
                    else (8 if vram_tier == "16gb" else 16)
                )
            _apply("max_num_seqs", target_seqs)

        if (
            is_server
            and not getattr(
                getattr(engine_args, "reasoning_config", None), "reasoning_parser", ""
            )
            and _can_set(
                "reasoning_parser", getattr(engine_args, "reasoning_parser", ""), ""
            )
        ):
            _apply("reasoning_parser", "qwen3")

        # Tiered QSA Host KV budgets based on real physical RAM (never swap) + VRAM.
        if not is_compact_qwen4_32gb and tp >= 2:
            _apply_kc("qsa_host_kv", True, False)
            _apply_kc("qsa_host_kv_dtype", "int8_per_token_head", "fp8_e4m3")
            _apply_kc("qsa_host_kv_draft_dtype", "int8_per_token_head", "float16")
            _apply_kc("qsa_host_kv_hot_dtype", "int8_per_token_head", "auto")
            _apply_kc("qsa_host_kv_trim_warmup_cache", True, None)
        is_qwen4_moe = _is_qwen4_moe_spec
        spec_cfg_cur = getattr(engine_args, "speculative_config", None)
        is_dflash_spec = isinstance(spec_cfg_cur, dict) and spec_cfg_cur.get(
            "method"
        ) in (
            "dflash",
            "dflash2",
        )
        if is_compact_qwen4_32gb and (
            "max_model_len" not in explicit_flags
            and getattr(engine_args, "max_model_len", None) is None
        ):
            # Qwen4-35B-A3B config.json declares max_position_embeddings=1048576 (1M).
            # On 4x16 GiB V100, total KV pool is ~245K-314K tokens, so an unbounded
            # 1M default fails KV admission unless capped automatically. On 4x32 GiB
            # with DFlash2, cap default to 256K to avoid 1M draft RoPE table bloat.
            _default_mml: int | None = None
            if vram_tier == "16gb":
                _default_mml = (
                    262144
                    if getattr(engine_args, "language_model_only", False)
                    else 131072
                )
            elif vram_tier == "32gb" and is_dflash_spec:
                _default_mml = 262144
            if (
                _default_mml is not None
                and int(getattr(model_config, "max_model_len", 0) or 0) > _default_mml
            ):
                _apply("max_model_len", _default_mml)
                with contextlib.suppress(AttributeError):
                    model_config.max_model_len = _default_mml
                if vram_tier == "16gb":
                    report.degradations.append(
                        f"vram_16gb: bounded default max_model_len={_default_mml} "
                        "to fit 16 GiB KV pool (override via --max-model-len)"
                    )

        if is_compact_qwen4_32gb and is_dflash_spec and isinstance(spec_cfg_cur, dict):
            # Verified lossless + VRAM-safe defaults for Qwen4-35B-A3B + DFlash2
            # on 4x16 GiB V100: sharded selector codebook saves ~191 MiB/GPU while
            # qpn8_rerank preserves exact FP32 candidate rerank (+0.45 AL).
            if vram_tier in ("16gb", "32gb"):
                raw_util = CacheConfig.gpu_memory_utilization
                default_util = getattr(raw_util, "default", raw_util)
                if _can_set(
                    "gpu_memory_utilization",
                    getattr(engine_args, "gpu_memory_utilization", default_util),
                    default_util,
                ):
                    _apply("gpu_memory_utilization", 0.88)
            if (
                "kv_cache_dtype" not in spec_cfg_cur
                or spec_cfg_cur.get("kv_cache_dtype") == "auto"
            ):
                spec_cfg_cur["kv_cache_dtype"] = "float16"
                report.applied_defaults["speculative_config.kv_cache_dtype"] = "float16"
            dflash2_opts = spec_cfg_cur.get("sm70_dflash2")
            if dflash2_opts is None:
                dflash2_opts = {}
                spec_cfg_cur["sm70_dflash2"] = dflash2_opts
            if isinstance(dflash2_opts, dict):
                _use_sharded_ctx_fc = vram_tier in ("16gb", "32gb")
                _use_sharded_codebook = vram_tier in ("16gb", "32gb")
                for k, v in (
                    ("qpn8_rerank", False),
                    ("sharded_context_fc", _use_sharded_ctx_fc),
                    ("sharded_selector_codebook", _use_sharded_codebook),
                ):
                    if k not in dflash2_opts:
                        dflash2_opts[k] = v
                        report.applied_defaults[
                            f"speculative_config.sm70_dflash2.{k}"
                        ] = v
            _apply_kc("qsa_dense_short_context", True, False)
        if vram_tier == "32gb" and tp in (2, 4) and not is_dflash_spec:
            # Draft-only trim. Never auto-apply a hot table smaller than the
            # model vocab: Qwen4 BPE is 248320, and 147456 plus greedy
            # local-argmax corrupted native MTP (#1741). Explicit
            # kernel_config.sm70_draft_hot_vocab still opts in.
            vocab = _model_vocab_size(model_config)
            if is_qwen4_moe:
                hot, ids = 147456, "qwen4_bpe_special"
                if vocab > 0 and hot >= vocab:
                    _apply_kc("sm70_draft_hot_vocab", hot, 0)
                    _apply_kc("sm70_draft_hot_vocab_ids", ids, "")
            else:
                hot = 65536
                if vocab <= 0 or hot >= vocab:
                    _apply_kc("sm70_draft_hot_vocab", hot, 0)

        if tp == 4 and hw.interconnect == "nvlink" and is_sharded_hc_shape:
            if hw.tp4_nvlink_hc_qualified is False:
                _apply_kc("hc_weight_storage", "replicated", None)
                if "kernel_config.hc_weight_storage" in report.applied_defaults:
                    report.degradations.append(
                        "nvlink_non_ring_tp4: selected replicated HC storage "
                        "(requires >=2 direct NVLink peers per rank)"
                    )
            else:
                _apply_kc("hc_weight_storage", "sharded", None)
                if (
                    kc is not None
                    and "kernel_config.hc_weight_storage" in report.applied_defaults
                ):
                    kc.hc_weight_storage_auto = True
        elif hw.interconnect in ("pcie_p2p", "pcie_no_p2p") or not is_sharded_hc_shape:
            _apply_kc("hc_weight_storage", "replicated", None)

        # Unknown host RAM conservatively maps to medium rather than high to avoid
        # unexpectedly allocating ~2 GiB GPU hot cache + giant pinned host pools.
        if not is_compact_qwen4_32gb and tp >= 2:
            if vram_tier == "32gb" and host_ram_tier == "high":
                # 262K hot tokens covers c=8 @ 64K (8 * 32K = 256K local under DCP=2)
                # without PCIe miss thrashing, and 64K draft hot tokens (+48 MiB)
                # eliminates 4-way set-associative conflicts at c=8 (8 * 2048 top-k).
                _apply_kc("qsa_host_kv_hot_tokens", 262144, 8192)
                _apply_kc("qsa_host_kv_draft_hot_tokens", 65536, None)
                _apply_kc("qsa_host_kv_prefill_stage_tokens", 262144, 0)
                _apply_kc("qsa_host_kv_state_blocks", 176, 0)
                _apply_kc("qsa_host_kv_history_blocks", 768, 0)
            elif vram_tier == "32gb" and host_ram_tier in ("medium", "unknown"):
                _apply_kc("qsa_host_kv_hot_tokens", 65536, 8192)
                _apply_kc("qsa_host_kv_draft_hot_tokens", 16384, None)
                _apply_kc("qsa_host_kv_prefill_stage_tokens", 131072, 0)
                _apply_kc("qsa_host_kv_state_blocks", 88, 0)
                _apply_kc("qsa_host_kv_history_blocks", 384, 0)
                report.degradations.append(
                    f"host_ram_{host_ram_tier} ({hw.host_memory.usable_gib:.0f} GiB "
                    "usable): scaled QSA host KV pool to medium tier"
                )
            else:
                # 16 GB VRAM or compact physical host RAM (<44 GiB usable): stay safe.
                _apply_kc(
                    "qsa_host_kv_hot_tokens",
                    16384 if vram_tier == "32gb" else 8192,
                    8192,
                )
                _apply_kc(
                    "qsa_host_kv_draft_hot_tokens",
                    8192 if vram_tier == "32gb" else 4096,
                    None,
                )
                _apply_kc(
                    "qsa_host_kv_prefill_stage_tokens",
                    32768 if vram_tier == "32gb" else 16384,
                    0,
                )
                _apply_kc(
                    "qsa_host_kv_state_blocks", 44 if vram_tier == "32gb" else 29, 0
                )
                _apply_kc(
                    "qsa_host_kv_history_blocks", 192 if vram_tier == "32gb" else 128, 0
                )
                if vram_tier == "16gb":
                    _apply_kc("qsa_host_indexer_history", True, False)
                report.degradations.append(
                    f"compact_tier (vram={vram_tier}, "
                    f"host_ram={hw.host_memory.usable_gib:.0f} GiB): "
                    "applied conservative QSA host KV pool"
                )

    elif family == "inkling2":
        # Inkling 2 Mini (Loop architecture + DSpark7): uses custom rel_attention
        # with float16 KV, bounded 2048-token prefill budget (fits comfortably in
        # 32 GiB at ~30.4 GiB peak with 942K KV), and native inkling parsers.
        if _can_set(
            "kv_cache_dtype", getattr(engine_args, "kv_cache_dtype", "auto"), "auto"
        ):
            _apply("kv_cache_dtype", "float16")

        if _can_set(
            "enable_prefix_caching",
            getattr(engine_args, "enable_prefix_caching", None),
            None,
        ):
            _apply("enable_prefix_caching", True)

        target_batched = 1024 if vram_tier == "16gb" else 2048
        if getattr(
            engine_args, "enable_chunked_prefill", None
        ) is not False and _can_set(
            "max_num_batched_tokens",
            getattr(engine_args, "max_num_batched_tokens", None),
            None,
        ):
            _apply("max_num_batched_tokens", target_batched)

        target_seqs = 4 if vram_tier == "16gb" else 8
        if _can_set("max_num_seqs", getattr(engine_args, "max_num_seqs", None), None):
            _apply("max_num_seqs", target_seqs)

        if (
            is_server
            and not getattr(
                getattr(engine_args, "reasoning_config", None), "reasoning_parser", ""
            )
            and _can_set(
                "reasoning_parser", getattr(engine_args, "reasoning_parser", ""), ""
            )
        ):
            _apply("reasoning_parser", "inkling")

        if vram_tier == "16gb":
            report.degradations.append(
                "vram_16gb: bounded Inkling2 max_num_batched_tokens=1024 "
                "and max_num_seqs=4"
            )

    else:
        # Generic SM70 / other hybrid models: safe conservative tuning.
        target_batched = 2048 if vram_tier == "16gb" else 4096
        target_seqs = 16 if vram_tier == "16gb" else 64
        if getattr(
            engine_args, "enable_chunked_prefill", None
        ) is not False and _can_set(
            "max_num_batched_tokens",
            getattr(engine_args, "max_num_batched_tokens", None),
            None,
        ):
            _apply("max_num_batched_tokens", target_batched)
        if _can_set("max_num_seqs", getattr(engine_args, "max_num_seqs", None), None):
            _apply("max_num_seqs", target_seqs)
        if vram_tier == "16gb":
            report.degradations.append(
                "vram_16gb: bounded max_num_batched_tokens=2048 and max_num_seqs=16"
            )

    # 4. Concurrent decode-priority prefill pacing (split_mtp_phase_pure):
    # Ensure pure phase separation is enabled for PP1 chunked serving on SM70
    # unless user explicitly opted out or enabled mixed latency mode.
    if (
        getattr(engine_args, "pipeline_parallel_size", 1) == 1
        and getattr(engine_args, "mixed_prefill_step_latency_ms", 0) == 0
        and _can_set(
            "split_mtp_phase_pure",
            getattr(engine_args, "split_mtp_phase_pure", None),
            None,
        )
    ):
        _apply("split_mtp_phase_pure", True)

    if report.applied_defaults or report.applied_env_defaults:
        summary_parts = [f"{k}={v}" for k, v in report.applied_defaults.items()] + [
            f"env:{k}={v}" for k, v in report.applied_env_defaults.items()
        ]
        logger.info_once(
            "SM70 auto-profile [%s | %s | ram=%s | %s]: applied %d defaults (%s)",
            report.family,
            report.vram_tier,
            report.host_ram_tier,
            report.interconnect,
            len(summary_parts),
            ", ".join(summary_parts[:10]) + (" ..." if len(summary_parts) > 10 else ""),
        )
        for deg in report.degradations:
            logger.info_once("SM70 compatibility adjustment: %s", deg)

    return report
