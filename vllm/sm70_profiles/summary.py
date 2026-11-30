# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concise startup summary & acceleration path health formatter for 1Cat-vLLM."""

from __future__ import annotations

from typing import Any

from vllm.sm70_profiles.hardware import HardwareSnapshot, probe_hardware


def summarize_acceleration_health(
    acceleration_report: dict[str, Any] | None,
) -> dict[str, Any]:
    """Summarize SM70 acceleration paths into green/yellow/red badges."""
    report = acceleration_report or {}
    paths = report.get("paths") or {}
    expected = list(report.get("expected_acceleration") or [])
    items: list[dict[str, Any]] = []
    ok_count = 0
    warn_count = 0

    for name, row in paths.items():
        if not isinstance(row, dict):
            continue
        reason = row.get("reason")
        if reason == "not_applicable":
            continue
        if (
            name == "profile_hardware"
            and not report.get("profile")
            and not row.get("enabled")
        ):
            continue
        enabled = bool(row.get("enabled", False))
        is_expected = name in expected
        if enabled:
            status = "ok"
            ok_count += 1
        elif is_expected:
            status = "degraded"
            warn_count += 1
        else:
            status = "inactive"
        items.append(
            {
                "name": name,
                "enabled": enabled,
                "expected": is_expected,
                "status": status,
                "reason": reason,
            }
        )

    overall = "ok" if warn_count == 0 else "degraded"
    return {
        "overall": overall,
        "profile": report.get("profile"),
        "sm70": bool(report.get("sm70", False)),
        "enabled_count": ok_count,
        "degraded_count": warn_count,
        "total_paths": len(items),
        "expected_failures": list(report.get("expected_failures") or []),
        "items": items,
    }


def format_sm70_ready_banner(
    vllm_config: Any,
    *,
    host: str | None = None,
    port: int | None = None,
    studio_url: str | None = None,
    studio_status: str = "not_started",
    hardware: HardwareSnapshot | None = None,
) -> str:
    """Format a compact (~12-line) 1Cat-vLLM ready banner with acceleration health."""
    hw = hardware if hardware is not None else probe_hardware(include_native_ops=False)
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    par_cfg = getattr(vllm_config, "parallel_config", None)
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    auto_rep = getattr(vllm_config, "sm70_auto_profile_report", None) or {}
    adm_rep = getattr(vllm_config, "sm70_admission_report", None) or {}
    acc_rep = getattr(vllm_config, "sm70_acceleration_report", None) or {}
    health = summarize_acceleration_health(acc_rep)

    model_name = getattr(model_cfg, "served_model_name", None) or getattr(
        model_cfg, "model", "unknown"
    )
    dtype = getattr(model_cfg, "dtype", "auto")
    quant = getattr(model_cfg, "quantization", None) or "unquantized"
    max_len = getattr(model_cfg, "max_model_len", "?")
    tp = getattr(par_cfg, "tensor_parallel_size", 1)
    pp = getattr(par_cfg, "pipeline_parallel_size", 1)
    dcp = getattr(par_cfg, "decode_context_parallel_size", 1)
    kv_dtype = getattr(cache_cfg, "cache_dtype", "auto")
    prefix_on = getattr(cache_cfg, "enable_prefix_caching", False)
    phase_pure = getattr(sched_cfg, "split_mtp_phase_pure", False)

    if spec_cfg is not None:
        spec_str = (
            f"{getattr(spec_cfg, 'method', 'spec')}(k="
            f"{getattr(spec_cfg, 'num_speculative_tokens', '?')})"
        )
    else:
        spec_str = "off"

    gpu_desc = "none"
    if hw.gpus:
        gpu_desc = (
            f"{len(hw.gpus)}x {hw.gpus[0].name} "
            f"({hw.min_gpu_vram_gib:.0f} GiB, {hw.interconnect})"
        )
    ram_desc = (
        f"Host RAM {hw.host_memory.available_gib:.1f}/{hw.host_memory.total_gib:.1f} GiB"
        if hw.host_memory.total_gib > 0
        else "Host RAM n/a"
    )

    auto_family = auto_rep.get("family", "manual")
    auto_cnt = len(auto_rep.get("applied_defaults") or {}) + len(
        auto_rep.get("applied_env_defaults") or {}
    )
    degradations = auto_rep.get("degradations") or []

    enabled_names = [it["name"] for it in health["items"] if it["enabled"]]
    degraded_names = [
        f"{it['name']}({it['reason']})"
        for it in health["items"]
        if it["status"] == "degraded"
    ]
    if health["total_paths"] > 0:
        if degraded_names:
            acc_line = (
                f"WARN ({health['enabled_count']} active, "
                f"{len(degraded_names)} degraded: {', '.join(degraded_names[:4])})"
            )
        else:
            acc_line = (
                f"OK ({health['enabled_count']}/{health['total_paths']} paths active: "
                f"{', '.join(enabled_names[:6])}"
                f"{'...' if len(enabled_names) > 6 else ''})"
            )
    else:
        acc_line = "ready"

    display_host = "127.0.0.1" if not host or host in ("0.0.0.0", "::") else host
    display_port = port or 8000
    base_url = f"http://{display_host}:{display_port}"

    lines = [
        "================ 1Cat-vLLM SM70 Ready ================",
        f"  Model      : {model_name} ({quant}, {dtype}, max_len={max_len})",
        f"  Hardware   : {gpu_desc} | {ram_desc}",
        f"  Parallel   : TP={tp} PP={pp} DCP={dcp} | Spec={spec_str}",
        (
            f"  KV & Sched : kv={kv_dtype}, prefix_cache={prefix_on}, "
            f"decode_priority_phase={phase_pure}"
        ),
        (
            f"  AutoProfile: {auto_family} ({auto_cnt} defaults applied, "
            f"admission={adm_rep.get('status', 'ok')})"
        ),
    ]
    if degradations:
        lines.append(f"  CompatMode : {'; '.join(degradations[:2])}")
    lines.append(f"  AccelCheck : {acc_line}")
    lines.append(f"  OpenAI API : {base_url}/v1")
    lines.append(f"  Status API : {base_url}/v1/1cat/status")
    if studio_url:
        lines.append(
            f"  1Cat Studio: {studio_url}  (auto-attached, or open {base_url}/ui)"
        )
    elif studio_status == "managed_by_studio":
        lines.append("  1Cat Studio: managed parent instance")
    elif studio_status == "not_installed":
        lines.append(
            "  1Cat Studio: not detected (install onecat-studio or set ONECAT_STUDIO_PATH)"
        )
    lines.append("======================================================")
    return "\n".join(lines)
