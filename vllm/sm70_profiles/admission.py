# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preflight hardware & memory admission gate for SM70 (Tesla V100).

Runs before model weights are loaded so impossible configurations (too few
GPUs, foreign processes hogging VRAM, insufficient per-rank VRAM, or host
physical RAM / cgroup exhaustion — strictly excluding swap) fail fast in
<1 second with clear, actionable fix instructions instead of crashing minutes
into startup.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vllm.logger import init_logger
from vllm.sm70_profiles.hardware import (
    HardwareSnapshot,
    probe_hardware,
)

logger = init_logger(__name__)

_GIB = 1024**3
_MIB = 1024**2

# Tensor name substrings that reside on host/disk (PLE / CPU-offloaded tables)
# and should not be counted toward per-rank GPU resident weight VRAM.
_CPU_RESIDENT_WEIGHT_MARKERS = (
    "per_layer_embedding",
    "per_layer_model_projection",
    "embed_tokens_per_layer",
    "ple_table",
    "ngram_embedding",
)


@dataclass
class AdmissionIssue:
    severity: str  # "reject" | "warn" | "info"
    code: str
    message: str
    suggestion: str = ""


@dataclass
class SM70AdmissionReport:
    status: str = "admit"  # "admit" | "warn" | "reject" | "skipped"
    mode: str = "enforce"
    estimated_weight_vram_per_rank_gib: float = 0.0
    estimated_draft_vram_per_rank_gib: float = 0.0
    estimated_total_vram_per_rank_gib: float = 0.0
    min_gpu_free_vram_gib: float = 0.0
    min_gpu_total_vram_gib: float = 0.0
    estimated_host_ram_gib: float = 0.0
    host_available_ram_gib: float = 0.0
    host_usable_ram_gib: float = 0.0
    swap_excluded_gib: float = 0.0
    interconnect: str = "unknown"
    issues: list[AdmissionIssue] = field(default_factory=list)
    missing_native_ops: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_dir_weight_bytes(
    model_path: str | None,
    *,
    exclude_cpu_ple: bool = False,
) -> tuple[int, int]:
    """Return (gpu_weight_bytes, cpu_or_disk_weight_bytes) for a local model dir.

    Returns ``(0, 0)`` if the path is not a local directory (e.g. remote HF repo
    id not yet downloaded).
    """
    if not model_path:
        return 0, 0
    root = Path(model_path)
    if root.is_file():
        try:
            return root.stat().st_size, 0
        except OSError:
            return 0, 0
    if not root.is_dir():
        return 0, 0

    # Fast exact inspection via safetensors index if present.
    index_file = root / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            data = json.loads(index_file.read_text(encoding="utf-8"))
            meta = data.get("metadata") or {}
            total_size = int(meta.get("total_size") or 0)
            weight_map = data.get("weight_map") or {}
            if exclude_cpu_ple and weight_map:
                cpu_shards: set[str] = set()
                gpu_shards: set[str] = set()
                for tensor_name, shard in weight_map.items():
                    low = tensor_name.lower()
                    if any(m in low for m in _CPU_RESIDENT_WEIGHT_MARKERS):
                        cpu_shards.add(shard)
                    else:
                        gpu_shards.add(shard)
                # Shards containing exclusively CPU PLE weights are excluded
                # from GPU resident VRAM; mixed shards count conservatively.
                pure_cpu_shards = cpu_shards - gpu_shards
                gpu_bytes = 0
                cpu_bytes = 0
                for shard_name in set(weight_map.values()):
                    p = root / shard_name
                    try:
                        sz = p.stat().st_size
                    except OSError:
                        continue
                    if shard_name in pure_cpu_shards:
                        cpu_bytes += sz
                    else:
                        gpu_bytes += sz
                if gpu_bytes > 0 or cpu_bytes > 0:
                    return gpu_bytes, cpu_bytes
            if total_size > 0:
                return total_size, 0
        except (OSError, ValueError, TypeError):
            pass

    total = 0
    for pattern in ("*.safetensors", "*.bin", "*.gguf"):
        for fp in root.glob(pattern):
            try:
                total += fp.stat().st_size
            except OSError:
                continue
        if total > 0:
            break
    return total, 0


def _collect_process_ancestry_pids() -> set[int]:
    """Return PIDs belonging to current process (and parent) to ignore self."""
    pids = {os.getpid(), os.getppid()}
    return pids


def _estimate_qsa_host_kv_bytes(
    model_config: Any,
    engine_args: Any,
    tp: int,
) -> int:
    kc = getattr(engine_args, "kernel_config", None)
    if kc is None or not getattr(kc, "qsa_host_kv", False):
        return 0
    text = getattr(model_config, "hf_text_config", None)
    layer_types = getattr(text, "layer_types", None) or []
    n_full_layers = sum(1 for lt in layer_types if lt == "full_attention")
    if n_full_layers == 0:
        n_full_layers = max(1, int(getattr(text, "num_hidden_layers", 1) or 1) // 4)
    head_dim = int(getattr(text, "head_dim", 256) or 256)
    n_kv_heads = int(getattr(text, "num_key_value_heads", 2) or 2)
    dtype_str = str(getattr(kc, "qsa_host_kv_dtype", "int8_per_token_head"))
    elem_bytes = 2.0 if dtype_str == "float16" else 1.05

    block_size = int(getattr(engine_args, "block_size", 2048) or 2048)
    history_blocks = int(getattr(kc, "qsa_host_kv_history_blocks", 0) or 0)
    if history_blocks > 0:
        total_tokens = history_blocks * block_size
    else:
        max_len = int(getattr(model_config, "max_model_len", 32768) or 32768)
        max_seqs = int(getattr(engine_args, "max_num_seqs", 4) or 4)
        total_tokens = min(max_len * max_seqs, 1024 * 1024)

    # K + V per full-attention layer across unique KV heads (replicas share SHM
    # only when decode_context_parallel_size == 1; DCP>1 allocates per-rank pools).
    dcp = max(1, int(getattr(engine_args, "decode_context_parallel_size", 1) or 1))
    share_replicas = bool(getattr(kc, "qsa_host_kv_share_replicas", True)) and dcp == 1
    bytes_per_token_all_layers = 2 * n_full_layers * n_kv_heads * head_dim * elem_bytes
    if not share_replicas:
        replica_mult = max(1, tp // max(1, n_kv_heads))
        bytes_per_token_all_layers *= replica_mult
    return int(total_tokens * bytes_per_token_all_layers)


def format_admission_message(report: SM70AdmissionReport) -> str:
    lines = [
        "================ 1Cat-vLLM SM70 Preflight Admission ================",
        (
            f"Status: {report.status.upper()} (mode={report.mode}, "
            f"interconnect={report.interconnect})"
        ),
        (
            f"GPU VRAM / rank: est={report.estimated_total_vram_per_rank_gib:.1f} GiB "
            f"(weights={report.estimated_weight_vram_per_rank_gib:.1f} + "
            f"draft={report.estimated_draft_vram_per_rank_gib:.1f} + runtime) "
            f"vs free={report.min_gpu_free_vram_gib:.1f} / "
            f"total={report.min_gpu_total_vram_gib:.1f} GiB"
        ),
        (
            f"Host Physical RAM (swap excluded: {report.swap_excluded_gib:.1f} GiB): "
            f"est={report.estimated_host_ram_gib:.1f} GiB vs "
            f"avail={report.host_available_ram_gib:.1f} GiB "
            f"(usable after OS reserve={report.host_usable_ram_gib:.1f} GiB)"
        ),
    ]
    for issue in report.issues:
        prefix = f"[{issue.severity.upper()}:{issue.code}]"
        lines.append(f"  {prefix} {issue.message}")
        if issue.suggestion:
            lines.append(f"    -> Suggestion: {issue.suggestion}")
    lines.append("====================================================================")
    return "\n".join(lines)


def run_sm70_preflight_admission(
    engine_args: Any,
    model_config: Any,
    *,
    hardware: HardwareSnapshot | None = None,
    mode: str | None = None,
    self_pids: set[int] | None = None,
) -> SM70AdmissionReport:
    """Validate hardware, VRAM, foreign GPU processes, and physical RAM.

    Raises ``RuntimeError`` when ``status == "reject"`` and ``mode == "enforce"``.
    """
    from vllm import envs

    resolved_mode = (mode or envs.VLLM_SM70_ADMISSION_MODE or "enforce").strip().lower()
    report = SM70AdmissionReport(mode=resolved_mode)

    if resolved_mode == "off":
        report.status = "skipped"
        return report

    hw = hardware if hardware is not None else probe_hardware(include_native_ops=True)
    if not hw.is_sm70 or hw.gpu_count == 0:
        report.status = "skipped"
        return report

    report.interconnect = hw.interconnect
    report.min_gpu_free_vram_gib = round(hw.min_gpu_free_vram_gib, 2)
    report.min_gpu_total_vram_gib = round(hw.min_gpu_vram_gib, 2)
    report.host_available_ram_gib = round(hw.host_memory.available_gib, 2)
    report.host_usable_ram_gib = round(hw.host_memory.usable_gib, 2)
    report.swap_excluded_gib = round(hw.host_memory.swap_total_bytes / _GIB, 2)

    tp = max(1, int(getattr(engine_args, "tensor_parallel_size", 1) or 1))
    pp = max(1, int(getattr(engine_args, "pipeline_parallel_size", 1) or 1))
    dp_local_raw = getattr(engine_args, "data_parallel_size_local", None)
    if dp_local_raw is None:
        dp_total = max(1, int(getattr(engine_args, "data_parallel_size", 1) or 1))
        dp_external = bool(getattr(engine_args, "data_parallel_external_lb", False))
        dp_local = 1 if dp_external else dp_total
    else:
        dp_local = max(1, int(dp_local_raw or 1))
    requested_gpus = tp * pp * dp_local

    # 1. GPU count check.
    if requested_gpus > hw.gpu_count:
        report.issues.append(
            AdmissionIssue(
                severity="reject",
                code="insufficient_gpus",
                message=(
                    f"Requested {requested_gpus} GPUs "
                    f"(TP={tp}, PP={pp}, DP_local={dp_local}), "
                    f"but only {hw.gpu_count} visible SM70 GPU(s) were detected."
                ),
                suggestion=(
                    f"Set --tensor-parallel-size {hw.gpu_count} or expose more GPUs "
                    "via CUDA_VISIBLE_DEVICES."
                ),
            )
        )

    # 2. Estimate per-rank VRAM needed (weights + draft + runtime floor).
    kc = getattr(engine_args, "kernel_config", None)
    architectures = set(getattr(model_config, "architectures", ()) or ())
    text = getattr(model_config, "hf_text_config", None)
    is_qwen4_ple_arch = bool(
        architectures
        & {
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
        }
        and getattr(text, "ple_layer_ids", None)
    )
    ple_disk_offload = bool(
        kc is not None
        and (
            getattr(kc, "ple_disk_cascade", False)
            or getattr(kc, "ple_disk_only", False)
        )
    )
    exclude_ple = ple_disk_offload or is_qwen4_ple_arch
    model_path = getattr(model_config, "model", None) or getattr(
        engine_args, "model", None
    )
    gpu_weight_bytes, cpu_ple_bytes = _estimate_dir_weight_bytes(
        model_path, exclude_cpu_ple=exclude_ple
    )
    # Qwen4Exp/Qwen4Moe checkpoints that bundle PLE weights inside mixed shards
    # keep the FP8 PLE n-gram table on CPU host RAM (or disk cascade), never in
    # GPU VRAM.
    if (
        is_qwen4_ple_arch
        and exclude_ple
        and cpu_ple_bytes == 0
        and gpu_weight_bytes > 20 * _GIB
    ):
        ple_dim = int(getattr(text, "ple_embed_dim", 0) or 0)
        ngram_vocab = int(getattr(text, "ngram_vocab_size_base", 0) or 0)
        ngram_size = int(getattr(text, "ngram_size", 0) or 0)
        est_fp8_ple = (
            ple_dim * ngram_vocab * max(ngram_size - 1, 1)
            if (ple_dim > 0 and ngram_vocab > 0 and ngram_size >= 2)
            else 0
        )
        if 0 < est_fp8_ple < gpu_weight_bytes:
            cpu_ple_bytes = est_fp8_ple
        else:
            # Conservative GPU fraction for Qwen4Exp NVFP4 (~45 GB of ~68 GB)
            cpu_ple_bytes = int(gpu_weight_bytes * 0.35)
        gpu_weight_bytes = gpu_weight_bytes - cpu_ple_bytes

    draft_bytes = 0
    spec_cfg = getattr(engine_args, "speculative_config", None)
    if isinstance(spec_cfg, dict) and isinstance(spec_cfg.get("model"), str):
        draft_bytes, _ = _estimate_dir_weight_bytes(
            spec_cfg["model"], exclude_cpu_ple=False
        )

    per_rank_weight_gib = (gpu_weight_bytes / max(1, tp * pp)) / _GIB
    # Small draft models (DFlash2/MTP) are TP-sharded across TP ranks.
    per_rank_draft_gib = (draft_bytes / max(1, tp)) / _GIB
    enforce_eager = bool(getattr(engine_args, "enforce_eager", False))
    runtime_floor_gib = 1.6 if enforce_eager else 2.2
    # Add post-KV HostQSAKV GPU hot cache + staging overhead when QSA host KV is active.
    if kc is not None and bool(getattr(kc, "qsa_host_kv", False)):
        text = getattr(model_config, "hf_text_config", None)
        layer_types = getattr(text, "layer_types", None) or []
        n_qsa_layers = sum(1 for lt in layer_types if lt == "full_attention") or max(
            1, int(getattr(text, "num_hidden_layers", 1) or 1) // 4
        )
        head_dim = int(getattr(text, "head_dim", 256) or 256)
        hot_tokens = int(getattr(kc, "qsa_host_kv_hot_tokens", 8192) or 8192)
        draft_hot_tokens = int(
            getattr(kc, "qsa_host_kv_draft_hot_tokens", None) or hot_tokens
        )
        hot_dtype = str(getattr(kc, "qsa_host_kv_hot_dtype", "auto"))
        if hot_dtype == "auto":
            hot_dtype = str(getattr(kc, "qsa_host_kv_dtype", "int8_per_token_head"))
        target_elem = 2.0 if hot_dtype == "float16" else 1.03
        stage_tokens = int(getattr(kc, "qsa_host_kv_prefill_stage_tokens", 0) or 0)
        stage_slots = int(getattr(kc, "qsa_host_kv_prefill_stage_slots", 2) or 2)
        qsa_gpu_bytes = (
            n_qsa_layers * hot_tokens * 2 * head_dim * target_elem
            + (
                draft_hot_tokens * 2 * head_dim * 2.0
                if isinstance(spec_cfg, dict)
                else 0.0
            )
            + stage_slots * stage_tokens * (2 * head_dim + 8)
            + 68 * 1024 * 1024
        )
        runtime_floor_gib += qsa_gpu_bytes / _GIB
    elif isinstance(spec_cfg, dict) and spec_cfg.get("method") in ("dflash", "dflash2"):
        runtime_floor_gib += 0.5
    elif isinstance(spec_cfg, dict) and spec_cfg.get("method") == "mtp":
        # Account for SM70 MTP bounded target head (~1.20 GiB / TP) and hot/full
        # NVFP4 draft head (~0.20–0.67 GiB / TP) resident before KV sizing.
        runtime_floor_gib += 1.45 / max(1, tp)
    est_total_vram_gib = per_rank_weight_gib + per_rank_draft_gib + runtime_floor_gib

    report.estimated_weight_vram_per_rank_gib = round(per_rank_weight_gib, 2)
    report.estimated_draft_vram_per_rank_gib = round(per_rank_draft_gib, 2)
    report.estimated_total_vram_per_rank_gib = round(est_total_vram_gib, 2)

    # 3. Foreign GPU process detection on the target GPUs.
    own_pids = self_pids if self_pids is not None else _collect_process_ancestry_pids()
    target_gpus = hw.gpus[: min(requested_gpus, len(hw.gpus))]
    foreign_holders: list[tuple[int, int, str, float]] = []
    for gpu in target_gpus:
        for proc in gpu.processes:
            if proc.pid not in own_pids and proc.used_mib >= 1024.0:
                foreign_holders.append(
                    (gpu.index, proc.pid, proc.name or "process", proc.used_mib)
                )

    # 4. Per-GPU free VRAM vs estimated demand.
    min_target_free_gib = (
        min(
            ((g.free_mib / 1024.0) for g in target_gpus if g.total_mib > 0),
            default=hw.min_gpu_free_vram_gib,
        )
        if target_gpus
        else hw.min_gpu_free_vram_gib
    )
    report.min_gpu_free_vram_gib = round(min_target_free_gib, 2)

    if gpu_weight_bytes > 0 and min_target_free_gib > 0:
        if est_total_vram_gib > min_target_free_gib * 0.98:
            recommended_tp = tp
            if hw.min_gpu_vram_gib > runtime_floor_gib + 2.0:
                avail_per_gpu = max(1.0, hw.min_gpu_vram_gib - runtime_floor_gib - 2.0)
                needed_total = (gpu_weight_bytes + draft_bytes) / _GIB
                for cand in (1, 2, 4, 8):
                    if cand <= hw.gpu_count and needed_total / cand <= avail_per_gpu:
                        recommended_tp = cand
                        break
            if foreign_holders:
                pids_str = ", ".join(
                    f"GPU{g}:PID={p}({n}, {m:.0f}MiB)"
                    for g, p, n, m in foreign_holders[:6]
                )
                kill_pids = " ".join(sorted({str(p) for _, p, _, _ in foreign_holders}))
                report.issues.append(
                    AdmissionIssue(
                        severity="reject",
                        code="foreign_gpu_vram_occupied",
                        message=(
                            f"Foreign process(es) occupy GPU VRAM ({pids_str}), "
                            f"leaving only {min_target_free_gib:.1f} GiB free vs "
                            f"estimated {est_total_vram_gib:.1f} GiB/rank required."
                        ),
                        suggestion=(
                            f"Stop stale GPU processes (`kill {kill_pids}`) or select "
                            "free GPUs with CUDA_VISIBLE_DEVICES."
                        ),
                    )
                )
            else:
                suggestion = (
                    f"Use --tensor-parallel-size {recommended_tp} "
                    "(or higher quantization / more GPUs)."
                    if recommended_tp > tp
                    else (
                        "Model weights exceed available GPU VRAM on this host; use a "
                        "more compact quantization (e.g. NVFP4/GGUF) or add GPUs."
                    )
                )
                report.issues.append(
                    AdmissionIssue(
                        severity="reject",
                        code="insufficient_vram",
                        message=(
                            f"Estimated VRAM per rank is {est_total_vram_gib:.1f} GiB "
                            f"(weights {per_rank_weight_gib:.1f} + draft "
                            f"{per_rank_draft_gib:.1f} + runtime "
                            f"{runtime_floor_gib:.1f}), exceeding free VRAM "
                            f"{min_target_free_gib:.1f} GiB on V100."
                        ),
                        suggestion=suggestion,
                    )
                )
        elif foreign_holders:
            pids_str = ", ".join(
                f"GPU{g}:PID={p}({n}, {m:.0f}MiB)" for g, p, n, m in foreign_holders[:4]
            )
            report.issues.append(
                AdmissionIssue(
                    severity="warn",
                    code="foreign_gpu_process_present",
                    message=(
                        f"Other GPU process(es) are active ({pids_str}); "
                        f"free VRAM is {min_target_free_gib:.1f} GiB."
                    ),
                    suggestion=(
                        "Ensure --gpu-memory-utilization leaves headroom "
                        "or stop unused jobs."
                    ),
                )
            )
        elif est_total_vram_gib > min_target_free_gib * 0.88:
            report.issues.append(
                AdmissionIssue(
                    severity="warn",
                    code="tight_vram_headroom",
                    message=(
                        f"Tight VRAM headroom: estimated "
                        f"{est_total_vram_gib:.1f} GiB/rank vs "
                        f"{min_target_free_gib:.1f} GiB free "
                        "(limited KV cache capacity)."
                    ),
                    suggestion=(
                        "Consider lowering --max-model-len or using "
                        "--kv-cache-dtype int8_per_token_head."
                    ),
                )
            )

    # 5. Host Physical RAM check (strictly excluding swap!).
    worker_rss_gib = 1.4 * requested_gpus + 1.0
    qsa_host_kv_gib = _estimate_qsa_host_kv_bytes(model_config, engine_args, tp) / _GIB
    ple_offload_mode = (
        str(getattr(engine_args, "ple_offload", "auto") or "auto").strip().lower()
    )
    row_cache_gib = (
        float(getattr(kc, "ple_row_cache_mib", 1536) or 0) / 1024.0
        if kc is not None
        else 1.5
    )
    ple_row_cache_gib = 0.0
    if cpu_ple_bytes > 0:
        exact_ple_bytes = None
        explicit_disk_env = False
        explicit_host_gib_set = False
        if is_qwen4_ple_arch:
            from vllm.models.qwen4_exp.common.ple import (
                default_full_pinned_host_gib,
                ple_disk_offload_requested,
                ple_host_budget_bytes,
                ple_table_bytes,
            )

            exact_ple_bytes = ple_table_bytes(model_path)
            explicit_disk_env = ple_disk_offload_requested()
            explicit_host_gib_set = ple_host_budget_bytes() is not None
        full_ple_gib = (exact_ple_bytes or cpu_ple_bytes) / _GIB
        if ple_offload_mode == "ram":
            ple_row_cache_gib = full_ple_gib
        elif (
            ple_offload_mode == "disk"
            or explicit_disk_env
            or bool(kc is not None and getattr(kc, "ple_disk_only", False))
        ):
            ple_row_cache_gib = row_cache_gib
        elif explicit_host_gib_set:
            ple_row_cache_gib = full_ple_gib
        elif is_qwen4_ple_arch:
            # In auto mode, PLE only pins to host RAM when real available
            # physical RAM (cgroup- and RLIMIT_MEMLOCK-aware) safely holds the
            # full table alongside worker RSS; otherwise it automatically falls
            # back to disk-mmap (~1.5 GiB row cache, 0 GiB VRAM).
            host_kv_active = bool(kc is not None and getattr(kc, "qsa_host_kv", False))
            worker_headroom_gib = max(16.0, 3.0 * tp + 6.0)
            fits_in_snapshot = (
                not host_kv_active
                and hw.host_memory.available_gib - full_ple_gib >= worker_headroom_gib
            )
            will_pin = fits_in_snapshot and (
                default_full_pinned_host_gib(model_path, tp) is not None
            )
            ple_row_cache_gib = full_ple_gib if will_pin else row_cache_gib
        elif ple_disk_offload:
            ple_row_cache_gib = row_cache_gib
        else:
            ple_row_cache_gib = full_ple_gib
    est_host_ram_gib = worker_rss_gib + qsa_host_kv_gib + ple_row_cache_gib
    report.estimated_host_ram_gib = round(est_host_ram_gib, 2)

    if hw.host_memory.effective_available_bytes > 0:
        if est_host_ram_gib > hw.host_memory.available_gib:
            host_ram_suggestion = (
                "Pass --ple-offload disk (or auto) to offload PLE n-gram "
                "tables to disk mmap (~1.5 GiB RAM, 0 GiB VRAM)."
                if is_qwen4_ple_arch and ple_row_cache_gib > row_cache_gib
                else (
                    "Reduce --max-model-len, --max-num-seqs, or "
                    "kernel_config.qsa_host_kv_history_blocks."
                )
            )
            report.issues.append(
                AdmissionIssue(
                    severity="reject",
                    code="insufficient_host_ram",
                    message=(
                        f"Estimated host physical RAM demand is "
                        f"{est_host_ram_gib:.1f} GiB "
                        f"(workers={worker_rss_gib:.1f}, "
                        f"QSA_host_KV={qsa_host_kv_gib:.1f}, "
                        f"PLE_cache={ple_row_cache_gib:.1f}), exceeding physical "
                        f"available RAM {hw.host_memory.available_gib:.1f} GiB "
                        f"(swap {report.swap_excluded_gib:.1f} GiB is excluded)."
                    ),
                    suggestion=host_ram_suggestion,
                )
            )
        elif est_host_ram_gib > hw.host_memory.usable_gib:
            report.issues.append(
                AdmissionIssue(
                    severity="warn",
                    code="tight_host_ram",
                    message=(
                        f"Estimated host RAM {est_host_ram_gib:.1f} GiB exceeds "
                        f"usable budget {hw.host_memory.usable_gib:.1f} GiB "
                        f"(after OS headroom "
                        f"{hw.host_memory.os_headroom_bytes / _GIB:.1f} GiB)."
                    ),
                    suggestion=(
                        "Monitor RSS or reduce qsa_host_kv_history_blocks "
                        "if memory pressure rises."
                    ),
                )
            )

    # 6. Native SM70 _C operator presence check (informational / warning only).
    if hw.native_ops:
        missing = [k for k, present in hw.native_ops.items() if not present]
        report.missing_native_ops = missing
        if missing and len(missing) < len(hw.native_ops):
            report.issues.append(
                AdmissionIssue(
                    severity="info",
                    code="partial_native_sm70_ops",
                    message=(
                        f"{len(missing)} optional SM70 native op(s) not present in "
                        f"loaded _C extension ({', '.join(missing[:4])}"
                        f"{'...' if len(missing) > 4 else ''})."
                    ),
                    suggestion=(
                        "Upgrade to the latest 1Cat-vLLM SM70 wheel "
                        "for all native fast paths."
                    ),
                )
            )

    has_reject = any(i.severity == "reject" for i in report.issues)
    has_warn = any(i.severity == "warn" for i in report.issues)
    report.status = "reject" if has_reject else ("warn" if has_warn else "admit")

    if has_reject:
        msg = format_admission_message(report)
        if resolved_mode == "enforce":
            logger.error("\n%s", msg)
            raise RuntimeError(
                "SM70 preflight admission rejected launch (set "
                "VLLM_SM70_ADMISSION_MODE=warn or off to bypass):\n" + msg
            )
        logger.warning("\n%s", msg)
    elif has_warn:
        logger.warning("\n%s", format_admission_message(report))
    else:
        logger.info_once(
            "SM70 preflight admission OK: est %.1f GiB/rank VRAM (free %.1f/%.1f GiB), "
            "est %.1f GiB physical RAM (avail %.1f GiB, swap excluded), topology=%s.",
            report.estimated_total_vram_per_rank_gib,
            report.min_gpu_free_vram_gib,
            report.min_gpu_total_vram_gib,
            report.estimated_host_ram_gib,
            report.host_available_ram_gib,
            report.interconnect,
        )

    return report
