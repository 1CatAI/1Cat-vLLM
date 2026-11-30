# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live 1 Hz telemetry monitor for ``/v1/1cat/status`` and the offline WebUI."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from vllm.sm70_profiles.hardware import query_nvml_gpus, read_host_memory
from vllm.sm70_profiles.summary import summarize_acceleration_health


def _read_prometheus_snapshot() -> dict[str, float]:
    """Read key vLLM counters/gauges directly from the in-process Prometheus registry."""
    out: dict[str, float] = {}
    try:
        from prometheus_client import REGISTRY
    except Exception:
        return out

    targets = {
        "vllm:prompt_tokens_total",
        "vllm:prompt_tokens",
        "vllm:generation_tokens_total",
        "vllm:generation_tokens",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_accepted_tokens",
    }
    try:
        for metric in REGISTRY.collect():
            if metric.name not in targets and f"{metric.name}_total" not in targets:
                continue
            for sample in metric.samples:
                if sample.name.endswith("_created"):
                    continue
                if sample.name in targets:
                    out[sample.name] = out.get(sample.name, 0.0) + float(sample.value)
    except Exception:
        pass
    return out


class OneCatStatusMonitor:
    """Lightweight 1 Hz telemetry sampler with a 60-second rolling history."""

    def __init__(self, vllm_config: Any = None, sample_interval_s: float = 1.0) -> None:
        self._vllm_config = vllm_config
        self._interval = max(0.5, float(sample_interval_s))
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = time.time()

        self._prev_ts: float | None = None
        self._prev_prompt_tokens: float | None = None
        self._prev_gen_tokens: float | None = None

        self._history: deque[dict[str, Any]] = deque(maxlen=60)
        self._latest_inference: dict[str, Any] = {
            "prefill_tps": 0.0,
            "decode_tps": 0.0,
            "prompt_tokens_total": 0,
            "generation_tokens_total": 0,
            "running_requests": 0,
            "waiting_requests": 0,
            "kv_cache_usage_pct": 0.0,
            "prefix_cache_hit_rate_pct": None,
            "spec_acceptance_rate_pct": None,
            "spec_mean_accept_length": None,
        }
        self._latest_gpus: list[dict[str, Any]] = []
        self._latest_host: dict[str, Any] = {}

    def set_vllm_config(self, vllm_config: Any) -> None:
        with self._lock:
            self._vllm_config = vllm_config

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="1cat-status-monitor",
                daemon=True,
            )
            self._thread.start()
        try:
            self.sample_once()
        except Exception:
            pass

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.sample_once()
            except Exception:
                pass

    def sample_once(
        self,
        *,
        prom_metrics: dict[str, float] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now_ts is None else float(now_ts)
        prom = _read_prometheus_snapshot() if prom_metrics is None else prom_metrics

        prompt_tot = prom.get(
            "vllm:prompt_tokens_total", prom.get("vllm:prompt_tokens", 0.0)
        )
        gen_tot = prom.get(
            "vllm:generation_tokens_total", prom.get("vllm:generation_tokens", 0.0)
        )
        running = int(round(prom.get("vllm:num_requests_running", 0.0)))
        waiting = int(round(prom.get("vllm:num_requests_waiting", 0.0)))
        kv_raw = prom.get(
            "vllm:kv_cache_usage_perc", prom.get("vllm:gpu_cache_usage_perc", 0.0)
        )
        kv_pct = round(kv_raw * 100.0 if kv_raw <= 1.0 else kv_raw, 2)

        prefix_hits = prom.get(
            "vllm:prefix_cache_hits_total", prom.get("vllm:prefix_cache_hits", 0.0)
        )
        prefix_queries = prom.get(
            "vllm:prefix_cache_queries_total",
            prom.get("vllm:prefix_cache_queries", 0.0),
        )
        prefix_hit_pct = (
            round(100.0 * prefix_hits / prefix_queries, 2)
            if prefix_queries > 0
            else None
        )

        drafts = prom.get(
            "vllm:spec_decode_num_drafts_total",
            prom.get("vllm:spec_decode_num_drafts", 0.0),
        )
        draft_tokens = prom.get(
            "vllm:spec_decode_num_draft_tokens_total",
            prom.get("vllm:spec_decode_num_draft_tokens", 0.0),
        )
        accepted_tokens = prom.get(
            "vllm:spec_decode_num_accepted_tokens_total",
            prom.get("vllm:spec_decode_num_accepted_tokens", 0.0),
        )
        accept_rate = (
            round(100.0 * accepted_tokens / draft_tokens, 2)
            if draft_tokens > 0
            else None
        )
        mean_accept_len = (
            round(1.0 + (accepted_tokens / drafts), 2) if drafts > 0 else None
        )

        prefill_tps = 0.0
        decode_tps = 0.0
        if self._prev_ts is not None and ts > self._prev_ts:
            dt = ts - self._prev_ts
            if self._prev_prompt_tokens is not None:
                prefill_tps = max(0.0, (prompt_tot - self._prev_prompt_tokens) / dt)
            if self._prev_gen_tokens is not None:
                decode_tps = max(0.0, (gen_tot - self._prev_gen_tokens) / dt)

        self._prev_ts = ts
        self._prev_prompt_tokens = prompt_tot
        self._prev_gen_tokens = gen_tot

        gpus = [g.to_dict() for g in query_nvml_gpus(visible_only=True)]
        host = read_host_memory().to_dict()

        point = {
            "ts": round(ts, 2),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(decode_tps, 1),
            "running": running,
            "waiting": waiting,
            "kv_cache_usage_pct": kv_pct,
            "spec_acceptance_rate_pct": accept_rate,
        }
        inference = {
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(decode_tps, 1),
            "prompt_tokens_total": int(prompt_tot),
            "generation_tokens_total": int(gen_tot),
            "running_requests": running,
            "waiting_requests": waiting,
            "kv_cache_usage_pct": kv_pct,
            "prefix_cache_hit_rate_pct": prefix_hit_pct,
            "spec_acceptance_rate_pct": accept_rate,
            "spec_mean_accept_length": mean_accept_len,
        }
        with self._lock:
            self._history.append(point)
            peak_pre = max((p["prefill_tps"] for p in self._history), default=0.0)
            peak_dec = max((p["decode_tps"] for p in self._history), default=0.0)
            inference["peak_prefill_tps_60s"] = round(peak_pre, 1)
            inference["peak_decode_tps_60s"] = round(peak_dec, 1)
            self._latest_inference = inference
            self._latest_gpus = gpus
            self._latest_host = host
        return point

    def snapshot(self) -> dict[str, Any]:
        # Refresh on-demand in live monitor mode if the latest sample is stale
        # (>0.4s) so callers querying right after a short burst see fresh counters.
        if (
            self._thread is not None
            and self._thread.is_alive()
            and (self._prev_ts is None or (time.time() - self._prev_ts) > 0.4)
        ):
            try:
                self.sample_once()
            except Exception:
                pass
        with self._lock:
            cfg = self._vllm_config
            inference = dict(self._latest_inference)
            history = list(self._history)
            gpus = list(self._latest_gpus)
            host = dict(self._latest_host)

        if not gpus and not host:
            # Ensure on-demand freshness even before monitor thread starts.
            gpus = [g.to_dict() for g in query_nvml_gpus(visible_only=True)]
            host = read_host_memory().to_dict()

        model_info: dict[str, Any] = {}
        auto_profile: dict[str, Any] = {}
        admission: dict[str, Any] = {}
        acc_health: dict[str, Any] = {}
        if cfg is not None:
            mc = getattr(cfg, "model_config", None)
            cc = getattr(cfg, "cache_config", None)
            pc = getattr(cfg, "parallel_config", None)
            sc = getattr(cfg, "speculative_config", None)
            sched = getattr(cfg, "scheduler_config", None)
            so = getattr(cfg, "structured_outputs_config", None)
            model_info = {
                "model": getattr(mc, "model", None),
                "served_model_name": getattr(mc, "served_model_name", None),
                "dtype": str(getattr(mc, "dtype", "")),
                "quantization": getattr(mc, "quantization", None),
                "max_model_len": getattr(mc, "max_model_len", None),
                "tensor_parallel_size": getattr(pc, "tensor_parallel_size", 1),
                "pipeline_parallel_size": getattr(pc, "pipeline_parallel_size", 1),
                "decode_context_parallel_size": getattr(
                    pc, "decode_context_parallel_size", 1
                ),
                "kv_cache_dtype": getattr(cc, "cache_dtype", None),
                "enable_prefix_caching": getattr(cc, "enable_prefix_caching", False),
                "mamba_cache_mode": getattr(cc, "mamba_cache_mode", None),
                "decode_priority_phase": getattr(sched, "split_mtp_phase_pure", False),
                "reasoning_parser": getattr(so, "reasoning_parser", None),
                "speculative": (
                    {
                        "method": getattr(sc, "method", None),
                        "num_speculative_tokens": getattr(
                            sc, "num_speculative_tokens", None
                        ),
                    }
                    if sc is not None
                    else None
                ),
            }
            auto_profile = dict(getattr(cfg, "sm70_auto_profile_report", None) or {})
            admission = dict(getattr(cfg, "sm70_admission_report", None) or {})
            acc_health = summarize_acceleration_health(
                getattr(cfg, "sm70_acceleration_report", None)
            )

        measured_power = [
            g["power_w"] for g in gpus if isinstance(g.get("power_w"), (int, float))
        ]
        total_power_w = (
            round(sum(measured_power), 1)
            if gpus and len(measured_power) == len(gpus)
            else None
        )
        gpu_uuids = [str(g.get("uuid") or "") for g in gpus if g.get("uuid")]

        import os

        studio_managed = os.environ.get(
            "ONECAT_STUDIO_MANAGED", ""
        ).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        return {
            "schema_version": "1cat-status/v1",
            "timestamp": round(time.time(), 2),
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "studio_managed": studio_managed,
            "model": model_info,
            "inference": inference,
            "history_60s": history,
            "gpus": gpus,
            "gpu_uuids": gpu_uuids,
            "total_power_w": total_power_w,
            "host_memory": host,
            "auto_profile": auto_profile,
            "admission": admission,
            "acceleration": acc_health,
        }
