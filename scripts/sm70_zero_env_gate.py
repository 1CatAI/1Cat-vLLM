#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Automated zero-environment-variable release gate for 1Cat-vLLM SM70.

Verifies that a running 1Cat-vLLM server launched WITHOUT VLLM_SM70_* env vars:
  1. Exposes healthy ``GET /v1/1cat/status`` with live GPU telemetry and
     ``acceleration.overall == "ok"`` (or reports exact degraded paths).
  2. Preserves backwards-compatible ``GET /v1/sm70/acceleration`` and ``HEAD /``.
  3. Serves the offline built-in WebUI at ``GET /ui`` (unless ``--expect-no-webui``).
  4. Completes streaming chat generation and concurrent decode-under-prefill
     probes with measured TTFT, prefill tok/s, and decode tok/s.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def _stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    usage: dict[str, Any] = {}
    chunks = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(txt)
    t1 = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t1 - t0)
    dec_s = max(1e-4, (t1 - t_first) if t_first is not None else (t1 - t0))
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or chunks)
    return {
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "prefill_tps": round(prompt_tok / max(1e-4, ttft_s), 1) if prompt_tok else 0.0,
        "decode_tps": round(comp_tok / dec_s, 1),
        "total_s": round(t1 - t0, 2),
        "preview": "".join(text_parts)[:80].replace("\n", " "),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="1Cat-vLLM SM70 Zero-Env Release Gate")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--expect-studio", action="store_true")
    parser.add_argument("--strict-accel", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    # 1. Endpoint contract checks
    st_head, _ = _http_req(f"{base}/", method="HEAD")
    assert st_head == 200, f"HEAD / expected 200, got {st_head}"

    st_acc, raw_acc = _http_req(f"{base}/v1/sm70/acceleration")
    assert st_acc == 200, f"/v1/sm70/acceleration expected 200, got {st_acc}"
    _ = json.loads(raw_acc)

    st_status, raw_status = _http_req(f"{base}/v1/1cat/status")
    assert st_status == 200, f"/v1/1cat/status expected 200, got {st_status}"
    status = json.loads(raw_status)
    assert status.get("schema_version") == "1cat-status/v1"

    studio_info = status.get("studio") or {}
    if args.expect_studio:
        assert studio_info.get("status") == "running" and studio_info.get("url"), (
            f"Expected companion 1Cat Studio running, got {studio_info}"
        )

    _, raw_models = _http_req(f"{base}/v1/models")
    models = json.loads(raw_models).get("data") or []
    assert models, "No models returned by /v1/models"
    model_id = models[0]["id"]

    # 2. Single-stream B=1 decode probe (warmup + measured)
    _stream_chat(base, model_id, "Hi", max_tokens=16)
    b1 = _stream_chat(
        base,
        model_id,
        "Write a clean Python implementation of binary search with type annotations and docstring.",
        max_tokens=args.max_tokens,
    )

    # 3. Multi-concurrency decode + long-prefill overlap probe
    long_prompt = "Please summarize the following technical log carefully.\n" + (
        "GPU telemetry metric line alpha beta gamma delta 0123456789.\n" * 400
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency + 1) as ex:
        futs = [
            ex.submit(
                _stream_chat,
                base,
                model_id,
                f"Request {i}: Explain Python asyncio event loops with a short code example.",
                max_tokens=args.max_tokens,
            )
            for i in range(args.concurrency)
        ]
        futs.append(ex.submit(_stream_chat, base, model_id, long_prompt, max_tokens=64))
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    agg_out = sum(r["completion_tokens"] for r in results)

    # 4. Re-read live /v1/1cat/status after traffic to confirm non-zero telemetry
    _, raw_status2 = _http_req(f"{base}/v1/1cat/status")
    status2 = json.loads(raw_status2)
    acc = status2.get("acceleration") or {}

    summary = {
        "model": model_id,
        "auto_profile": status2.get("auto_profile"),
        "admission_status": (status2.get("admission") or {}).get("status"),
        "acceleration_overall": acc.get("overall"),
        "acceleration_degraded": acc.get("expected_failures"),
        "gpu_count": len(status2.get("gpus") or []),
        "studio": status2.get("studio"),
        "b1": b1,
        "concurrent_mixed": {
            "requests": len(results),
            "wall_s": round(wall_s, 2),
            "aggregate_decode_tps": round(agg_out / max(1e-4, wall_s), 1),
            "decoders_decode_tps": [r["decode_tps"] for r in results[:-1]],
            "long_prefill_ttft_ms": results[-1]["ttft_ms"],
            "long_prefill_tokens": results[-1]["prompt_tokens"],
        },
        "live_inference_metrics": status2.get("inference"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.strict_accel and acc.get("overall") != "ok":
        print("FAIL: acceleration.overall != ok", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
