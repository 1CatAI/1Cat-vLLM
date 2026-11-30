#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live 4xV100 stress regression probe for SM70 precision, anti-exclamation-spam,
anti-repetition-loop, mixed-batch GDN replay, long-context (>2K/4K) prefill,
and sampler penalty enforcement.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import regex as re
import sys
import time
import urllib.request
from dataclasses import dataclass

EXCLAMATION_SPAM_RE = re.compile(r"!{6,}|！{6,}")
REPETITION_LOOP_RE = re.compile(r"(.{20,120})\1{3,}", re.DOTALL)
NUMERIC_LOOP_RE = re.compile(r"(\b\d+(?:[.,:\-\s]+\d+){2,10}\b)(?:[\s,;]+\1){4,}")


@dataclass
class ProbeResult:
    name: str
    ok: bool
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    tok_per_s: float
    issues: list[str]
    preview: str


def call_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    extra: dict | None = None,
    timeout: float = 180.0,
) -> tuple[dict, float]:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return data, dt


def inspect_text(
    name: str, data: dict, dt: float, expected_substr: str | None = None
) -> ProbeResult:
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    combined = f"{reasoning}\n{content}" if reasoning else content
    usage = data.get("usage") or {}
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    tps = ctok / max(dt, 1e-6)

    issues: list[str] = []
    if ctok == 0 or not combined.strip():
        issues.append("empty_output")
    if EXCLAMATION_SPAM_RE.search(combined):
        issues.append("exclamation_spam_detected")
    if REPETITION_LOOP_RE.search(combined):
        issues.append("text_repetition_loop_detected")
    if NUMERIC_LOOP_RE.search(combined):
        issues.append("numeric_repetition_loop_detected")
    if "\ufffd" in combined:
        issues.append("utf8_replacement_char_detected")
    if expected_substr and expected_substr not in combined:
        issues.append(f"missing_expected:{expected_substr}")

    preview = content.replace("\n", " ")[:120] or reasoning.replace("\n", " ")[:120]
    return ProbeResult(
        name=name,
        ok=not issues,
        latency_s=dt,
        prompt_tokens=ptok,
        completion_tokens=ctok,
        tok_per_s=tps,
        issues=issues,
        preview=preview,
    )


def make_long_prompt(target_words: int, needle_code: str) -> str:
    filler_para = (
        "In distributed GPU inference systems, maintaining FP32 accumulation across "
        "long-K matrix multiplications and tensor-parallel reductions prevents half-precision "
        "overflow and numerical drift during extended multi-turn sessions. "
    )
    chunks = []
    words = 0
    idx = 0
    while words < target_words:
        if idx == target_words // 60:
            chunks.append(
                f"\n[BUILD_LOG_RECORD]: The benchmark build identifier is {needle_code}.\n"
            )
        chunks.append(f"Section {idx}: {filler_para}")
        words += 28
        idx += 1
    chunks.append(
        "\nQuestion: What is the exact benchmark build identifier from [BUILD_LOG_RECORD]? "
        "Reply concisely with the identifier and a 2-sentence technical summary of why FP32 accumulation matters."
    )
    return "\n".join(chunks)


def make_shared_prefix_prompt(
    shared_words: int, unique_tag: str, unique_val: str
) -> str:
    filler_para = (
        "GPU memory hierarchies pair HBM2 bandwidth with pinned host memory staging "
        "and page-granular KV caching so multi-turn serving maintains high throughput "
        "without corrupting prefix blocks across concurrent sessions. "
    )
    chunks = [
        f"Shared Architecture Doc Paragraph {i}: {filler_para}"
        for i in range(shared_words // 28)
    ]
    chunks.append(
        f"\n[SESSION_FACT_{unique_tag}]: Project codename={unique_tag}, port_number={unique_val}.\n"
        f"Question: State only the exact project codename and port_number from [SESSION_FACT_{unique_tag}]."
    )
    return "\n".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="123456")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    results: list[ProbeResult] = []

    # 1. Warmup + B=1 baseline speed & clean generation
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {
                "role": "user",
                "content": "请用中文简要介绍 NVIDIA Tesla V100 的 Tensor Core 架构特点，并用 5 个要点总结。",
            }
        ],
        max_tokens=256,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    results.append(inspect_text("b1_baseline_greedy", data, dt))

    # 2. Long prefill (M > 2048 & M > 4096) exercising NVFP4 FP32 accum + GDN chunked prefill clamp + INT8 KV
    needle = "SM70-ZERO-NAN-94827"
    long_prompt = make_long_prompt(3400, needle)  # ~4.5K-5K tokens (> 4096!)
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [{"role": "user", "content": long_prompt}],
        max_tokens=200,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    results.append(
        inspect_text("long_prefill_5k_needle", data, dt, expected_substr=needle)
    )

    # 3. Penalty enforcement test (previously silently dropped by compact_topk20 fast path!)
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {
                "role": "user",
                "content": "请写一段 200 字左右关于量子计算纠错码的科普短文，不要重复句子。",
            }
        ],
        max_tokens=256,
        temperature=1.0,
        extra={
            "top_k": 20,
            "top_p": 0.95,
            "repetition_penalty": 1.2,
            "presence_penalty": 0.5,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    results.append(inspect_text("sampler_topk20_with_penalties", data, dt))

    # 4. Tight top_k=1 + thinking enabled (tests empty-residual rejection fallback & long reasoning)
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [{"role": "user", "content": "计算 17 * 23 + 89 - 14 并给出逐步验证。"}],
        max_tokens=300,
        temperature=0.7,
        extra={
            "top_k": 1,
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )
    results.append(inspect_text("topk1_thinking_math", data, dt, expected_substr="466"))

    # 5. Mixed-batch concurrency stress: 6 parallel requests combining long prefills (>3K),
    #    short decodes, greedy & random sampling + penalties -> forces [spec, plain_decode] & [prefill, plain_decode]!
    mixed_specs = [
        (
            "mixed_0_long_prefill",
            make_long_prompt(2400, "MIXED-A-7102"),
            180,
            0.0,
            {"chat_template_kwargs": {"enable_thinking": False}},
            "MIXED-A-7102",
        ),
        (
            "mixed_1_long_prefill",
            make_long_prompt(2600, "MIXED-B-8391"),
            180,
            0.6,
            {
                "top_p": 0.95,
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "MIXED-B-8391",
        ),
        (
            "mixed_2_short_greedy",
            "列出从 1 到 30 的所有质数，并简述埃拉托斯特尼筛法。",
            256,
            0.0,
            {"chat_template_kwargs": {"enable_thinking": False}},
            "29",
        ),
        (
            "mixed_3_short_penalty",
            "用 Python 写一个快速排序并附上时间复杂度分析，避免啰嗦重复。",
            300,
            1.0,
            {
                "top_k": 20,
                "top_p": 0.95,
                "repetition_penalty": 1.15,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "def ",
        ),
        (
            "mixed_4_thinking_long",
            "解释为什么深度学习中 FP16 下大内积容易溢出以及 FP32 累加如何缓解。",
            320,
            0.7,
            {"top_p": 0.9, "chat_template_kwargs": {"enable_thinking": True}},
            None,
        ),
        (
            "mixed_5_json_numeric",
            "生成一个包含 12 个城市名称和对应经纬度（保留两位小数）的 JSON 数组，不要重复城市。",
            320,
            0.3,
            {
                "repetition_penalty": 1.1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "[",
        ),
    ]

    def run_one(spec):
        name, prompt, mtok, temp, extra, expect = spec
        d, t = call_chat(
            args.base_url,
            args.api_key,
            args.model,
            [{"role": "user", "content": prompt}],
            max_tokens=mtok,
            temperature=temp,
            extra=extra,
        )
        return inspect_text(name, d, t, expected_substr=expect)

    t_batch0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(mixed_specs)) as ex:
        futs = [ex.submit(run_one, s) for s in mixed_specs]
        for fut in futs:
            results.append(fut.result())
    batch_wall = time.perf_counter() - t_batch0

    # 6. Silent IQ-2 check: literal <think> tag inside final answer (thinking ON & OFF)
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {
                "role": "user",
                "content": "请用一句简短的话说明 XML 标签 <think> 的作用，并在最终回答中必须原样包含字面字符串 <think>。",
            }
        ],
        max_tokens=256,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": True}},
    )
    r_think_on = inspect_text(
        "literal_think_tag_on", data, dt, expected_substr="<think>"
    )
    if not (data["choices"][0]["message"].get("content") or "").strip():
        r_think_on.ok = False
        r_think_on.issues.append("content_wiped_to_none")
    results.append(r_think_on)

    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {
                "role": "user",
                "content": "请原样输出下面这行示例文本，不要改动标签：prefix <think>demo</think> suffix",
            }
        ],
        max_tokens=128,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    r_think_off = inspect_text(
        "literal_think_tag_off", data, dt, expected_substr="prefix"
    )
    if "<think>" not in (data["choices"][0]["message"].get("content") or ""):
        r_think_off.ok = False
        r_think_off.issues.append("literal_think_stripped_when_disabled")
    results.append(r_think_off)

    # 7. Silent IQ-1 check: long shared-prefix partial_prefix_cache + HostQSAKV isolation
    #    (~3K shared prefix + divergent suffix across two back-to-back & concurrent sessions)
    p_alpha = make_shared_prefix_prompt(2400, "ALPHA", "4918")
    p_omega = make_shared_prefix_prompt(2400, "OMEGA", "7263")
    d_a, t_a = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [{"role": "user", "content": p_alpha}],
        max_tokens=96,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    r_a = inspect_text("prefix_iso_alpha_t1", d_a, t_a, expected_substr="4918")
    if "7263" in (d_a["choices"][0]["message"].get("content") or ""):
        r_a.ok = False
        r_a.issues.append("cross_session_leak_omega_in_alpha")
    results.append(r_a)

    d_o, t_o = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [{"role": "user", "content": p_omega}],
        max_tokens=96,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    r_o = inspect_text("prefix_iso_omega_t1", d_o, t_o, expected_substr="7263")
    if "4918" in (d_o["choices"][0]["message"].get("content") or ""):
        r_o.ok = False
        r_o.issues.append("cross_session_leak_alpha_in_omega")
    results.append(r_o)

    # Multi-turn follow-up on ALPHA after OMEGA ran (verifies HostQSAKV multi-turn integrity!)
    a_reply = d_a["choices"][0]["message"].get("content") or "ALPHA 4918"
    d_a2, t_a2 = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {"role": "user", "content": p_alpha},
            {"role": "assistant", "content": a_reply},
            {
                "role": "user",
                "content": "把刚才提到的 port_number 加上 100，只输出最终数字。",
            },
        ],
        max_tokens=64,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    results.append(
        inspect_text("prefix_iso_alpha_t2", d_a2, t_a2, expected_substr="5018")
    )

    # 8. Reasoning & logic accuracy check (ensures no silent IQ drop)
    data, dt = call_chat(
        args.base_url,
        args.api_key,
        args.model,
        [
            {
                "role": "user",
                "content": (
                    "有 A、B、C 三人。A 说：'B 在说谎'；B 说：'C 在说谎'；"
                    "C 说：'A 和 B 都在说谎'。请问谁说的是真话？请先简短推理再明确给出唯一结论。"
                ),
            }
        ],
        max_tokens=384,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": True}},
    )
    results.append(inspect_text("logic_puzzle_thinking", data, dt, expected_substr="B"))

    all_ok = True
    print(f"\n=== SM70 Precision & Stability Stress Report ({args.model}) ===")
    for r in results:
        status = "PASS" if r.ok else "FAIL"
        if not r.ok:
            all_ok = False
        print(
            f"[{status}] {r.name:30s} | ptok={r.prompt_tokens:5d} ctok={r.completion_tokens:4d} "
            f"| {r.latency_s:5.2f}s ({r.tok_per_s:6.1f} tok/s) | issues={r.issues} | {r.preview}"
        )
    mixed_ctoks = sum(
        r.completion_tokens for r in results if r.name.startswith("mixed_")
    )
    print(
        f"Mixed-6 aggregate completion throughput: {mixed_ctoks / max(batch_wall, 1e-6):.1f} tok/s (wall={batch_wall:.2f}s)"
    )
    print(f"OVERALL: {'ALL_PASS' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
