# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Qwen4-35B HC prefill, request isolation and optional long-context logits.

The default prompts are a few hundred tokens, and --long-context uses 28K/56K
inputs that end hundreds of tokens past a 1024-token state block. Neither set
covers #1774 (prompt length mod 1024 in 1-7). Use benchmarks/boundary_opening.py
against a running server for those sizes.
"""

import argparse
import json
import math
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Also check the 28K and 56K FP8 regressions with greedy logprobs.",
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")

    def send(prompt, expected, *, logprobs=False):
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("VLLM_API_KEY"):
            headers["Authorization"] = "Bearer " + key
        body = dict(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=42,
            max_tokens=48,
            chat_template_kwargs={"enable_thinking": False},
        )
        if logprobs:
            body.update(logprobs=True, top_logprobs=3)
        req = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as exc:
            return dict(
                expected=expected,
                status=exc.code,
                passed=False,
                error=exc.read(1024).decode(errors="replace"),
            )
        choice = answer["choices"][0]
        text = choice["message"]["content"] or ""
        finite = True
        if logprobs:
            tokens = (choice.get("logprobs") or {}).get("content") or []
            finite = bool(tokens) and all(
                math.isfinite(token["logprob"]) for token in tokens
            )
        return dict(
            expected=expected,
            actual=text,
            prompt_tokens=answer["usage"]["prompt_tokens"],
            finish_reason=choice["finish_reason"],
            passed=text.strip() == expected
            and choice["finish_reason"] == "stop"
            and finite,
        )

    def check(index):
        expected = str(73519246 + index)
        prompt = (
            "Records are indexed in acquisition order. " * (44 + index)
            + "\nThe sample number is "
            + expected
            + ". Return only the sample number."
        )
        return send(prompt, expected)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(check, range(12)))
    if args.long_context:
        filler = (
            "In distributed systems engineering, latency tail bounds and "
            "memory bandwidth determine throughput. "
        ) * 2000
        rows.append(
            send(
                "The entries below are from an inventory. "
                + filler
                + "\nRecord number 78362461. Return only the record number.",
                "78362461",
                logprobs=True,
            )
        )
        expected = "SECRET_NEEDLE_CODE_987654321"
        prompt = (
            f"[LONGCTX-SOURCE-0] {filler}\nIMPORTANT FACT: "
            f"The secret verification code is {expected}.\n{filler}\n"
            "Return only the full secret verification code exactly as written."
        )
        rows.append(send(prompt, expected, logprobs=True))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    return int(any(not row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
