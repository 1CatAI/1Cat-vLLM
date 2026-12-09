# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Qwen4-35B HC prefill, request isolation and optional long-context logits."""

import argparse
import json
import math
import os
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--logprobs",
        action="store_true",
        help="Check token probabilities on short prompts.",
    )
    parser.add_argument(
        "--cold-prefixes",
        action="store_true",
        help="Give each request a unique cache salt to exercise uncached prefills.",
    )
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Also check the 28K and 56K FP8 regressions with greedy logprobs.",
    )
    args = parser.parse_args()
    if min(args.concurrency, args.trials) < 1:
        parser.error("--concurrency and --trials must be positive")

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
        if args.cold_prefixes:
            body["cache_salt"] = uuid.uuid4().hex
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
        row = dict(
            request_id=answer["id"],
            expected=expected,
            actual=text,
            prompt_tokens=answer["usage"]["prompt_tokens"],
            cached_tokens=answer["usage"].get("prompt_cache_hit_tokens"),
            finish_reason=choice["finish_reason"],
            passed=text.strip() == expected
            and choice["finish_reason"] == "stop"
            and finite,
        )
        if logprobs and not row["passed"]:
            row["first_tokens"] = [
                (entry["token"], entry["logprob"]) for entry in tokens[:5]
            ]
        return row

    def check(index):
        expected = str(73519246 + index)
        prompt = (
            "Records are indexed in acquisition order. " * (44 + index % 12)
            + "\nThe sample number is "
            + expected
            + ". Return only the sample number."
        )
        return send(prompt, expected, logprobs=args.logprobs)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(check, range(12 * args.trials)))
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
