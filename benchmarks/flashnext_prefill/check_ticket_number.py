# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the 319-row Flash-Next NVFP4 digit-repetition regression over HTTP."""

import argparse
import json
import uuid
from itertools import groupby
from pathlib import Path

from measure_prefill import request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3.8-flash-next-nvfp4")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    chat = json.loads(Path(__file__).with_name("ticket_number.json").read_text())
    base = args.base_url.rstrip("/")
    with request(base, "/tokenize", dict(chat, model=args.model)) as response:
        ids = json.load(response)["tokens"]
    if len(ids) != 319:
        parser.exit(2, f"Expected the 319-token Flash-Next fixture, got {len(ids)}.\n")

    # Passing the rendered IDs through completions avoids chat prefix boundaries
    # splitting the exact prefill shape that exposed the missed sigmoid.
    passed = True
    for trial in range(1, args.trials + 1):
        body = {
            "model": args.model,
            "prompt": ids,
            "temperature": 0,
            "max_tokens": 256,
            "cache_salt": uuid.uuid4().hex,
        }
        with request(base, "/v1/completions", body) as response:
            result = json.load(response)
        choice = result["choices"][0]
        text = choice["text"]
        ok = text.strip() == "67382451" and choice["finish_reason"] == "stop"
        digit_runs = (
            len(list(run)) for digit, run in groupby(text) if digit in "0123456789"
        )
        print(
            json.dumps(
                {
                    "trial": trial,
                    "passed": ok,
                    "text": text,
                    "longest_same_digit_run": max(digit_runs, default=0),
                    "finish_reason": choice["finish_reason"],
                    "usage": result["usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
