#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Reproduce output drift between cold, warm, and concurrent requests.

Use --require-stop for accuracy checks. For a finite answer set, repeat
--choice for each allowed answer. With --reasoning-end-token-id, the first
request reasons freely and the second continues from those token IDs using
the remaining budget. This changes the generation protocol. Keep unconstrained
runs as controls when investigating recurrent state or sampling differences.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=520)
    parser.add_argument("--leading-marker", default="")
    parser.add_argument("--serial-requests", type=int, default=3)
    parser.add_argument("--concurrent-requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--question", default="Give the capital of France.")
    parser.add_argument(
        "--choice", action="append", help="Repeat to constrain the final response to one of these strings."
    )
    parser.add_argument(
        "--reasoning-end-token-id",
        type=int,
        help="Generate freely through this token, then constrain only the final choice on a second request.",
    )
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument(
        "--require-stop", action="store_true", help="Fail on length-capped responses even when the texts match."
    )
    parser.add_argument(
        "--detect-repetition",
        type=int,
        nargs=2,
        metavar=("MAX_PATTERN_SIZE", "MIN_COUNT"),
        help="Ask vLLM to detect repeated token sequences and fail the run on detection.",
    )
    args = parser.parse_args()
    if args.detect_repetition:
        size, count = args.detect_repetition
        if size < 1 or count < 2:
            parser.error("Repetition detection requires a positive size and a count of at least two.")
    if args.reasoning_end_token_id is not None and (args.reasoning_end_token_id < 0 or not args.choice):
        parser.error("A nonnegative reasoning boundary requires --choice.")
    return args


def main() -> int:
    args = parse_args()
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    prompt = args.leading_marker + "Async prefix cache validation. " * args.repeats + "\n" + args.question
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 0,
        "max_tokens": args.max_tokens,
    }

    boundary = args.reasoning_end_token_id
    if boundary is not None:
        payload.update(stop_token_ids=[boundary], include_stop_str_in_output=True, return_token_ids=True)
    elif args.choice:
        payload["structured_outputs"] = {"choice": args.choice}
    if args.detect_repetition:
        size, count = args.detect_repetition
        payload["repetition_detection"] = {"max_pattern_size": size, "min_count": count}

    def post(endpoint: str, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        http_request = urllib_request.Request(
            endpoint,
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib_request.urlopen(http_request, timeout=args.timeout) as response:
                return response.status, json.load(response)
        except urllib_error.HTTPError as response:
            return response.code, json.load(response)

    def request(index: int, phase: str) -> dict[str, Any]:
        start = time.perf_counter()
        status, data = post(url, payload)
        choice = (data.get("choices") or [{}])[0]
        prompt_tokens = (data.get("usage") or {}).get("prompt_tokens")
        reasoning_tokens = 0
        if boundary is not None and status == 200:
            # Reuse exact IDs so retokenization cannot change the cached prefix.
            prefix = data.get("prompt_token_ids")
            generated = choice.get("token_ids") or []
            reasoning_tokens = len(generated)
            if (
                not prefix
                or not generated
                or generated[-1] != boundary
                or choice.get("finish_reason") != "stop"
                or choice.get("stop_reason") != boundary
                or reasoning_tokens >= args.max_tokens
            ):
                data = {"error": "Reasoning did not reach its boundary with a remaining answer budget."}
            else:
                status, data = post(
                    f"{args.base_url.rstrip('/')}/v1/completions",
                    {
                        "model": args.model,
                        "prompt": prefix + generated,
                        "structured_outputs": {"choice": args.choice},
                        "max_tokens": args.max_tokens - reasoning_tokens,
                        "temperature": 0,
                        "seed": 0,
                    },
                )
                choice = (data.get("choices") or [{}])[0]
        text = choice.get("text") if boundary is not None else choice.get("message", {}).get("content")
        return {
            "phase": phase,
            "index": index,
            "status": status,
            "elapsed_seconds": round(time.perf_counter() - start, 4),
            "text": text,
            "reasoning_tokens": reasoning_tokens,
            "cached_tokens": ((data.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"),
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": prompt_tokens,
            "error": data.get("error"),
        }

    rows = [request(index, "serial") for index in range(args.serial_requests)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrent_requests) as executor:
        rows.extend(
            executor.map(
                lambda index: request(index, "concurrent"),
                range(args.concurrent_requests),
            )
        )

    outputs = {row["text"] for row in rows}
    valid = bool(rows) and all(
        row["status"] == 200
        and not row["error"]
        and isinstance(row["text"], str)
        and (not args.require_stop or row["text"].strip())
        and (not args.choice or (row["finish_reason"] == "stop" and row["text"] in args.choice))
        and row["stop_reason"] != "repetition_detected"
        and (row["finish_reason"] == "stop" or (not args.require_stop and row["finish_reason"] == "length"))
        for row in rows
    )
    report = {
        "valid": valid,
        "repeats": args.repeats,
        "leading_marker": args.leading_marker,
        "consistent": len(outputs) == 1,
        "distinct_outputs": sorted(outputs, key=repr),
        "requests": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if valid and report["consistent"] else 1


if __name__ == "__main__":
    sys.exit(main())
