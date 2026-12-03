#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure selectable context workloads on a dedicated completions server.

Uses exact token-ID prompts and per-trial cache salts. Prefix percentage denotes
the shared prompt fraction; actual cache reuse is measured from server usage.
No cache reset, development endpoints, or vLLM benchmark monkeypatching is used.
"""

# Keep tools/bisect off the module search path when invoked as a script.
# ruff: noqa: E402
import sys
from pathlib import Path

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from http.client import HTTPException
from types import MappingProxyType
from urllib.request import Request, urlopen

from tools.tests import vq2a8_benchmark_common as throughput
from tools.tests.vq2a8_benchmark_common import sse_data
from tools.tests.vq2a8_benchmark_metrics import MetricsSampler

KIBI_TOKENS = 1024
WORKLOADS = MappingProxyType(
    {
        # Preset names retain the default 1K output; values are input tokens and prefix percent.
        "1k-1k-p0": (KIBI_TOKENS, 0),
        "16k-1k-p0": (16 * KIBI_TOKENS, 0),
        "64k-1k-p0": (64 * KIBI_TOKENS, 0),
        "64k-1k-p90": (64 * KIBI_TOKENS, 90),
        "256k-1k-p90": (256 * KIBI_TOKENS, 90),
    }
)
TOKEN_SOURCE = (
    "The benchmark measures a language model serving requests with long contexts. "
    "Each request has an input prefix and a separate suffix. Mathematics physics chemistry "
    "biology engineering economics history music language research science computer storage "
    "memory network processing data examples instructions questions answers numbers 0123456789."
)
SERVER_FIELDS = ("server_running_mean", "server_running_peak", "server_waiting_mean", "server_waiting_peak")
HTTP_TIMEOUT_HELP = "Per-request HTTP socket timeout in seconds; not a wall deadline for the whole sweep"
OUTPUT_THROUGHPUT_DEFINITION = (
    "End-to-end output tokens / whole measured HTTP trial seconds, including queuing, prefill, decode and delivery; "
    "not decode-only throughput"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--workloads", nargs="+", choices=tuple(WORKLOADS), default=list(WORKLOADS))
    parser.add_argument(
        "--output-len", type=int, default=KIBI_TOKENS, help="Output tokens for every selected workload (default: 1024)"
    )
    parser.add_argument("--metrics-interval", type=float, default=0.5)
    parser.add_argument("--help", "-h", action="store_true")
    extra, remaining = parser.parse_known_args(argv)
    if extra.help:
        parser.print_help()
        print("\nCommon options (input lengths come from --workloads; output defaults to 1024):")
        throughput.parse_args(["--help"], timeout_help=HTTP_TIMEOUT_HELP)
    if any(option.split("=", 1)[0] == "--input-len" for option in remaining):
        parser.error("Select --workloads instead of overriding --input-len")
    args = throughput.parse_args([*remaining, "--output-len", str(extra.output_len)], timeout_help=HTTP_TIMEOUT_HELP)
    if len(set(extra.workloads)) != len(extra.workloads):
        parser.error("--workloads must be distinct")
    if not math.isfinite(extra.metrics_interval) or extra.metrics_interval < 0.1:
        parser.error("--metrics-interval must be finite and >=0.1 seconds")
    if any(WORKLOADS[name][1] for name in extra.workloads) and args.num_warmups < 1:
        parser.error("p90 workloads require --num-warmups >=1 per DP engine")
    args.workloads = extra.workloads
    args.metrics_interval = extra.metrics_interval
    args.require_concurrency_trace = True
    return args


def workload_label(name, output_len):
    input_label, _, cache_label = name.split("-")
    output_label = f"{output_len // KIBI_TOKENS}k" if output_len % KIBI_TOKENS == 0 else str(output_len)
    return f"{input_label}-{output_label}-{cache_label}"


def json_request(base_url, endpoint, payload=None, *, timeout=30):
    request = Request(
        base_url + endpoint,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def preflight(args):
    """Check live model identity and context before constructing long requests."""
    snapshot = json_request(args.base_url, "/v1/models")
    models = snapshot.get("data") if isinstance(snapshot, dict) else None
    if not isinstance(models, list) or any(not isinstance(entry, dict) for entry in models):
        raise ValueError("Invalid /v1/models response")
    matches = [entry for entry in models if entry.get("id") == args.model]
    if len(matches) != 1 or matches[0].get("root") != args.tokenizer:
        raise ValueError("Served model id/root must match --model and --tokenizer (the checkpoint path)")
    tokenized = json_request(
        args.base_url, "/tokenize", {"model": args.model, "prompt": TOKEN_SOURCE, "add_special_tokens": False}
    )
    if not isinstance(tokenized, dict):
        raise ValueError("Invalid /tokenize response")
    tokens = tokenized.get("tokens")
    if (
        not isinstance(tokens, list)
        or not tokens
        or any(type(token) is not int or token < 0 for token in tokens)
        or type(tokenized.get("count")) is not int
        or tokenized["count"] != len(tokens)
    ):
        raise ValueError("Invalid server /tokenize response")
    required = max(WORKLOADS[name][0] for name in args.workloads) + args.output_len
    context = tokenized.get("max_model_len")
    if type(context) is not int or context < required:
        raise ValueError(f"Server max_model_len={context}; selected workloads require at least {required}")
    pool = tuple(dict.fromkeys(tokens))
    if len(pool) < 16:
        raise ValueError("Server tokenizer returned too few distinct tokens for synthetic prompts")
    return snapshot, tokenized, pool


def make_prompt(pool, prefix, length, index, seed):
    """Preserve exactly P prefix tokens; distinguish suffixes before their first block."""
    suffix_length = length - len(prefix)
    if suffix_length < 8 or not 0 <= index < len(pool) ** 8:
        raise ValueError("Request index must fit in the eight-token unique suffix marker")
    marker = []
    remainder = index
    for _ in range(8):
        marker.append(pool[remainder % len(pool)])
        remainder //= len(pool)
    suffix = random.Random(seed + index).choices(pool, k=suffix_length - len(marker))
    return [*prefix, *marker, *suffix]


def request_body(args, prompt, output_len, salt):
    return json.dumps(
        {
            "model": args.model,
            "prompt": prompt,
            "max_tokens": output_len,
            "temperature": 0,
            "seed": args.seed,
            "ignore_eos": True,
            "add_special_tokens": False,
            "skip_special_tokens": False,
            "cache_salt": salt,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        separators=(",", ":"),
    ).encode("utf-8")


def measure_request(args, body, *, rank=None, require_text=True, opener=urlopen, clock=time.perf_counter):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if rank is not None:
        headers["X-data-parallel-rank"] = str(rank)
    request = Request(args.base_url + "/v1/completions", data=body, headers=headers)
    started = clock()
    first = last = usage = finish_reason = None
    done = False
    with opener(request, timeout=args.timeout) as response:
        if response.headers.get("Content-Type", "").split(";", 1)[0].strip() != "text/event-stream":
            raise ValueError("Expected an SSE completions response")
        for data in sse_data(response):
            if data.strip() == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if not isinstance(event, dict):
                raise ValueError("Invalid SSE completion payload")
            if event.get("error") is not None:
                raise ValueError(f"Server stream error: {event['error']}")
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("Expected one completion per request")
            if choices:
                choice = choices[0]
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise ValueError("Unexpected streamed choice")
                content = choice.get("text", "")
                if not isinstance(content, str):
                    raise ValueError("Completion text must be a string")
                if content:
                    last = clock()
                    if first is None:
                        first = last
                finish_reason = choice.get("finish_reason") or finish_reason
            if event.get("usage") is not None:
                if not isinstance(event["usage"], dict):
                    raise ValueError("Invalid token usage payload")
                usage = event["usage"]
    ended = clock()
    if not done or (require_text and first is None) or not isinstance(usage, dict) or finish_reason != "length":
        raise ValueError("Incomplete stream, missing token usage, or output stopped before max_tokens")
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    prompt_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if (
        type(prompt_tokens) is not int
        or prompt_tokens < 1
        or type(output_tokens) is not int
        or output_tokens < 1
        or type(cached) is not int
        or not 0 <= cached <= prompt_tokens
    ):
        raise ValueError("Missing/invalid token usage; start server with --enable-prompt-tokens-details")
    return {
        "start_time": started,
        "latency": ended - started,
        "ttft_ms": (first - started) * 1000 if first is not None else None,
        "tpot_ms": (last - first) * 1000 / (output_tokens - 1) if output_tokens > 1 and first is not None else 0.0,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def result_from_requests(args, requests, duration):
    """Emit the same count/latency schema as the existing throughput validator."""
    ttfts = [request["ttft_ms"] for request in requests]
    tpots = [request["tpot_ms"] for request in requests]
    output_tokens = sum(request["output_tokens"] for request in requests)
    return {
        "model_id": args.model,
        "completed": len(requests),
        "failed": 0,
        "duration": duration,
        "total_output_tokens": output_tokens,
        "output_throughput": output_tokens / duration,
        "output_throughput_definition": OUTPUT_THROUGHPUT_DEFINITION,
        "request_throughput": len(requests) / duration,
        "input_lens": [request["prompt_tokens"] for request in requests],
        "output_lens": [request["output_tokens"] for request in requests],
        "errors": [""] * len(requests),
        "start_times": [request["start_time"] for request in requests],
        "latencies": [request["latency"] for request in requests],
        "mean_ttft_ms": statistics.mean(ttfts),
        "p99_ttft_ms": percentile(ttfts, 0.99),
        "mean_tpot_ms": statistics.mean(tpots),
        "p99_tpot_ms": percentile(tpots, 0.99),
        "p99_e2el_ms": percentile([request["latency"] * 1000 for request in requests], 0.99),
        "requests": requests,
    }


def cache_measurement(requests, input_len, prefix_len):
    if any(request["prompt_tokens"] != input_len for request in requests):
        raise ValueError("Server input token count differs from the exact workload length")
    cached = [request["cached_tokens"] for request in requests]
    if any(count > prefix_len for count in cached):
        raise ValueError("Cache reused tokens beyond the intended shared prefix (trial contamination)")
    if prefix_len and not any(cached):
        raise ValueError("Warm prefix workload had zero cache hits; verify APC, DP routing and KV capacity")
    total = input_len * len(requests)
    return {
        "actual_prefix_cache_ratio": sum(cached) / total,
        "cached_input_tokens": sum(cached),
        "uncached_input_tokens": total - sum(cached),
        "min_cached_tokens": min(cached),
        "max_cached_tokens": max(cached),
        "zero_hit_requests": sum(count == 0 for count in cached),
    }


def run_trial(args, pool, prefix_len, concurrency, path):
    count = throughput.requests_per_trial(args, concurrency)
    salt = uuid.uuid4().hex
    prefix = random.Random(args.seed).choices(pool, k=prefix_len)
    # Prepare/serialize all prompts before timing; avoid tokenization and JSON CPU
    # work in the request scheduler. Memory use grows with request count and length.
    bodies = [
        request_body(
            args,
            make_prompt(pool, prefix, args.input_len, index + 1, args.seed),
            args.output_len,
            salt if prefix_len else f"{salt}-{index}",
        )
        for index in range(count)
    ]
    warmups = []
    for rank in range(args.dp):
        for index in range(args.num_warmups):
            warm_prompt = prefix or make_prompt(pool, [], args.input_len, 0, args.seed)
            warm_salt = salt if prefix_len else f"{salt}-warm-{rank}-{index}"
            # A single byte-fallback token can have no printable text. Warmup
            # validates usage rather than requiring a text-based TTFT sample.
            result = measure_request(args, request_body(args, warm_prompt, 1, warm_salt), rank=rank, require_text=False)
            if result["prompt_tokens"] != len(warm_prompt) or result["output_tokens"] != 1:
                raise ValueError("Warmup token counts differ from the requested prefix")
            warmups.append({"rank": rank, **result})
    throughput.write_json(path.with_suffix(".warmup.json"), {"cache_salt": salt, "requests": warmups})
    print(f"  C={concurrency}: warmed {len(warmups)} requests, sending {count} measured requests", flush=True)
    with (
        MetricsSampler(
            args.base_url,
            args.model,
            expected_engines=args.dp,
            interval=args.metrics_interval,
            snapshot_path=path.with_suffix(".metrics.jsonl"),
        ) as sampler,
        ThreadPoolExecutor(max_workers=concurrency) as executor,
    ):
        started = time.perf_counter()
        futures = {executor.submit(measure_request, args, body): index for index, body in enumerate(bodies)}
        completed = {}
        try:
            for future in as_completed(futures):
                completed[futures[future]] = future.result()
        except (OSError, ValueError, RuntimeError, HTTPException, KeyboardInterrupt) as error:
            for future in futures:
                future.cancel()
            throughput.write_json(
                path,
                {
                    "valid": False,
                    "error": f"{type(error).__name__}: {error}",
                    "cache_salt": salt,
                    "completed_before_failure": completed,
                },
            )
            raise
        requests = [completed[index] for index in range(count)]
        ended = time.perf_counter()
    result = result_from_requests(args, requests, ended - started)
    result["cache_salt"] = salt
    result["server_metrics"] = sampler.summary(started, ended)
    throughput.write_json(path, result)
    metrics = throughput.validate_result(result, args, concurrency)
    metrics.update(cache_measurement(requests, args.input_len, prefix_len))
    metrics["server_metrics_status"] = result["server_metrics"]["availability"]
    metrics.update({field: result["server_metrics"].get(field) for field in SERVER_FIELDS})
    return metrics


def workload_summary(args, runs):
    report = throughput.summarize(args, runs)
    for row in report["by_concurrency"]:
        valid = [run for run in runs if run["valid"] and run["concurrency"] == row["concurrency"]]
        for field in ("actual_prefix_cache_ratio", *SERVER_FIELDS):
            values = [run[field] for run in valid if run.get(field) is not None]
            row[f"median_{field}"] = statistics.median(values) if len(values) == args.repeats else None
        row["server_metrics_repeats"] = sum(run.get("server_metrics_status") == "available" for run in valid)
        statuses = [run.get("server_metrics_status") for run in valid]
        row["server_metrics_status"] = (
            "available"
            if len(statuses) == args.repeats and all(status == "available" for status in statuses)
            else "partial"
            if any(status in ("available", "partial") for status in statuses)
            else "unavailable"
        )
    return report


def write_reports(directory, reports, args):
    summary = {
        "complete": len(reports) == len(args.workloads) and all(report["complete"] for report in reports),
        "prefix_cache_definition": "Target shared input fraction; actual cached tokens come from per-request usage",
        "client_concurrency_interval": "HTTP send through response close after DONE (including server queuing)",
        "output_throughput_definition": OUTPUT_THROUGHPUT_DEFINITION,
        "model_path": args.tokenizer,
        "workloads": reports,
    }
    throughput.write_json(directory / "summary.json", summary)
    rows = [
        {
            "workload": report["workload"],
            "workload_preset": report["workload_preset"],
            "input_tokens": report["input_tokens"],
            "output_tokens": report["output_tokens"],
            "target_prefix_cache_ratio": report["target_prefix_cache_ratio"],
            **row,
        }
        for report in reports
        for row in report["by_concurrency"]
    ]
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Run the workload sweep and persist each trial before continuing or reporting failure."""
    args = parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "workloads": {
                        workload_label(name, args.output_len): {
                            "input_tokens": WORKLOADS[name][0],
                            "output_tokens": args.output_len,
                            "prefix_tokens": WORKLOADS[name][0] * WORKLOADS[name][1] // 100,
                        }
                        for name in args.workloads
                    },
                    "required_max_model_len": max(WORKLOADS[name][0] for name in args.workloads) + args.output_len,
                    "parallel_mode": args.parallel_mode,
                    "tp": args.tp,
                    "dp": args.dp,
                    "ep_size": args.ep_size,
                    "global_sequence_cap": args.global_sequence_cap,
                    "concurrency": args.concurrency,
                    "dp_engines_to_warm": args.dp,
                    "scope": "Plan only; no server or NPU validation",
                },
                indent=2,
            )
        )
        return 0
    directory = args.result_dir.resolve() / "long-context"
    directory.mkdir(parents=True, exist_ok=False)
    reports = []
    try:
        context = throughput.runtime_context(args)
        models, tokenized, pool = preflight(args)
        throughput.write_json(directory / "models.json", models)
        if context is not None:
            (directory / "service-runtime.json").write_bytes(context["raw_record"])
        throughput.write_json(
            directory / "manifest.json",
            {
                "created_utc": datetime.now(UTC).isoformat(),
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                },
                "client_environment": throughput.client_metadata(),
                "tokenization": tokenized,
                "token_pool_sha256": hashlib.sha256(json.dumps(pool).encode()).hexdigest(),
                "server_runtime": context["record"] if context is not None else None,
                "scope": "Synthetic HTTP delivery performance; declared topology; no kernel execution certification",
                "timing_scope": (
                    "Client concurrency and E2EL include final usage/DONE delivery; TPOT uses first/last text"
                ),
                "output_throughput_definition": OUTPUT_THROUGHPUT_DEFINITION,
            },
        )
        for name in args.workloads:
            trial_args = copy.copy(args)
            trial_args.input_len, percentage = WORKLOADS[name]
            label = workload_label(name, trial_args.output_len)
            prefix_len = trial_args.input_len * percentage // 100
            workload_dir = directory / label
            workload_dir.mkdir()
            runs = []
            reports.append({})
            for repeat in range(1, args.repeats + 1):
                for concurrency in args.concurrency:
                    path = workload_dir / f"c{concurrency}-r{repeat}.json"
                    run = {
                        "concurrency": concurrency,
                        "repeat": repeat,
                        "valid": False,
                        "num_prompts": throughput.requests_per_trial(args, concurrency),
                        "result_file": str(path),
                    }
                    print(f"{label}: repeat={repeat}, C={concurrency}", flush=True)
                    try:
                        run.update(run_trial(trial_args, pool, prefix_len, concurrency, path))
                        run["valid"] = True
                    except (OSError, ValueError, RuntimeError, HTTPException, KeyboardInterrupt) as error:
                        run["error"] = f"{type(error).__name__}: {error}"
                    runs.append(run)
                    reports[-1] = {
                        "workload": label,
                        "workload_preset": name,
                        "input_tokens": trial_args.input_len,
                        "output_tokens": trial_args.output_len,
                        "target_prefix_cache_ratio": percentage / 100,
                        "shared_prefix_tokens": prefix_len,
                        **workload_summary(trial_args, runs),
                    }
                    write_reports(directory, reports, args)
                    if not run["valid"]:
                        print(f"Stopped: {run['error']}; results: {directory}", file=sys.stderr)
                        return 1
                    print(
                        f"  QPS={run['qps']:.4f}, E2E output TPS={run['output_throughput']:.2f}, "
                        f"cache hit={run['actual_prefix_cache_ratio']:.2%}, "
                        f"client concurrency mean/peak={run['client_concurrency_mean']:.2f}/"
                        f"{run['client_concurrency_peak']}, server metrics={run['server_metrics_status']}",
                        flush=True,
                    )
    except (OSError, ValueError, RuntimeError, HTTPException, KeyboardInterrupt) as error:
        throughput.write_json(
            directory / "failure.json", {"complete": False, "error": f"{type(error).__name__}: {error}"}
        )
        print(f"Stopped: {error}; results: {directory}", file=sys.stderr)
        return 1
    print(f"Results: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
