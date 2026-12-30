#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Closed-loop, fixed-length GSM8K sweep against a dedicated local vLLM server.

Use a separate --output-dir per server configuration. Invoke with --resume to
reuse verified points. Requires aiohttp and prometheus-client. No model imports.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import time
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from prometheus_client.parser import text_string_to_metric_families

GAUGES = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting"}
COUNTERS = {
    "vllm:generation_tokens_total": "generation_tokens",
    "vllm:request_success_total": "success",
    "vllm:spec_decode_num_drafts_total": "rounds",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted",
    "vllm:spec_decode_num_draft_tokens_total": "proposed",
    "vllm:spec_decode_num_verified_tokens_total": "verified",
}
SPEC = {"rounds", "accepted", "proposed"}
POLL_S = 0.075


def payload(model, prompt, limit):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"},
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 42,
        "max_tokens": limit,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def generate(client, model, index, prompt, limit):
    request = payload(model, prompt, limit)
    ids, text, reasoning, chunks = [], [], [], []
    finish = usage = server_metrics = request_id = prompt_ids = None
    done = False
    start = time.perf_counter()
    async with client.post("/v1/chat/completions", json=request, allow_redirects=False) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Request {index} HTTP {resp.status} {(await resp.text())[:600]}")
        # vLLM emits one SSE data line per JSON object. Empty assistant role
        # frames, usage and the [DONE] sentinel are not generated tokens.
        async for line in resp.content:
            now = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(f"Request {index} stream error {obj['error']}")
            request_id = obj.get("id") or request_id
            prompt_ids = obj.get("prompt_token_ids") or prompt_ids
            usage = obj.get("usage") or usage
            server_metrics = obj.get("metrics") or server_metrics
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                text.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                finish = choice.get("finish_reason") or finish
                token_ids = choice.get("token_ids") or []
                if token_ids:
                    ids.extend(token_ids)
                    chunks.append([(now - start) * 1000, len(token_ids)])
    end = time.perf_counter()
    if not done or not usage or finish != "length":
        raise RuntimeError(f"Request {index} incomplete stream, done={done}, {finish=}, {usage=}")
    if len(ids) != limit or usage["completion_tokens"] != limit:
        raise RuntimeError(f"Request {index} expected {limit} tokens, got {len(ids)} IDs, {usage=}")
    first, last = chunks[0][0], chunks[-1][0]
    return {
        "index": index,
        "prompt": prompt,
        "request": request,
        "request_id": request_id,
        "usage": usage,
        "server_metrics": server_metrics,
        "prompt_tokens": usage["prompt_tokens"],
        "prompt_ids": prompt_ids,
        "tokens": len(ids),
        "ids": ids,
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "finish_reason": finish,
        "start": start,
        "end": end,
        "elapsed": end - start,
        "tokens_per_second": limit / (end - start),
        "ttft_ms": first,
        "tpot_ms": (last - first) / (limit - 1) if limit > 1 else None,
        "chunks_ms_and_tokens": chunks,
    }


async def metrics(client, poll=False):
    async with client.get("/metrics", timeout=10, allow_redirects=False) as response:
        response.raise_for_status()
        body = await response.text()
    names = GAUGES if poll else {**GAUGES, **COUNTERS}
    prefixes = tuple(names)
    lines = (line for line in body.splitlines() if line.startswith(prefixes))
    values = Counter()
    for family in text_string_to_metric_families("\n".join(lines)):
        for sample in family.samples:
            if key := names.get(sample.name):
                values[key] += int(sample.value)
    required = set(GAUGES.values())
    if not poll:
        required.add("generation_tokens")
    if missing := required.difference(values):
        raise RuntimeError(f"Missing server metrics {missing}")
    return dict(values)


async def idle(client, expected=None):
    # Some engine versions publish counters shortly after sending the final event.
    deadline = time.monotonic() + 8
    while True:
        point = await metrics(client)
        generated = point["generation_tokens"]
        if expected is not None and generated > expected:
            raise RuntimeError(f"Extra server traffic or token counter mismatch {generated} > {expected}")
        if not (point["running"] or point["waiting"]) and expected in (None, generated):
            return point
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Endpoint failed to drain, expected generation_tokens={expected}, got {point}")
        await asyncio.sleep(0.1)


async def monitor(client, samples, errors):
    while True:
        await asyncio.sleep(POLL_S)
        try:
            p = await metrics(client, poll=True)
            samples.append([time.perf_counter(), p["running"], p["waiting"]])
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError) as exc:
            errors.append(repr(exc))


def distribution(summary, name, unit, samples):
    values = sorted(value for value in samples if value is not None)

    def percentile(fraction):
        pos = fraction * (len(values) - 1)
        a, b = math.floor(pos), math.ceil(pos)
        return values[a] + (values[b] - values[a]) * (pos - a)

    for label, fraction in [("avg", None), ("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]:
        value = None
        if values:
            value = statistics.fmean(values) if fraction is None else percentile(fraction)
        summary[f"{name}_{label}_{unit}"] = value


def summarize(point):
    opts = point["options"]
    rows = point["results"]
    before, after = point["counters_before"], point["counters_after"]
    keys = (before.keys() | after.keys()) & set(COUNTERS.values())
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(keys)}
    n, count = opts["concurrency"], opts["count"]
    tokens = sum(row["tokens"] for row in rows)
    if len(rows) != count or tokens != count * opts["max_tokens"]:
        raise RuntimeError("Incomplete workload")
    if min(delta.values()) < 0 or delta["generation_tokens"] != tokens:
        raise RuntimeError(f"Generation mismatch or reset, {tokens=}, {delta=}")
    if delta.get("success", count) != count:
        raise RuntimeError(f"Unexpected request count, {count=}, {delta=}")
    rounds, accepted, proposed = (delta.get(k, 0) for k in ("rounds", "accepted", "proposed"))
    if (keys & SPEC and not keys >= SPEC) or accepted > proposed or bool(rounds) != bool(proposed):
        raise RuntimeError(f"Inconsistent speculation counters {delta}")
    width = proposed / rounds if rounds else 0
    if opts["expected_width"] not in (None, width):
        raise RuntimeError(f"Expected draft width {opts['expected_width']}, got {width}")
    samples = point["samples_elapsed_running_waiting"]
    peak = max((r for _, r, _ in samples), default=None)
    if peak is not None and peak > n:
        raise RuntimeError(f"Unexpected server load, peak running {peak} > concurrency {n}")
    elapsed = max(row["end"] for row in rows) - min(row["start"] for row in rows)
    summary = {
        "concurrency": n,
        "requests": count,
        "tokens": tokens,
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "elapsed": elapsed,
        "tokens_per_second": tokens / elapsed,
        "requests_per_second": count / elapsed,
        "avg_request_tokens_per_second": statistics.fmean(row["tokens_per_second"] for row in rows),
        "verification_rounds": rounds,
        "accepted": accepted,
        "proposed": proposed,
        "draft_width": width,
        "width_matches": opts["expected_width"] in (None, width),
        "mean_acceptance_length": 1 + accepted / rounds if rounds else None,
        "acceptance_rate": accepted / proposed if proposed else None,
        "effective_length": (tokens - count) / rounds if rounds else None,
        "metric_deltas": delta,
        "counters_verified": True,
        "metric_samples": len(samples),
        "poll_errors": len(point["poll_errors"]),
        "max_running": peak,
        "max_waiting": max((w for _, _, w in samples), default=None),
        "reached_concurrency": peak == n,
    }
    distribution(summary, "latency", "s", (r["elapsed"] for r in rows))
    distribution(summary, "ttft", "ms", (r["ttft_ms"] for r in rows))
    distribution(summary, "tpot", "ms", (r["tpot_ms"] for r in rows))
    return summary


async def measure(client, opts, prompts):
    n, model, limit = opts["concurrency"], opts["model"], opts["max_tokens"]
    initial = await idle(client)
    warmup_limit = opts["warmup_tokens"]
    await asyncio.gather(
        *(generate(client, model, -1 - i, f"What is {17 + i} times 23?", warmup_limit) for i in range(n))
    )
    before = await idle(client, initial["generation_tokens"] + n * warmup_limit)
    samples, errors, rows = [], [], []
    # Each client owns its first request and takes the next available prompt
    # immediately after completion. No draining the server between waves.
    todo = iter(range(n, len(prompts)))

    async def worker(worker_id):
        index = worker_id
        while index is not None:
            row = await generate(client, model, index, prompts[index], limit)
            row["worker"] = worker_id
            rows.append(row)
            index = next(todo, None)

    timestamp = datetime.now(timezone.utc).isoformat()
    watcher = asyncio.create_task(monitor(client, samples, errors))
    try:
        await asyncio.gather(*(worker(i) for i in range(n)))
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher
    after = await idle(client, before["generation_tokens"] + limit * len(prompts))
    start = min(r["start"] for r in rows)
    for row in rows:
        row["start"] -= start
        row["end"] -= start
    point = {
        "options": opts,
        "started_utc": timestamp,
        "counters_before": before,
        "counters_after": after,
        "samples_elapsed_running_waiting": [[t - start, r, w] for t, r, w in samples],
        "poll_errors": errors,
        "results": sorted(rows, key=lambda r: r["index"]),
    }
    point["summary"] = summarize(point)
    return point


def save(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def reuse(path, opts, prompts):
    point = json.loads(path.read_text(encoding="utf-8"))
    if point["options"] != opts or point["summary"] != summarize(point):
        raise RuntimeError(f"Configuration or summary mismatch in {path}")
    for i, row in enumerate(point["results"]):
        if (
            row["index"] != i
            or row["prompt"] != prompts[i]
            or row["request"] != payload(opts["model"], prompts[i], opts["max_tokens"])
            or row["tokens"] != row["usage"]["completion_tokens"]
            or len(row["ids"]) != row["tokens"]
            or row["tokens"] != opts["max_tokens"]
            or row["finish_reason"] != "length"
        ):
            raise RuntimeError(f"Invalid result {i} in {path}")
    return point["summary"]


async def run(args, prompts):
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    config = {
        "schema": 1,
        "port": args.port,
        "model": args.model,
        "count": args.count,
        "max_tokens": args.max_tokens,
        "fixed": True,
        "seed": 42,
        "temperature": 0.0,
        "reasoning_effort": "xhigh",
        "expected_width": args.expected_width,
        "warmup_tokens": args.warmup_tokens,
        "poll_interval_s": POLL_S,
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "run_id": args.run_id,
    }
    summaries = {}
    for path in sorted(out.glob("c[0-9]*.json")):
        if not path.stem[1:].isdigit():
            continue
        if not args.resume:
            raise FileExistsError(f"{path} exists. Choose a new directory or use --resume")
        n = int(path.stem[1:])
        summaries[n] = reuse(path, {**config, "concurrency": n}, prompts)
    if summaries:
        save(out / "summary.json", [summaries[n] for n in sorted(summaries)])
    timeout = aiohttp.ClientTimeout(total=1800, sock_connect=10)
    async with aiohttp.ClientSession(f"http://127.0.0.1:{args.port}", trust_env=False, timeout=timeout) as client:
        for n in args.concurrencies:
            if n in summaries:
                print(f"Resuming, verified C={n}", flush=True)
                continue
            print(f"Starting C={n}", flush=True)
            point = await measure(client, {**config, "concurrency": n}, prompts)
            save(out / f"c{n}.json", point)
            summaries[n] = point["summary"]
            save(out / "summary.json", [summaries[k] for k in sorted(summaries)])
            print(json.dumps(summaries[n]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="q38")
    p.add_argument("--data", "--dataset", type=Path, required=True)
    p.add_argument("--concurrencies", nargs="+", type=int, default=[1, 2, 4, 6, 8, 16])
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--warmup-tokens", type=int, default=32, help="One warmup per worker per point")
    p.add_argument("--expected-width", type=int, help="Check proposals per round (0 for AR)")
    p.add_argument("--run-id", default="", help="Optional server configuration label for resume checks")
    p.add_argument("--resume", action="store_true", help="Reuse verified points in this directory")
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or min(args.max_tokens, args.warmup_tokens, args.count) < 1:
        p.error("Invalid port, request count or token count")
    if any(n < 1 or n > args.count for n in args.concurrencies):
        p.error("Require 1 <= concurrency <= count")
    if args.expected_width is not None and args.expected_width < 0:
        p.error("Expected width must be nonnegative")
    lines = args.data.read_text(encoding="utf-8").splitlines()
    if len(lines) < args.count:
        p.error(f"Dataset contains only {len(lines)} rows")
    prompts = [json.loads(line)["question"] for line in lines[: args.count]]
    if not all(isinstance(q, str) and q.strip() for q in prompts):
        p.error("Empty or invalid question")
    asyncio.run(run(args, prompts))


if __name__ == "__main__":
    main()
