# SPDX-License-Identifier: Apache-2.0
"""Measure one GLM-5.1 TP8 server on the local A2 node. See GLM5.md section 7.2."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Barrier, Event
from time import perf_counter, sleep
from urllib.request import ProxyHandler, Request, build_opener

import regex as re

from tools.mrv1_mrv2_compare import GLM_SHORT_IDS, valid_token_ids

HTTP = build_opener(ProxyHandler({}))
SHAPES = ((32, 8), (512, 16), (4096, 16))


def stream(url: str, length: int, output: int, barrier: Barrier) -> dict:
    payload = {
        "model": "glm-5.1",
        "prompt": GLM_SHORT_IDS * (length // len(GLM_SHORT_IDS)),
        "temperature": 0,
        "max_tokens": output,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    times: list[float] = []
    tokens: list[int] = []
    response_id = None
    finished = False
    saw_done = False
    usage: dict[str, int] = {}
    barrier.wait(timeout=15)
    start = perf_counter()
    with HTTP.open(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if saw_done:
                raise RuntimeError("Unexpected data after [DONE]")
            if line.strip() == b"data: [DONE]":
                saw_done = True
                continue
            now = perf_counter()
            chunk = json.loads(line[6:])
            if not chunk.get("id") or response_id not in (None, chunk["id"]):
                raise RuntimeError("Missing or inconsistent completion ID")
            response_id = chunk["id"]
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                ids = choice.get("token_ids") or []
                if finished or choice.get("index") != 0 or not valid_token_ids(ids):
                    raise RuntimeError("Unexpected choice or token IDs")
                finished = choice.get("finish_reason") == "length"
                times.extend([now] * len(ids))
                tokens.extend(ids)
    end = perf_counter()
    if not saw_done:
        raise RuntimeError("Stream closed before [DONE]")
    if (
        not finished
        or len(tokens) != output
        or usage.get("completion_tokens") != output
        or usage.get("prompt_tokens") != length
    ):
        raise RuntimeError(f"Expected {length}/{output} tokens, received {usage} and {len(tokens)} output IDs")
    if times[0] == times[-1]:
        raise RuntimeError("Cannot measure decode time from a single emission")
    return dict(response_id=response_id, start=start, first=times[0], last=times[-1], end=end, token_ids=tokens)


def sample_hbm(done: Event) -> list[list[int]]:
    samples = []
    while True:
        status = subprocess.check_output(["npu-smi", "info"], text=True, timeout=8)
        values = re.findall(r"/\s+0\s+(\d+)\s*/\s*65536", status)
        if len(values) != 8:
            raise RuntimeError("Expected eight 64 GiB A2 devices in npu-smi info")
        samples.append(list(map(int, values)))
        if done.wait(1.5):
            return samples


def metrics(rows: list[dict], length: int, output: int) -> dict:
    start = min(r["start"] for r in rows)
    first = min(r["first"] for r in rows)
    last = max(r["last"] for r in rows)
    end = max(r["end"] for r in rows)
    return {
        "ttft_ms": 1000 * median(r["first"] - r["start"] for r in rows),
        "tpot_ms": 1000 * median((r["last"] - r["first"]) / (output - 1) for r in rows),
        "e2e_ms": 1000 * median(r["end"] - r["start"] for r in rows),
        "prefill_tps": len(rows) * length / (max(r["first"] for r in rows) - start),
        "decode_tps": len(rows) * (output - 1) / (last - first),
        "output_tps": len(rows) * output / (end - start),
    }


def counters(base: str, expected: int | None = None) -> tuple[int, float]:
    """Wait for the local DP1 server to publish all completions before taking a delta."""
    for _ in range(40):
        with HTTP.open(base + "/metrics", timeout=10) as response:
            values = {
                line.partition("{")[0]: float(line.split()[-1])
                for line in response.read().decode().splitlines()
                if line.startswith(
                    (
                        "vllm:num_requests_",
                        "vllm:request_decode_time_seconds_count",
                        "vllm:request_prefill_time_seconds_sum",
                    )
                )
            }
        completed = int(values["vllm:request_decode_time_seconds_count"])
        if not (values["vllm:num_requests_running"] or values["vllm:num_requests_waiting"]):
            if expected is None or completed == expected:
                return completed, values["vllm:request_prefill_time_seconds_sum"]
        sleep(0.25)
    raise RuntimeError("Expected an idle, dedicated server with matching completion counts")


def batch(base: str, length: int, output: int, concurrency: int, *, warmup: bool = False) -> dict:
    url = base + "/v1/completions"
    completed, before = counters(base)
    barrier = Barrier(concurrency)
    done = Event()
    with ThreadPoolExecutor(max_workers=concurrency + 1) as pool:
        monitor = None if warmup else pool.submit(sample_hbm, done)
        try:
            jobs = [pool.submit(stream, url, length, output, barrier) for _ in range(concurrency)]
            rows = [job.result() for job in jobs]
        finally:
            done.set()
    _, after = counters(base, completed + concurrency)
    if monitor is None:
        return {}
    samples = monitor.result()
    return {
        "engine_prefill_ms": 1000 * (after - before) / concurrency,
        "input": length,
        "output": output,
        "concurrency": concurrency,
        "requests": rows,
        "hbm_mib": samples,
        "hbm_peak_mib": max(map(max, samples)),
        **metrics(rows, length, output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--short", action="store_true", help="only measure 32 input and 8 output tokens")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    url = f"http://127.0.0.1:{args.port}"
    for concurrency in (1, 2, 4):
        batch(url, 32, 8, concurrency, warmup=True)
    for length, output in SHAPES[:1] if args.short else SHAPES:
        for concurrency in (1, 2, 4):
            for repetition in range(1, args.repeats + 1):
                row = batch(url, length, output, concurrency)
                print(json.dumps({"repetition": repetition, **row}), flush=True)


if __name__ == "__main__":
    main()
