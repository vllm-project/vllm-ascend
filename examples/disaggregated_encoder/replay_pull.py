# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Replay the 3B EPD comparison against the local services in replay_pull.md."""

import argparse
import base64
import io
import json
import math
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families

from tools.epd_bench import parse_proxy_metrics_delta

HOST = "http://127.0.0.1"
TOPOLOGIES = (("baseline", 19230), ("epd-combined", 19235), ("epd", 19236), ("epd-fanout", 19238))
ENCODER_PORT, PREFILL_PORT, DECODE_PORT = 19231, 19233, 19234
COLORS = ("red", "blue", "green", "yellow")
PROMPTS = 16
CONCURRENCY = 4
WARMUP_INDEX = 59644  # The original two-image handoff probe, outside the measured inputs.
POST_TIMEOUT = (5, 75)


def image_item(color: str, index: int) -> dict:
    image = Image.new("RGB", (224, 224), color)
    image.putpixel((0, 0), (index % 256, index // 256, 39))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def payload(index: int) -> dict:
    content: str | list[dict]
    if index % 6 == 5:
        content = "Count from one to ten in English."
    else:
        content = [image_item(COLORS[index % len(COLORS)], index)]
        prompt = "Name the solid color of this image. Answer with one word."
        if index % 6 == 4:
            content.append(image_item("blue", index + 1))
            prompt = "Name the colors of the two images in order, separated by a comma."
        content.append({"type": "text", "text": prompt})
    return {
        "model": "t3-vl",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 12,
        "messages": [{"role": "user", "content": content}],
    }


def post(port: int, body: dict, request_id: str) -> requests.Response:
    return requests.post(
        f"{HOST}:{port}/v1/chat/completions",
        json=body,
        headers={"x-request-id": request_id},
        stream=body.get("stream", False),
        timeout=POST_TIMEOUT,
        allow_redirects=False,
    )


def warm_up() -> None:
    """Prime the standalone model and check one direct E to P to D handoff."""
    body = payload(WARMUP_INDEX)

    def send(port: int, **options) -> dict:
        with post(port, {**body, **options}, "t3-cacheproof") as response:
            assert response.status_code == 200, (port, response.status_code, response.text[:400])
            return response.json()

    encoder = send(ENCODER_PORT, max_tokens=1)
    assert encoder["usage"]["completion_tokens"] == 0 and encoder["choices"][0]["message"]["content"] == ""
    assert len(encoder["ec_transfer_params"]) == 2
    params = {"do_remote_decode": True, "do_remote_prefill": False}
    handoff = send(PREFILL_PORT, max_tokens=1, kv_transfer_params=params)["kv_transfer_params"]
    assert handoff["remote_block_ids"] and handoff["do_remote_prefill"]
    decoded = send(DECODE_PORT, kv_transfer_params=handoff)
    baseline = send(TOPOLOGIES[0][1])
    assert decoded["choices"][0]["message"]["content"] == baseline["choices"][0]["message"]["content"]


def completion(name: str, port: int, index: int, streaming: bool) -> dict:
    request_id = f"t3-{name}-{'bench' if streaming else 'accuracy'}-{index}"
    start = time.perf_counter()
    body = {**payload(index), "stream": streaming}
    if streaming:
        body["stream_options"] = {"include_usage": True}
    else:
        body["return_token_ids"] = True
    text = ""
    finish = usage = first = ids = None
    with post(port, body, request_id) as response:
        assert response.status_code == 200, (request_id, response.status_code, response.text[:400])
        if streaming:
            done = False
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                assert not done, f"{request_id}: data after [DONE]"
                if line == b"data: [DONE]":
                    done = True
                    continue
                event = json.loads(line[6:])
                assert event["id"] == "chatcmpl-" + request_id, event
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    part = choice["delta"].get("content") or ""
                    if part and first is None:
                        first = time.perf_counter() - start
                    text += part
                    finish = choice.get("finish_reason") or finish
            assert done and first is not None and usage, f"{request_id}: incomplete stream"
        else:
            result = response.json()
            assert result["id"] == "chatcmpl-" + request_id and len(result["choices"]) == 1, result
            choice = result["choices"][0]
            text, finish, ids = choice["message"]["content"], choice["finish_reason"], choice["token_ids"]
            usage = result["usage"]
            assert ids, request_id
    assert text and finish, request_id
    return {
        "index": index,
        "text": text,
        "finish": finish,
        "token_ids": ids,
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "latency": time.perf_counter() - start,
        "ttft": first,
    }


def snapshot(output: Path, name: str, port: int, phase: str) -> tuple[str, float]:
    def scrape(target: int, label: str) -> str:
        with requests.get(f"{HOST}:{target}/metrics", timeout=5) as response:
            response.raise_for_status()
            (output / f"{name}-{label}-{phase}.txt").write_text(response.text, encoding="utf-8")
            return response.text

    metrics = scrape(port, "metrics")
    decoder = scrape(DECODE_PORT, "decoder")
    hits = sum(
        sample.value
        for family in text_string_to_metric_families(decoder)
        for sample in family.samples
        if sample.name == "vllm:external_prefix_cache_hits_total"
    )
    return metrics, hits


def run_batch(name: str, port: int, streaming: bool) -> tuple[list[dict], float]:
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        start = time.perf_counter()
        futures = [pool.submit(completion, name, port, i, streaming) for i in range(PROMPTS)]
        rows = [future.result() for future in futures]
        return rows, time.perf_counter() - start


def check_batch(rows: list[dict], reference: list[dict], path: Path, *, streaming: bool) -> None:
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    keys: tuple[str, ...] = ("index", "text", "finish", "prompt_tokens", "output_tokens")
    if not streaming:
        keys += ("token_ids",)
    for actual, expected in zip(rows, reference, strict=True):
        for key in keys:
            assert actual[key] == expected[key], (path.name, actual["index"], key, actual[key], expected[key])


def replay(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    warm_up()
    summary = {}
    reference: list[dict] = []
    for name, port in TOPOLOGIES:
        accuracy, _ = run_batch(name, port, streaming=False)
        if not reference:
            reference = accuracy
            assert len({row["text"] for row in accuracy[:4]}) == len(COLORS), "indistinguishable baseline colors"
        check_batch(accuracy, reference, output / f"{name}-accuracy.json", streaming=False)

        before, previous_hits = snapshot(output, name, port, "before")
        rows, elapsed = run_batch(name, port, streaming=True)
        after, current_hits = snapshot(output, name, port, "after")
        memory = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
        (output / f"{name}-hbm.txt").write_text(memory, encoding="utf-8")
        check_batch(rows, reference, output / f"{name}-stream.json", streaming=True)
        stages = parse_proxy_metrics_delta(before, after) if name != "baseline" else {}
        hits = current_hits - previous_hits
        if name != "baseline":
            counts = {"encode": 16 if name == "epd-fanout" else 14, "decode": PROMPTS}
            if name != "epd-combined":
                counts["prefill"] = PROMPTS
                assert hits > 0, f"{name}: no external KV hits"
            assert {key: value["count"] for key, value in stages.items()} == counts, (name, stages)
        ttft = sorted(row["ttft"] * 1000 for row in rows)
        summary[name] = {
            "requests": PROMPTS,
            "concurrency": CONCURRENCY,
            "seconds": elapsed,
            "requests_per_second": PROMPTS / elapsed,
            "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / elapsed,
            "ttft_p50_ms": ttft[math.ceil(PROMPTS * 0.50) - 1],
            "ttft_p99_ms": ttft[math.ceil(PROMPTS * 0.99) - 1],
            "latency_p50_ms": statistics.median(row["latency"] * 1000 for row in rows),
            "stages": stages,
            "external_kv_hit_tokens": hits,
        }
        print(name, json.dumps(summary[name]), flush=True)
        (output / "serving-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so all replay assertions are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for results and snapshots")
    replay(parser.parse_args().output)
