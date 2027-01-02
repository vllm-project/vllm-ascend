# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Replay the 3B EPD comparison against the local services in replay_pull.md."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regex as re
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


def direct(index: int, request_id: str, *, defer: bool = False) -> dict:
    """Check a direct E to P to D handoff and keep the exact D input for replay."""
    body = payload(index)

    def send(port: int, **options) -> dict:
        with post(port, {**body, **options}, request_id) as response:
            assert response.status_code == 200, (port, response.status_code, response.text[:400])
            return response.json()

    encoder = send(ENCODER_PORT, max_tokens=1)
    assert encoder["usage"]["completion_tokens"] == 0 and encoder["choices"][0]["message"]["content"] == ""
    assert len(encoder["ec_transfer_params"]) == len(body["messages"][0]["content"]) - 1
    params = {"do_remote_decode": True, "do_remote_prefill": False}
    handoff = send(PREFILL_PORT, max_tokens=1, kv_transfer_params=params)["kv_transfer_params"]
    assert handoff["remote_block_ids"] and handoff["do_remote_prefill"]
    if not defer:
        decoded = send(DECODE_PORT, kv_transfer_params=handoff)
        baseline = send(TOPOLOGIES[0][1])
        assert decoded["choices"][0]["message"]["content"] == baseline["choices"][0]["message"]["content"]
    return {**body, "kv_transfer_params": handoff}


def check_expiry(log: Path) -> None:
    delayed = direct(42, "check-expired", defer=True)
    time.sleep(int(os.environ["VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"]) + 2)
    consumed = direct(43, "check-consumed")
    for request_id, body in (("check-expired", delayed), ("check-consumed", consumed)):
        remote = body["kv_transfer_params"]["remote_request_id"]
        with post(DECODE_PORT, body, request_id) as response:
            assert response.status_code == 500, (remote, response.status_code)
            with log.open(errors="replace") as lines:
                assert any(f"Cannot confirm pull for {remote} " in line and "EXPIRED" in line for line in lines), remote
            print("Rejected", remote, response.status_code, flush=True)
    direct(44, "check-recovered")


def stream_lines(response: requests.Response) -> Iterator[bytes]:
    """Keep every SSE body byte, including line endings, without buffering later events."""
    pending = bytearray()
    for chunk in response.iter_content(chunk_size=1):
        for part in chunk.splitlines(keepends=True):
            pending.extend(part)
            if part.endswith((b"\r", b"\n")):
                yield bytes(pending)
                pending.clear()
    if pending:
        yield bytes(pending)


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
    response_bytes = 0
    with post(port, body, request_id) as response:
        assert response.status_code == 200, (request_id, response.status_code, response.text[:400])
        if streaming:
            done = False
            for line in stream_lines(response):
                response_bytes += len(line)
                if not line.startswith(b"data:"):
                    continue
                # The space after the SSE field separator is optional.
                data = line[5:].strip()
                assert not done, f"{request_id}: data after [DONE]"
                if data == b"[DONE]":
                    done = True
                    continue
                event = json.loads(data)
                assert event["id"] == "chatcmpl-" + request_id and event.get("error") is None, event
                assert usage is None and len(event["choices"]) <= 1, event
                usage = event.get("usage")
                for choice in event["choices"]:
                    assert choice["index"] == 0 and finish is None, choice
                    part = choice["delta"].get("content") or ""
                    if part and first is None:
                        first = time.perf_counter() - start
                    text += part
                    finish = choice.get("finish_reason")
            assert done and first is not None and usage, f"{request_id}: incomplete stream"
        else:
            result = response.json()
            assert result["id"] == "chatcmpl-" + request_id and len(result["choices"]) == 1, result
            assert result.get("error") is None, result
            choice = result["choices"][0]
            text, finish, ids = choice["message"]["content"], choice["finish_reason"], choice["token_ids"]
            usage = result["usage"]
            assert choice["index"] == 0 and ids and len(ids) == usage["completion_tokens"], request_id
    assert text and finish in ("stop", "length"), request_id
    row = {
        "index": index,
        "text": text,
        "finish": finish,
        "token_ids": ids,
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "latency": time.perf_counter() - start,
        "ttft": first,
    }
    if streaming:
        row["http_body_bytes"] = {
            "request": int(response.request.headers["Content-Length"]),
            "response": response_bytes,
        }
    return row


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


def http_body_bytes(rows: list[dict], stages: dict, before: str, after: str) -> dict:
    directions = ("request", "response")

    def counters(text: str) -> tuple[dict, dict]:
        sizes: dict[tuple[str, str], int] = {}
        attempts: dict[tuple[str, str], int] = {}
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                if sample.name == "epd_requests_total":
                    values, label = attempts, "status"
                elif sample.name == "epd_stage_http_body_bytes_total":
                    values, label = sizes, "direction"
                else:
                    continue
                key = sample.labels["stage"], sample.labels[label]
                assert key not in values and sample.value >= 0 and float(sample.value).is_integer(), sample
                values[key] = int(sample.value)
        # The preceding accuracy round has already exercised every stage.
        assert set(sizes) == {(stage, direction) for stage in stages for direction in directions}, (stages, sizes)
        return sizes, attempts

    links = {"client": {d: sum(row["http_body_bytes"][d] for row in rows) for d in directions}}
    if stages:
        previous, old_attempts = counters(before)
        current, new_attempts = counters(after)
        # A late HTTP read failure can follow a valid [DONE] without recording body bytes.
        delta = {
            key: new_attempts.get(key, 0) - old_attempts.get(key, 0)
            for key in old_attempts.keys() | new_attempts.keys()
        }
        assert {key: n for key, n in delta.items() if n} == {(s, "ok"): stages[s]["count"] for s in stages}, delta
        for stage in stages:
            links[stage] = {d: current[stage, d] - previous[stage, d] for d in directions}
            assert all(size > 0 for size in links[stage].values()), (stage, links[stage])
        # This replay forwards the decoder's complete SSE events byte for byte.
        assert links["decode"]["response"] == links["client"]["response"], ("decode response size mismatch", links)
    return {**links, "total": sum(sum(link.values()) for link in links.values())}


def run_batch(name: str, port: int, streaming: bool, offset: int = 0) -> tuple[list[dict], float]:
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        start = time.perf_counter()
        futures = [pool.submit(completion, name, port, offset + i, streaming) for i in range(PROMPTS)]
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


def verify_kv_handoffs(prefill_log: Path, decode_log: Path) -> dict:
    """Match each single-rank P allocation with exactly one successful D pull."""
    expected = {
        f"chatcmpl-t3-{name}-{phase}-{index}"
        for name in ("epd", "epd-fanout")
        for phase in ("accuracy", "bench")
        for index in range(PROMPTS)
    }
    allocations = {}
    transfers = {}
    request_id = r"(chatcmpl-t3-epd-[\w-]+)"
    prefill = re.compile(r"Delaying free of (\d+) blocks for request " + request_id)
    decode = re.compile(
        rf"KV cache transfer for request {request_id} took (\d+\.\d+) ms\.(?: bytes (\d+) local_request_id (\S+))?"
    )
    with prefill_log.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            # A late D pull can still report success after P has reused the source blocks.
            assert "Force freed expired request: chatcmpl-t3-" not in line, line.strip()
            if match := prefill.search(line):
                blocks, remote_id = match.groups()
                external_id = re.sub(r"-[0-9a-f]{8}$", "", remote_id)
                assert external_id in expected and external_id not in allocations and int(blocks) > 0, remote_id
                allocations[external_id] = {"remote_id": remote_id, "blocks": int(blocks)}
    # D logs bytes before the receive ACK and final cache layout conversion.
    failed = re.compile(
        r"(?:Cannot confirm pull for |Failed to (?:transfer KV cache|reformat KV cache after all pulls) for request "
        r"|Skipping KV cache transfer for request\. remote_request_id=)chatcmpl-t3-"
    )
    with decode_log.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            assert not failed.search(line), line.strip()
            if match := decode.search(line):
                remote_id, elapsed, size, local_id = match.groups()
                assert size and int(size) > 0 and local_id, f"Incomplete KV record for {remote_id}"
                assert re.sub(r"-[0-9a-f]{8}$", "", local_id) == re.sub(r"-[0-9a-f]{8}$", "", remote_id), line
                assert remote_id not in transfers, f"Duplicate KV transfer for {remote_id}"
                transfers[remote_id] = {
                    "local_id": local_id,
                    "transfer_ms": float(elapsed),
                    "transfer_bytes": int(size),
                }
    assert allocations.keys() == expected, expected - allocations.keys()
    remote_ids = {row["remote_id"] for row in allocations.values()}
    assert transfers.keys() == remote_ids, transfers.keys() ^ remote_ids
    for row in allocations.values():
        row.update(transfers[row["remote_id"]])
    return allocations


def ec_cache_key(mm_hash: str) -> str:
    """Map a logged media ID to the v2 ECExampleConnector cache key."""
    digest = hashlib.sha256(mm_hash.encode("utf-8", "surrogatepass")).hexdigest()
    return f"id-{digest}"


def ec_file_key(path: Path) -> str:
    """Normalize vLLM 0.36's raw directory names to the v2 keys used for comparison."""
    if path.name == "encoder_cache.safetensors":
        return ec_cache_key(path.parent.name)
    return path.parent.name


def ec_file_bytes(files: set[Path]) -> int | None:
    try:
        return sum(path.stat().st_size for path in files)
    except OSError:
        # Cleanup can race this optional measurement after the consumer has read the files.
        return None


def hbm_snapshot() -> str:
    try:
        return subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"Cannot record HBM usage. Check that 'npu-smi info' works in this environment. {exc}"
        ) from exc


def replay(output: Path, cold_logs: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=False)
    if not cold_logs:
        direct(WARMUP_INDEX, "t3-cacheproof")
    summary = {}
    reference: list[dict] = []
    for group, (name, port) in enumerate(TOPOLOGIES):
        offset = 0
        if cold_logs:
            if name == "baseline":
                continue
            # Preserve the prompt and color cycles while changing each image.
            offset = 1200 * group
            reference, _ = run_batch("control", TOPOLOGIES[0][1], streaming=True, offset=offset)
            (output / f"{name}-ref.json").write_text(json.dumps(reference, indent=2))
            log = cold_logs / ("19232.log" if name == "epd-combined" else "19233.log")
            start = log.stat().st_size
            files = set((cold_logs / "ec").rglob("*.safetensors"))
        else:
            accuracy, _ = run_batch(name, port, streaming=False)
            if not reference:
                reference = accuracy
                assert len({row["text"] for row in accuracy[:4]}) == len(COLORS), "indistinguishable baseline colors"
            check_batch(accuracy, reference, output / f"{name}-accuracy.json", streaming=False)

        before, previous_hits = snapshot(output, name, port, "before")
        rows, elapsed = run_batch(f"cold-{name}" if cold_logs else name, port, streaming=True, offset=offset)
        after, current_hits = snapshot(output, name, port, "after")
        (output / f"{name}-hbm.txt").write_text(hbm_snapshot(), encoding="utf-8")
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
        latency = sorted(row["latency"] * 1000 for row in rows)
        p50_index = math.ceil(len(rows) * 0.50) - 1
        summary[name] = {
            "requests": PROMPTS,
            "concurrency": CONCURRENCY,
            "seconds": elapsed,
            "requests_per_second": PROMPTS / elapsed,
            "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / elapsed,
            "ttft_p50_ms": ttft[p50_index],
            "ttft_p99_ms": ttft[math.ceil(len(rows) * 0.99) - 1],
            "latency_p50_ms": latency[p50_index],
            "stages": stages,
            "http_body_bytes": http_body_bytes(rows, stages, before, after),
            "external_kv_hit_tokens": hits,
        }
        if cold_logs:
            fresh = set((cold_logs / "ec").rglob("*.safetensors")) - files
            with log.open("rb") as consumer:
                consumer.seek(start)
                reads = re.findall(
                    r"Success load encoder cache for hash (\S+)", consumer.read().decode(errors="replace")
                )
            keys = sorted(map(ec_file_key, fresh))
            assert len(keys) == len(set(keys)) == PROMPTS and keys == sorted(map(ec_cache_key, reads)), (
                name,
                keys,
                reads,
            )
            summary[name].update(ec_files=keys, ec_reads=reads, ec_bytes=ec_file_bytes(fresh))
        print(name, json.dumps(summary[name]), flush=True)
        (output / "serving-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so all replay assertions are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for results and snapshots")
    parser.add_argument("--kv-logs", type=Path, help="Fresh directory with P and D INFO logs for this run")
    parser.add_argument("--check-recovery", action="store_true", help="Also check cold EC loads and late KV pulls")
    args = parser.parse_args()
    if args.check_recovery and not args.kv_logs:
        parser.error("--check-recovery requires --kv-logs")
    replay(args.output)
    if args.kv_logs:
        handoffs = verify_kv_handoffs(args.kv_logs / f"{PREFILL_PORT}.log", args.kv_logs / f"{DECODE_PORT}.log")
        (args.output / "kv-handoffs.json").write_text(json.dumps(handoffs, indent=2, sort_keys=True), encoding="utf-8")
        if args.check_recovery:
            replay(args.output / "cold", args.kv_logs)
            check_expiry(args.kv_logs / f"{DECODE_PORT}.log")
