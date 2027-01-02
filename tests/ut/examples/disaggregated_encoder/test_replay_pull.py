# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from examples.disaggregated_encoder import replay_pull as replay
from examples.disaggregated_encoder.disagg_epd_proxy import ProxyStats
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.36.0"):
    from vllm.distributed.ec_transfer.ec_connector.example.connector import ECExampleConnector
else:
    from vllm.distributed.ec_transfer.ec_connector.example_connector import ECExampleConnector


def test_ec_cache_key_matches_connector(tmp_path):
    connector = object.__new__(ECExampleConnector)
    connector._storage_path = str(tmp_path)
    mm_hash = "content:abc123"
    path = Path(connector._generate_filename_debug(mm_hash, create_folder=False))
    assert path.parent.parent == tmp_path.resolve()
    assert replay.ec_file_key(path) == replay.ec_cache_key(mm_hash)


@pytest.fixture
def handoff_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "PROMPTS", 1)
    prefill = tmp_path / "19233.log"
    decode = tmp_path / "19234.log"
    requests = [
        "chatcmpl-t3-cacheproof",
        "chatcmpl-t3-epd-accuracy-0",
        "chatcmpl-t3-epd-bench-0-1234abcd",
        "chatcmpl-t3-epd-fanout-accuracy-0",
        "chatcmpl-t3-epd-fanout-bench-0",
    ]
    prefill.write_text("".join(f"INFO Delaying free of 3 blocks for request {rid}\n" for rid in requests))
    decode.write_text(
        "".join(
            f"INFO KV cache transfer for request {rid} took 1.23 ms. bytes 4096 local_request_id "
            f"{rid.removesuffix('-1234abcd')}-87654321 local_ip localhost\n"
            for rid in reversed(requests)
        )
    )
    return prefill, decode


def test_match_handoffs_in_any_order(handoff_logs):
    rows = replay.verify_kv_handoffs(*handoff_logs)
    assert len(rows) == 4
    assert rows["chatcmpl-t3-epd-bench-0"] == {
        "remote_id": "chatcmpl-t3-epd-bench-0-1234abcd",
        "local_id": "chatcmpl-t3-epd-bench-0-87654321",
        "blocks": 3,
        "transfer_ms": 1.23,
        "transfer_bytes": 4096,
    }


@pytest.mark.parametrize(
    "side, message",
    [
        (0, "Force freed expired request: "),
        (1, "Cannot confirm pull for "),
        (1, "Failed to reformat KV cache after all pulls for request "),
        (1, "Failed to transfer KV cache for request "),
        (1, "Skipping KV cache transfer for request. remote_request_id="),
    ],
)
def test_reject_unconfirmed_pull(handoff_logs, side, message):
    with handoff_logs[side].open("a") as log:
        log.write(f"WARNING {message}chatcmpl-t3-epd-bench-0-1234abcd.\n")
    with pytest.raises(AssertionError, match=message):
        replay.verify_kv_handoffs(*handoff_logs)


@pytest.mark.parametrize("side", [0, 1], ids=["prefill", "decode"])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_allocation"])
def test_reject_incomplete_or_ambiguous_handoffs(handoff_logs, side, fault):
    path = handoff_logs[side]
    log = path.read_text()
    record = next(line for line in log.splitlines(keepends=True) if "1234abcd" in line)
    replacement = {"missing": "", "duplicate": record * 2, "wrong_allocation": record.replace("1234abcd", "abcd1234")}
    path.write_text(log.replace(record, replacement[fault]))
    with pytest.raises(AssertionError):
        replay.verify_kv_handoffs(*handoff_logs)


@pytest.mark.parametrize("replacement", ["", " bytes 0", " bytes 4096 local_request_id another-request"])
def test_reject_invalid_kv_transfer(handoff_logs, replacement):
    decode = handoff_logs[1]
    decode.write_text(decode.read_text().replace(" bytes 4096", replacement, 1))
    with pytest.raises(AssertionError):
        replay.verify_kv_handoffs(*handoff_logs)


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b""])
@pytest.mark.parametrize("separator", [b"data: ", b"data:"])
def test_stream_counts_sse_bytes_and_times_first_delta(monkeypatch, ending, separator):
    first = (
        ': ping\r\n\r\ndata: {"id":"chatcmpl-t3-epd-bench-5","choices":[{"index":0,"delta":{"content":"蓝色"},'
        '"finish_reason":"stop"}]}\r\n\r\n'
    ).encode()
    last = (
        b'data: {"id":"chatcmpl-t3-epd-bench-5","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
        b"data: [DONE]" + ending
    )
    first = first.replace(b"data: ", separator)
    last = last.replace(b"data: ", separator)
    now = 0

    def chunks(chunk_size):
        nonlocal now
        now = 1
        for byte in first:
            yield bytes([byte])
        now = 2
        yield last

    request = SimpleNamespace(headers={"Content-Length": "96"})
    response = SimpleNamespace(status_code=200, request=request, iter_content=chunks)
    monkeypatch.setattr(replay, "post", lambda *_: nullcontext(response))
    monkeypatch.setattr(replay, "time", SimpleNamespace(perf_counter=lambda: now))
    row = replay.completion("epd", 0, 5, streaming=True)
    assert row["text"] == "蓝色"
    assert row["ttft"] == 1 and row["latency"] == 2
    assert row["http_body_bytes"] == {"request": 96, "response": len(first + last)}


@pytest.mark.parametrize("finish, ids", [("abort", [12, 13]), ("error", [12, 13]), ("stop", [12])])
def test_accuracy_rejects_partial_generation(monkeypatch, finish, ids):
    result = {
        "id": "chatcmpl-t3-epd-accuracy-0",
        "choices": [{"index": 0, "message": {"content": "blue"}, "finish_reason": finish, "token_ids": ids}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }
    response = SimpleNamespace(status_code=200, json=lambda: result)
    monkeypatch.setattr(replay, "post", lambda *_: nullcontext(response))
    with pytest.raises(AssertionError):
        replay.completion("epd", 0, 0, streaming=False)


def test_ec_file_bytes_never_reports_a_partial_total(tmp_path):
    files = {tmp_path / "one.safetensors", tmp_path / "two.safetensors"}
    for path in files:
        path.write_bytes(b"abc")
    assert replay.ec_file_bytes(files) == 6
    (tmp_path / "two.safetensors").unlink()
    assert replay.ec_file_bytes(files) is None


def test_missing_npu_smi_reports_the_required_command(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SystemExit, match="npu-smi info"):
        replay.hbm_snapshot()


def test_replay_reports_nearest_rank_percentiles(tmp_path, monkeypatch):
    rows = [
        {
            "index": i,
            "text": str(i),
            "finish": "stop",
            "token_ids": [i],
            "prompt_tokens": 1,
            "output_tokens": 1,
            "ttft": i / 1000,
            "latency": i / 500,
            "http_body_bytes": {"request": 1, "response": 1},
        }
        for i in range(16, 0, -1)
    ]
    monkeypatch.setattr(replay, "TOPOLOGIES", (("baseline", 0),))
    monkeypatch.setattr(replay, "direct", lambda *_: None)
    monkeypatch.setattr(replay, "run_batch", lambda *args, **kwargs: (rows, 1.0))
    monkeypatch.setattr(replay, "snapshot", lambda *_: ("", 0))
    monkeypatch.setattr(replay.subprocess, "check_output", lambda *args, **kwargs: "")
    output = tmp_path / "results"
    replay.replay(output)
    summary = json.loads((output / "serving-summary.json").read_text())["baseline"]
    assert summary["ttft_p50_ms"] == 8
    assert summary["ttft_p99_ms"] == 16
    assert summary["latency_p50_ms"] == 16


def test_http_body_bytes_counts_each_link_once_and_excludes_accuracy():
    rows = [{"http_body_bytes": {"request": 10, "response": 20}}] * 2
    assert replay.http_body_bytes(rows, {}, "", "") == {"client": {"request": 20, "response": 40}, "total": 60}
    stats = ProxyStats()
    response = SimpleNamespace(request_info=SimpleNamespace(headers={"Content-Length": "50"}))
    stages = {stage: {"count": 1} for stage in ("encode", "prefill", "decode")}
    for stage in stages:
        stats.record_stage(stage, "ok", 0.5)
        stats.record_stage_body(stage, response, 1234)
    before = stats.render_prometheus()
    for index, stage in enumerate(stages, 1):
        stats.record_stage(stage, "ok", 0.5)
        stats.record_stage_body(stage, response, 40 if stage == "decode" else index)
    assert replay.http_body_bytes(rows, stages, before, stats.render_prometheus()) == {
        "client": {"request": 20, "response": 40},
        "encode": {"request": 50, "response": 1},
        "prefill": {"request": 50, "response": 2},
        "decode": {"request": 50, "response": 40},
        "total": 253,
    }
    stats.stage_body_bytes["decode", "response"] -= 1
    with pytest.raises(AssertionError, match="decode"):
        replay.http_body_bytes(rows, stages, before, stats.render_prometheus())


def test_http_body_bytes_rejects_failure_after_done():
    stats = ProxyStats()
    response = SimpleNamespace(request_info=SimpleNamespace(headers={"Content-Length": "50"}))
    stats.record_stage_body("decode", response, 100)
    before = stats.render_prometheus()
    for _ in range(15):
        stats.record_stage("decode", "ok", 0.5)
        stats.record_stage_body("decode", response, 100)
    stats.record_stage("decode", "connection", 0.5)
    with pytest.raises(AssertionError, match="connection"):
        replay.http_body_bytes([], {"decode": {"count": 16}}, before, stats.render_prometheus())


@pytest.mark.parametrize("value", [None, -1, 1, 2, 2.5])
def test_http_body_bytes_rejects_missing_invalid_or_reset_counters(value):
    stats = ProxyStats()
    stats.stage_body_bytes["decode", "request"] = 2
    stats.stage_body_bytes["decode", "response"] = 3
    before = stats.render_prometheus()
    stats.record_stage("decode", "ok", 0.5)
    stats.stage_body_bytes["decode", "response"] += 1
    if value is None:
        del stats.stage_body_bytes["decode", "request"]
    else:
        stats.stage_body_bytes["decode", "request"] = value
    with pytest.raises(AssertionError):
        replay.http_body_bytes([], {"decode": {"count": 1}}, before, stats.render_prometheus())
