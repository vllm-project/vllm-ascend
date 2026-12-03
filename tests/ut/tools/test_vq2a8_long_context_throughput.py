# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only workload, streaming protocol and live HTTP scheduling regressions."""

import csv
import importlib.util
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "tools/tests/run_vq2a8_long_context_throughput.py"


@pytest.fixture
def benchmark():
    spec = importlib.util.spec_from_file_location("vq2a8_long_context_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(benchmark, *extra):
    return benchmark.parse_args(
        ["--tokenizer", "/models/test", "--concurrency", "1", "2", "--num-prompts", "2", *extra]
    )


def stream_events(*, prompt_tokens=16, output_tokens=4, cached_tokens=0):
    return [
        {"choices": [{"index": 0, "text": "first", "finish_reason": None}]},
        {"choices": [{"index": 0, "text": "last", "finish_reason": "length"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": output_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    ]


def sse_bytes(events, *, done=True):
    data = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return data + (b"data: [DONE]\n\n" if done else b"")


class StreamResponse(io.BytesIO):
    def __init__(self, events, *, done=True, content_type="text/event-stream; charset=utf-8"):
        super().__init__(sse_bytes(events, done=done))
        self.headers = {"Content-Type": content_type}


def test_dry_run_plans_all_five_workloads_without_server_or_files(benchmark, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "preflight", lambda *_: pytest.fail("dry-run accessed server"))
    destination = tmp_path / "results"
    assert benchmark.main(["--tokenizer", "missing", "--result-dir", str(destination), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["required_max_model_len"] == 263168
    assert plan["workloads"] == {
        "1k-1k-p0": {"input_tokens": 1024, "output_tokens": 1024, "prefix_tokens": 0},
        "16k-1k-p0": {"input_tokens": 16384, "output_tokens": 1024, "prefix_tokens": 0},
        "64k-1k-p0": {"input_tokens": 65536, "output_tokens": 1024, "prefix_tokens": 0},
        "64k-1k-p90": {"input_tokens": 65536, "output_tokens": 1024, "prefix_tokens": 58982},
        "256k-1k-p90": {"input_tokens": 262144, "output_tokens": 1024, "prefix_tokens": 235929},
    }
    assert not destination.exists()


@pytest.mark.parametrize("mode,cards", [("tp-ep", n) for n in (1, 2, 4, 8)] + [("dp-ep", n) for n in (2, 4, 8)])
def test_single_workload_dry_run_selects_card_topology_and_short_output(benchmark, capsys, mode, cards):
    assert (
        benchmark.main(
            [
                "--tokenizer",
                "missing",
                "--parallel-mode",
                mode,
                "--ep-size",
                str(cards),
                "--max-num-seqs",
                "8",
                "--workloads",
                "1k-1k-p0",
                "--output-len=128",
                "--dry-run",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["workloads"] == {"1k-128-p0": {"input_tokens": 1024, "output_tokens": 128, "prefix_tokens": 0}}
    assert plan["required_max_model_len"] == 1152
    assert plan["tp"] == (cards if mode == "tp-ep" else 1)
    assert plan["dp"] == plan["dp_engines_to_warm"] == (cards if mode == "dp-ep" else 1)
    assert plan["ep_size"] == cards
    assert plan["global_sequence_cap"] == plan["dp"] * 8
    assert plan["concurrency"][-1] == plan["global_sequence_cap"]


@pytest.mark.parametrize("preset", ["1k-1k-p0", "16k-1k-p0", "64k-1k-p0", "64k-1k-p90", "256k-1k-p90"])
def test_each_preset_can_be_selected_alone(benchmark, capsys, preset):
    assert benchmark.main(["--tokenizer", "missing", "--workloads", preset, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert list(plan["workloads"]) == [preset]
    assert plan["required_max_model_len"] == plan["workloads"][preset]["input_tokens"] + 1024


@pytest.mark.parametrize(
    "options",
    [
        ["--input-len", "16384"],
        ["--output-len=0"],
        ["--output-len", "1"],
        ["--output-len", "-1"],
        ["--output-len", "1.5"],
        ["--ep-size", "3"],
        ["--parallel-mode", "dp-ep", "--ep-size", "1"],
        ["--workloads", "16k-1k-p0", "16k-1k-p0"],
        ["--num-warmups", "0"],
        ["--metrics-interval", "nan"],
        ["--metrics-interval", "0.01"],
    ],
)
def test_invalid_workload_options_fail_before_execution(benchmark, options):
    with pytest.raises(SystemExit):
        arguments(benchmark, *options)


def test_zero_cache_workloads_can_omit_warmups(benchmark):
    args = arguments(benchmark, "--workloads", "16k-1k-p0", "64k-1k-p0", "--num-warmups", "0")
    assert args.num_warmups == 0
    assert args.require_concurrency_trace


@pytest.mark.parametrize("failure", ["wrong_root", "duplicate_model", "short_context", "wrong_count", "few_tokens"])
def test_preflight_rejects_identity_tokenizer_and_context_mismatches(benchmark, monkeypatch, failure):
    models = {"data": [{"id": "vq2a8", "root": "/models/test"}]}
    tokenized = {"tokens": list(range(32)), "count": 32, "max_model_len": 263168}
    if failure == "wrong_root":
        models["data"][0]["root"] = "/models/other"
    elif failure == "duplicate_model":
        models["data"] *= 2
    elif failure == "short_context":
        tokenized["max_model_len"] = 262144
    elif failure == "wrong_count":
        tokenized["count"] = 31
    elif failure == "few_tokens":
        tokenized.update(tokens=[1] * 32)
    monkeypatch.setattr(
        benchmark, "json_request", lambda _url, endpoint, *_args: models if endpoint == "/v1/models" else tokenized
    )
    with pytest.raises(ValueError):
        benchmark.preflight(arguments(benchmark))


def test_preflight_requires_context_only_for_selected_workloads(benchmark, monkeypatch):
    models = {"data": [{"id": "vq2a8", "root": "/models/test"}]}
    tokenized = {"tokens": list(range(32)), "count": 32, "max_model_len": 17408}
    monkeypatch.setattr(
        benchmark, "json_request", lambda _url, endpoint, *_args: models if endpoint == "/v1/models" else tokenized
    )
    snapshot, tokenizer, pool = benchmark.preflight(arguments(benchmark, "--workloads", "16k-1k-p0"))
    assert snapshot == models
    assert tokenizer == tokenized
    assert pool == tuple(range(32))


@pytest.mark.parametrize("output_len", [128, 1024, 2048])
def test_preflight_uses_selected_output_length_for_context_boundary(benchmark, monkeypatch, output_len):
    models = {"data": [{"id": "vq2a8", "root": "/models/test"}]}
    tokenized = {"tokens": list(range(32)), "count": 32, "max_model_len": 1024 + output_len}
    monkeypatch.setattr(
        benchmark, "json_request", lambda _url, endpoint, *_args: models if endpoint == "/v1/models" else tokenized
    )
    args = arguments(benchmark, "--workloads", "1k-1k-p0", "--output-len", str(output_len))
    benchmark.preflight(args)
    tokenized["max_model_len"] -= 1
    with pytest.raises(ValueError, match="selected workloads require"):
        benchmark.preflight(args)


@pytest.mark.parametrize("length,prefix_len", [(1024, 0), (16384, 0), (65536, 0), (65536, 58982), (262144, 235929)])
def test_token_prompts_have_exact_lengths_and_distinct_suffix_markers(benchmark, length, prefix_len):
    pool = tuple(range(32))
    prefix = [7] * prefix_len
    first = benchmark.make_prompt(pool, prefix, length, 1, 0)
    second = benchmark.make_prompt(pool, prefix, length, 2, 0)
    assert len(first) == len(second) == length
    assert first[:prefix_len] == second[:prefix_len] == prefix
    assert first[prefix_len : prefix_len + 8] != second[prefix_len : prefix_len + 8]
    assert first == benchmark.make_prompt(pool, prefix, length, 1, 0)


@pytest.mark.parametrize("length,index", [(7, 0), (16, -1), (16, 16**8)])
def test_unrepresentable_suffix_markers_are_rejected(benchmark, length, index):
    with pytest.raises(ValueError, match="suffix marker"):
        benchmark.make_prompt(tuple(range(16)), [], length, index, 0)


def test_stream_timing_uses_usage_tokens_and_includes_http_tail_for_concurrency(benchmark):
    captured = []

    def opener(request, timeout):
        captured.append((request, timeout))
        return StreamResponse(stream_events())

    ticks = iter([10.0, 10.1, 10.4, 10.5])
    args = arguments(benchmark)
    body = benchmark.request_body(args, [1] * 16, 4, "trial-salt")
    result = benchmark.measure_request(args, body, rank=3, opener=opener, clock=lambda: next(ticks))
    assert result["latency"] == pytest.approx(0.5)
    assert result["ttft_ms"] == pytest.approx(100)
    assert result["tpot_ms"] == pytest.approx(100)  # Two SSE chunks, four actual output tokens.
    assert result["cached_tokens"] == 0
    request, timeout = captured[0]
    assert request.get_header("X-data-parallel-rank") == "3"
    assert timeout == args.timeout
    payload = json.loads(request.data)
    assert payload["cache_salt"] == "trial-salt"
    assert payload["prompt"] == [1] * 16
    assert payload["max_tokens"] == 4
    assert payload["add_special_tokens"] is False
    assert payload["ignore_eos"] is True


def test_single_token_warmup_can_finish_without_printable_text(benchmark):
    events = stream_events(output_tokens=1)
    events[0]["choices"][0]["text"] = events[1]["choices"][0]["text"] = ""
    result = benchmark.measure_request(
        arguments(benchmark),
        b"{}",
        require_text=False,
        opener=lambda *_args, **_kwargs: StreamResponse(events),
    )
    assert result["output_tokens"] == 1
    assert result["ttft_ms"] is None
    assert result["cached_tokens"] == 0


@pytest.mark.parametrize(
    "change",
    [
        "missing_done",
        "missing_usage",
        "missing_cached_tokens",
        "invalid_cached_tokens",
        "boolean_cached_tokens",
        "boolean_output_tokens",
        "early_stop",
        "no_text",
        "wrong_content_type",
    ],
)
def test_stream_rejects_incomplete_or_unverifiable_response(benchmark, change):
    events = stream_events()
    options = {}
    if change == "missing_done":
        options["done"] = False
    elif change == "missing_usage":
        events.pop()
    elif change == "missing_cached_tokens":
        del events[-1]["usage"]["prompt_tokens_details"]
    elif change == "invalid_cached_tokens":
        events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] = 17
    elif change == "boolean_cached_tokens":
        events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] = False
    elif change == "boolean_output_tokens":
        events[-1]["usage"]["completion_tokens"] = True
    elif change == "early_stop":
        events[1]["choices"][0]["finish_reason"] = "stop"
    elif change == "no_text":
        events[0]["choices"][0]["text"] = events[1]["choices"][0]["text"] = ""
    elif change == "wrong_content_type":
        options["content_type"] = "application/json"
    with pytest.raises(ValueError):
        benchmark.measure_request(
            arguments(benchmark), b"{}", opener=lambda *_args, **_kwargs: StreamResponse(events, **options)
        )


@pytest.mark.parametrize(
    "event",
    [
        [],
        {"choices": None},
        {"choices": [None]},
        {"choices": [{"index": 1, "text": "a"}]},
        {"choices": [{"text": 123}]},
        {"usage": []},
        {"error": {"message": "failed"}},
    ],
)
def test_stream_rejects_malformed_json_shapes_with_a_reportable_error(benchmark, event):
    with pytest.raises(ValueError):
        benchmark.measure_request(arguments(benchmark), b"{}", opener=lambda *_args, **_kwargs: StreamResponse([event]))


@pytest.mark.parametrize(
    "requests,input_len,prefix_len",
    [
        ([{"prompt_tokens": 15, "cached_tokens": 0}], 16, 0),
        ([{"prompt_tokens": 16, "cached_tokens": 1}], 16, 0),
        ([{"prompt_tokens": 16, "cached_tokens": 13}], 16, 12),
        ([{"prompt_tokens": 16, "cached_tokens": 0}], 16, 12),
    ],
)
def test_cache_measurement_rejects_wrong_length_contamination_and_zero_hit_warmup(
    benchmark, requests, input_len, prefix_len
):
    with pytest.raises(ValueError):
        benchmark.cache_measurement(requests, input_len, prefix_len)


def test_cache_measurement_reports_actual_token_hit_ratio_without_rounding_to_target(benchmark):
    records = [{"prompt_tokens": 100, "cached_tokens": cached} for cached in (80, 80, 0)]
    report = benchmark.cache_measurement(records, 100, 90)
    assert report["actual_prefix_cache_ratio"] == pytest.approx(160 / 300)
    assert report["zero_hit_requests"] == 1
    assert report["uncached_input_tokens"] == 140


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    state = {"requests": [], "warm_prefixes": {}, "active": 0, "peak": 0, "fail_output": False, "delay": 0.035}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_body(self, content_type, body):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_body(
                    "application/json", json.dumps({"data": [{"id": "vq2a8", "root": "/models/test"}]}).encode()
                )
            elif self.path == "/metrics":
                with lock:
                    active = state["active"]
                text = "\n".join(
                    f'vllm:num_requests_{kind}{{model_name="vq2a8",engine="{rank}"}} '
                    f"{active if rank == 0 and kind == 'running' else 0}"
                    for rank in range(4)
                    for kind in ("running", "waiting")
                )
                self.send_body("text/plain", text.encode())
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                self.send_body(
                    "application/json",
                    json.dumps({"tokens": list(range(32)), "count": 32, "max_model_len": 263168}).encode(),
                )
                return
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            rank_header = self.headers.get("X-data-parallel-rank")
            with lock:
                state["requests"].append({"body": body, "rank": rank_header})
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                salt = body["cache_salt"]
                rank = int(rank_header) if rank_header is not None else len(state["requests"]) % 4
                prefix = state["warm_prefixes"].get((rank, salt), [])
                cached = len(prefix) if body["prompt"][: len(prefix)] == prefix else 0
                if rank_header is not None:
                    state["warm_prefixes"][rank, salt] = body["prompt"]
            output_tokens = body["max_tokens"]
            if state["fail_output"] and rank_header is None:
                output_tokens -= 1
            events = stream_events(prompt_tokens=len(body["prompt"]), output_tokens=output_tokens, cached_tokens=cached)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for event in events:
                    self.wfile.write(sse_bytes([event], done=False))
                    self.wfile.flush()
                    time.sleep(state["delay"])
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            finally:
                with lock:
                    state["active"] -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("prefix_len", [0, 112])
def test_live_http_trial_warms_every_dp_engine_and_measures_actual_concurrency(
    benchmark, http_server, tmp_path, prefix_len
):
    url, state = http_server
    args = arguments(
        benchmark, "--base-url", url, "--parallel-mode", "dp-ep", "--ep-size", "4", "--metrics-interval", "0.1"
    )
    args.input_len = 128
    args.output_len = 4
    destination = tmp_path / "trial.json"
    result = benchmark.run_trial(args, tuple(range(32)), prefix_len, 2, destination)
    assert result["client_concurrency_peak"] == 2
    assert 0 < result["client_concurrency_mean"] <= 2
    assert result["qps"] == result["completed"] / result["duration"]
    assert result["actual_prefix_cache_ratio"] == prefix_len / 128
    warmups = [request for request in state["requests"] if request["rank"] is not None]
    formal = [request for request in state["requests"] if request["rank"] is None]
    assert {request["rank"] for request in warmups} == {"0", "1", "2", "3"}
    assert all(request["body"]["max_tokens"] == 1 for request in warmups)
    assert all(len(request["body"]["prompt"]) == (prefix_len or 128) for request in warmups)
    assert len(formal) == 2
    assert all(len(request["body"]["prompt"]) == 128 for request in formal)
    salts = {request["body"]["cache_salt"] for request in formal}
    if prefix_len:
        assert len(salts) == 1
        assert salts == {request["body"]["cache_salt"] for request in warmups}
    else:
        assert len(salts) == 2
        assert salts.isdisjoint(request["body"]["cache_salt"] for request in warmups)
    raw = json.loads(destination.read_text())
    assert raw["output_throughput"] == raw["total_output_tokens"] / raw["duration"]
    assert raw["output_throughput_definition"] == benchmark.OUTPUT_THROUGHPUT_DEFINITION
    assert len(raw["start_times"]) == len(raw["latencies"]) == 2
    assert destination.with_suffix(".warmup.json").is_file()
    assert destination.with_suffix(".metrics.jsonl").is_file()


def test_live_http_failure_never_reports_a_partial_peak(benchmark, http_server, tmp_path, monkeypatch):
    url, state = http_server
    state["delay"] = 0
    monkeypatch.setattr(benchmark.throughput, "client_metadata", lambda: {})
    run_trial = benchmark.run_trial

    def fail_second_trial(args, pool, prefix_len, concurrency, path):
        state["fail_output"] = concurrency == 2
        return run_trial(args, pool, prefix_len, concurrency, path)

    monkeypatch.setattr(benchmark, "run_trial", fail_second_trial)
    destination = tmp_path / "results"
    assert (
        benchmark.main(
            [
                "--tokenizer",
                "/models/test",
                "--base-url",
                url,
                "--parallel-mode",
                "dp-ep",
                "--ep-size",
                "4",
                "--workloads",
                "16k-1k-p0",
                "--concurrency",
                "1",
                "2",
                "--num-prompts",
                "2",
                "--result-dir",
                str(destination),
            ]
        )
        == 1
    )
    report = json.loads((destination / "long-context/summary.json").read_text())
    assert not report["complete"]
    workload = report["workloads"][0]
    assert not workload["complete"]
    assert workload["peak_measured"] is workload["peak_measured_with_slo"] is None
    assert workload["runs"][0]["valid"]
    assert not workload["runs"][1]["valid"]
    assert "total_output_tokens" in workload["runs"][1]["error"]
    with (destination / "long-context/summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["median_client_concurrency_peak"] == "1"
    assert rows[1]["median_client_concurrency_peak"] == ""


@pytest.mark.parametrize("output_len", [1024, 128])
def test_live_http_all_five_workloads_write_comparable_complete_reports(
    benchmark, http_server, tmp_path, monkeypatch, output_len
):
    url, state = http_server
    state["delay"] = 0
    monkeypatch.setattr(benchmark.throughput, "client_metadata", lambda: {})
    destination = tmp_path / "results"
    assert (
        benchmark.main(
            [
                "--tokenizer",
                "/models/test",
                "--base-url",
                url,
                "--parallel-mode",
                "dp-ep",
                "--ep-size",
                "4",
                "--concurrency",
                "1",
                "--num-prompts",
                "1",
                "--result-dir",
                str(destination),
                *([] if output_len == 1024 else ["--output-len", str(output_len)]),
            ]
        )
        == 0
    )
    report = json.loads((destination / "long-context/summary.json").read_text())
    assert report["complete"]
    assert report["output_throughput_definition"] == benchmark.OUTPUT_THROUGHPUT_DEFINITION
    assert len(report["workloads"]) == 5
    labels = [benchmark.workload_label(name, output_len) for name in benchmark.WORKLOADS]
    assert [workload["workload"] for workload in report["workloads"]] == labels
    for workload in report["workloads"]:
        assert workload["output_tokens"] == output_len
        assert (destination / "long-context" / workload["workload"] / "c1-r1.json").is_file()
        peak = workload["peak_measured"]
        assert peak["eligible"]
        assert peak["median_qps"] == peak["median_output_throughput"] / output_len
        assert peak["median_client_concurrency_peak"] == 1
        assert peak["client_concurrency_measured_repeats"] == 1
        assert peak["median_actual_prefix_cache_ratio"] == workload["shared_prefix_tokens"] / workload["input_tokens"]
    with (destination / "long-context/summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    assert [row["workload"] for row in rows] == labels
    assert [row["workload_preset"] for row in rows] == list(benchmark.WORKLOADS)
    assert all(int(row["output_tokens"]) == output_len for row in rows)
    assert all(float(row["median_qps"]) > 0 for row in rows)
    formal = [request for request in state["requests"] if request["rank"] is None]
    assert len(formal) == 5
    assert all(request["body"]["max_tokens"] == output_len for request in formal)


def test_live_http_selected_short_workload_does_not_run_other_presets(benchmark, http_server, tmp_path, monkeypatch):
    url, state = http_server
    state["delay"] = 0
    monkeypatch.setattr(benchmark.throughput, "client_metadata", lambda: {})
    assert (
        benchmark.main(
            [
                "--tokenizer",
                "/models/test",
                "--base-url",
                url,
                "--ep-size",
                "1",
                "--workloads",
                "1k-1k-p0",
                "--output-len",
                "128",
                "--concurrency",
                "1",
                "--num-prompts",
                "1",
                "--result-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "long-context/summary.json").read_text())
    assert report["complete"]
    assert len(report["workloads"]) == 1
    assert report["workloads"][0]["workload"] == "1k-128-p0"
    assert report["workloads"][0]["output_tokens"] == 128
    assert len(state["requests"]) == 2  # One warmup and one measured request.
    assert all(len(request["body"]["prompt"]) == 1024 for request in state["requests"])
