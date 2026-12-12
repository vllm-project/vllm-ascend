#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for tools/epd_bench.py (pure functions, no NPU/vllm)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.epd_bench as epd_bench
from tools.epd_bench import (
    _fetch_text,
    _load_ec_bytes,
    _write_reports,
    aggregate_stage_metrics,
    compare_with_tolerance,
    main,
    parse_bench_output,
    parse_proxy_metrics,
    parse_proxy_metrics_delta,
    render_json,
    render_markdown,
)

SERVING_OUTPUT = """============ Serving Benchmark Result ============
Successful requests:                     10
Failed requests:                         0
Benchmark duration (s):                  19.92
Total input tokens:                      1374
Total generated tokens:                  2663
Request throughput (req/s):              0.50
Output token throughput (tok/s):         133.67
Total Token throughput (tok/s):          202.64
---------------Time to First Token----------------
Mean TTFT (ms):                          127.10
Median TTFT (ms):                        136.29
P99 TTFT (ms):                           137.83
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          25.85
Median TPOT (ms):                        25.78
P99 TPOT (ms):                           26.64
---------------Inter-token Latency----------------
Mean ITL (ms):                           25.78
Median ITL (ms):                         25.74
P99 ITL (ms):                            28.85
==================================================
"""


def test_parse_bench_output() -> None:
    parsed = parse_bench_output(SERVING_OUTPUT)

    assert parsed["successful_requests"] == 10
    assert parsed["failed_requests"] == 0
    assert parsed["benchmark_duration_s"] == pytest.approx(19.92)
    assert parsed["total_input_tokens"] == 1374
    assert parsed["total_generated_tokens"] == 2663
    assert parsed["request_throughput_rps"] == pytest.approx(0.50)
    assert parsed["output_token_throughput"] == pytest.approx(133.67)
    assert parsed["total_token_throughput"] == pytest.approx(202.64)
    assert parsed["mean_ttft_ms"] == pytest.approx(127.10)
    assert parsed["median_ttft_ms"] == pytest.approx(136.29)
    assert parsed["p99_ttft_ms"] == pytest.approx(137.83)
    assert parsed["mean_tpot_ms"] == pytest.approx(25.85)
    assert parsed["p99_tpot_ms"] == pytest.approx(26.64)
    assert parsed["mean_itl_ms"] == pytest.approx(25.78)

    offline = parse_bench_output("Throughput: 2.73 requests/s, 699.93 total tokens/s, 349.97 output tokens/s")
    assert offline["request_throughput_rps"] == pytest.approx(2.73)
    assert offline["total_token_throughput"] == pytest.approx(699.93)
    assert offline["output_token_throughput"] == pytest.approx(349.97)

    missing = parse_bench_output("")
    assert all(value is None for value in missing.values()), "empty output must not invent values"


def test_aggregate_stage_metrics() -> None:
    rows = [
        {"stage": "encode", "seconds": 0.2},
        {"stage": "encode", "seconds": 0.4},
        {"stage": "encode", "seconds": 0.6},
        {"stage": "decode", "seconds": 0.01},
        {"stage": "unknown", "seconds": None},
        "not-a-row",
    ]
    aggregated = aggregate_stage_metrics(rows)

    encode = aggregated["encode"]
    assert encode["count"] == 3
    assert encode["mean_ms"] == pytest.approx(400.0)
    assert encode["p50_ms"] == pytest.approx(400.0)
    assert encode["p99_ms"] == pytest.approx(600.0)
    assert encode["min_ms"] == pytest.approx(200.0)
    assert encode["max_ms"] == pytest.approx(600.0)

    decode = aggregated["decode"]
    assert decode["count"] == 1
    assert decode["mean_ms"] == pytest.approx(10.0)
    assert decode["p50_ms"] == pytest.approx(10.0)
    assert decode["p99_ms"] == pytest.approx(10.0)

    assert aggregate_stage_metrics([]) == {}


def _baseline() -> dict:
    return {
        "benchmark": {
            "request_throughput_rps": 100.0,
            "output_token_throughput": 1000.0,
            "mean_ttft_ms": 100.0,
            "mean_tpot_ms": 50.0,
        }
    }


def _current(**overrides: float) -> dict:
    metrics = dict(_baseline()["benchmark"])
    metrics.update(overrides)
    return {"benchmark": metrics}


def test_compare_with_tolerance() -> None:
    within = compare_with_tolerance(
        _current(request_throughput_rps=97.0, mean_ttft_ms=97.0, mean_tpot_ms=51.5),
        _baseline(),
        tol=0.05,
    )
    statuses = {entry["metric"]: entry["status"] for entry in within["metrics"]}
    assert statuses["request_throughput_rps"] == "within_tolerance"  # -3% vs 5% tolerance
    assert statuses["mean_ttft_ms"] == "within_tolerance"  # lower latency is better, -3% is below 5%
    assert statuses["mean_tpot_ms"] == "within_tolerance"  # +3% vs 5%
    assert within["has_regression"] is False

    regressed = compare_with_tolerance(
        _current(request_throughput_rps=94.0, mean_tpot_ms=53.0),
        _baseline(),
        tol=0.05,
    )
    assert set(regressed["regressions"]) == {"request_throughput_rps", "mean_tpot_ms"}
    assert regressed["has_regression"] is True

    improved = compare_with_tolerance(
        _current(request_throughput_rps=110.0, mean_ttft_ms=90.0),
        _baseline(),
        tol=0.05,
    )
    assert set(improved["improvements"]) == {"request_throughput_rps", "mean_ttft_ms"}
    assert improved["has_regression"] is False

    boundary = compare_with_tolerance(
        _current(request_throughput_rps=95.0, mean_ttft_ms=105.0),
        _baseline(),
        tol=0.05,
    )
    boundary_statuses = {entry["metric"]: entry["status"] for entry in boundary["metrics"]}
    assert boundary_statuses["request_throughput_rps"] == "within_tolerance"  # exactly -5%
    assert boundary_statuses["mean_ttft_ms"] == "within_tolerance"  # exactly +5%
    assert boundary["has_regression"] is False

    missing = compare_with_tolerance({"benchmark": {"request_throughput_rps": 100.0}}, _baseline(), tol=0.05)
    missing_statuses = {entry["metric"]: entry["status"] for entry in missing["metrics"]}
    assert missing_statuses["mean_ttft_ms"] == "missing"
    assert missing["has_regression"] is False


def test_report_markdown_contains_required_fields() -> None:
    benchmark = parse_bench_output(SERVING_OUTPUT)
    report = {
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "command": ["vllm", "bench", "serve"],
        "benchmark": benchmark,
        "stages": aggregate_stage_metrics([{"stage": "encode", "seconds": 0.01}]),
        "ec_transfer_bytes": 1024,
        "hbm_peak_gb": None,
        "comparison": compare_with_tolerance(_current(request_throughput_rps=90.0), _baseline()),
        "notes": ["synthetic test data"],
    }
    markdown = render_markdown(report)

    required = [
        "Request throughput (req/s)",
        "Output token throughput (tok/s)",
        "Total token throughput (tok/s)",
        "Mean TTFT (ms)",
        "Mean TPOT (ms)",
        "encode",
        "EC transfer bytes",
        "HBM peak (GB)",
        "regressed",
    ]
    for field in required:
        assert field in markdown, f"report markdown is missing {field!r}"
    assert "未采集" in markdown, "missing HBM peak must be rendered as 未采集"
    assert "None" not in markdown, "the renderer must not print Python None"

    empty = render_markdown({"model": "m", "benchmark": parse_bench_output(""), "notes": []})
    assert "未采集" in empty
    assert "None" not in empty

    parsed = json.loads(render_json(report))
    assert parsed["benchmark"]["mean_ttft_ms"] == pytest.approx(127.10)
    assert parsed["stages"]["encode"]["count"] == 1


def test_help_works_without_vllm() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0


class _UnreadableCacheEntry:
    """Stand-in for an encoder-cache entry whose stat() fails mid-scan."""

    def is_file(self) -> bool:
        return True

    def stat(self) -> object:
        raise OSError("simulated stat failure")


def test_fetch_text_rejects_url_without_host() -> None:
    with pytest.raises(ValueError) as excinfo:
        _fetch_text("not-a-url")
    assert "has no host" in str(excinfo.value)
    assert "not-a-url" in str(excinfo.value)


def test_fetch_text_rejects_unsupported_scheme() -> None:
    with pytest.raises(ValueError, match="only http and https are supported"):
        _fetch_text("ftp://127.0.0.1:9100/metrics")


def test_load_ec_bytes_returns_none_when_stat_fails(monkeypatch, tmp_path) -> None:
    (tmp_path / "entry.safetensors").write_bytes(b"x")
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter([_UnreadableCacheEntry()]))
    args = SimpleNamespace(ec_transfer_bytes=None, ec_shared_storage_path=str(tmp_path))
    assert _load_ec_bytes(args) is None


def test_main_reports_missing_vllm_as_user_error(monkeypatch, tmp_path) -> None:
    report_md = tmp_path / "epd_report.md"
    report_json = tmp_path / "epd_report.json"

    def _missing_vllm(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("vllm")

    monkeypatch.setattr(subprocess, "run", _missing_vllm)
    exit_code = main(["--model", "m", "--report-md", str(report_md), "--report-json", str(report_json)])

    assert exit_code == 2
    assert report_md.is_file()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert any("failed to execute benchmark command" in note for note in report["notes"])
    assert report["benchmark"] == parse_bench_output("")


SUMMARY_ONLY_METRICS = """
epd_stage_seconds_count{stage="encode"} 4
epd_stage_seconds_sum{stage="encode"} 0.096
"""

BUCKET_METRICS = """
epd_stage_seconds_bucket{stage="encode",le="0.05"} 2
epd_stage_seconds_bucket{stage="encode",le="0.1"} 4
epd_stage_seconds_bucket{stage="encode",le="+Inf"} 4
epd_stage_seconds_count{stage="encode"} 4
epd_stage_seconds_sum{stage="encode"} 0.096
"""


def test_parse_proxy_metrics_reports_bucket_upper_bounds() -> None:
    stages = parse_proxy_metrics(BUCKET_METRICS)

    encode = stages["encode"]
    assert encode["count"] == 4
    assert encode["mean_ms"] == pytest.approx(24.0)
    # The percentiles are histogram bucket upper bounds, not exact quantiles.
    assert encode["p50_ms"] == pytest.approx(50.0)
    assert encode["p99_ms"] == pytest.approx(100.0)


def test_parse_proxy_metrics_never_falls_back_to_the_mean() -> None:
    stages = parse_proxy_metrics(SUMMARY_ONLY_METRICS)

    encode = stages["encode"]
    assert encode["mean_ms"] == pytest.approx(24.0)
    assert encode["p50_ms"] is None, "a summary-only exporter must not turn the mean into p50"
    assert encode["p99_ms"] is None, "a summary-only exporter must not turn the mean into p99"


def test_parse_proxy_metrics_requires_the_inf_bucket_for_percentiles() -> None:
    without_inf = "\n".join(line for line in BUCKET_METRICS.splitlines() if "+Inf" not in line)
    encode = parse_proxy_metrics(without_inf)["encode"]
    assert encode["count"] == 4
    assert encode["p50_ms"] is None
    assert encode["p99_ms"] is None

    # Exporters may write integral counts as floats; the parser still reads them.
    float_counts = BUCKET_METRICS.replace("} 4", "} 4.0").replace("} 2", "} 2.0")
    encode = parse_proxy_metrics(float_counts)["encode"]
    assert encode["p50_ms"] == pytest.approx(50.0)
    assert encode["p99_ms"] == pytest.approx(100.0)

    empty = parse_proxy_metrics("")
    assert empty == {}


def test_parse_proxy_metrics_handles_a_partial_family() -> None:
    buckets_only = "\n".join(
        line for line in BUCKET_METRICS.splitlines() if "count{" not in line and "sum{" not in line
    )
    encode = parse_proxy_metrics(buckets_only)["encode"]
    assert encode["count"] == 4, "the +Inf bucket is the observation count"
    assert encode["mean_ms"] is None, "a missing _sum must stay unmeasured"
    assert encode["p99_ms"] == pytest.approx(100.0)


def test_parse_bench_output_keeps_a_measured_zero() -> None:
    text = (
        "Request throughput (req/s): 0.00\nThroughput: 2.73 requests/s, 699.93 total tokens/s, 349.97 output tokens/s"
    )
    parsed = parse_bench_output(text)
    assert parsed["request_throughput_rps"] == pytest.approx(0.0)


def test_dry_run_records_the_command_without_running_it(tmp_path) -> None:
    report_md = tmp_path / "epd_report.md"
    report_json = tmp_path / "epd_report.json"

    exit_code = main(["--model", "m", "--dry-run", "--report-md", str(report_md), "--report-json", str(report_json)])

    assert exit_code == 0
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["command"][:3] == ["vllm", "bench", "serve"]
    assert report["benchmark_outcome"] == "dry_run"
    assert any("not executed" in note for note in report["notes"])
    assert all(value is None for value in report["benchmark"].values())
    assert not list(tmp_path.glob("*.tmp")), "no temporary report file may be left behind"
    markdown = report_md.read_text(encoding="utf-8")
    assert "- Benchmark command (not executed: dry run): vllm bench serve" in markdown


def test_bench_output_does_not_record_a_command(tmp_path) -> None:
    bench_output = tmp_path / "bench.txt"
    bench_output.write_text(SERVING_OUTPUT, encoding="utf-8")
    report_json = tmp_path / "epd_report.json"

    exit_code = main(
        [
            "--model",
            "m",
            "--bench-output",
            str(bench_output),
            "--report-md",
            str(tmp_path / "r.md"),
            "--report-json",
            str(report_json),
        ]
    )

    assert exit_code == 0
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["command"] is None, "a parsed previous run must not claim a command was executed"
    assert report["benchmark_outcome"] == "parsed_output"
    assert any("no benchmark command was executed" in note for note in report["notes"])
    assert report["benchmark"]["successful_requests"] == 10
    markdown = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "parsed an existing benchmark output file" in markdown


def _run_cli(tmp_path, *extra: str) -> tuple[int, Path, Path]:
    report_md = tmp_path / "epd_report.md"
    report_json = tmp_path / "epd_report.json"
    args = ["--model", "m", "--report-md", str(report_md), "--report-json", str(report_json), *extra]
    return main(args), report_md, report_json


def test_invalid_inputs_are_user_errors(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")

    cases = [
        (["--bench-output", str(tmp_path / "missing.txt")], "does not exist"),
        (["--dry-run", "--baseline-json", str(tmp_path / "missing.json")], "does not exist"),
        (["--dry-run", "--fail-on-regression"], "needs --baseline-json"),
        (["--dry-run", "--tolerance", "0"], "tolerance"),
        (["--dry-run", "--tolerance", "1.5"], "tolerance"),
        (["--dry-run", "--bench-timeout-seconds", "0"], "bench-timeout-seconds"),
        (["--dry-run", "--bench-output", str(baseline)], "cannot be combined"),
        (["--dry-run", "--report-md", str(tmp_path / "missing" / "r.md")], "parent directory"),
    ]
    for extra, expected in cases:
        exit_code, report_md, report_json = _run_cli(tmp_path, *extra)
        assert exit_code == 2, f"{extra} should be rejected as a user error"
        assert expected in capsys.readouterr().err
        assert not report_md.exists() and not report_json.exists(), f"{extra} must not write a report"


def test_broken_baseline_still_writes_the_report(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{not-json", encoding="utf-8")

    exit_code, report_md, report_json = _run_cli(tmp_path, "--dry-run", "--baseline-json", str(baseline))

    assert exit_code == 0
    assert report_md.is_file() and report_json.is_file()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["comparison"] is None
    assert any("comparison skipped" in note for note in report["notes"])


@pytest.mark.parametrize(
    "baseline",
    [
        {"completed": 1, "failed": 99, "request_throughput": 0.1},
        {"completed": 0, "failed": 0, "request_throughput": 0.1},
        {"benchmark": {"failed_requests": 2, "request_throughput_rps": 0.1}},
        {"benchmark_outcome": "timeout", "benchmark": {"request_throughput_rps": 0.1}},
        {"request_throughput": float("nan")},
        {"request_throughput": float("inf")},
    ],
)
def test_unusable_baseline_cannot_pass_regression_gate(tmp_path, baseline) -> None:
    bench_output = tmp_path / "bench.txt"
    bench_output.write_text(SERVING_OUTPUT, encoding="utf-8")
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    code, _, output = _run_cli(
        tmp_path, "--bench-output", str(bench_output), "--baseline-json", str(path), "--fail-on-regression"
    )
    assert code == 2
    comparison = json.loads(output.read_text())["comparison"]
    assert all(metric["status"] == "missing" for metric in comparison["metrics"])
    assert comparison["improvements"] == []


def test_raw_successful_baseline_is_comparable() -> None:
    baseline = {"completed": 10, "failed": 0, "request_throughput": 0.1}
    comparison = compare_with_tolerance({"request_throughput": 1}, baseline)
    assert comparison["improvements"] == ["request_throughput_rps"]


def test_regression_is_reported_with_exit_code_one(tmp_path) -> None:
    bench_output = tmp_path / "bench.txt"
    bench_output.write_text(SERVING_OUTPUT, encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "benchmark": {
                    "request_throughput_rps": 100.0,
                    "output_token_throughput": 1000.0,
                    "mean_ttft_ms": 100.0,
                    "mean_tpot_ms": 50.0,
                }
            }
        ),
        encoding="utf-8",
    )

    exit_code, _, report_json = _run_cli(
        tmp_path,
        "--bench-output",
        str(bench_output),
        "--baseline-json",
        str(baseline),
        "--fail-on-regression",
    )

    assert exit_code == 1, "the documented regression exit code is 1"
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["comparison"]["has_regression"] is True


def test_failed_benchmark_is_marked_failed(monkeypatch, tmp_path) -> None:
    completed = SimpleNamespace(returncode=1, stdout="", stderr="boom\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    exit_code, report_md, report_json = _run_cli(tmp_path)

    assert exit_code == 2
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["benchmark_outcome"] == "failed"
    assert all(value is None for value in report["benchmark"].values())
    markdown = report_md.read_text(encoding="utf-8")
    assert "- Benchmark command (failed): vllm bench serve" in markdown


def test_unwritable_report_is_a_user_error(monkeypatch, tmp_path, capsys) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise OSError("simulated read-only directory")

    monkeypatch.setattr(Path, "write_text", _fail)

    exit_code, report_md, report_json = _run_cli(tmp_path, "--dry-run")

    assert exit_code == 2, "a write failure must use the documented harness error code"
    assert "failed to write" in capsys.readouterr().err
    assert not report_md.exists() and not report_json.exists()


def test_unparsable_stage_metrics_degrade_to_a_note(monkeypatch, tmp_path) -> None:
    def _overflow(*args: object) -> None:
        raise OverflowError("bucket count out of range")

    monkeypatch.setattr(epd_bench, "_load_stage_metrics", _overflow)

    exit_code, _, report_json = _run_cli(tmp_path, "--dry-run")

    assert exit_code == 0
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert any("stage metrics were not collected" in note for note in report["notes"])


def test_benchmark_timeout_is_a_user_error(monkeypatch, tmp_path) -> None:
    def _timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="vllm", timeout=1, output="partial stdout\n")

    monkeypatch.setattr(subprocess, "run", _timeout)

    exit_code, report_md, report_json = _run_cli(tmp_path, "--bench-timeout-seconds", "1")

    assert exit_code == 2
    assert report_md.is_file()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["benchmark_outcome"] == "timeout"
    assert any("timed out" in note for note in report["notes"])
    assert any("partial stdout" in note for note in report["notes"])
    assert "- Benchmark command (timed out): vllm bench serve" in report_md.read_text(encoding="utf-8")


def test_reports_are_written_as_a_pair(monkeypatch, tmp_path) -> None:
    reports = SimpleNamespace(report_md=str(tmp_path / "r.md"), report_json=str(tmp_path / "r.json"))
    original_write_text = Path.write_text
    calls = {"count": 0}

    def _flaky_write_text(self, data, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated disk failure")
        return original_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _flaky_write_text)
    with pytest.raises(OSError, match="simulated disk failure"):
        _write_reports(reports, {"model": "m", "benchmark": parse_bench_output("")})

    assert not (tmp_path / "r.md").exists(), "the markdown half must not be committed alone"
    assert not (tmp_path / "r.json").exists()
    assert not list(tmp_path.glob("*.tmp")), "temporary files must be cleaned up"


def test_executed_benchmark_is_marked_as_executed(monkeypatch, tmp_path) -> None:
    completed = SimpleNamespace(returncode=0, stdout=SERVING_OUTPUT, stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    exit_code, report_md, report_json = _run_cli(tmp_path)

    assert exit_code == 0
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["benchmark_outcome"] == "completed"
    markdown = report_md.read_text(encoding="utf-8")
    assert "- Benchmark command: vllm bench serve" in markdown
    assert "(not executed" not in markdown


def test_proxy_percentiles_are_annotated_as_bucket_bounds(tmp_path) -> None:
    metrics_path = tmp_path / "metrics.txt"
    metrics_path.write_text(BUCKET_METRICS, encoding="utf-8")
    report = {
        "model": "m",
        "stages": parse_proxy_metrics(BUCKET_METRICS),
        "stage_percentile_source": "prometheus_bucket_upper_bound",
        "notes": [],
    }
    markdown = render_markdown(report)
    assert "histogram bucket upper bounds, not exact quantiles" in markdown


def test_stage_metrics_json_reports_exact_percentiles(tmp_path) -> None:
    stage_rows = tmp_path / "stages.json"
    stage_rows.write_text(json.dumps([{"stage": "encode", "seconds": 0.01}]), encoding="utf-8")

    exit_code, report_md, report_json = _run_cli(tmp_path, "--dry-run", "--stage-metrics-json", str(stage_rows))

    assert exit_code == 0
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["stage_percentile_source"] == "exact"
    assert report["stage_metrics_scope"] == "provided_rows"
    markdown = report_md.read_text(encoding="utf-8")
    assert "bucket upper bounds" not in markdown
    assert "time window is defined by the input file" in markdown


def test_help_documents_the_exit_codes(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])

    assert excinfo.value.code == 0
    assert "Exit codes" in capsys.readouterr().out


def test_stage_rows_report_unmeasured_percentiles() -> None:
    report = {
        "model": "m",
        "benchmark": parse_bench_output(""),
        "stages": parse_proxy_metrics(SUMMARY_ONLY_METRICS),
        "notes": [],
    }
    markdown = render_markdown(report)
    row = next(line for line in markdown.splitlines() if line.startswith("| encode |"))

    assert "| 4 | 24.0000 | 未采集 | 未采集 | 未采集 |" in row


def test_random_mm_benchmark_honors_length_options(tmp_path):
    target = tmp_path / "report.json"
    assert (
        epd_bench.main(
            [
                "--model",
                "local-vl",
                "--dry-run",
                "--dataset",
                "random-mm",
                "--input-len",
                "64",
                "--output-len",
                "8",
                "--report-json",
                str(target),
                "--report-md",
                str(tmp_path / "report.md"),
            ]
        )
        == 0
    )
    command = json.loads(target.read_text())["command"]
    assert command[command.index("--input-len") + 1] == "64"
    assert command[command.index("--output-len") + 1] == "8"


def test_script_entrypoint_runs_outside_checkout(tmp_path):
    script = Path(epd_bench.__file__).resolve()
    run = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "--proxy-metrics-url" in run.stdout


def test_partial_request_failures_in_saved_run_invalidate_performance(tmp_path):
    output = tmp_path / "partial.txt"
    output.write_text("Successful requests: 2\nFailed requests: 1\nRequest throughput (req/s): 99\n")
    report_json = tmp_path / "report.json"
    assert (
        main(
            [
                "--model",
                "local-vl",
                "--bench-output",
                str(output),
                "--report-json",
                str(report_json),
                "--report-md",
                str(tmp_path / "report.md"),
            ]
        )
        == 2
    )
    report = json.loads(report_json.read_text())
    assert report["benchmark_outcome"] == "failed"
    assert report["command"] is None
    assert report["benchmark"]["request_throughput_rps"] is None


def test_total_token_throughput_from_current_cli():
    assert parse_bench_output("Total token throughput (tok/s): 458.08")["total_token_throughput"] == 458.08


def test_online_stage_metrics_exclude_prior_requests(monkeypatch, tmp_path):
    """100 slow historical requests must not contaminate ten new 1ms requests."""
    previous = """
epd_stage_seconds_bucket{stage="encode",le="0.005"} 0
epd_stage_seconds_bucket{stage="encode",le="10"} 100
epd_stage_seconds_bucket{stage="encode",le="+Inf"} 100
epd_stage_seconds_count{stage="encode"} 100
epd_stage_seconds_sum{stage="encode"} 1000
"""
    current = """
epd_stage_seconds_bucket{stage="encode",le="0.005"} 10
epd_stage_seconds_bucket{stage="encode",le="10"} 110
epd_stage_seconds_bucket{stage="encode",le="+Inf"} 110
epd_stage_seconds_count{stage="encode"} 110
epd_stage_seconds_sum{stage="encode"} 1000.01
"""
    events = []
    snapshots = iter((previous, current))

    def fetch(url):
        events.append("snapshot")
        return next(snapshots)

    def run(*args, **kwargs):
        events.append("benchmark")
        return SimpleNamespace(returncode=0, stdout=SERVING_OUTPUT, stderr="")

    monkeypatch.setattr(epd_bench, "_fetch_text", fetch)
    monkeypatch.setattr(subprocess, "run", run)
    code, report_md, report_json = _run_cli(tmp_path, "--proxy-metrics-url", "http://proxy/metrics")

    assert code == 0
    assert events == ["snapshot", "benchmark", "snapshot"]
    report = json.loads(report_json.read_text())
    assert report["benchmark"]["successful_requests"] == 10
    assert report["stages"]["encode"] == pytest.approx({"count": 10, "mean_ms": 1, "p50_ms": 5, "p99_ms": 5})
    assert report["stage_metrics_scope"] == "benchmark_command_interval"
    assert "after minus before" in report_md.read_text()
    assert "including readiness/warmup" in report_md.read_text()


def test_new_stage_uses_zero_only_for_a_valid_empty_family():
    initial = "# TYPE epd_stage_seconds histogram\n"
    assert parse_proxy_metrics_delta(initial, BUCKET_METRICS) == parse_proxy_metrics(BUCKET_METRICS)
    with pytest.raises(ValueError, match="before snapshot has no EPD histogram"):
        parse_proxy_metrics_delta("", BUCKET_METRICS)


def test_unchanged_histogram_reports_no_observations():
    assert parse_proxy_metrics_delta(BUCKET_METRICS, BUCKET_METRICS)["encode"] == {
        "count": 0,
        "mean_ms": None,
        "p50_ms": None,
        "p99_ms": None,
    }


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (BUCKET_METRICS, BUCKET_METRICS.replace("} 4", "} 3"), "reset histogram counters"),
        (BUCKET_METRICS, BUCKET_METRICS.replace("0.096", "0.05"), "reset histogram sum"),
        # A single bucket can reset even if the overall request count increases.
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace("} 4", "} 5").replace("} 2", "} 1").replace("0.096", "0.2"),
            "reset histogram counters",
        ),
        (BUCKET_METRICS, BUCKET_METRICS.replace('le="0.05"', 'le="0.025"'), "boundaries changed"),
        (SUMMARY_ONLY_METRICS, BUCKET_METRICS, "before encode: incomplete histogram"),
        (BUCKET_METRICS, SUMMARY_ONLY_METRICS, "after encode: incomplete histogram"),
        (BUCKET_METRICS, "# TYPE epd_stage_seconds histogram\n", "lost stages"),
        (BUCKET_METRICS, "<html>temporarily unavailable</html>", "after snapshot has no EPD histogram"),
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace('count{stage="encode"} 4', 'count{stage="encode"} 5'),
            "inconsistent cumulative histogram",
        ),
        # Both cumulative snapshots are valid but their delta is not cumulative.
        (
            BUCKET_METRICS,
            BUCKET_METRICS.replace("} 4", "} 5").replace("} 2", "} 4").replace("0.096", "0.196"),
            "encode delta: inconsistent cumulative histogram",
        ),
    ],
)
def test_invalid_histogram_interval_is_not_reported(before, after, message):
    with pytest.raises(ValueError, match=message):
        parse_proxy_metrics_delta(before, after)


@pytest.mark.parametrize("failed_snapshot", ["before", "after"])
def test_snapshot_failure_keeps_benchmark_but_omits_stage_values(monkeypatch, tmp_path, failed_snapshot):
    calls = 0

    def fetch(url):
        nonlocal calls
        calls += 1
        if calls == (1 if failed_snapshot == "before" else 2):
            raise OSError(f"{failed_snapshot} endpoint unavailable")
        return BUCKET_METRICS

    monkeypatch.setattr(epd_bench, "_fetch_text", fetch)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=SERVING_OUTPUT, stderr="")
    )
    code, report_md, report_json = _run_cli(tmp_path, "--proxy-metrics-url", "http://proxy/metrics")
    report = json.loads(report_json.read_text())
    assert code == 0
    assert report["benchmark"]["successful_requests"] == 10
    assert report["stages"] == {}
    assert report["stage_metrics_scope"] is None
    assert f"{failed_snapshot} endpoint unavailable" in report_md.read_text()


def test_counter_reset_omits_stage_values_in_report(monkeypatch, tmp_path):
    snapshots = iter((BUCKET_METRICS, BUCKET_METRICS.replace("} 4", "} 3")))
    monkeypatch.setattr(epd_bench, "_fetch_text", lambda url: next(snapshots))
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=SERVING_OUTPUT, stderr="")
    )
    code, report_md, report_json = _run_cli(tmp_path, "--proxy-metrics-url", "http://proxy/metrics")
    report = json.loads(report_json.read_text())
    assert code == 0
    assert report["stages"] == {}
    assert report["stage_metrics_scope"] is None
    assert "reset histogram counters" in report_md.read_text()


@pytest.mark.parametrize("mode", ["saved", "dry-run"])
def test_offline_run_does_not_attribute_live_proxy_metrics(monkeypatch, tmp_path, mode):
    def unexpected(*args, **kwargs):
        pytest.fail("Offline reports must not run a benchmark or fetch current cumulative metrics")

    monkeypatch.setattr(epd_bench, "_fetch_text", unexpected)
    monkeypatch.setattr(subprocess, "run", unexpected)
    if mode == "saved":
        output = tmp_path / "previous.txt"
        output.write_text(SERVING_OUTPUT)
        args = ["--bench-output", str(output)]
    else:
        args = ["--dry-run"]
    code, report_md, report_json = _run_cli(tmp_path, *args, "--proxy-metrics-url", "http://proxy/metrics")
    assert code == 0
    report = json.loads(report_json.read_text())
    assert report["stages"] == {}
    assert report["stage_metrics_scope"] is None
    assert "belongs to the proxy lifetime, not that run" in report_md.read_text()
