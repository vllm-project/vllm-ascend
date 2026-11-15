# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared measurement contracts and stdlib-only compatibility entry points."""

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.tests import vq2a8_benchmark_common as common

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "script,extra,expected",
    [
        ("tools/tests/run_vq2a8_throughput.py", ["--dry-run"], "--random-input-len 1024"),
        ("tools/tests/run_vq2a8_long_context_throughput.py", ["--dry-run"], '"required_max_model_len": 263168'),
        ("tools/tests/run_vq2a8_dspark_performance.py", ["--dry-run"], "--random-output-len 512"),
        ("tools/tests/run_vq2a8_throughput.py", ["--help"], "Sweep an existing VQ2A8 server"),
        ("tools/benchmark_vq2a8_serving.py", ["--help"], "--warmups"),
    ],
)
def test_scripts_run_from_external_directory_without_site_packages(tmp_path, script, extra, expected):
    output = tmp_path / "must not create results"
    options = [] if "--help" in extra else ["--tokenizer", "missing checkpoint", "--result-dir", str(output)]
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONSTARTUP"}}
    environment["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, "-S", str(REPO_ROOT / script), *options, *extra],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_common_import_and_runtime_contract_do_not_import_the_engine():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from tools.tests import vq2a8_benchmark_common as common\n"
        "name, schema = common.runtime_contract()\n"
        "assert isinstance(name, str) and schema\n"
        "assert not {'torch', 'torch_npu', 'triton', 'vllm', 'vllm_ascend'} & sys.modules.keys()\n"
    )
    result = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_qps_and_exact_concurrency_keep_distinct_meanings():
    args = common.parse_args(["--tokenizer", "local", "--num-prompts", "4", "--concurrency", "2", "--output-len", "4"])
    # Two requests occupy each [0, 2), [2, 4); the formal window also
    # includes two seconds of fill/drain. Boundary touches do not overlap.
    result = {
        "completed": 4,
        "failed": 0,
        "total_output_tokens": 16,
        "output_lens": [4] * 4,
        "input_lens": [1024] * 4,
        "errors": [""] * 4,
        "duration": 6.0,
        "output_throughput": 16 / 6,
        "request_throughput": 4 / 6,
        "start_times": [0.0, 0.0, 2.0, 2.0],
        "latencies": [2.0] * 4,
        **{field: 1.0 for field in common.LATENCY_FIELDS},
    }
    metrics = common.validate_result(result, args, 2)
    assert metrics["qps"] == pytest.approx(4 / 6)
    assert metrics["client_concurrency_mean"] == pytest.approx(8 / 6)
    assert metrics["client_concurrency_peak"] == metrics["requested_concurrency"] == 2
    assert metrics["client_concurrency_source"] == "start_times+latencies"
    report = common.summarize(args, [{"concurrency": 2, "valid": True, **metrics}])
    assert report["complete"]
    assert report["peak_measured"]["median_qps"] == metrics["qps"]
    assert report["peak_measured_with_slo"] is None


def test_sse_parser_keeps_multiline_comments_and_truncation_semantics():
    data = io.BytesIO(b': keepalive\r\ndata: {"choices":\r\ndata: []}\r\n\r\ndata: [DONE]\r\n\r\n')
    assert list(common.sse_data(data)) == ['{"choices":\n[]}', "[DONE]"]
    with pytest.raises(ValueError, match="Truncated SSE event"):
        list(common.sse_data(io.BytesIO(b"data: [DONE]\n")))


@pytest.fixture
def startup(tmp_path):
    from tests.ut.tools.test_vq2a8_throughput_benchmark import startup_record

    record = startup_record()
    record["model_path"] = "/remote/checkpoint"
    raw = json.dumps(record, indent=2).encode() + b"\n"
    path = tmp_path / "startup.json"
    path.write_bytes(raw)
    snapshot = {"data": [{"id": "vq2a8", "root": record["model_path"]}]}
    return path, record, raw, snapshot


def test_shared_record_matching_preserves_exact_bytes_and_limits_evidence(startup):
    path, record, raw, snapshot = startup
    assert common.read_runtime_record(path) == (record, raw)
    context = common.match_runtime_record(path, "vq2a8", snapshot)
    assert context["record"] == record and context["raw_record"] == raw
    assert context["models"] is snapshot
    assert context["source"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert "not live HTTP proof" in context["source"]["scope"]
    assert context["record"]["device_execution_verified"] is False
    report = common.attach_runtime_context({"by_concurrency": [{"concurrency": 1}]}, context)
    assert report["by_concurrency"][0]["model_path"] == record["model_path"]
    assert report["server_runtime_source"] == context["source"]


@pytest.mark.parametrize("change", ["wrong_model", "wrong_root", "duplicate", "missing_models"])
def test_shared_matching_rejects_ambiguous_or_different_services(startup, change):
    path, record, raw, snapshot = startup
    if change == "wrong_model":
        snapshot["data"][0]["id"] = "other"
    elif change == "wrong_root":
        snapshot["data"][0]["root"] = "/different"
    elif change == "duplicate":
        snapshot["data"].append(dict(snapshot["data"][0]))
    else:
        snapshot.clear()
    with pytest.raises(ValueError):
        common.match_runtime_record(path, "vq2a8", snapshot)


def test_invalid_artifacts_fail_before_requesting_live_models(startup):
    path, record, raw, snapshot = startup
    record["artifacts"]["extension"]["sha256"] = "invalid"
    path.write_text(json.dumps(record), encoding="utf-8")
    args = SimpleNamespace(runtime_record=path, base_url="http://127.0.0.1:8003", model="vq2a8")
    with pytest.raises(ValueError, match="SHA256"):
        common.runtime_context(args, opener=lambda *a, **k: pytest.fail("invalid record sent an HTTP request"))
