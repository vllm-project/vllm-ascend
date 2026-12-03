# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise scheduler sampling without an inference server or NPU runtime."""

import importlib.util
import io
import json
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def metrics():
    path = REPO_ROOT / "tools/tests/vq2a8_benchmark_metrics.py"
    spec = importlib.util.spec_from_file_location("vq2a8_benchmark_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(rows=((3, 2),), model="vq2a8", *, cache=True):
    lines = ["# HELP vllm:num_requests_running Running requests"]
    for engine, (running, waiting) in enumerate(rows):
        labels = f'model_name="{model}",engine="{engine}"'
        lines.extend(
            [
                f"vllm:num_requests_running{{{labels}}} {running}",
                f"vllm:num_requests_waiting{{{labels}}} {waiting}",
            ]
        )
        if cache:
            lines.append(
                'vllm:cache_config_info{enable_prefix_caching="True",'
                f'engine="{engine}",block_size="128",max_model_len="263168"}} 1'
            )
    return "\n".join(lines)


def test_dp_aggregation_keeps_engine_values_and_cache_config(metrics):
    result = metrics.parse_metrics(snapshot(((1, 0), (2, 4), (3, 1), (0, 2))), "vq2a8", expected_engines=4)
    assert result["valid"]
    assert result["running"] == 6
    assert result["waiting"] == 7
    assert result["per_engine"]["1"] == {"running": 2, "waiting": 4}
    assert result["cache_config"]["enable_prefix_caching"] is True
    assert result["cache_config"]["block_size"] == 128
    assert result["cache_config"]["max_model_len"] == 263168


def test_never_use_a_different_models_counters(metrics):
    foreign = snapshot(((999, 888),), model="other-model", cache=False)
    result = metrics.parse_metrics(foreign, "vq2a8")
    assert not result["valid"]
    assert result["running"] is None
    assert result["observed_models"] == ["other-model"]
    assert result["cache_config"]["enable_prefix_caching"] is None
    combined = metrics.parse_metrics(snapshot() + "\n" + foreign, "vq2a8")
    assert combined["valid"]
    assert combined["running"] == 3


@pytest.mark.parametrize(
    "bad",
    [
        "",
        'vllm:num_requests_running{model_name="vq2a8",engine="0"} 3',
        'vllm:num_requests_running{model_name="vq2a8",engine="0"} NaN',
        'vllm:num_requests_running{model_name="vq2a8",engine="0"} -1',
        'vllm:num_requests_running{model_name="vq2a8",engine="0"} 1.5',
        'vllm:num_requests_running{model_name="vq2a8"} 1',
        'vllm:num_requests_running{model_name="vq2a8",engine="8"} 1',
    ],
)
def test_missing_or_invalid_gauges_are_unknown_not_zero(metrics, bad):
    result = metrics.parse_metrics(bad, "vq2a8")
    assert not result["valid"]
    assert result["errors"]
    assert result["running"] is None
    assert result["waiting"] is None


def test_partial_dp_and_duplicate_gauges_fail(metrics):
    assert not metrics.parse_metrics(snapshot(), "vq2a8", expected_engines=4)["valid"]
    duplicated = snapshot() + '\nvllm:num_requests_running{model_name="vq2a8",engine="0"} 3'
    result = metrics.parse_metrics(duplicated, "vq2a8")
    assert not result["valid"]
    assert any("Duplicate" in error for error in result["errors"])


def test_label_escapes_are_decoded_without_corrupting_backslashes(metrics):
    model = 'model\\folder"name\n,{},commas,and-braces}'
    encoded = model.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    assert metrics.parse_metrics(snapshot(model=encoded), model)["valid"]
    assert metrics._parse_labels('engine="0", model_name="a"') == {"engine": "0", "model_name": "a"}
    with pytest.raises(ValueError, match="escape"):
        metrics._parse_labels(r'model_name="bad\q"')
    with pytest.raises(ValueError, match="duplicate"):
        metrics._parse_labels('engine="0",engine="1"')


@pytest.mark.parametrize(
    "labels",
    [
        'model_name="missing-end',
        'model_name="ends-with-backslash\\',
        'model_name="line\nbreak"',
        'model_name="valid" engine="0"',
        '1invalid="name"',
    ],
)
def test_malformed_labels_are_rejected(metrics, labels):
    with pytest.raises(ValueError):
        metrics._parse_labels(labels)


def test_missing_model_identity_cannot_produce_available_summary(metrics):
    no_model = snapshot().replace('model_name="vq2a8",', "")
    sampler = metrics.MetricsSampler("http://localhost", "vq2a8", fetcher=lambda *args: no_model)
    sampler.sample_once()
    result = sampler.summary()
    assert result["availability"] == "unavailable"
    assert result["server_running_mean"] is None
    assert result["cache_config"] is None
    for invalid_model in (None, "", 1):
        with pytest.raises(ValueError, match="model"):
            metrics.parse_metrics(no_model, invalid_model)


@pytest.mark.parametrize(
    "sample",
    [
        'vllm:num_requests_running{model_name="vq2a8",engine="0" 1',
        'vllm:num_requests_running{model_name="vq2a8",engine="0"}1',
        'vllm:num_requests_running{model_name="vq2a8",engine="0"} 1 extra extra',
    ],
)
def test_malformed_sample_is_not_accepted(metrics, sample):
    result = metrics.parse_metrics(sample, "vq2a8")
    assert not result["valid"]
    assert result["running"] is None


def test_absent_cache_metadata_does_not_invalidate_gauges(metrics):
    result = metrics.parse_metrics(snapshot(cache=False), "vq2a8")
    assert result["valid"]
    assert result["cache_config"]["enable_prefix_caching"] is None
    assert "block_size" not in result["cache_config"]
    inconsistent = snapshot(((1, 0), (1, 0)))
    inconsistent = inconsistent.replace(
        'enable_prefix_caching="True",engine="1"', 'enable_prefix_caching="False",engine="1"'
    )
    result = metrics.parse_metrics(inconsistent, "vq2a8", expected_engines=2)
    assert result["valid"]
    assert result["cache_config"]["enable_prefix_caching"] is None


def test_sampler_partial_failure_and_timed_window(metrics):
    fetcher = Mock(side_effect=[snapshot(((1, 2),)), TimeoutError("offline"), snapshot(((5, 0),))])
    times = iter((0, 0.2, 1, 1.2, 2, 2.2))
    sampler = metrics.MetricsSampler("http://localhost:8000", "vq2a8", fetcher=fetcher, clock=lambda: next(times))
    for _ in range(3):
        sampler.sample_once()
    result = sampler.summary()
    assert result["availability"] == "partial"
    assert (result["sample_count"], result["attempt_count"], result["error_count"]) == (2, 3, 1)
    assert result["server_running_mean"] == 3
    assert result["server_running_peak"] == 5
    assert result["server_waiting_mean"] == 1
    assert "offline" in result["errors"][0]["errors"][0]
    assert "not exact per-step" in result["scope"]
    selected = sampler.summary(started=2, ended=3)
    assert selected["availability"] == "available"
    assert selected["sample_count"] == 1
    assert selected["server_running_mean"] == 5
    assert sampler.summary(started=4)["availability"] == "unavailable"
    assert sampler.summary(started=4)["server_running_peak"] is None
    with pytest.raises(ValueError, match="precede"):
        sampler.summary(2, 1)


def test_context_samples_background_and_preserves_raw_snapshots(metrics, tmp_path):
    polled = threading.Event()
    count = 0

    def fetcher(base_url, timeout):
        nonlocal count
        count += 1
        if count >= 2:
            polled.set()
        return snapshot()

    path = tmp_path / "metrics.jsonl"
    with metrics.MetricsSampler(
        "http://localhost", "vq2a8", fetcher=fetcher, interval=0.01, snapshot_path=path
    ) as sampler:
        assert polled.wait(2)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= 2
    assert all(item["raw"] == snapshot() for item in records)
    assert all(item["started"] <= item["timestamp"] <= item["finished"] for item in records)
    assert all(item["utc"] for item in records)
    assert all("raw" not in item for item in sampler.samples)
    assert sampler.summary()["sample_count"] == len(records)
    assert not sampler._thread.is_alive()
    with pytest.raises(RuntimeError, match="restarted"):
        sampler.start()


def test_http_url_and_timeout(metrics, monkeypatch):
    opener = Mock(return_value=io.BytesIO(snapshot().encode()))
    monkeypatch.setattr(metrics, "urlopen", opener)
    assert metrics.fetch_metrics("http://localhost:8000/v1/", timeout=3) == snapshot()
    opener.assert_called_once_with("http://localhost:8000/metrics", timeout=3)


@pytest.mark.parametrize("kwargs", [{"expected_engines": 0}, {"interval": 0}, {"timeout": float("inf")}])
def test_sampler_rejects_invalid_configuration(metrics, kwargs):
    with pytest.raises(ValueError):
        metrics.MetricsSampler("http://localhost", "vq2a8", **kwargs)


def test_file_write_failure_is_recorded_as_partial_not_silently_dropped(metrics):
    sampler = metrics.MetricsSampler("http://localhost", "vq2a8", fetcher=lambda *args: snapshot())
    sampler.sample_once()
    sampler._output = Mock()
    sampler._output.write.side_effect = OSError("disk full")
    record = sampler.sample_once()
    assert "disk full" in record["error"]
    assert sampler.summary()["availability"] == "partial"
    assert sampler.summary()["sample_count"] == 1
    assert sampler.samples[-1]["raw"] == snapshot()
