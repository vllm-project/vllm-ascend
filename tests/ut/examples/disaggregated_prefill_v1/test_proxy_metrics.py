import asyncio
import math
import sys
import time

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


def build_scheduler(prefill_ports=(19001,), decode_ports=(19002,)) -> proxy.SharedProxyScheduler:
    return proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", port) for port in prefill_ports],
        decoder_instances=[("127.0.0.1", port) for port in decode_ports],
    )


def parse_samples(rendered: bytes) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    samples = {}
    for family in text_string_to_metric_families(rendered.decode("utf-8")):
        for sample in family.samples:
            samples[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
    return samples


def sample_key(name: str, **labels: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    return name, tuple(sorted(labels.items()))


def instance_labels(role: str, instance: str = "127.0.0.1:19002") -> tuple[tuple[str, str], ...]:
    return (("instance", instance), ("role", role))


def test_render_metrics_reflects_scheduler_state_and_request_timings():
    scheduler = build_scheduler()
    prefiller = scheduler.begin_request(120.0)
    decoder = scheduler.pick_decoder(30.0)
    scheduler.finish_request(
        prefiller["key"],
        120.0,
        decoder["key"],
        30.0,
        True,
        {
            "prefill_seconds": 0.25,
            "kv_wait_seconds": 0.75,
            "e2e_seconds": 4.0,
            "recompute": 1,
            "completion_tokens": 42,
            "failed_stage": None,
        },
    )

    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))

    assert samples[("pd_proxy_inflight_requests", ())] == 0.0
    assert samples[("pd_proxy_waiting_instances", ())] == 0.0
    assert samples[("pd_proxy_requests_total", (("result", "ok"),))] == 1.0
    assert samples[("pd_proxy_recompute_total", ())] == 1.0
    assert samples[("pd_proxy_completion_tokens_total", ())] == 42.0

    # Load reserved by the scheduler is released once the request finishes.
    assert samples[("pd_proxy_instance_active_tokens", instance_labels("decode"))] == 0.0
    assert samples[("pd_proxy_instance_active_kv_cache", instance_labels("prefill", "127.0.0.1:19001"))] == 0.0
    assert samples[("pd_proxy_instance_pick_total", instance_labels("prefill", "127.0.0.1:19001"))] == 1.0
    assert samples[("pd_proxy_instance_pick_total", instance_labels("decode"))] == 1.0

    # Durations are histogrammed so that TTFT can be split into its legs.
    assert samples[("pd_proxy_prefill_seconds_count", ())] == 1.0
    assert samples[("pd_proxy_prefill_seconds_sum", ())] == pytest.approx(0.25)
    assert samples[("pd_proxy_kv_wait_seconds_sum", ())] == pytest.approx(0.75)
    assert samples[("pd_proxy_request_seconds_sum", ())] == pytest.approx(4.0)
    assert samples[("pd_proxy_prefill_seconds_bucket", (("le", "0.25"),))] == 1.0
    assert samples[("pd_proxy_prefill_seconds_bucket", (("le", "0.1"),))] == 0.0
    assert samples[("pd_proxy_prefill_seconds_bucket", (("le", "+Inf"),))] == 1.0


def test_every_admitted_request_is_counted_once_in_requests_total():
    scheduler = build_scheduler()
    # Every stage a request can fail in, plus cancellation, which is a result of
    # its own rather than a pipeline failure.
    failures = ("prefill", "decode_pick", "decode_status", "decode_connect", "decode_stream", "cancelled")
    for stage in failures:
        prefiller = scheduler.begin_request(10.0)
        scheduler.finish_request(
            prefiller["key"],
            10.0,
            None,
            0.0,
            True,
            {"failed_stage": stage, "e2e_seconds": 1.0},
        )

    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))

    # An early failure in the prefiller leg is counted by the same finish_request
    # call that releases it, so the result label always sums to the requests the
    # proxy admitted.
    assert sum(value for (name, _), value in samples.items() if name == "pd_proxy_requests_total") == len(failures)
    assert samples[("pd_proxy_requests_total", (("result", "error"),))] == 5.0
    assert samples[("pd_proxy_requests_total", (("result", "cancelled"),))] == 1.0
    assert samples[("pd_proxy_requests_failed_total", (("stage", "prefill"),))] == 1.0
    assert samples[("pd_proxy_requests_failed_total", (("stage", "decode_status"),))] == 1.0
    assert samples[("pd_proxy_requests_failed_total", (("stage", "decode_stream"),))] == 1.0
    assert samples.get(("pd_proxy_requests_failed_total", (("stage", "cancelled"),))) is None
    # Failed requests still contribute the time they spent inside the proxy.
    assert samples[("pd_proxy_request_seconds_count", ())] == float(len(failures))
    # No first decode chunk ever arrived, so the KV leg was never sampled.
    assert samples[("pd_proxy_kv_wait_seconds_count", ())] == 0.0
    assert samples[("pd_proxy_inflight_requests", ())] == 0.0


class RecordingRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    async def schedule(self, method, /, *args, **kwargs):
        self.calls.append((method, args, kwargs))


def test_aborted_prefill_selection_reports_metrics_through_finish_request():
    runtime = RecordingRuntime()
    metrics = proxy._failure_metrics("decode_status", time.monotonic())

    asyncio.run(
        proxy._abort_prefill_selection(runtime, "127.0.0.1:19001", 5.0, is_initial_request=True, metrics=metrics)
    )

    method, args, kwargs = runtime.calls[0]
    assert method == "finish_request"
    assert args == ("127.0.0.1:19001", 5.0, None, 0.0)
    assert kwargs["release_prefill_kv"] is True
    assert kwargs["metrics"] is metrics


def test_aborted_recompute_only_releases_its_prefill_reservation():
    runtime = RecordingRuntime()

    asyncio.run(proxy._abort_prefill_selection(runtime, "127.0.0.1:19001", 5.0, is_initial_request=False))

    # The enclosing request reports once, so this path must not finish it.
    assert [call[0] for call in runtime.calls] == ["release_prefill_kv"]


def test_failure_metrics_carry_the_stage_and_the_elapsed_time():
    metrics = proxy._failure_metrics("prefill", time.monotonic() - 1.5)
    assert metrics["failed_stage"] == "prefill"
    assert metrics["e2e_seconds"] >= 1.5
    # A caller without a request timer still reports the stage.
    assert proxy._failure_metrics("prefill", None) == {"failed_stage": "prefill"}


def test_taint_waiting_and_scale_events_are_exposed():
    scheduler = build_scheduler()
    scheduler.begin_request(10.0)
    assert scheduler.remove_instances(proxy.ServerRole.DECODE, [("127.0.0.1", 19002)]) is True
    scheduler.add_instances(proxy.ServerRole.PREFILL, [("127.0.0.1", 19003)])
    scheduler.activate_waiting_instance(proxy.ServerRole.PREFILL, "127.0.0.1", 19003)

    snapshot = scheduler.metrics_snapshot()
    assert snapshot["inflight_requests"] == 1
    assert snapshot["waiting_instances"] == 0
    assert [item["instance"] for item in snapshot["instances"] if item["tainted"]] == ["127.0.0.1:19002"]

    samples = parse_samples(proxy.render_metrics(snapshot))
    assert samples[("pd_proxy_instance_tainted", instance_labels("decode"))] == 1.0
    assert samples[("pd_proxy_instance_tainted", instance_labels("prefill", "127.0.0.1:19003"))] == 0.0
    assert samples[("pd_proxy_instances_added_total", (("role", "prefill"),))] == 1.0

    # Draining completes once the in-flight request is released.
    scheduler.finish_request(None, 0.0, None, 0.0, True, None)
    scheduler.finalize_tainted_instances()
    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))
    assert samples[("pd_proxy_instances_removed_total", (("role", "decode"),))] == 1.0
    assert samples.get(("pd_proxy_instance_tainted", instance_labels("decode"))) is None


def test_histogram_buckets_are_cumulative():
    metrics = proxy.ProxyMetrics()
    for value in (0.05, 0.3, 2.0):
        metrics.observe("pd_proxy_prefill_seconds", value)

    state = metrics.snapshot()["histograms"]["pd_proxy_prefill_seconds"]
    assert state["observations"] == 3
    assert state["total"] == pytest.approx(2.35)
    assert state["counts"] == sorted(state["counts"])
    # Buckets are upper bounds: 0.05 lands in le="0.05" and 0.3 in le="0.5".
    bounds = dict(zip(state["upper_bounds"], state["counts"]))
    assert bounds[0.01] == 0
    assert bounds[0.05] == 1
    assert bounds[0.1] == 1
    assert bounds[0.5] == 2
    assert bounds[2.5] == 3
    assert bounds[60.0] == 3


def backend_metrics_text(*extra_lines: str) -> str:
    return (
        "\n".join(
            [
                "# HELP vllm:num_requests_running Number of requests running on the engine.",
                "# TYPE vllm:num_requests_running gauge",
                'vllm:num_requests_running{model_name="qwen"} 2.0',
                "# HELP vllm:request_success_total Successfully finished requests.",
                "# TYPE vllm:request_success_total counter",
                'vllm:request_success_total{finished_reason="stop",model_name="qwen,1"} 5.0',
                'vllm:request_success_created{finished_reason="stop",model_name="qwen,1"} 1700000000.0',
                "# HELP vllm:e2e_request_latency_seconds End to end request latency.",
                "# TYPE vllm:e2e_request_latency_seconds histogram",
                'vllm:e2e_request_latency_seconds_bucket{le="0.5"} 1.0',
                'vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 3.0',
                "vllm:e2e_request_latency_seconds_sum 1.2",
                "vllm:e2e_request_latency_seconds_count 3.0",
                # Hardware / runtime namespaces are dropped before merging.
                "# TYPE npu_utilization gauge",
                'npu_utilization{device="0"} 88.0',
                "# TYPE node_memory_MemAvailable_bytes gauge",
                "node_memory_MemAvailable_bytes 1.0",
                "# TYPE process_cpu_seconds_total counter",
                "process_cpu_seconds_total 42.0",
                "# TYPE python_info gauge",
                'python_info{version="3.10"} 1.0',
                *extra_lines,
            ]
        )
        + "\n"
    )


def backend_result(role: str, instance: str, text: str) -> dict:
    return {"role": role, "instance": instance, "ok": True, "text": text}


def test_merge_backend_metrics_relabels_series_per_backend_and_drops_hardware_namespaces():
    merged = proxy.merge_backend_metrics(
        [
            backend_result("prefill", "10.0.0.1:8001", backend_metrics_text()),
            backend_result("decode", "10.0.0.3:8002", backend_metrics_text()),
        ]
    )

    assert merged["up"] == {
        ("prefill", "10.0.0.1:8001"): 1.0,
        ("decode", "10.0.0.3:8002"): 1.0,
    }
    assert merged["failed"] == []

    text = proxy.render_backend_families(merged["families"])
    samples = parse_samples(text.encode())
    families = {family.name: family for family in text_string_to_metric_families(text)}

    # HELP/TYPE survive the round trip; without them histogram_quantile cannot
    # tell the buckets apart from ordinary untyped samples.
    assert families["vllm:e2e_request_latency_seconds"].type == "histogram"
    assert families["vllm:e2e_request_latency_seconds"].documentation == "End to end request latency."
    assert families["vllm:request_success"].type == "counter"
    assert families["vllm:num_requests_running"].type == "gauge"

    # Both pools expose the same family. Series are kept per backend (role +
    # instance) rather than summed, so attribution is not lost.
    assert (
        samples[
            sample_key(
                "vllm:num_requests_running",
                instance="10.0.0.1:8001",
                model_name="qwen",
                role="prefill",
            )
        ]
        == 2.0
    )
    assert (
        samples[
            sample_key(
                "vllm:num_requests_running",
                instance="10.0.0.3:8002",
                model_name="qwen",
                role="decode",
            )
        ]
        == 2.0
    )
    assert (
        samples[
            sample_key(
                "vllm:e2e_request_latency_seconds_bucket",
                instance="10.0.0.3:8002",
                le="+Inf",
                role="decode",
            )
        ]
        == 3.0
    )
    assert (
        samples[
            sample_key(
                "vllm:request_success_total",
                finished_reason="stop",
                instance="10.0.0.1:8001",
                model_name="qwen,1",
                role="prefill",
            )
        ]
        == 5.0
    )

    assert not any("_created" in name for name, _ in samples)
    assert not any(name.startswith(("npu_", "node_", "process_", "python_")) for name, _ in samples)


def test_merge_backend_metrics_preserves_foreign_identity_labels_and_isolates_bad_backends():
    collision = backend_result(
        "prefill",
        "10.0.0.1:8001",
        "# TYPE vllm:custom gauge\n"
        'vllm:custom{instance="backend-a",role="backend-role"} 1.0\n'
        "# TYPE vllm:missing gauge\n"
        "vllm:missing NaN\n"
        # A buggy backend repeating a series must not poison the merged scrape.
        "# TYPE vllm:duplicated gauge\n"
        "vllm:duplicated 1.0\n"
        "vllm:duplicated 2.0\n"
        # The proxy namespace is reserved even if a backend emits the same name.
        "# TYPE pd_proxy_requests_total counter\n"
        'pd_proxy_requests_total{result="ok"} 999.0\n',
    )
    malformed = backend_result("decode", "10.0.0.3:8002", "this is not an exposition line\n")
    conflicting = backend_result(
        "decode",
        "10.0.0.4:8002",
        "# TYPE vllm:custom counter\nvllm:custom 9.0\n",
    )

    merged = proxy.merge_backend_metrics([collision, malformed, conflicting])

    assert merged["up"] == {
        ("prefill", "10.0.0.1:8001"): 1.0,
        ("decode", "10.0.0.3:8002"): 0.0,
        ("decode", "10.0.0.4:8002"): 1.0,
    }
    assert merged["failed"] == ["decode:10.0.0.3:8002"]

    text = proxy.render_backend_families(merged["families"])
    samples = parse_samples(text.encode())

    # A backend that already uses role/instance keeps its values under exported_*.
    assert (
        samples[
            sample_key(
                "vllm:custom",
                exported_instance="backend-a",
                exported_role="backend-role",
                instance="10.0.0.1:8001",
                role="prefill",
            )
        ]
        == 1.0
    )
    # Same family declared with a different type by another backend is dropped
    # instead of emitting samples under a wrong TYPE.
    assert not any(name == "vllm:custom" and ("instance", "10.0.0.4:8002") in labels for name, labels in samples)
    assert math.isnan(samples[sample_key("vllm:missing", instance="10.0.0.1:8001", role="prefill")])
    assert 'vllm:missing{role="prefill",instance="10.0.0.1:8001"} NaN' in text
    # First occurrence wins and the duplicate is not emitted twice.
    assert samples[sample_key("vllm:duplicated", instance="10.0.0.1:8001", role="prefill")] == 1.0
    assert text.count("vllm:duplicated{") == 1
    # Backend metrics under the proxy's own namespace are dropped.
    assert not merged_contains(merged, "pd_proxy_requests_total")
    assert "999" not in text


def merged_contains(merged: dict, family_name: str) -> bool:
    return any(family["name"] == family_name for family in merged["families"])


def test_collect_backend_metrics_uses_mock_backends_and_exposes_scrape_health():
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.port == 8001:
            return httpx.Response(200, text=backend_metrics_text())
        return httpx.Response(503, text="unavailable")

    scheduler = build_scheduler(prefill_ports=(8001,), decode_ports=(8002,))
    payload = asyncio.run(
        proxy.collect_backend_metrics(
            scheduler,
            timeout=1.0,
            exclude_prefixes=proxy.DEFAULT_METRICS_EXCLUDE_PREFIXES,
            transport=httpx.MockTransport(handler),
        )
    )

    assert sorted(requested) == [
        "http://127.0.0.1:8001/metrics",
        "http://127.0.0.1:8002/metrics",
    ]
    assert payload["up"] == {
        ("prefill", "127.0.0.1:8001"): 1.0,
        ("decode", "127.0.0.1:8002"): 0.0,
    }
    assert payload["failed"] == ["decode:127.0.0.1:8002"]

    scheduler.set_backend_metrics({**payload, "timestamp": 123.0, "scrape_seconds": 0.25})
    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))

    # One failed backend only marks itself down; proxy metrics and the healthy
    # backend stay in the same response.
    assert samples[sample_key("pd_proxy_backend_up", instance="127.0.0.1:8001", role="prefill")] == 1.0
    assert samples[sample_key("pd_proxy_backend_up", instance="127.0.0.1:8002", role="decode")] == 0.0
    assert samples[("pd_proxy_backend_scrape_timestamp_seconds", ())] == 123.0
    assert samples[("pd_proxy_backend_scrape_seconds", ())] == 0.25
    assert samples[("pd_proxy_inflight_requests", ())] == 0.0
    assert (
        samples[
            sample_key(
                "vllm:num_requests_running",
                instance="127.0.0.1:8001",
                model_name="qwen",
                role="prefill",
            )
        ]
        == 2.0
    )
    assert not any(
        name == "vllm:num_requests_running" and ("instance", "127.0.0.1:8002") in labels for name, labels in samples
    )


def test_backend_metrics_are_omitted_until_first_scrape():
    scheduler = build_scheduler()
    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))
    assert not any(name.startswith(("pd_proxy_backend_", "vllm:")) for name, _ in samples)

    scheduler.set_backend_metrics(
        {
            "up": {
                ("prefill", "127.0.0.1:19001"): 1.0,
                ("decode", "127.0.0.1:19002"): 1.0,
                ("decode", "10.9.9.9:1"): 0.0,
            },
            "text": "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0.0\n",
            "timestamp": 5.0,
            "scrape_seconds": 0.1,
        }
    )
    samples = parse_samples(proxy.render_metrics(scheduler.metrics_snapshot()))
    # The backend section is one atomic snapshot of the last poller round, so a
    # backend that failed its scrape keeps its `up=0` point next to the rest.
    assert samples[sample_key("pd_proxy_backend_up", instance="127.0.0.1:19001", role="prefill")] == 1.0
    assert samples[sample_key("pd_proxy_backend_up", instance="127.0.0.1:19002", role="decode")] == 1.0
    assert samples[sample_key("pd_proxy_backend_up", instance="10.9.9.9:1", role="decode")] == 0.0


def test_parse_args_backend_metrics_flags(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy"])
    args = proxy.parse_args()
    assert args.metrics_scrape_interval == 5.0
    assert args.metrics_scrape_timeout == 3.0
    assert args.metrics_exclude_prefix is None

    monkeypatch.setattr(
        sys,
        "argv",
        ["proxy", "--metrics-scrape-interval", "0", "--metrics-exclude-prefix", "npu_"],
    )
    args = proxy.parse_args()
    assert args.metrics_scrape_interval == 0.0
    assert args.metrics_exclude_prefix == ["npu_"]

    # An empty prefix list keeps every backend metric.
    monkeypatch.setattr(sys, "argv", ["proxy", "--metrics-exclude-prefix"])
    assert proxy.parse_args().metrics_exclude_prefix == []
