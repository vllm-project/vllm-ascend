import asyncio
import time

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
