# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EP dispatch/combine MS Service Metric collection."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

_PACKAGE_ROOT = Path(__file__).parents[3] / "vllm_ascend" / "observability" / "ms_metrics"
_COMMON_MODULE = "vllm_ascend.observability.ms_metrics.handlers.common"
_LEVEL_MODULE = "vllm_ascend.observability.ms_metrics.level"


def _load_source(module_name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, _PACKAGE_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_parallel_env(monkeypatch, *, metrics: Mock | None, level: str = "detail"):
    if metrics is not None:
        metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
        api_module = ModuleType("ms_service_metric.provider_api")
        api_module.MetricType = metric_type  # type: ignore[attr-defined]
        api_module.get_metric_recorder = lambda: metrics  # type: ignore[attr-defined]
        pkg_module = ModuleType("ms_service_metric")
        pkg_module.provider_api = api_module  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ms_service_metric", pkg_module)
        monkeypatch.setitem(sys.modules, "ms_service_metric.provider_api", api_module)
    else:
        monkeypatch.delitem(sys.modules, "ms_service_metric", raising=False)
        monkeypatch.delitem(sys.modules, "ms_service_metric.provider_api", raising=False)

    level_mod = _load_source("test_ep_level", "level.py")
    level_mod.set_metric_level(level)
    monkeypatch.setitem(sys.modules, _LEVEL_MODULE, level_mod)

    common_mod = _load_source("test_ep_common", "handlers/common.py")
    monkeypatch.setitem(sys.modules, _COMMON_MODULE, common_mod)

    parallel_mod = _load_source("test_ep_parallel", "handlers/parallel.py")
    return parallel_mod, common_mod


class _FakeNPUEvent:
    """Minimal stand-in for ``torch.npu.Event(enable_timing=True)``."""

    def __init__(self, clock: list[float], *, ready: bool = True, fail_query: bool = False) -> None:
        self._clock = clock
        self.ready = ready
        self.fail_query = fail_query
        self.timestamp_ms: float = 0.0
        self.record_calls: int = 0

    def record(self, stream=None) -> None:
        self.record_calls += 1
        self.timestamp_ms = self._clock[0]

    def query(self) -> bool:
        if self.fail_query:
            raise RuntimeError("simulated event query failure")
        return self.ready

    def elapsed_time(self, end_event: "_FakeNPUEvent") -> float:
        return end_event.timestamp_ms - self.timestamp_ms


def test_ep_comm_timing_noop_at_basic_level(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="basic")
    created = 0

    def _factory():
        nonlocal created
        created += 1
        return _FakeNPUEvent([0.0])

    parallel.begin_ep_comm_step(active=True)
    assert parallel.ep_comm_timing_enabled() is False
    assert parallel.record_ep_comm_event(event_factory=_factory) is None
    parallel.flush_ep_comm_step(failed=False)

    assert created == 0
    metrics.record_metric.assert_not_called()


def test_ep_comm_timing_noop_without_provider(monkeypatch):
    parallel, _ = _install_parallel_env(monkeypatch, metrics=None, level="detail")

    parallel.begin_ep_comm_step(active=True)
    assert parallel.ep_comm_timing_enabled() is False
    assert parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent([0.0])) is None
    parallel.flush_ep_comm_step(failed=False)


def test_ep_comm_timing_aggregates_layers_per_step_and_recycles_events(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="detail")
    clock = [0.0]
    created_events: list[_FakeNPUEvent] = []

    def _factory():
        evt = _FakeNPUEvent(clock, ready=True)
        created_events.append(evt)
        return evt

    parallel.begin_ep_comm_step(active=True)
    # Layer 0: dispatch 1.5ms, combine 2.0ms
    s0 = parallel.record_ep_comm_event(event_factory=_factory)
    clock[0] += 1.5
    e0 = parallel.record_ep_comm_event(event_factory=_factory)
    parallel.record_ep_dispatch_span("MC2", 3, s0, e0)

    c_s0 = parallel.record_ep_comm_event(event_factory=_factory)
    clock[0] += 2.0
    c_e0 = parallel.record_ep_comm_event(event_factory=_factory)
    parallel.record_ep_combine_span("MC2", 3, c_s0, c_e0)

    # Layer 1: dispatch 0.5ms, combine 1.25ms
    s1 = parallel.record_ep_comm_event(event_factory=_factory)
    clock[0] += 0.5
    e1 = parallel.record_ep_comm_event(event_factory=_factory)
    parallel.record_ep_dispatch_span("MC2", 3, s1, e1)

    c_s1 = parallel.record_ep_comm_event(event_factory=_factory)
    clock[0] += 1.25
    c_e1 = parallel.record_ep_comm_event(event_factory=_factory)
    parallel.record_ep_combine_span("MC2", 3, c_s1, c_e1)

    parallel.flush_ep_comm_step(failed=False)

    assert metrics.record_metric.call_count == 2
    calls = {call.args[0]: call.kwargs for call in metrics.record_metric.call_args_list}
    assert calls["parallel:ep_dispatch_duration_ms"] == {
        "value": 2.0,
        "labels": {"comm": "MC2", "ep_rank": "3"},
    }
    assert calls["parallel:ep_combine_duration_ms"] == {
        "value": 3.25,
        "labels": {"comm": "MC2", "ep_rank": "3"},
    }
    # All 8 events were returned to the pool and will be reused on the next step.
    assert len(created_events) == 8
    assert len(parallel._ep_comm_collector._event_pool) == 8

    metrics.reset_mock()
    parallel.begin_ep_comm_step(active=True)
    s2 = parallel.record_ep_comm_event(event_factory=_factory)
    clock[0] += 0.75
    e2 = parallel.record_ep_comm_event(event_factory=_factory)
    parallel.record_ep_dispatch_span("MC2", 3, s2, e2)
    parallel.flush_ep_comm_step(failed=False)

    assert len(created_events) == 8
    metrics.record_metric.assert_called_once_with(
        "parallel:ep_dispatch_duration_ms",
        value=0.75,
        labels={"comm": "MC2", "ep_rank": "3"},
    )


def test_ep_comm_timing_defers_unready_step_without_blocking(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="detail")
    clock = [10.0]
    step1_events: list[_FakeNPUEvent] = []

    def _step1_factory():
        evt = _FakeNPUEvent(clock, ready=False)
        step1_events.append(evt)
        return evt

    parallel.begin_ep_comm_step(active=True)
    s = parallel.record_ep_comm_event(event_factory=_step1_factory)
    clock[0] += 4.0
    e = parallel.record_ep_comm_event(event_factory=_step1_factory)
    parallel.record_ep_dispatch_span("ALLTOALL", 1, s, e)
    parallel.flush_ep_comm_step(failed=False)

    # Not ready yet: no blocking wait, no metric emitted.
    metrics.record_metric.assert_not_called()
    assert len(parallel._ep_comm_collector._pending_steps) == 1

    # Mark step 1 complete; next step's flush drains it cleanly.
    for evt in step1_events:
        evt.ready = True
    parallel.begin_ep_comm_step(active=False)
    parallel.flush_ep_comm_step(failed=False)

    metrics.record_metric.assert_called_once_with(
        "parallel:ep_dispatch_duration_ms",
        value=4.0,
        labels={"comm": "ALLTOALL", "ep_rank": "1"},
    )
    assert len(parallel._ep_comm_collector._pending_steps) == 0


def test_ep_comm_timing_discards_failed_and_inactive_steps(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="detail")
    clock = [0.0]

    # Inactive step (dummy_run / is_profile)
    parallel.begin_ep_comm_step(active=False)
    assert parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent(clock)) is None
    parallel.flush_ep_comm_step(failed=False)
    metrics.record_metric.assert_not_called()

    # Failed step discards staged spans and recycles events
    parallel.begin_ep_comm_step(active=True)
    s = parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent(clock))
    clock[0] += 3.0
    e = parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent(clock))
    parallel.record_ep_dispatch_span("MC2", 0, s, e)
    parallel.flush_ep_comm_step(failed=True)

    metrics.record_metric.assert_not_called()
    assert len(parallel._ep_comm_collector._pending_steps) == 0
    assert len(parallel._ep_comm_collector._event_pool) == 2


def test_ep_comm_timing_separates_mixed_comm_types_in_one_step(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="detail")
    clock = [0.0]

    parallel.begin_ep_comm_step(active=True)
    for comm, delta in (("MC2", 1.0), ("ALLTOALL", 2.5)):
        s = parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent(clock))
        clock[0] += delta
        e = parallel.record_ep_comm_event(event_factory=lambda: _FakeNPUEvent(clock))
        parallel.record_ep_dispatch_span(comm, 2, s, e)
    parallel.flush_ep_comm_step(failed=False)

    assert metrics.record_metric.call_count == 2
    recorded = {
        (c.kwargs["labels"]["comm"], c.kwargs["labels"]["ep_rank"]): c.kwargs["value"]
        for c in metrics.record_metric.call_args_list
    }
    assert recorded == {("MC2", "2"): 1.0, ("ALLTOALL", "2"): 2.5}


def test_ep_comm_timing_drops_oldest_when_pending_queue_full(monkeypatch):
    metrics = Mock()
    parallel, _ = _install_parallel_env(monkeypatch, metrics=metrics, level="detail")
    collector = parallel._EPCommStepCollector(max_pending_steps=2, max_pooled_events=16)
    monkeypatch.setattr(parallel, "_ep_comm_collector", collector)
    clock = [0.0]
    all_events: list[_FakeNPUEvent] = []

    def _unready_factory():
        evt = _FakeNPUEvent(clock, ready=False)
        all_events.append(evt)
        return evt

    for idx in range(3):
        parallel.begin_ep_comm_step(active=True)
        s = parallel.record_ep_comm_event(event_factory=_unready_factory)
        clock[0] += float(idx + 1)
        e = parallel.record_ep_comm_event(event_factory=_unready_factory)
        parallel.record_ep_dispatch_span("MC2", 0, s, e)
        parallel.flush_ep_comm_step(failed=False)

    # Queue is capped at 2; step 0 (1.0ms) was dropped and its 2 events recycled.
    assert len(collector._pending_steps) == 2
    assert len(collector._event_pool) == 2

    for evt in all_events:
        evt.ready = True
    parallel.begin_ep_comm_step(active=False)
    parallel.flush_ep_comm_step(failed=False)

    values = [c.kwargs["value"] for c in metrics.record_metric.call_args_list]
    assert values == [2.0, 3.0]
