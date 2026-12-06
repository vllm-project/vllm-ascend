# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACL graph replay metrics for the V2 model runner.

Every V2 ACL graph (FULL, PIECEWISE and drafter graphs) is an
``UpdatableGraph``, so one hook on ``UpdatableGraph.replay`` covers all replay
dispatch paths. Capture-side metrics are listed as deleted in the
ModelRunnerV2 DFX sheet, so only replay is instrumented.

Two label-free histograms, both detail-level:

- ``graph:replay:duration_ms`` is the host-side CPU time of *dispatching* one
  replay (``time.thread_time_ns`` around the call). The replay is enqueued
  asynchronously onto the NPU stream, so this covers Python orchestration
  plus async enqueue and does **not** include device execution. A value that
  stays small is the point of ACL graphs; a rising value means the host
  dispatch path grew heavier and can become the CPU-bound limit.
- ``graph:replay:device_ms`` is the device execution span of one replay,
  measured with a reusable ``torch.npu.Event`` pair recorded around the call.
  Only every ``_DEVICE_SAMPLE_INTERVAL``-th enabled call is sampled, and
  finished samples are drained on later calls with non-blocking ``query()``
  polls: the host never synchronizes on the device for this metric, and an
  unfinished sample is simply left pending.

The event pool below is per-process mutable state. Replays run serially on
the worker main thread, so no locking is needed; the pending deque stays
short because every enabled call drains it.
"""

import time
from collections import deque
from typing import Any

import torch

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    metric_enabled,
    record_observation,
    safe_recording,
)

_ACL_GRAPH_KEY = "acl_graph"
_DEVICE_SAMPLE_INTERVAL = 10
_NS_PER_MS = 1_000_000.0

_HOST_SPEC = MetricSpec(
    "graph:replay:duration_ms",
    MetricType.HISTOGRAM,
    (),
    level=METRIC_LEVEL_DETAIL,
)
_DEVICE_SPEC = MetricSpec(
    "graph:replay:device_ms",
    MetricType.HISTOGRAM,
    (),
    level=METRIC_LEVEL_DETAIL,
)
_SPECS = (_HOST_SPEC, _DEVICE_SPEC)

_recorders: dict[str, Any] = {}
_ev_call_n = 0
_ev_free: list[tuple[Any, Any]] = []
_ev_pending: deque[tuple[Any, Any]] = deque()


def _get_event_pair() -> tuple[Any, Any] | None:
    """Reuse a recycled event pair, or create a fresh timing-enabled one."""
    if _ev_free:
        return _ev_free.pop()
    with safe_recording(_ACL_GRAPH_KEY):
        return torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    return None


def _drain_pending() -> None:
    """Record finished device samples; never block on an unfinished one."""
    with safe_recording(_ACL_GRAPH_KEY):
        while _ev_pending:
            start, end = _ev_pending[0]
            if not end.query():
                break
            elapsed_ms = start.elapsed_time(end)
            _ev_pending.popleft()
            _ev_free.append((start, end))
            record_observation(
                _recorders,
                _ACL_GRAPH_KEY,
                _SPECS,
                _DEVICE_SPEC,
                elapsed_ms,
                {},
                _ACL_GRAPH_KEY,
            )


def graph_replay_handler(original_func, graph, *args, **kwargs):
    """Host dispatch CPU time of one replay; device span sampled 1-in-10."""
    global _ev_call_n
    # Level gate first: at basic level this stays a pure passthrough with no
    # timing reads, no counters and no event traffic on the per-step path.
    if not metric_enabled(_HOST_SPEC):
        return original_func(graph, *args, **kwargs)

    _ev_call_n += 1
    events = _get_event_pair() if _ev_call_n % _DEVICE_SAMPLE_INTERVAL == 0 else None
    _drain_pending()

    armed = False
    if events is not None:
        with safe_recording(_ACL_GRAPH_KEY):
            events[0].record()
            armed = True
    started = time.thread_time_ns()
    result = original_func(graph, *args, **kwargs)
    host_ms = (time.thread_time_ns() - started) / _NS_PER_MS
    if events is not None and armed:
        with safe_recording(_ACL_GRAPH_KEY):
            events[1].record()
            _ev_pending.append(events)
    record_observation(
        _recorders,
        _ACL_GRAPH_KEY,
        _SPECS,
        _HOST_SPEC,
        host_ms,
        {},
        _ACL_GRAPH_KEY,
    )
    return result
