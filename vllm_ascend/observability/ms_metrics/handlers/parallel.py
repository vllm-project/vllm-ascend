# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metrics for MoE communication selection and EP dispatch/combine duration.

``set_additional_forward_context`` is the upstream platform hook that runs once
per forward context. It selects the MoE communication method, which is where
ModelRunner V2 exposes the per-step choice.

EP dispatch/combine timing cannot use a YAML symbol hook on ``fused_experts``
or ``token_dispatch``/``token_combine`` because those methods execute on the
``@support_torch_compile`` / ACLGraph capture path (see PR #25038 and
``test_ms_metrics_hook_specs.py``). Instead, ``MoECommMethod.fused_experts``
records pooled NPU timing events directly when the ``detail`` level is active
and the stream is not capturing, and ``NPUModelRunner.execute_model`` drains
completed steps non-blockingly via ``Event.query()`` at step boundaries.

Coverage boundary:
- Covers ``MC2CommImpl``, ``AlltoAllCommImpl``, and ``AllGatherCommImpl`` when
  ``ep_size > 1`` and execution is outside ACLGraph capture.
- ``FusedMC2CommImpl`` / ``DeepGemmFusedMC2CommImpl`` run a single fused
  ``mega_moe`` kernel where dispatch, expert GEMM, and combine cannot be split
  at the Python layer, so they are intentionally excluded.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    metric_enabled,
    record_observation,
    safe_recording,
)

_recorders: dict[str, Any] = {}
_KEY = "parallel"

_MOE_COMM_SELECTION_SPEC = MetricSpec(
    "parallel:moe_comm_selection_total",
    MetricType.COUNTER,
    ("comm",),
    level=METRIC_LEVEL_DETAIL,
)
_EP_DISPATCH_DURATION_SPEC = MetricSpec(
    "parallel:ep_dispatch_duration_ms",
    MetricType.HISTOGRAM,
    ("comm", "ep_rank"),
    level=METRIC_LEVEL_DETAIL,
)
_EP_COMBINE_DURATION_SPEC = MetricSpec(
    "parallel:ep_combine_duration_ms",
    MetricType.HISTOGRAM,
    ("comm", "ep_rank"),
    level=METRIC_LEVEL_DETAIL,
)
_SPECS = (
    _MOE_COMM_SELECTION_SPEC,
    _EP_DISPATCH_DURATION_SPEC,
    _EP_COMBINE_DURATION_SPEC,
)

_MAX_PENDING_STEPS = 64
_MAX_POOLED_EVENTS = 512


@dataclass
class _EPCommSpanBucket:
    dispatch_spans: list[tuple[Any, Any]] = field(default_factory=list)
    combine_spans: list[tuple[Any, Any]] = field(default_factory=list)


@dataclass
class _PendingEPCommStep:
    buckets: dict[tuple[str, str], _EPCommSpanBucket]
    last_event: Any


class _EPCommStepCollector:
    """Per-process non-blocking NPU event collector for EP dispatch/combine."""

    def __init__(
        self,
        *,
        max_pending_steps: int = _MAX_PENDING_STEPS,
        max_pooled_events: int = _MAX_POOLED_EVENTS,
    ) -> None:
        self._max_pending_steps = max_pending_steps
        self._max_pooled_events = max_pooled_events
        self._step_active: bool = False
        self._current_buckets: dict[tuple[str, str], _EPCommSpanBucket] = {}
        self._current_last_event: Any = None
        self._pending_steps: deque[_PendingEPCommStep] = deque()
        self._event_pool: list[Any] = []

    def begin_step(self, *, active: bool) -> None:
        """Start a forward step. Warmup/dummy/profile runs pass ``active=False``."""
        self._discard_current()
        self._step_active = active and ep_comm_timing_enabled()

    def is_recording(self) -> bool:
        return self._step_active and ep_comm_timing_enabled()

    def record_event(self, event_factory: Callable[[], Any] | None = None) -> Any:
        """Acquire a pooled timing event and record it on the current NPU stream."""
        if not self.is_recording():
            return None
        if event_factory is None:
            import torch

            npu = getattr(torch, "npu", None)
            if npu is None:
                return None
            is_capturing = getattr(npu, "is_current_stream_capturing", None)
            if callable(is_capturing) and is_capturing():
                return None
            event = self._event_pool.pop() if self._event_pool else npu.Event(enable_timing=True)
            event.record(npu.current_stream())
            return event
        event = self._event_pool.pop() if self._event_pool else event_factory()
        event.record()
        return event

    def add_dispatch_span(self, comm: str, ep_rank: int | str, start_evt: Any, end_evt: Any) -> None:
        if start_evt is None or end_evt is None:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)
            return
        if not self._step_active:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)
            return
        bucket = self._current_buckets.setdefault((comm, str(ep_rank)), _EPCommSpanBucket())
        bucket.dispatch_spans.append((start_evt, end_evt))
        self._current_last_event = end_evt

    def add_combine_span(self, comm: str, ep_rank: int | str, start_evt: Any, end_evt: Any) -> None:
        if start_evt is None or end_evt is None:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)
            return
        if not self._step_active:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)
            return
        bucket = self._current_buckets.setdefault((comm, str(ep_rank)), _EPCommSpanBucket())
        bucket.combine_spans.append((start_evt, end_evt))
        self._current_last_event = end_evt

    def flush_step(self, *, failed: bool = False) -> None:
        """Queue the finished step (if valid) and non-blockingly drain ready steps."""
        if failed or not self._step_active or not self._current_buckets or self._current_last_event is None:
            self._discard_current()
        else:
            if len(self._pending_steps) >= self._max_pending_steps:
                dropped = self._pending_steps.popleft()
                self._recycle_step(dropped)
            self._pending_steps.append(
                _PendingEPCommStep(
                    buckets=self._current_buckets,
                    last_event=self._current_last_event,
                )
            )
            self._current_buckets = {}
            self._current_last_event = None
        self._step_active = False
        self._drain_ready()

    def _drain_ready(self) -> None:
        while self._pending_steps:
            step = self._pending_steps[0]
            try:
                ready = bool(step.last_event.query())
            except Exception:
                self._pending_steps.popleft()
                self._recycle_step(step)
                continue
            if not ready:
                break
            self._pending_steps.popleft()
            try:
                self._emit_step(step)
            finally:
                self._recycle_step(step)

    def _emit_step(self, step: _PendingEPCommStep) -> None:
        with safe_recording("parallel"):
            for (comm, ep_rank), bucket in step.buckets.items():
                labels = {"comm": comm, "ep_rank": ep_rank}
                if bucket.dispatch_spans and metric_enabled(_EP_DISPATCH_DURATION_SPEC):
                    dispatch_ms = sum(float(start.elapsed_time(end)) for start, end in bucket.dispatch_spans)
                    record_observation(
                        _recorders,
                        _KEY,
                        _SPECS,
                        _EP_DISPATCH_DURATION_SPEC,
                        dispatch_ms,
                        labels,
                        "parallel",
                    )
                if bucket.combine_spans and metric_enabled(_EP_COMBINE_DURATION_SPEC):
                    combine_ms = sum(float(start.elapsed_time(end)) for start, end in bucket.combine_spans)
                    record_observation(
                        _recorders,
                        _KEY,
                        _SPECS,
                        _EP_COMBINE_DURATION_SPEC,
                        combine_ms,
                        labels,
                        "parallel",
                    )

    def _discard_current(self) -> None:
        for bucket in self._current_buckets.values():
            self._recycle_bucket(bucket)
        self._current_buckets = {}
        self._current_last_event = None

    def _recycle_step(self, step: _PendingEPCommStep) -> None:
        for bucket in step.buckets.values():
            self._recycle_bucket(bucket)

    def _recycle_bucket(self, bucket: _EPCommSpanBucket) -> None:
        for start_evt, end_evt in bucket.dispatch_spans:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)
        for start_evt, end_evt in bucket.combine_spans:
            self._recycle_event(start_evt)
            self._recycle_event(end_evt)

    def _recycle_event(self, event: Any) -> None:
        if event is not None and len(self._event_pool) < self._max_pooled_events:
            self._event_pool.append(event)

    def reset(self) -> None:
        """Clear all staged, pending, and pooled events (intended for tests)."""
        self._discard_current()
        self._pending_steps.clear()
        self._event_pool.clear()
        self._step_active = False


_ep_comm_collector = _EPCommStepCollector()


def ep_comm_timing_enabled() -> bool:
    """Return whether EP dispatch/combine timing should be collected."""
    return metric_enabled(_EP_DISPATCH_DURATION_SPEC) or metric_enabled(_EP_COMBINE_DURATION_SPEC)


def begin_ep_comm_step(*, active: bool = True) -> None:
    """Begin an EP communication timing step in ``NPUModelRunner.execute_model``."""
    _ep_comm_collector.begin_step(active=active)


def record_ep_comm_event(event_factory: Callable[[], Any] | None = None) -> Any:
    """Record a pooled NPU timing event when EP timing is active for this step."""
    return _ep_comm_collector.record_event(event_factory=event_factory)


def record_ep_dispatch_span(comm: str, ep_rank: int | str, start_evt: Any, end_evt: Any) -> None:
    """Stage one MoE layer's EP dispatch event pair for step-end aggregation."""
    _ep_comm_collector.add_dispatch_span(comm, ep_rank, start_evt, end_evt)


def record_ep_combine_span(comm: str, ep_rank: int | str, start_evt: Any, end_evt: Any) -> None:
    """Stage one MoE layer's EP combine event pair for step-end aggregation."""
    _ep_comm_collector.add_combine_span(comm, ep_rank, start_evt, end_evt)


def flush_ep_comm_step(*, failed: bool = False) -> None:
    """Finalize the current step and non-blockingly emit ready EP timing metrics."""
    _ep_comm_collector.flush_step(failed=failed)


def moe_comm_selection_handler(original_func, *args, **kwargs):
    """Count the MoE communication method chosen for each forward context.

    Non-MoE models return ``None`` and are skipped instead of being recorded as
    a ``comm=none`` series.
    """
    # Level gate first: skip the result inspection and the label resolution on
    # the per-forward path when the detail level is not enabled.
    if not metric_enabled(_MOE_COMM_SELECTION_SPEC):
        return original_func(*args, **kwargs)
    result = original_func(*args, **kwargs)
    comm_type = result.get("moe_comm_type") if isinstance(result, dict) else None
    if comm_type is not None:
        record_observation(
            _recorders,
            _KEY,
            _SPECS,
            _MOE_COMM_SELECTION_SPEC,
            1.0,
            {"comm": getattr(comm_type, "name", str(comm_type))},
            "parallel",
        )
    return result
