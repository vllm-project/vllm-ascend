# SPDX-License-Identifier: Apache-2.0
"""Non-blocking device timing and rank-aligned EP telemetry.

The runner owns the single producer. Only the logger thread touches the file.
No import of torch here: the device interface and clock are injectable for replay.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import math
import queue
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, NamedTuple


class AsyncLog:
    """Bounded, best-effort JSONL sink. Submit only immutable CPU summaries."""

    def __init__(self, path, capacity=4096, batch_size=64, flush_seconds=1.0):
        if min(capacity, batch_size, flush_seconds) <= 0:
            raise ValueError("log limits must be positive")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._rows = queue.Queue(maxsize=capacity)
        self._batch_size = batch_size
        self._flush_seconds = flush_seconds
        self._stop = threading.Event()
        self.dropped = 0
        self.errors = 0
        self._thread = threading.Thread(target=self._run, name="autocore-log", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    def write(self, record):
        if not self._stop.is_set():
            try:
                self._rows.put_nowait(dict(record))
                return True
            except queue.Full:
                pass
        self.dropped += 1
        return False

    def _run(self):
        batch = []
        deadline = time.monotonic() + self._flush_seconds
        while True:
            try:
                row = self._rows.get(timeout=max(0, deadline - time.monotonic()))
                if row is not None:
                    batch.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            except queue.Empty:
                pass
            except (TypeError, ValueError):
                self.errors += 1
            done = self._stop.is_set() and self._rows.empty()
            if len(batch) >= self._batch_size or time.monotonic() >= deadline or done:
                if batch:
                    try:
                        self._file.writelines(batch)
                        self._file.flush()
                    except OSError:
                        self.errors += len(batch)
                    batch.clear()
                deadline = time.monotonic() + self._flush_seconds
            if done:
                self._file.close()
                return

    def close(self):
        if not self._stop.is_set():
            self._stop.set()
            with contextlib.suppress(queue.Full):
                self._rows.put_nowait(None)
            self._thread.join()
            atexit.unregister(self.close)


class _Events:
    def __init__(self, npu):
        self.start = npu.Event(enable_timing=True)
        self.graph_start = npu.Event(enable_timing=True)
        self.graph_end = npu.Event(enable_timing=True)
        self.main_end = npu.Event()
        self.end = npu.Event(enable_timing=True)


@dataclass
class _Ticket:
    step_id: int
    events: _Events
    graph_id: int = -1
    cores: int = 0
    config_epoch: int = 0
    graph_finished: bool = False
    submitted: bool = False
    complete: bool = False
    dependencies: tuple = ()
    metadata: Any = None


@dataclass(frozen=True)
class Sample:
    step_id: int
    graph_id: int
    cores: int
    config_epoch: int
    device_step_us: int | None
    target_graph_us: int | None
    route_rows: int | None
    valid: bool
    reason: str


class _Column(NamedTuple):
    rank: int
    group_epoch: int
    watermark: int
    last_gap: int
    step_id: int
    config_epoch: int
    graph_id: int
    cores: int
    device_step_us: int
    target_graph_us: int
    route_rows: int
    status: int


WIDTH = len(_Column._fields)
_MAX_INT = 2**31 - 1
_OK, _MISSING, _INCOMPLETE = range(3)


def _elapsed_us(start, end):
    elapsed = start.elapsed_time(end) * 1000
    if math.isfinite(elapsed) and 0 < elapsed <= _MAX_INT:
        return max(1, round(elapsed))
    return None


class EventRing:
    """Record one ticket per logical step, including ineligible steps.

    The observer waits on the model stream and the supplied side-stream
    completion events. No model stream ever waits on the observer. The caller
    must set complete=False when it cannot establish all dependencies.
    """

    def __init__(self, npu, capacity=256, group_epoch=1, rank=0, log=None):
        if capacity <= 0:
            raise ValueError("event ring capacity must be positive")
        self._npu = npu
        self._observer = npu.Stream()
        self._free = [_Events(npu) for _ in range(capacity)]
        self._pending = deque()
        self._history = OrderedDict()
        self._capacity = capacity
        self._last_step = -1
        self._last_gap = -1
        self.watermark = -1
        self.group_epoch = group_epoch
        self.rank = rank
        self.log = log
        self.dropped = 0
        self.invalid = 0
        self.metadata_errors = 0

    def begin(self, step_id):
        if not self._last_step < step_id <= _MAX_INT:
            raise ValueError("step IDs must increase within an int32 group epoch")
        if self._last_step >= 0 and step_id != self._last_step + 1:
            self._last_gap = step_id - 1
        self._last_step = step_id
        if not self._free:
            self.dropped += 1
            self._last_gap = step_id
            if self.log:
                self.log.write(dict(kind="ring_full", rank=self.rank, step_id=step_id, dropped=self.dropped))
            return None
        ticket = _Ticket(step_id, self._free.pop())
        ticket.events.start.record(self._npu.current_stream())
        self._pending.append(ticket)
        return ticket

    def mark_graph_start(self, ticket, graph_id, cores, config_epoch=0):
        if ticket is None:
            return
        ticket.graph_id = graph_id
        ticket.cores = cores
        ticket.config_epoch = config_epoch
        ticket.events.graph_start.record(self._npu.current_stream())

    def mark_graph_end(self, ticket):
        if ticket is not None and ticket.graph_id >= 0:
            ticket.events.graph_end.record(self._npu.current_stream())
            ticket.graph_finished = True

    def finish(self, ticket, dependencies=(), complete=True, metadata=None):
        if ticket is None:
            return
        if ticket.submitted:
            raise ValueError("step already submitted")
        ticket.metadata = metadata
        ticket.dependencies = tuple(dependencies)
        ticket.complete = complete and all(event is not None for event in ticket.dependencies)
        events = ticket.events
        events.main_end.record(self._npu.current_stream())
        self._observer.wait_event(events.main_end)
        for event in ticket.dependencies:
            if event is not None:
                self._observer.wait_event(event)
        events.end.record(self._observer)
        ticket.submitted = True

    def _collect(self, ticket):
        events = ticket.events
        graph_us = None
        step_us = None
        try:
            if ticket.graph_finished:
                graph_us = _elapsed_us(events.graph_start, events.graph_end)
            if ticket.complete:
                step_us = _elapsed_us(events.start, events.end)
        except RuntimeError:
            # Query proved completion, but the device did not provide usable timing.
            step_us = None
        metadata = ticket.metadata
        try:
            # A callback may read a pinned D2H buffer. If a required producer
            # event is missing even the observer cannot prove it is safe to read.
            if ticket.complete:
                data = metadata() if callable(metadata) else metadata
                data = {k: v() if callable(v) else v for k, v in (data or {}).items()}
            else:
                data = {} if callable(metadata) else {k: v for k, v in (metadata or {}).items() if not callable(v)}
            if "reason" in data:
                data["eligibility_reason"] = data.pop("reason")
            rows = data.get("route_rows")
            if rows is not None:
                rows = int(rows)
                if not 0 <= rows <= _MAX_INT:
                    raise ValueError("invalid routing summary")
        except Exception as exc:
            self.metadata_errors += 1
            data = {"metadata_error": type(exc).__name__}
            rows = None
        reason = ""
        if step_us is None:
            reason = "incomplete_timing"
        elif graph_us is None:
            reason = "missing_graph"
        elif "metadata_error" in data:
            reason = "metadata_error"
        sample = Sample(
            ticket.step_id,
            ticket.graph_id,
            ticket.cores,
            ticket.config_epoch,
            step_us,
            graph_us,
            rows,
            not reason,
            reason,
        )
        if self.log:
            self.log.write(
                {
                    **data,
                    **vars(sample),
                    "kind": "step",
                    "group_epoch": self.group_epoch,
                    "rank": self.rank,
                    "poll_lag_steps": self._last_step - ticket.step_id,
                }
            )
        return sample

    def poll(self):
        """Consume only a ready prefix. Keep all references until the final event."""
        samples = []
        while self._pending:
            ticket = self._pending[0]
            if not ticket.submitted or not ticket.events.end.query():
                break
            sample = self._collect(ticket)
            self._pending.popleft()
            self._free.append(ticket.events)
            if not sample.valid:
                self.invalid += 1
            if sample.device_step_us is None:
                self._last_gap = max(self._last_gap, sample.step_id)
            else:
                self.watermark = sample.step_id
            self._history[sample.step_id] = sample
            if len(self._history) > self._capacity:
                self._history.popitem(last=False)
            samples.append(sample)
        return samples

    def encode(self, step_id):
        """Return an int32 column for a predetermined historical ID, never a local latest ID."""
        header = (self.rank, self.group_epoch, self.watermark, self._last_gap)
        sample = self._history.get(step_id)
        if sample is None:
            requested = -1 if step_id is None else step_id
            return _Column(*header, requested, -1, -1, 0, -1, -1, -1, _MISSING)
        return _Column(
            *header,
            sample.step_id,
            sample.config_epoch,
            sample.graph_id,
            sample.cores,
            sample.device_step_us or -1,
            sample.target_graph_us or -1,
            -1 if sample.route_rows is None else sample.route_rows,
            _OK if sample.valid else _INCOMPLETE,
        )


@dataclass(frozen=True)
class GroupSample:
    step_id: int
    valid: bool
    reason: str
    cores: int = 0
    graph_id: int = -1
    config_epoch: int = -1
    device_step_us: int | None = None
    slow_rank: int | None = None
    route_skew: float | None = None
    completed_us: int | None = None
    target_graph_us: int | None = None


class GroupTelemetry:
    """Use only the coordinator's wall clock. Never compare device timestamps across hosts."""

    def __init__(self, world_size=16, clock_ns=time.monotonic_ns, history_size=256):
        if world_size <= 0 or history_size <= 0:
            raise ValueError("positive world size and history size required")
        self._size = world_size
        self._clock_ns = clock_ns
        self._history_size = history_size
        self._completed = OrderedDict()
        self._epoch = None
        self._last_id = -1
        self._last_us = None
        self.watermark = -1
        self.span = 0
        self.lag = None
        self.wall_us_per_step = None
        self.invalid = 0

    def _advance(self, columns, current_step):
        watermark = min(c.watermark for c in columns)
        gap = max(c.last_gap for c in columns)
        if gap > self.watermark:
            self._last_us = None
        if watermark <= self.watermark or watermark <= gap:
            return
        now_us = self._clock_ns() // 1000
        if self._last_us is not None:
            self.span = watermark - self.watermark
            self.wall_us_per_step = (now_us - self._last_us) / self.span
        self.watermark = watermark
        self.lag = current_step - watermark
        self._last_us = now_us
        # Mark only the last completed step of a jump. There is no observation
        # of the intermediate completion times, even for constant device times.
        self._completed[watermark] = now_us
        if len(self._completed) > self._history_size:
            self._completed.popitem(last=False)

    def _invalid(self, step_id, reason):
        self.invalid += 1
        return GroupSample(step_id, False, reason)

    def resolve(self, columns, current_step):
        self.span = 0
        self.wall_us_per_step = None
        self.lag = None
        if len(columns) != self._size or any(len(c) != WIDTH for c in columns):
            return self._invalid(-1, "missing_rank")
        cols = [_Column(*c) for c in columns]
        first = cols[0]
        step_id = first.step_id
        if any(c.rank != i or c.group_epoch != first.group_epoch for i, c in enumerate(cols)):
            return self._invalid(step_id, "rank_or_epoch")
        if self._epoch is None:
            self._epoch = first.group_epoch
        if first.group_epoch != self._epoch:
            return self._invalid(step_id, "group_changed")
        if any(c.step_id != step_id or c.watermark > current_step for c in cols):
            return self._invalid(step_id, "misaligned")
        self._advance(cols, current_step)
        if step_id < 0:
            return None
        if step_id <= self._last_id:
            return self._invalid(step_id, "out_of_order")
        previous = self._last_id
        self._last_id = step_id
        if previous >= 0 and step_id != previous + 1:
            return self._invalid(step_id, "gap")
        if any(c.status == _MISSING for c in cols):
            return self._invalid(step_id, "missing_sample")
        if any(c.status != _OK or c.device_step_us <= 0 or c.watermark < step_id for c in cols):
            return self._invalid(step_id, "incomplete_timing")
        if any(
            (c.config_epoch, c.graph_id, c.cores) != (first.config_epoch, first.graph_id, first.cores) for c in cols
        ):
            return self._invalid(step_id, "graph_mismatch")
        slow = max(cols, key=lambda c: c.device_step_us)
        rows = [c.route_rows for c in cols]
        skew = max(rows) / fmean(rows) if min(rows) >= 0 and max(rows) else None
        return GroupSample(
            step_id,
            True,
            "",
            first.cores,
            first.graph_id,
            first.config_epoch,
            slow.device_step_us,
            slow.rank,
            skew,
            self._completed.get(step_id),
            max(c.target_graph_us for c in cols),
        )


def summarize(samples):
    """Summarize a complete window of already aligned rank maxima (nearest-rank percentiles)."""
    if not samples or any(not s.valid for s in samples):
        raise ValueError("incomplete window")
    first = samples[0]
    for i, s in enumerate(samples):
        if s.step_id != first.step_id + i or (s.config_epoch, s.graph_id, s.cores) != (
            first.config_epoch,
            first.graph_id,
            first.cores,
        ):
            raise ValueError("mixed window")
    times = sorted(s.device_step_us for s in samples)
    return {
        "start": first.step_id,
        "end": samples[-1].step_id,
        "mean_us": fmean(times),
        "p50_us": times[math.ceil(0.5 * len(times)) - 1],
        "p90_us": times[math.ceil(0.9 * len(times)) - 1],
        "slow_ranks": dict(Counter(s.slow_rank for s in samples)),
    }


def summarize_quality(records):
    """Offline, observation-only totals for one window, with missing data kept unknown.

    Provide one CPU record per rank and step. Accepted drafts come from the
    sampler and committed tokens from the output path after truncation.
    Missing measurements are never derived from generated sequence lengths.
    """
    rows = list(records)
    totals = {}
    by_rank = {}
    for row in rows:
        by_rank.setdefault(row["rank"], []).append(row)
    for field in ("drafted", "verified", "accepted", "committed"):
        values = [row.get(field) for row in rows]
        if any(v is not None and (type(v) is not int or v < 0) for v in values):
            raise ValueError(f"invalid {field} count")
        totals[field] = sum(values) if values and None not in values else None
    for row in rows:
        for smaller, larger in (("accepted", "verified"), ("verified", "drafted")):
            if row.get(smaller) is not None and row.get(larger) is not None and row[smaller] > row[larger]:
                raise ValueError(f"{smaller} exceeds {larger}")
    verified, accepted = totals["verified"], totals["accepted"]
    totals["acceptance_rate"] = accepted / verified if verified and accepted is not None else None
    frequencies = {}
    for rank, rank_rows in by_rank.items():
        mhz = sorted(f for r in rank_rows if (f := r.get("frequency_mhz")) is not None and math.isfinite(f) and f > 0)
        frequencies[rank] = {
            "coverage": len(mhz) / len(rank_rows),
            "mean_mhz": fmean(mhz) if mhz else None,
            "p10_mhz": mhz[math.ceil(0.1 * len(mhz)) - 1] if mhz else None,
        }
    return {**totals, "frequency": frequencies}
