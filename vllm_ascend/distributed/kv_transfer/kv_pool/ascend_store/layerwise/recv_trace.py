# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded host timeline and conservative, sampled receive-queue HOL evidence.

The observer never waits on device events. Readiness callbacks must only query
already-recorded events and must return None for dependencies they cannot prove.
Unknown readiness is never counted as ready. Sampling provides readiness observations, not exact device completion
timestamps or proof of uninterrupted readiness between samples.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import StoreLayerLoadTask

Readiness = Mapping[str, bool | None]
TRACE_FLUSH_INTERVAL_S = 5.0

_RANK_ATTRS = (
    "dp_rank",
    "pp_rank",
    "pp_size",
    "pcp_rank",
    "pcp_size",
    "dcp_rank",
    "dcp_size",
    "tp_rank",
    "tp_size",
    "local_rank",
    "kv_role",
)

_WAIT_BEGIN_EVENTS = frozenset(
    {
        "compute_boundary_wait_begin",
        "save_cpu_wait_begin",
        "save_npu_wait_begin",
        "gate_record_wait_begin",
        "gate_npu_wait_begin",
        "external_slot_wait_begin",
        "pd_ready_wait_begin",
        "copy_lock_wait_begin",
    }
)

_WAIT_END_TO_DEPENDENCY = {
    "compute_boundary_wait_end": "compute_boundary",
    "save_cpu_wait_end": "save_cpu",
    "save_npu_wait_end": "save_npu",
    "external_slot_wait_end": "external_slot",
    "pd_ready_wait_end": "pd_ready",
    "copy_lock_wait_end": "copy_lock",
}


def trace_session_path(
    prefix: str,
    tp_rank: int,
    *,
    pcp_rank: int | None = None,
    dcp_rank: int | None = None,
    pp_rank: int | None = None,
    dp_rank: int | None = None,
    channel: str | None = None,
) -> str:
    """Keep worker snapshots distinct across ranks, channels, and PID namespaces."""
    parts = [prefix]
    if channel:
        parts.append(channel)
    for label, value in (("dp", dp_rank), ("pp", pp_rank), ("pcp", pcp_rank), ("dcp", dcp_rank)):
        if value is not None:
            parts.append(f"{label}{value}")
    parts.extend((f"tp{tp_rank}", f"pid{os.getpid()}", uuid4().hex, "json"))
    return ".".join(parts)


def extract_rank_info(owner: Any, *, channel: str) -> dict[str, Any]:
    """Collect parallel rank coordinates from a pool worker for per-rank analysis."""
    info: dict[str, Any] = {"channel": channel, "pid": os.getpid()}
    for attr in _RANK_ATTRS:
        value = getattr(owner, attr, None)
        if value is not None:
            info[attr] = value
    return info


def _group_has_active_payload(active_groups: Mapping[int, Any], group_id: int, shared: Any) -> bool:
    entry = active_groups.get(group_id)
    if entry is None:
        return True
    if isinstance(entry, tuple) and len(entry) == 2:
        entry_shared, active_indices = entry
        if entry_shared is not shared and shared is not None:
            return True
        return active_indices is None or bool(active_indices)
    return bool(entry)


def _is_store_layer_load(task: Any) -> bool:
    return isinstance(task, StoreLayerLoadTask) or (
        hasattr(task, "sessions") and hasattr(task, "copy_lock") and not hasattr(task, "transfer_tasks")
    )


def _store_task_has_payload(task: Any) -> bool:
    owners = task.owners
    for session in task.sessions:
        if getattr(session, "closed", False) or getattr(session, "released", False):
            continue
        layer_ranges = getattr(session, "layer_ranges", None)
        if layer_ranges is not None and owners in layer_ranges:
            if layer_ranges[owners]:
                return True
            continue
        ranges_by_owner = getattr(session, "ranges_by_owner", None)
        if ranges_by_owner is not None:
            if any(ranges_by_owner.get(owner) for owner in owners):
                return True
            continue
        if getattr(session, "plans", ()):
            return True
    return False


@dataclass
class PendingTask:
    task_id: int
    probe: Callable[[], Readiness]
    metadata: dict[str, Any]
    published: bool = False


class RecvTimeline:
    """One bounded trace per receive thread; independent of FIFO scheduling."""

    def __init__(
        self,
        capacity: int = 100000,
        clock: Callable[[], int] = time.monotonic_ns,
        rank_info: Mapping[str, Any] | None = None,
    ):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("layerwise_trace_capacity must be a positive integer")
        self.capacity = capacity
        self.rank_info = dict(rank_info) if rank_info is not None else {}
        self.clock_anchor = {"monotonic_ns": clock(), "unix_ns": time.time_ns()}
        self.clock = clock
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._pending: dict[int, PendingTask] = {}
        self._next_id = 0
        self._active: int | None = None
        self._epoch = 0
        self.dropped = 0

    def _record(self, task_id: int, event: str, **fields: Any) -> None:
        if len(self._events) >= self.capacity:
            self.dropped += 1
            return
        self._events.append(dict(ts_ns=self.clock(), task_id=task_id, event=event, **fields))

    def enqueue(self, probe: Callable[[], Readiness], **metadata: Any) -> int | None:
        with self._lock:
            # Bound retained callbacks and request metadata as well as events.
            if len(self._events) >= self.capacity or len(self._pending) >= self.capacity:
                self.dropped += 1
                return None
            task_id = self._next_id
            self._next_id += 1
            self._pending[task_id] = PendingTask(task_id, probe, metadata)
            self._record(task_id, "enqueue", **metadata)
            return task_id

    def publish(self, task_id: int | None) -> None:
        with self._lock:
            if task_id is not None and task_id in self._pending:
                self._pending[task_id].published = True

    def mark(self, task_id: int | None, event: str, **fields: Any) -> None:
        if task_id is None:
            return
        with self._lock:
            self._record(task_id, event, **fields)

    def boundary(self, task_id: int | None, event: str, **fields: Any) -> None:
        with self._lock:
            self._epoch += 1
            if task_id is not None:
                self._record(task_id, event, **fields)

    def dequeue(self, task_id: int | None) -> None:
        with self._lock:
            self._active = task_id
            self._epoch += 1
            if task_id is not None:
                self._record(task_id, "dequeue")

    def finish(self, task_id: int | None, outcome: str = "complete") -> None:
        with self._lock:
            if task_id is not None:
                self._record(task_id, outcome)
                self._pending.pop(task_id, None)
            self._active = None
            self._epoch += 1

    def sample(self, *, extra_fields: Mapping[str, Any] | None = None) -> None:
        """Record all dependency observations, not just a derived HOL boolean.

        Recheck the head after probing followers: it must still be blocked at
        the end of the observation. Epoch validation discards samples crossing
        a consumer dispatch boundary. Callbacks run outside the trace lock.
        """
        with self._lock:
            head_id, epoch = self._active, self._epoch
            if head_id is None or head_id not in self._pending or len(self._events) >= self.capacity:
                return
            tasks = [task for task in self._pending.values() if task.published or task.task_id == head_id]
        head = next(task for task in tasks if task.task_id == head_id)
        observations = []
        for task in tasks:
            if task.task_id < head_id:
                continue
            try:
                dependencies = dict(task.probe())
            except Exception as exc:
                dependencies = {"probe_error": None}
                self.mark(task.task_id, "probe_error", error=type(exc).__name__)
            observations.append((task.task_id, dependencies))
        try:
            head_dependencies = dict(head.probe())
        except Exception:
            head_dependencies = {"probe_error": None}
        blocked = any(
            value is False
            for name, value in head_dependencies.items()
            if name not in ("has_payload", "transfer_enabled")
        )
        ready = [
            task_id
            for task_id, deps in observations
            if task_id > head_id and deps and all(value is True for value in deps.values())
        ]
        fields: dict[str, Any] = {
            "dependencies": observations,
            "head_recheck": head_dependencies,
            "ready_followers": ready if blocked else [],
            "pending_tasks": len(tasks),
        }
        if extra_fields:
            fields.update(extra_fields)
        with self._lock:
            if epoch != self._epoch or head_id != self._active:
                return
            self._record(head_id, "readiness_sample", **fields)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": 1,
                "clock": "monotonic_ns",
                "clock_anchor": self.clock_anchor,
                "rank_info": dict(self.rank_info),
                "capacity": self.capacity,
                "dropped": self.dropped,
                "events": list(self._events),
            }

    def dump(self, path: str | Path) -> None:
        """Call after quiescing the observer; never called on the disabled path."""
        Path(path).write_text(json.dumps(self.snapshot(), ensure_ascii=False), encoding="utf-8")


class RecvTraceSession:
    """Optional receive-thread observer. Never changes queue selection."""

    def __init__(
        self,
        worker: Any,
        path: str,
        capacity: int,
        sample_interval_ms: float,
        metrics_probe: Callable[[], Mapping[str, int | None]] | None = None,
        *,
        rank_info: Mapping[str, Any] | None = None,
        send_queue_depth_probe: Callable[[], int | None] | None = None,
    ):
        if not 1 <= sample_interval_ms <= 1000:
            raise ValueError("layerwise_trace_interval_ms must be between 1 and 1000")
        self.worker = worker
        self.metrics_probe = metrics_probe
        self.send_queue_depth_probe = send_queue_depth_probe
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.timeline = RecvTimeline(capacity, rank_info=rank_info)
        self.interval = sample_interval_ms / 1000
        self._stop = threading.Event()
        self._id_lock = threading.Lock()
        self._task_ids: dict[int, deque[int]] = {}
        self._active_id: int | None = None
        self._waiting = False
        self._satisfied: dict[int, set[str]] = {}
        self._observer = threading.Thread(target=self._observe, name="KVRecvObserver", daemon=True)
        self._observer.start()

    def _record_task_id(self, task: Any, task_id: int | None) -> None:
        if task_id is None:
            return
        with self._id_lock:
            self._task_ids.setdefault(id(task), deque()).append(task_id)

    def _peek_task_id(self, task: Any) -> int | None:
        with self._id_lock:
            ids = self._task_ids.get(id(task))
            return ids[-1] if ids else None

    def _pop_task_id(self, task: Any) -> int | None:
        with self._id_lock:
            key = id(task)
            ids = self._task_ids.get(key)
            if not ids:
                return None
            task_id = ids.popleft()
            if not ids:
                del self._task_ids[key]
            return task_id

    def _transfer_enabled(self) -> bool:
        load_disabled = getattr(self.worker, "load_disabled", None)
        abort = getattr(self.worker, "_load_abort_event", None)
        return not (load_disabled is not None and load_disabled.is_set()) and not (abort is not None and abort.is_set())

    def _enqueue_store_layer_load(self, task: Any) -> None:
        dependencies: set[str] = set()

        def probe() -> Readiness:
            result: dict[str, bool | None] = {}
            if task.ready is not None:
                result["pd_ready"] = "pd_ready" in dependencies or bool(task.ready.query())
            locked = getattr(task.copy_lock, "locked", None)
            if callable(locked):
                result["copy_lock"] = "copy_lock" in dependencies or not bool(locked())
            else:
                result["copy_lock"] = True if "copy_lock" in dependencies else None
            result["transfer_enabled"] = self._transfer_enabled()
            result["has_payload"] = _store_task_has_payload(task)
            return result

        task_id = self.timeline.enqueue(
            probe,
            task_type="store_layer_load",
            layer=task.layer_id,
            owners=sorted(task.owners),
            sessions=len(task.sessions),
            path="shared_store",
        )
        self._record_task_id(task, task_id)
        if task_id is not None:
            self._satisfied[task_id] = dependencies

    def enqueue(self, task: Any) -> None:
        if _is_store_layer_load(task):
            self._enqueue_store_layer_load(task)
            return

        dependencies: set[str] = set()
        merged_tasks = getattr(task, "merged_layer_tasks", ())
        all_tasks = [*task.transfer_tasks, *merged_tasks]
        payload_items: list[tuple[int, Any]] = []
        for item in all_tasks:
            shared = item.shared_block_data
            if shared is not None:
                has_payload = len(shared.block_ids_arr) > 0
            else:
                has_payload = any(
                    min(br.end_block, len(br.request.block_hashes)) > br.start_block for br in item.block_ranges
                )
            if has_payload:
                payload_items.append((item.group_id, shared))

        def probe() -> Readiness:
            result: dict[str, bool | None] = {}
            for owner in task.wait_for_save_layers:
                cpu_key, npu_key = f"save_cpu:{owner}", f"save_npu:{owner}"
                cpu_ready = cpu_key in dependencies or self.worker.layer_save_finished_events[owner].is_set()
                result[cpu_key] = cpu_ready
                events = getattr(self.worker, "sync_save_events", None)
                if events is not None:
                    result[npu_key] = npu_key in dependencies or (cpu_ready and bool(events[owner].query()))
            if task.compute_boundary is not None:
                result["compute_boundary"] = "compute_boundary" in dependencies or bool(task.compute_boundary.query())
            gate = task.load_gate
            if gate is not None:
                recorded, complete = gate.readiness()
                result.update(gate_record=recorded, gate_npu=complete)
            # A blocking external callback has no readiness contract. Never
            # infer its state, invoke it early, or claim such a follower ready.
            if getattr(self.worker, "external_slot_release_waiter", None) is not None:
                result["external_slot"] = True if "external_slot" in dependencies else None
            result["transfer_enabled"] = self._transfer_enabled()
            active_groups = getattr(self.worker, "_group_load_indices", {})
            has_payload = any(_group_has_active_payload(active_groups, gid, shared) for gid, shared in payload_items)
            result["has_payload"] = has_payload
            return result

        metadata: dict[str, Any] = {
            "task_type": "layer_load",
            "layer": task.layer_id,
            "groups": sorted({item.group_id for item in all_tasks}),
            "requests": sorted({br.request.req_id for item in all_tasks for br in item.block_ranges}),
            "save_owners": list(task.wait_for_save_layers),
            "path": "block_key" if any(t.use_key_major_ranges for t in all_tasks) else self.worker.name,
        }
        if merged_tasks:
            metadata["merged_layers"] = [item.layer_id for item in merged_tasks]
        task_id = self.timeline.enqueue(probe, **metadata)
        self._record_task_id(task, task_id)
        if task_id is not None:
            self._satisfied[task_id] = dependencies

    def publish(self, task: Any) -> None:
        self.timeline.publish(self._peek_task_id(task))

    def dequeue(self, task: Any) -> None:
        self._active_id = self._pop_task_id(task)
        self._waiting = False
        self.timeline.dequeue(self._active_id)

    def mark(self, event: str, source: int | None = None) -> None:
        self._waiting = event in _WAIT_BEGIN_EVENTS
        self.timeline.boundary(self._active_id, event, source=source)
        dependency = _WAIT_END_TO_DEPENDENCY.get(event)
        if dependency is not None and self._active_id is not None and self._active_id in self._satisfied:
            if source is not None:
                dependency = f"{dependency}:{source}"
            self._satisfied[self._active_id].add(dependency)

    def finish(self, outcome: str = "complete") -> None:
        self._waiting = False
        self.timeline.finish(self._active_id, outcome)
        if self._active_id is not None:
            self._satisfied.pop(self._active_id, None)
        self._active_id = None

    def _sample_extra_fields(self) -> dict[str, Any] | None:
        if self.send_queue_depth_probe is None:
            return None
        try:
            depth = self.send_queue_depth_probe()
        except Exception:
            return None
        return None if depth is None else {"send_queue_depth": depth}

    def _observe(self) -> None:
        try:
            self.worker.m_store.set_device()
            next_metrics = 0.0
            next_flush = time.monotonic() + TRACE_FLUSH_INTERVAL_S
            while not self._stop.wait(self.interval):
                if self._waiting:
                    self.timeline.sample(extra_fields=self._sample_extra_fields())
                if self.metrics_probe is not None and time.monotonic() >= next_metrics:
                    try:
                        fields = dict(self.metrics_probe())
                        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        fields["host_peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
                        self.timeline.mark(-1, "resources", **fields)
                    except Exception as exc:
                        self.timeline.mark(-1, "metrics_error", error=type(exc).__name__)
                    next_metrics = time.monotonic() + 0.1
                if time.monotonic() >= next_flush:
                    self._flush()
                    next_flush = time.monotonic() + TRACE_FLUSH_INTERVAL_S
        except Exception as exc:
            self.timeline.mark(-1, "observer_error", error=type(exc).__name__)

    def close(self) -> None:
        self._stop.set()
        self._observer.join()
        with self._id_lock:
            self._task_ids.clear()
        self._flush()

    def _flush(self) -> None:
        # Engine subprocess termination does not always call connector shutdown.
        # Replace a bounded snapshot atomically so completed captures survive it.
        temporary = Path(self.path + ".tmp")
        self.timeline.dump(temporary)
        temporary.replace(self.path)


def maybe_attach_recv_trace(
    receiver: Any,
    owner: Any,
    extra_config: Mapping[str, Any] | None,
    *,
    channel: str,
    metrics_probe: Callable[[], Mapping[str, int | None]] | None = None,
    send_queue_depth_probe: Callable[[], int | None] | None = None,
) -> RecvTraceSession | None:
    """Attach a RecvTraceSession only when layerwise_trace_path is configured."""
    if not extra_config:
        return None
    trace_path = extra_config.get("layerwise_trace_path")
    if not trace_path:
        return None
    rank_info = extract_rank_info(owner, channel=channel)
    session = RecvTraceSession(
        receiver,
        trace_session_path(
            str(trace_path),
            int(rank_info.get("tp_rank", 0)),
            pcp_rank=rank_info.get("pcp_rank"),
            dcp_rank=rank_info.get("dcp_rank"),
            pp_rank=rank_info.get("pp_rank"),
            dp_rank=rank_info.get("dp_rank"),
            channel=channel,
        ),
        extra_config.get("layerwise_trace_capacity", 100000),
        float(extra_config.get("layerwise_trace_interval_ms", 1)),
        metrics_probe=metrics_probe,
        rank_info=rank_info,
        send_queue_depth_probe=send_queue_depth_probe,
    )
    receiver.recv_trace = session
    return session


def close_recv_trace(receiver: Any) -> None:
    """Close an attached receive trace without aborting connector cleanup."""
    if receiver is not None and receiver.recv_trace is not None:
        try:
            receiver.recv_trace.close()
        except Exception:
            logger.exception("Failed to write layerwise receive trace")
