#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Process-local runtime_guard state: incidents, waves, dump quota, per-req store."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm_ascend.logger import init_logger_ascend

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager


logger = init_logger_ascend(__name__)

# ---- incident types ----

# Align with msprobe response_anomaly ILLDetector ill_type codes.
ILL_TYPE_NONE = 0
ILL_TYPE_REPEAT = 3
ILL_TYPE_NAN = 4

ILL_TYPE_NAME: dict[int, str] = {
    ILL_TYPE_NONE: "none",
    ILL_TYPE_REPEAT: "repetition",
    ILL_TYPE_NAN: "nan",
}


@dataclass(slots=True)
class Incident:
    """One runtime finding handed to the action executor."""

    incident_type: str
    req_id: str
    is_ill: bool = True
    ill_type: int = ILL_TYPE_NONE
    req_idx: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    consume_quota: bool = True
    block_ids: list[int] = field(default_factory=list)
    wave: int | None = None
    log_context: dict[str, Any] = field(default_factory=dict)
    block_ids_read_waves: tuple[int, int] | None = None

    @property
    def ill_type_name(self) -> str:
        return ILL_TYPE_NAME.get(self.ill_type, f"unknown({self.ill_type})")

    def to_report_detail(self) -> dict[str, Any]:
        out = dict(self.detail)
        if self.ill_type != ILL_TYPE_NONE:
            out.setdefault("ill_type", self.ill_type)
            out.setdefault("ill_type_name", self.ill_type_name)
        out.setdefault("is_ill", self.is_ill)
        # The processor adds the group-0 pages observed while handling the alert.
        return out


MANUAL_TRIGGER_REQ_ID = "__manual_trigger__"
MANUAL_TRIGGER_TYPE = "manual_trigger"


def request_state_index(owner: Any, req_id: str) -> int | None:
    """Read the live mapping. A released state slot can already belong to another request."""
    mapping = getattr(owner, "req_id_to_index", None)
    if not isinstance(mapping, dict):
        return None
    try:
        row = int(mapping[req_id])
    except (KeyError, TypeError, ValueError):
        return None
    return row if row >= 0 else None


def request_row_index(owner: Any, req_id: str, hint: int | None = None) -> int | None:
    """Locate a batch row using the IDs in that batch even when the index is incomplete."""
    mapped = request_state_index(owner, req_id)
    ids = getattr(owner, "req_ids", None)
    if ids is None:
        return mapped
    if mapped is not None:
        hint = mapped
    if hint is not None and 0 <= hint < len(ids) and ids[hint] == req_id:
        return hint
    try:
        return ids.index(req_id)
    except ValueError:
        return None


def iter_local_request_rows(
    runner: Any,
    scheduler_output: Any | None = None,
) -> list[tuple[str, int]]:
    """``(req_id, req_idx)`` for local live requests (v2 req_states / batch).

    Prefer ``input_batch.req_ids``; before prepare_inputs fall back to
    ``execute_model_state.input_batch``, ``req_states``, and
    ``scheduler_output.num_scheduled_tokens`` so manual_dump can arm on the
    first real prefill wave.
    """
    input_batch = getattr(runner, "input_batch", None)
    req_ids = getattr(input_batch, "req_ids", None) if input_batch is not None else None
    if req_ids:
        rows = [(str(req_id), idx) for idx, req_id in enumerate(req_ids) if req_id]
        if rows:
            return rows

    state = getattr(runner, "execute_model_state", None)
    state_batch = getattr(state, "input_batch", None) if state is not None else None
    state_ids = getattr(state_batch, "req_ids", None) if state_batch is not None else None
    if state_ids:
        rows = [(str(req_id), idx) for idx, req_id in enumerate(state_ids) if req_id]
        if rows:
            return rows

    requests = getattr(runner, "requests", None)
    if isinstance(requests, dict) and requests:
        return [(str(req_id), -1) for req_id in requests if req_id]

    req_states = getattr(runner, "req_states", None)
    id_map = getattr(req_states, "req_id_to_index", None) if req_states is not None else None
    if isinstance(id_map, dict) and id_map:
        return sorted(
            ((str(rid), int(idx)) for rid, idx in id_map.items() if rid),
            key=lambda item: item[1],
        )

    if scheduler_output is not None:
        num_scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(num_scheduled, dict) and num_scheduled:
            return [(str(req_id), -1) for req_id, n_tok in num_scheduled.items() if req_id and int(n_tok or 0) > 0]
    return []


@dataclass(slots=True)
class TriggerEvent:
    """One control-plane trigger consumed from runtime_config."""

    trigger_type: str
    req_id: str
    detail: dict[str, Any] = field(default_factory=dict)
    consume_quota: bool = False

    def to_report_detail(self) -> dict[str, Any]:
        out = dict(self.detail)
        out.setdefault("source", self.trigger_type)
        return out


# ---- wave tracker ----


class WaveTracker:
    """Process-local wave counter + per-req sample stamps.

    ``record`` runs on the inference thread; async ``take`` / ``pending`` may
    run on the output copy thread — all stamp mutations share ``_lock``.

    Stamps are a **FIFO per req** (W1-3): under async scheduling, step N+1 may
    ``record`` before step N's ``get_output`` ``take``. A single overwrite slot
    made the later take miss (``missing sample-wave stamp``) and polluted
    ``arm_wave``. Ordered ``deque`` FIFOs keep stamp/take paired.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wave = 0
        self._sample_waves: dict[str, deque[int]] = {}

    def advance(self, *, has_scheduled_tokens: bool = True) -> None:
        if not has_scheduled_tokens:
            return
        with self._lock:
            self._wave += 1

    def current_wave(self) -> int:
        with self._lock:
            return self._wave

    def record_sample_waves(self, req_ids: list[str] | None) -> None:
        if not req_ids:
            return
        with self._lock:
            wave = self._wave
            for req_id in req_ids:
                if not req_id:
                    continue
                rid = str(req_id)
                q = self._sample_waves.get(rid)
                if q is None:
                    q = deque()
                    self._sample_waves[rid] = q
                q.append(wave)

    def take_sample_wave(self, req_id: str) -> int | None:
        with self._lock:
            rid = str(req_id)
            q = self._sample_waves.get(rid)
            if not q:
                return None
            wave = q.popleft()
            if not q:
                self._sample_waves.pop(rid, None)
            return wave

    def pending(self, req_id: str) -> bool:
        """True when a stamp is still unconsumed (async output not yet materialized)."""
        with self._lock:
            q = self._sample_waves.get(str(req_id))
            return bool(q)

    def discard(self, req_id: str) -> None:
        with self._lock:
            self._sample_waves.pop(str(req_id), None)

    def try_reap(self, req_id: str, *, force: bool) -> bool:
        """Reject a stamp recorded since the drain probe, unless the defer cap expired."""
        with self._lock:
            if force:
                self._sample_waves.pop(req_id, None)
                return True
            return req_id not in self._sample_waves

    def discard_many(self, req_ids: list[str] | None) -> None:
        # Bulk reset when detection is disabled.
        if not req_ids:
            return
        with self._lock:
            for req_id in req_ids:
                if req_id:
                    self._sample_waves.pop(str(req_id), None)


# ---- dump quota ----


class DumpQuota:
    def __init__(self, runtime_config: RuntimeConfig) -> None:
        self._runtime_config = runtime_config
        self._total_count = 0
        self._last_ts: float | None = None
        self._lock = threading.Lock()
        self.sync_from_config()

    def sync_from_config(self) -> None:
        self._max_times = int(self._runtime_config.auto_dump_max_times())
        self._cooldown = float(self._runtime_config.auto_dump_cooldown_seconds())

    @property
    def total_count(self) -> int:
        return self._total_count

    @property
    def max_times(self) -> int:
        return self._max_times

    def reject_reason(self, *, consume_quota: bool = True) -> str | None:
        """Why ``try_consume`` would fail, or ``None`` if allowed.

        Distinguishes ``quota_exceeded`` from ``cooldown_active`` so arm skips
        and reports are attributable (avoid a merged ``quota_or_cooldown_blocked``).
        """
        if not consume_quota:
            return None
        with self._lock:
            return self._reject_reason_unlocked()

    def _reject_reason_unlocked(self) -> str | None:
        if self._max_times <= 0:
            return "quota_exceeded"
        # Allow exactly ``auto_max_times`` successful consumes (count 0..N-1).
        if self._total_count >= self._max_times:
            return "quota_exceeded"
        if self._last_ts is not None and self._cooldown > 0:
            if time.time() - self._last_ts < self._cooldown:
                return "cooldown_active"
        return None

    def can_consume(self, *, consume_quota: bool = True) -> bool:
        if not consume_quota:
            return True
        with self._lock:
            return self._reject_reason_unlocked() is None

    def try_consume_reason(self, *, consume_quota: bool = True) -> tuple[bool, str | None]:
        """Atomic check + consume, returning the reject reason on failure.

        Same atomic unit as :meth:`try_consume`, but callers that log / report
        *why* the consume failed get the reason captured under the same lock.
        A separate :meth:`reject_reason` call after a failed
        :meth:`try_consume` races refunds / hot reloads between the two lock
        acquisitions and can attribute the wrong reason.
        """
        with self._lock:
            if not consume_quota:
                return True, None
            reason = self._reject_reason_unlocked()
            if reason is not None:
                return False, reason
            self._total_count += 1
            self._last_ts = time.time()
            return True, None

    def try_consume(self, *, consume_quota: bool = True) -> bool:
        """Atomic check + consume (B'4).

        ``can_consume()`` followed by a separate ``consume()`` leaves a window
        where a hot-reloaded quota/cooldown boundary flips between the two —
        snapshots already captured then get dropped without being counted.

        Allows exactly ``auto_max_times`` units (``total_count`` ends at N after
        N successful consumes; the N+1-st is ``quota_exceeded``).
        """
        return self.try_consume_reason(consume_quota=consume_quota)[0]

    def refund(self, *, consume_quota: bool = True) -> None:
        """Give back one unit when a consumed dump captured nothing.

        Also clears cooldown (``_last_ts``): empty queue / all-skip arms must
        not block the next auto dump for ``auto_cooldown_seconds``.
        """
        if not consume_quota:
            return
        with self._lock:
            if self._total_count > 0:
                self._total_count -= 1
            self._last_ts = None

    def snapshot(self) -> tuple[int, int]:
        return self._total_count, self._max_times


# ---- request store ----

# Finished but sample_waves still non-empty this many real-steps later → force reap.
MAX_DEFERRED_REAP_WAVES = 8
# Post-reap late async appends: remember recently cleared ids.
REAPED_RING_MAX = 1024


@dataclass
class RequestGuardState:
    """All shared runtime-guard memory for one ``req_id`` until :meth:`RequestGuardStore.clear`."""

    req_id: str
    output_token_ids: list[int] = field(default_factory=list)
    detection_stopped: bool = False
    # Scheduler finished; keep state until reap (last get_output / idle sweep).
    finished: bool = False
    finish_mark_wave: int | None = None
    # Cached prompt token ids captured from scheduler_output.scheduled_new_reqs
    # on the first prefill wave. Avoids reading v2 RequestState.all_token_ids
    # StagedWriteTensor host mirror before apply_staged_writes commits (Bug #9:
    # mirror initialized to 0, snapshot returned 19 zeros / empty after clear).
    prompt_token_ids: list[int] | None = None
    # In-flight after-sample CPU detect jobs. Reap waits until 0 so Store /
    # detector windows survive until the ActionQueue worker finishes.
    cpu_jobs: int = 0
    # In-flight KV dump arms (queued → drain/drop). Reap waits so finished
    # requests can still complete an already-armed dump_kv (+1 wave).
    dump_jobs: int = 0


class RequestGuardStore:
    """Process-wide ``req_id → RequestGuardState`` with deferred finish clear."""

    _instance: RequestGuardStore | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_req: dict[str, RequestGuardState] = {}
        # Finished-but-not-yet-reaped ids (subset of ``_by_req`` keys) so the
        # per-step reap scan is O(finished) instead of O(all requests).
        # Invariant (under ``_lock``): rid in _finished ⇔ state.finished.
        self._finished: set[str] = set()
        # Soft deps (snapshot wave cache, …): called after state is popped.
        self._on_clear: list[Callable[[str], None]] = []
        self.max_deferred_waves = MAX_DEFERRED_REAP_WAVES
        self._reaped: OrderedDict[str, None] = OrderedDict()
        # B1: replaces the dead store-side sample-wave FIFO — the processor
        # injects WaveTracker.pending so reap waits for async output drains.
        self._drain_probe: Callable[[str], bool] | None = None

    def _note_reaped_locked(self, rid: str) -> None:
        """Remember a cleared id for post-reap zombie detection (caller holds lock)."""
        self._reaped[rid] = None
        if len(self._reaped) > REAPED_RING_MAX:
            self._reaped.popitem(last=False)

    def _discard_reaped_locked(self, rid: str) -> None:
        """Remove the old FIFO position so the next reap goes to the tail."""
        self._reaped.pop(rid, None)

    @classmethod
    def get(cls) -> RequestGuardStore:
        # B11: double-checked lock — two threads racing the first get() must
        # not build two stores.
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def set_drain_probe(self, probe: Callable[[str], bool] | None) -> None:
        self._drain_probe = probe

    @classmethod
    def reset_for_tests(cls) -> None:
        """Drop singleton (unit tests only)."""
        cls._instance = None

    def register_on_clear(self, hook: Callable[[str], None]) -> None:
        """Register a per-req cleanup hook (idempotent by function identity)."""
        if hook not in self._on_clear:
            self._on_clear.append(hook)

    def get_state(self, req_id: str) -> RequestGuardState | None:
        if not req_id:
            return None
        with self._lock:
            return self._by_req.get(str(req_id))

    def get_or_create(self, req_id: str) -> RequestGuardState:
        """Return existing state, or create once for a live request.

        Never allocates a second object for an id that already exists (including
        ``finished=True`` deferred states).
        """
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            if state is None:
                self._discard_reaped_locked(rid)
                state = RequestGuardState(req_id=rid)
                self._by_req[rid] = state
            return state

    def mark_finished(self, req_ids: Iterable[str] | None, *, wave: int) -> None:
        """Mark requests finished; keep state until :meth:`list_reapable` / reap sweep.

        Safe to call before the last ``record_sample_waves`` /
        ``check_after_sample`` (current runner order).
        """
        if not req_ids:
            return
        w = int(wave)
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                rid = str(raw)
                state = self._by_req.get(rid)
                if state is None:
                    # Finish can be the first event for a reused request id.
                    self._discard_reaped_locked(rid)
                    state = RequestGuardState(req_id=rid)
                    self._by_req[rid] = state
                state.finished = True
                self._finished.add(rid)
                if state.finish_mark_wave is None:
                    state.finish_mark_wave = w

    def add_cpu_jobs(self, req_ids: Iterable[str] | None) -> None:
        """Pin finished reqs until the after-sample CPU job runs (or is dropped)."""
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                rid = str(raw)
                state = self._by_req.get(rid)
                if state is None:
                    self._discard_reaped_locked(rid)
                    state = RequestGuardState(req_id=rid)
                    self._by_req[rid] = state
                state.cpu_jobs += 1

    def finish_cpu_jobs(self, req_ids: Iterable[str] | None) -> None:
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                state = self._by_req.get(str(raw))
                if state is not None and state.cpu_jobs > 0:
                    state.cpu_jobs -= 1

    def add_dump_jobs(self, req_ids: Iterable[str] | None) -> None:
        """Pin finished reqs until armed dump_kv drains or is dropped."""
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                rid = str(raw)
                state = self._by_req.get(rid)
                if state is None:
                    self._discard_reaped_locked(rid)
                    state = RequestGuardState(req_id=rid)
                    self._by_req[rid] = state
                state.dump_jobs += 1

    def finish_dump_jobs(self, req_ids: Iterable[str] | None) -> None:
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                state = self._by_req.get(str(raw))
                if state is not None and state.dump_jobs > 0:
                    state.dump_jobs -= 1

    def is_request_finished(self, req_id: str) -> bool:
        """True when Store has marked this req finished (not merely unknown)."""
        if not req_id:
            return False
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            return bool(state is not None and state.finished)

    def kv_dump_allowed(self, req_id: str) -> bool:
        """False only when reaped (blocks may already be reused by a new owner).

        Finished-but-not-reaped requests may still **arm** ``dump_kv`` (same-wave
        detect after ``mark_finished``). Drain of an already-armed job does not
        consult this gate — callers stamp ``request_finished_at_dump`` when the
        req was already finished so consumers know KV may be stale/wrong.
        Unknown ids (never in Store) return True so unit tests / manual dumps
        without Store state still proceed.
        """
        if not req_id:
            return False
        rid = str(req_id)
        with self._lock:
            return rid not in self._reaped

    def list_req_ids(self) -> list[str]:
        """All request ids currently held in the store (live + finished)."""
        with self._lock:
            return list(self._by_req)

    def _reap_candidates(self, current_wave: int, cutoff: int) -> list[RequestGuardState]:
        """Snapshot finished states, then run external drain probes without the store lock."""
        with self._lock:
            if not self._finished:
                return []
            probe = self._drain_probe
            candidates: list[RequestGuardState] = []
            to_probe: list[RequestGuardState] = []
            for rid in self._finished:
                state = self._by_req[rid]
                # A late append after reap starts its defer clock on the first scan.
                if state.finish_mark_wave is None:
                    state.finish_mark_wave = current_wave
                if state.finish_mark_wave <= cutoff:
                    candidates.append(state)
                elif not (state.cpu_jobs or state.dump_jobs):
                    (to_probe if probe is not None else candidates).append(state)

        if probe is None:
            return candidates
        for state in to_probe:
            try:
                pending = probe(state.req_id)
            except Exception:
                logger.debug("[runtime_guard reap] drain probe failed for %s", state.req_id, exc_info=True)
                pending = False
            if not pending:
                candidates.append(state)
        return candidates

    def _still_reapable_locked(self, state: RequestGuardState, cutoff: int) -> bool:
        """Never reap a replacement. Only expired requests can bypass new job pins."""
        if self._by_req.get(state.req_id) is not state or not state.finished:
            return False
        return not (state.cpu_jobs or state.dump_jobs) or (
            state.finish_mark_wave is not None and state.finish_mark_wave <= cutoff
        )

    def list_reapable(self, *, current_wave: int) -> list[str]:
        """Return a point-in-time snapshot only. Use reap_finished for actual cleanup."""
        cutoff = current_wave - self.max_deferred_waves
        candidates = self._reap_candidates(current_wave, cutoff)
        if not candidates:
            return []
        with self._lock:
            return [state.req_id for state in candidates if self._still_reapable_locked(state, cutoff)]

    def reap_finished(self, *, current_wave: int, detectors: DetectorManager, wave_tracker: WaveTracker) -> None:
        """Commit only the probed generation; never pass stale ids to unconditional clear."""
        cutoff = current_wave - self.max_deferred_waves
        candidates = self._reap_candidates(current_wave, cutoff)
        if not candidates:
            return
        cleared: list[str] = []
        failures: list[tuple[str, Exception]] = []
        with self._lock:
            hooks = tuple(self._on_clear)
            for state in candidates:
                if not self._still_reapable_locked(state, cutoff):
                    continue
                rid = state.req_id
                # Store -> WaveTracker only: tracker methods never call into the store.
                force = state.finish_mark_wave is not None and state.finish_mark_wave <= cutoff
                if not wave_tracker.try_reap(rid, force=force):
                    continue
                self._pop_locked(rid)
                cleared.append(rid)
                # Clear private maps before another request can acquire this id.
                try:
                    detectors.clear_history(rid)
                except Exception as exc:
                    failures.append((rid, exc))
        # Logging and user callbacks must not run under the store lock.
        for rid, error in failures:
            logger.error("[runtime_guard reap] detector cleanup failed req_id=%s", rid, exc_info=error)
        for rid in cleared:
            self._run_clear_hooks(rid, hooks)

    def _pop_locked(self, rid: str) -> RequestGuardState | None:
        state = self._by_req.pop(rid, None)
        if state is not None:
            self._finished.discard(rid)
            self._note_reaped_locked(rid)
        return state

    def clear(
        self,
        req_id: str,
        *,
        detectors: DetectorManager | None = None,
    ) -> RequestGuardState | None:
        """Pop shared state and clear detector private per-req maps."""
        if not req_id:
            return None
        rid = str(req_id)
        if detectors is not None:
            detectors.clear_finished(rid)
        with self._lock:
            state = self._pop_locked(rid)
            hooks = tuple(self._on_clear)
        self._run_clear_hooks(rid, hooks)
        return state

    @staticmethod
    def _run_clear_hooks(rid: str, hooks: tuple[Callable[[str], None], ...]) -> None:
        for hook in hooks:
            try:
                hook(rid)
            except Exception:
                logger.exception(
                    "[runtime_guard clear] on_clear hook failed req_id=%s hook=%r",
                    rid,
                    hook,
                )

    def clear_many(
        self,
        req_ids: Iterable[str],
        *,
        detectors: DetectorManager | None = None,
    ) -> None:
        for req_id in req_ids:
            if req_id:
                self.clear(str(req_id), detectors=detectors)

    def reset_detect_io_keep_prompts(self) -> list[str]:
        """Clear cumulative outputs / stop flags; keep Store rows and prompts.

        Used when hot-reload turns all detectors off. Mid-flight re-enable can
        still report the cached prompt; new samples append as a suffix. Finished
        rows stay so the next sync wave can reap them.
        """
        with self._lock:
            ids = list(self._by_req)
            for state in self._by_req.values():
                state.output_token_ids.clear()
                state.detection_stopped = False
            return ids

    # ---- IO helpers -------------------------------------------------------

    def append_output_ids(self, req_id: str, token_ids: list[int]) -> int | None:
        """Return the cumulative length of this sample under the append lock."""
        if not req_id or not token_ids:
            return None
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            if state is None:
                # New live request, or post-reap late async append (zombie).
                state = RequestGuardState(req_id=rid)
                if rid in self._reaped:
                    # S14/R1: clear() already ran; stamp finished so list_reapable
                    # can reap this zombie instead of leaving finished=False forever.
                    state.finished = True
                    self._finished.add(rid)
                    self._discard_reaped_locked(rid)
                self._by_req[rid] = state
            state.output_token_ids.extend(token_ids)
            return len(state.output_token_ids)

    def new_output_ids_since(self, req_id: str, consumed: int, end: int | None = None) -> tuple[int, list[int]]:
        """Return the end offset and new tail, bounded by the sample's recorded end.

        Detectors fold the cumulative output stream with a per-req cursor; a
        full ``list(output_token_ids)`` copy every step is O(total) per step.
        This materializes only ``ids[consumed:]`` (O(new)) under ``self._lock``
        so the slice never races ``append_output_ids``.
        """
        if not req_id:
            return 0, []
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            if state is None:
                return 0, []
            ids = state.output_token_ids
            total = len(ids) if end is None else min(end, len(ids))
            if consumed >= total:
                return total, []
            start = max(consumed, 0)
            return total, ids[start:total]

    # ---- prompt token ids cache (Bug #9 fix) -----------------------------

    def set_prompt_token_ids(self, req_id: str, token_ids: Sequence[int] | None) -> None:
        """Cache prompt token ids captured from scheduler_output on first wave.

        Idempotent: first non-None value wins. Later calls with a different list
        are ignored so prompt ids stay stable for the request's lifetime.
        """
        if not req_id or token_ids is None:
            return
        rid = str(req_id)
        ids = [int(x) for x in token_ids]
        if not ids:
            return
        with self._lock:
            state = self._by_req.get(rid)
            if state is None:
                self._discard_reaped_locked(rid)
                state = RequestGuardState(req_id=rid)
                self._by_req[rid] = state
            if state.prompt_token_ids is None:
                state.prompt_token_ids = ids

    # ---- sample waves -----------------------------------------------------
    # B1: the store-side sample-wave FIFO was dead code (never written by the
    # processor, which stamps WaveTracker instead). Drain gating now flows
    # through the injected ``_drain_probe`` (WaveTracker.pending).

    # ---- detection_stopped (report.max_per_req write-full) ----------------

    def stopped_req_ids(self) -> set[str]:
        with self._lock:
            return {rid for rid, st in self._by_req.items() if st.detection_stopped}

    def mark_detection_stopped(self, req_id: str | None) -> None:
        """Stop all detectors for ``req_id`` (report ``max_per_req`` reached).

        No-op when the id is already gone (reaped / never seen). Report commit
        can race finish→reap on ActionQueue; allocating here would resurrect an
        unfinished orphan and, on req_id reuse, stop-detect the new request.
        """
        if not req_id:
            return
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            if state is None:
                return
            state.detection_stopped = True
