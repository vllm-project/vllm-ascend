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
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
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

    def discard_many(self, req_ids: list[str] | None) -> None:
        # B2: reap-time cleanup — finished requests must not accumulate stamps.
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
    # Output ranges (zero-based start, exclusive end, optional sampling wave).
    # Store._lock protects these alongside output_token_ids.
    output_waves: deque[tuple[int, int, int | None]] | None = None

    def record_output_wave(self, count: int, wave: int | None) -> None:
        end = len(self.output_token_ids)
        start = end - count
        if self.output_waves and start < self.output_waves[-1][1]:
            self.output_waves = None  # Output cache was reset.
        if self.detection_stopped:
            return
        if self.output_waves is None:
            self.output_waves = deque()
        self.output_waves.append((start, end, wave))

    def sample_at_token(self, position: int) -> tuple[int | None, int | None]:
        """Return the wave and output end of the sample containing a one-based fired_at."""
        if self.output_waves:
            for start, end, wave in self.output_waves:
                if start < position <= end:
                    return wave, end
        return None, None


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
        self._reaped_ring: deque[str] = deque()
        self._reaped_set: set[str] = set()
        # B1: replaces the dead store-side sample-wave FIFO — the processor
        # injects WaveTracker.pending so reap waits for async output drains.
        self._drain_probe: Callable[[str], bool] | None = None

    def _note_reaped_locked(self, rid: str) -> None:
        """Remember a cleared id for post-reap zombie detection (caller holds lock)."""
        if rid in self._reaped_set:
            return
        while len(self._reaped_ring) >= REAPED_RING_MAX:
            old = self._reaped_ring.popleft()
            self._reaped_set.discard(old)
        self._reaped_ring.append(rid)
        self._reaped_set.add(rid)

    def _discard_reaped_locked(self, rid: str) -> None:
        """Drop reaped tracking when a new live request starts (caller holds lock)."""
        self._reaped_set.discard(rid)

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

    @contextmanager
    def read_states(self) -> Iterator[Mapping[str, RequestGuardState]]:
        """Borrow current rows to copy a CPU batch under one Store lock."""
        with self._lock:
            yield self._by_req

    def has_finished(self) -> bool:
        with self._lock:
            return bool(self._finished)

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
                    state = RequestGuardState(req_id=rid)
                    self._by_req[rid] = state
                state.finished = True
                self._finished.add(rid)
                if state.finish_mark_wave is None:
                    state.finish_mark_wave = w

    def add_cpu_jobs(self, req_ids: Iterable[str] | None, *, expected_states=None) -> None:
        """Pin finished reqs until the after-sample CPU job runs (or is dropped)."""
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                rid = str(raw)
                state = self._by_req.get(rid)
                if expected_states is not None:
                    expected = expected_states.get(rid)
                    if expected is None or (owner := expected()) is None or state is not owner:
                        continue
                if state is None:
                    self._discard_reaped_locked(rid)
                    state = RequestGuardState(req_id=rid)
                    self._by_req[rid] = state
                state.cpu_jobs += 1

    def finish_cpu_jobs(self, req_ids: Iterable[str] | None, *, expected_states=None) -> None:
        if not req_ids:
            return
        with self._lock:
            for raw in req_ids:
                if not raw:
                    continue
                state = self._by_req.get(str(raw))
                if expected_states is not None:
                    expected = expected_states.get(str(raw))
                    if expected is None or state is not expected():
                        continue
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
            return rid not in self._reaped_set

    def _ready_to_reap_locked(self, state: RequestGuardState, *, current_wave: int, deferred: bool = False) -> bool:
        # Defer-cap first: a finished req must not linger past it even if the
        # drain probe is stuck (dropped AsyncOutput / dead consumer).
        mark = state.finish_mark_wave
        # Post-reap late append stamps finished=True without a mark (zombie).
        # Start the defer clock on first reap scan so max_deferred_waves can
        # still force-reap when cpu_jobs / dump_jobs is stuck.
        if mark is None:
            if not state.finished:
                return True
            mark = int(current_wave)
            state.finish_mark_wave = mark
        if int(current_wave) - mark >= int(self.max_deferred_waves):
            return True
        if deferred or state.cpu_jobs > 0 or state.dump_jobs > 0:
            return False
        probe = self._drain_probe
        if probe is not None:
            try:
                return not probe(state.req_id)
            except Exception:
                logger.debug("[runtime_guard reap] drain probe failed for %s", state.req_id, exc_info=True)
                return True
        return True

    def list_req_ids(self) -> list[str]:
        """All request ids currently held in the store (live + finished)."""
        with self._lock:
            return list(self._by_req)

    def list_reapable(self, *, current_wave: int, deferred: set[str] | None = None) -> list[str]:
        """Finished reqs whose drain probe is clear (or past defer cap).

        Scans only the finished index (O(finished)), not every live request.
        """
        w = int(current_wave)
        with self._lock:
            out: list[str] = []
            for rid in self._finished:
                if self._ready_to_reap_locked(
                    self._by_req[rid], current_wave=w, deferred=bool(deferred and rid in deferred)
                ):
                    out.append(rid)
            return out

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
        with self._lock:
            state = self._by_req.pop(rid, None)
            if state is not None:
                self._finished.discard(rid)
                self._note_reaped_locked(rid)
            hooks = list(self._on_clear)
        # Remove shared identity before releasing private detector state. A late
        # CPU snapshot must not recreate private state in the removal gap.
        if detectors is not None:
            detectors.clear_finished(rid, expected_state=state)
        for hook in hooks:
            try:
                hook(rid)
            except Exception:
                logger.exception(
                    "[runtime_guard clear] on_clear hook failed req_id=%s hook=%r",
                    rid,
                    hook,
                )
        return state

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
                state.output_waves = None
                state.detection_stopped = False
            return ids

    # ---- IO helpers -------------------------------------------------------

    def append_output_ids(
        self,
        req_id: str,
        token_ids: list[int],
        *,
        expected_state=None,
        wave: int | None = None,
        track_sample: bool = False,
    ) -> int | None:
        """Return the cumulative length of this sample under the append lock."""
        if not req_id or not token_ids:
            return None
        rid = str(req_id)
        with self._lock:
            state = self._by_req.get(rid)
            if expected_state is not None and (state is None or state is not expected_state()):
                return None
            if state is None:
                # New live request, or post-reap late async append (zombie).
                state = RequestGuardState(req_id=rid)
                if rid in self._reaped_set:
                    # S14/R1: clear() already ran; stamp finished so list_reapable
                    # can reap this zombie instead of leaving finished=False forever.
                    state.finished = True
                    self._finished.add(rid)
                    self._reaped_set.discard(rid)
                self._by_req[rid] = state
            state.output_token_ids.extend(token_ids)
            if track_sample or wave is not None:
                state.record_output_wave(len(token_ids), wave)
            return len(state.output_token_ids)

    def append_single_token_batch(
        self,
        rows: list[tuple[str, int]],
        *,
        output_ends: dict[str, int] | None = None,
        wave_by_req: dict[str, int] | None = None,
    ) -> dict[str, RequestGuardState] | None:
        """Append to existing rows as one operation, or defer the entire batch."""
        with self._lock:
            owners = {rid: self._by_req[rid] for rid, _ in rows if rid in self._by_req}
            if any(rid not in owners for rid, _ in rows):
                return None
            for rid, token in rows:
                owner = owners[rid]
                owner.output_token_ids.append(token)
                wave = wave_by_req.get(rid) if wave_by_req else None
                if output_ends is not None or wave is not None:
                    owner.record_output_wave(1, wave)
                if output_ends is not None:
                    output_ends[rid] = len(owner.output_token_ids)
            return owners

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
            state.output_waves = None
