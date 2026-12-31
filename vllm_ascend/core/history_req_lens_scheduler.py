#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

"""Waiting-queue scheduling policy driven by historical decode lengths.

Ported from the SGLang history-req-lens feature (MindSpeed_for_lingqu PR#6 and
PR#25): during RL rollout the same prompt is sampled repeatedly (rollout.n
paths and cross-step dataset reuse), so the observed decode length of a
finished request is a good predictor for the next request with the same prompt.

The strategy has two parts:

- waiting queue (PR#6): on ``pop_request``, requests are dispatched
  longest-predicted-first (LJF) so long decoders start early and converge in
  parallel with short ones; requests without history keep FCFS order at the
  tail of the ordering; preempted / partially executed requests always resume
  first.
- retraction order (PR#25): when KV cache runs out and the scheduler must
  preempt a running request, the victim is chosen as the one holding the most
  tokens -- ``max(predicted_decode_len, current_output_len)`` -- so a single
  preemption frees the most memory and fewer retraction rounds are needed
  (SGLang's ``cal_kvcache_free_req``).

Decode-length records are backfilled the moment a request is freed, via a
per-scheduler ``_free_request`` wrapper installed by
:func:`install_history_req_lens_waiting_queue`.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from typing import SupportsIndex

from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy, TalliedRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus


def prompt_key(prompt_token_ids) -> int:
    """Hash the exact prompt token sequence (same key semantics as the SGLang implementation)."""
    return hash(tuple(prompt_token_ids))


def request_output_len(request) -> int:
    """Current decoded length (SGLang's ``len(req.output_ids)``)."""
    num_output_tokens = getattr(request, "num_output_tokens", None)
    if num_output_tokens is None:
        return len(getattr(request, "output_token_ids", ()) or ())
    return int(num_output_tokens)


_PROMPT_KEY_ATTR = "history_prompt_key"


def cached_prompt_key(request) -> int | None:
    """Return the request's prompt hash, computing and memoizing it once.

    Returns ``None`` for requests without token ids (embeddings-only pooling
    requests carry ``prompt_token_ids=None``); nothing is hashed or memoized
    in that case, and callers treat ``None`` as a guaranteed history miss.

    The waiting-queue selection scan calls this for every waiting request on
    every schedule() step; without memoization the same prompt would be
    re-hashed step after step (an O(prompt_tokens) cost repeated per request
    per step). SGLang pre-computes the equivalent key once at request
    arrival; lazy memoization on the first scan keeps ``add_request``
    hash-free and reaches the same one-hash-per-request budget. Upstream
    ``Request`` is a plain class, so the extra attribute is safe to add, and
    a prompt never changes after creation.
    """
    prompt_token_ids = request.prompt_token_ids
    if prompt_token_ids is None:
        return None
    key = getattr(request, _PROMPT_KEY_ATTR, None)
    if key is None:
        key = prompt_key(prompt_token_ids)
        setattr(request, _PROMPT_KEY_ATTR, key)
    return key


def retraction_key(request) -> float:
    """Estimated KV footprint of a running request (SGLang's ``per_token_num``).

    ``max(last_decode_len, current_decode_len)``, where ``last_decode_len`` is
    the predicted total decode length recorded on the request at admission
    (:meth:`HistoryReqLensRequestQueue._record_admission`). The prediction
    dominates once the request is known to be a long decoder, the actual
    output length takes over once it has decoded past the prediction.
    Preempting the largest key frees the most KV tokens per retraction round,
    and killing a known-long request early minimizes the tokens that later
    have to be recomputed. The stored value keeps the preempt path free of
    prompt hashing -- SGLang stores ``req.last_decode_len`` for the same
    reason; the preempt path can select victims O(running) times per step.
    """
    stored = getattr(request, "last_decode_len", 0) or 0
    return max(float(stored), request_output_len(request))


class HistoryReqLensDB:
    """LRU store of historical decode lengths, keyed by prompt hash.

    Each prompt keeps the last ``window_size`` observed output lengths and
    predicts the decode length as their rolling mean. The store is bounded by
    ``max_size`` entries (least-recently-used eviction).
    """

    RECORDED_IDS_LIMIT_MULTIPLIER = 8

    def __init__(self, max_size: int = 1024, window_size: int = 6) -> None:
        self.max_size = max_size
        self.window_size = window_size
        self._data: OrderedDict[int, list[int]] = OrderedDict()
        # Guard against double-recording: ``finished_req_ids`` persists until
        # the scheduler frees finished states on the next schedule() call.
        self._recorded_request_ids: OrderedDict[str, None] = OrderedDict()
        self.record_count = 0
        self.hit_count = 0
        self.miss_count = 0

    def record(self, key: int, output_len: int) -> None:
        if key in self._data:
            self._data.move_to_end(key)
            lens = self._data[key]
            if len(lens) >= self.window_size:
                lens.pop(0)
            lens.append(output_len)
        else:
            while len(self._data) >= self.max_size:
                self._data.popitem(last=False)
            self._data[key] = [output_len]
        self.record_count += 1

    def record_request(self, request_id: str, request: Request) -> None:
        if request_id in self._recorded_request_ids:
            return
        if request.prompt_token_ids is None:
            # Embeddings-only requests have no prompt to key on: not a valid
            # observation, nothing to hash or record.
            return
        self._recorded_request_ids[request_id] = None
        limit = self.max_size * self.RECORDED_IDS_LIMIT_MULTIPLIER
        while len(self._recorded_request_ids) > limit:
            self._recorded_request_ids.popitem(last=False)
        self.record(prompt_key(request.prompt_token_ids), request_output_len(request))

    def predict(self, key: int | None) -> float | None:
        if key is None:
            # Tokenless requests carry no prompt hash: always a miss.
            return None
        lens = self._data.get(key)
        if not lens:
            return None
        return sum(lens) / len(lens)


class HistoryReqLensRequestQueue(RequestQueue):
    """Waiting queue ordered by predicted decode length (longest first).

    Implements the standard vLLM ``RequestQueue`` contract. Selection is
    O(waiting_size) per pop: the request with the highest predicted decode
    length wins; ties and history misses keep FCFS order (stable selection).
    ``peek_request`` pins the selected request so the following ``pop_request``
    removes the same request even if the queue changed in between. ``iter()``
    yields the same admission order without side effects.
    """

    STATS_LOG_INTERVAL_S = 5.0

    def __init__(
        self,
        db: HistoryReqLensDB,
        immediate_predicate: Callable[[Request], bool] | None = None,
    ) -> None:
        self.db = db
        self.immediate_predicate = immediate_predicate
        # Preempted / partially executed requests resume ahead of fresh work.
        self._immediate_queue: deque[Request] = deque()
        # Fresh requests in FCFS arrival order; pop selects by prediction.
        self._waiting: list[Request] = []
        self._pinned_request_id: str | None = None
        self._last_stats_log_at = time.monotonic()

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _predict(self, request: Request) -> float:
        pred = self.db.predict(cached_prompt_key(request))
        return 0.0 if pred is None else pred

    def _select_best_request(self) -> Request | None:
        if self._immediate_queue:
            return self._immediate_queue[0]
        if not self._waiting:
            return None
        best_request: Request | None = None
        best_pred = -1.0
        for request in self._waiting:
            pred = self._predict(request)
            # Strictly greater keeps the earliest request on ties (FCFS).
            if pred > best_pred:
                best_request = request
                best_pred = pred
        return best_request

    def _record_admission(self, request: Request) -> None:
        """Count the hit/miss once per dispatched request and cache the prediction.

        The prediction is stored on ``request.last_decode_len`` (SGLang's
        admission-time write) so the retraction victim selection can read it
        without re-hashing prompts. Re-admission after a retraction overwrites
        the value on a fresh hit and keeps the old prediction on a miss,
        mirroring SGLang.
        """
        predicted = self.db.predict(cached_prompt_key(request))
        if predicted is None:
            self.db.miss_count += 1
        else:
            self.db.hit_count += 1
            request.last_decode_len = predicted

    def _remove_from_waiting(self, request: Request) -> None:
        for index, candidate in enumerate(self._waiting):
            if candidate.request_id == request.request_id:
                self._waiting.pop(index)
                return

    def _remove_from_immediate(self, request_id: str) -> bool:
        for index, candidate in enumerate(self._immediate_queue):
            if candidate.request_id == request_id:
                del self._immediate_queue[index]
                return True
        return False

    def _pop_specific(self, request: Request) -> None:
        if not self._remove_from_immediate(request.request_id):
            self._remove_from_waiting(request)

    def _find_request(self, request_id: str) -> Request | None:
        for request in self._immediate_queue:
            if request.request_id == request_id:
                return request
        for request in self._waiting:
            if request.request_id == request_id:
                return request
        return None

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        if (now - self._last_stats_log_at) < self.STATS_LOG_INTERVAL_S:
            return
        self._last_stats_log_at = now
        logger.info(
            "HistoryReqLens stats: db_size=%d window_size=%d "
            "queue=(immediate=%d waiting=%d) "
            "pop_hits=%d pop_misses=%d records=%d",
            len(self.db._data),
            self.db.window_size,
            len(self._immediate_queue),
            len(self._waiting),
            self.db.hit_count,
            self.db.miss_count,
            self.db.record_count,
        )

    # ------------------------------------------------------------------
    # RequestQueue contract
    # ------------------------------------------------------------------

    def add_request(self, request: Request) -> None:
        self._pinned_request_id = None
        if self.immediate_predicate is not None and self.immediate_predicate(request):
            self._immediate_queue.append(request)
        else:
            self._waiting.append(request)
        self._maybe_log_stats()

    def pop_request(self) -> Request:
        pinned_id = self._pinned_request_id
        if pinned_id is not None:
            request = self._find_request(pinned_id)
            if request is not None:
                self._record_admission(request)
                self._pop_specific(request)
                self._pinned_request_id = None
                self._maybe_log_stats()
                return request
            self._pinned_request_id = None
        request = self._select_best_request()
        if request is None:
            raise IndexError("pop from empty HistoryReqLens queue")
        self._record_admission(request)
        self._pop_specific(request)
        self._pinned_request_id = None
        self._maybe_log_stats()
        return request

    def peek_request(self) -> Request:
        request = self._select_best_request()
        if request is None:
            raise IndexError("peek from an empty HistoryReqLens queue")
        self._pinned_request_id = request.request_id
        return request

    def prepend_request(self, request: Request) -> None:
        self._pinned_request_id = None
        if self.immediate_predicate is not None and self.immediate_predicate(request):
            self._immediate_queue.appendleft(request)
        else:
            self._waiting.insert(0, request)
        self._maybe_log_stats()

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.prepend_request(request)

    def remove_request(self, request: Request) -> None:
        self._pinned_request_id = None
        self._remove_request_by_id(request.request_id)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        self._pinned_request_id = None
        for request in requests:
            self._remove_request_by_id(request.request_id)

    def _remove_request_by_id(self, request_id: str) -> None:
        if not self._remove_from_immediate(request_id):
            self._remove_from_waiting_by_id(request_id)

    def _remove_from_waiting_by_id(self, request_id: str) -> None:
        for index, candidate in enumerate(self._waiting):
            if candidate.request_id == request_id:
                self._waiting.pop(index)
                return

    def __bool__(self) -> bool:
        return len(self) > 0

    def __len__(self) -> int:
        return len(self._immediate_queue) + len(self._waiting)

    def __iter__(self) -> Iterator[Request]:
        # Iteration must mirror the admission order of peek/pop: upstream
        # callers such as PrefillHold._startable_waiting() estimate the next
        # prefill workload from iteration, so an insertion-order view would
        # disagree with the LJF request actually admitted. Recovery requests
        # keep their FIFO priority; fresh requests are yielded by predicted
        # decode length, stable-sorted so ties stay FCFS. Read-only: no pin,
        # no admission stats, no queue mutation.
        yield from self._immediate_queue
        yield from sorted(self._waiting, key=self._predict, reverse=True)

    def __contains__(self, request: object) -> bool:
        request_id = getattr(request, "request_id", None)
        return request_id is not None and self._find_request(request_id) is not None


def is_recovery_request(request: Request) -> bool:
    """Return whether a request must resume ahead of fresh waiting work."""
    return (
        request.status == RequestStatus.PREEMPTED
        or getattr(request, "num_computed_tokens", 0) > 0
        or getattr(request, "num_output_tokens", 0) > 0
    )


class RetractOrderRunningList(list):
    """Running list whose FCFS preemption victim is chosen by the history DB.

    Upstream ``Scheduler.schedule()`` picks the FCFS preemption victim as
    ``self.running[-1]`` and removes it with ``self.running.pop()`` -- both
    inline, with no overridable hook (the same code is duplicated in the
    recompute / DyntraLB schedule copies, and ``AsyncScheduler`` inherits
    ``schedule`` unchanged). Substituting this
    list for ``scheduler.running`` therefore redirects the victim choice on
    every scheduling path at once, without copying ``schedule()``: the newest
    request is replaced by the request with the highest
    :func:`retraction_key` among the running positions after the scheduling
    cursor (SGLang's ``cal_kvcache_free_req``, PR#25).

    Pin protocol, mirroring the ``peek``/``pop`` contract of
    :class:`HistoryReqLensRequestQueue`:

    - ``running[-1]`` (the victim query) returns the highest-key request
      after the scheduling cursor and pins it; outside schedule() there is
      no cursor anchor, so it falls back to the stock last element;
    - ``running.pop()`` removes the pinned request -- the two calls always
      agree on the same victim;
    - ``pop()`` without a pending pin keeps stock list semantics. This is what
      ``Scheduler.reset_prefix_cache`` relies on: it drains ``running`` with
      bare ``pop()`` calls and needs reverse order so preempted requests are
      re-admitted FIFO;
    - any other mutation clears the pin, and ``clear_step_schedule`` drops
      it at the entry of, and in ``finally`` after, every schedule() call, so
      a victim selected by an aborted preemption attempt
      (``_request_blocks_can_be_freed`` said no) or a raised schedule() can
      never be popped by a later unrelated ``pop()``.
    """

    def __init__(self, db: HistoryReqLensDB, *args) -> None:
        super().__init__(*args)
        self.db = db
        self._pinned_request: Request | None = None
        # The request the running loop is currently trying to schedule (the
        # cursor anchor); victim candidates are restricted to the positions
        # after it. See _select_victim for why the cursor matters.
        self._attempted_request: Request | None = None
        # Request ids already scheduled into the current step (decode batch or
        # admission). Updated by the allocate_slots tracker; see
        # _select_victim for why the victim must come from outside this set.
        self._scheduled_this_step: set[str] = set()

    def clear_step_schedule(self) -> None:
        """Reset per-step state at the start and end of each schedule().

        The victim pin must not outlive the schedule() call that created it:
        an aborted preemption attempt (``_request_blocks_can_be_freed`` said
        no) or a raised schedule() leaves its victim pinned, and a pin
        surviving the step would be consumed by the next unrelated bare
        ``pop()`` -- e.g. the ``reset_prefix_cache`` drain -- instead of stock
        order. The wrapper calls this at entry and in ``finally`` (see
        _install_retraction_rewrap_hook).
        """
        self._scheduled_this_step.clear()
        self._pinned_request = None
        self._attempted_request = None

    def note_scheduled(self, request_id: str) -> None:
        """Record a request as scheduled into the current step."""
        self._scheduled_this_step.add(request_id)

    def note_attempted(self, request: Request) -> None:
        """Record the request the running loop is currently trying to schedule.

        The allocate_slots tracker calls this before each attempt, so
        :meth:`_select_victim` can anchor the victim search on the loop
        cursor even when the allocation fails (the preemption point).
        """
        self._attempted_request = request

    def _select_victim(self) -> Request | None:
        if not self:
            return None
        attempted = self._attempted_request
        if attempted is None:
            # Outside the scheduling loop there is no cursor anchor: keep
            # stock list semantics. Bare ``pop()`` drains (reset_prefix_cache)
            # and any ``[-1]`` read there must follow stock order; victim
            # selection only happens inside schedule(), where the tracker has
            # recorded the attempted request.
            return list.__getitem__(self, -1)
        # Upstream's running loop retries ``running[req_index]`` after a
        # successful preemption WITHOUT re-reading the list (``req_index``
        # stays unchanged), so popping a victim BEFORE the cursor would shift
        # ``self.running`` left and silently skip the request the cursor then
        # points at. Requests skipped earlier in the loop (``continue``
        # without allocate_slots: PP+async stagger, defer_prefills, pending
        # EC connector, ``num_new_tokens == 0``) are absent from
        # ``_scheduled_this_step`` yet sit before the cursor, so the cursor
        # -- not the scheduled set alone -- defines the eligible range.
        # A victim after the cursor keeps ``[0, cur_idx]`` intact, preserving
        # the loop's positional invariants exactly as the stock LIFO victim
        # (always the last element) does.
        cur_idx = self.index(attempted)
        victim: Request | None = None
        victim_key = -1.0
        for request in self[cur_idx + 1 :]:
            # Upstream's FCFS preemption branch (0.33.0: ``running[-1]`` +
            # ``running.pop()``) has NO scheduled-victim cleanup -- only the
            # PRIORITY branch un-schedules its victim from
            # ``scheduled_running_reqs``. A victim already scheduled into this
            # step's batch would therefore stay in SchedulerOutput while its
            # blocks are freed -> model runner KeyError on req_id_to_index.
            if request.request_id in self._scheduled_this_step:
                continue
            key = retraction_key(request)
            # ``>=`` keeps the newest request on ties. Note that the
            # no-history case does NOT degrade to stock LIFO: the key still
            # ranks by the actual decode length (retraction_key falls back to
            # request_output_len), so the victim is the request holding the
            # most decoded tokens (SGLang's most-KV-freed choice); only equal
            # keys fall back to the stock LIFO victim.
            if key >= victim_key:
                victim = request
                victim_key = key
        if victim is not None:
            return victim
        # Nothing after the cursor is eligible. Fall back to the request the
        # cursor is currently trying to schedule: upstream's
        # ``if preempted_req == request: break`` then aborts the loop exactly
        # as in stock, where this state implies the cursor sits at the last
        # preemptible position. Picking any earlier request instead would
        # shift the list under the cursor (see above).
        return list.__getitem__(self, cur_idx)

    def __getitem__(self, index):
        if index != -1:
            return super().__getitem__(index)
        victim = self._select_victim()
        if victim is None:
            # Empty list: preserve the stock IndexError.
            return super().__getitem__(index)
        self._pinned_request = victim
        return victim

    def pop(self, index: SupportsIndex = -1):
        pinned = self._pinned_request
        self._pinned_request = None
        # ``int(index)`` normalizes any SupportsIndex argument (list.pop's
        # declared parameter type) so the pinned-pop fast path only triggers
        # for an integral -1, matching the stock pop() semantics.
        if int(index) == -1 and pinned is not None:
            try:
                return super().pop(super().index(pinned))
            except ValueError:
                pass  # pinned request was removed some other way
        return super().pop(index)

    def append(self, request) -> None:
        self._pinned_request = None
        super().append(request)

    def insert(self, index, request) -> None:
        self._pinned_request = None
        super().insert(index, request)

    def remove(self, request) -> None:
        self._pinned_request = None
        super().remove(request)

    def __delitem__(self, index) -> None:
        self._pinned_request = None
        super().__delitem__(index)

    def clear(self) -> None:
        self._pinned_request = None
        super().clear()


def _install_record_hook(scheduler: Scheduler, db: HistoryReqLensDB) -> None:
    """Wrap the scheduler's ``_free_request`` to backfill decode lengths.

    ``update_from_output`` frees each finished request immediately: it calls
    ``_free_request(request)``, which adds the id to ``finished_req_ids`` and
    deletes the request from ``scheduler.requests`` in the same call. Scanning
    ``finished_req_ids`` after ``update_from_output`` would only find ids whose
    request objects are already gone (records would silently stay at 0), so the
    observation is captured at the exact free moment instead, while the Request
    object is still alive.

    ``_free_request`` also serves the abort path (``finish_requests``); aborted
    decodes are censored observations, not natural lengths, and SGLang does not
    record them either -- skipped, like ignored requests.

    Instance-level wrapping covers the sync and async scheduler paths (both
    inherit ``update_from_output`` unchanged). Recording failures must never
    break inference, hence the catch-all.
    """
    original_free_request = scheduler._free_request

    def free_request_with_record(request, *args, **kwargs):
        try:
            # Natural completions only: aborted, ignored, errored and
            # repetition-cut decodes are censored observations, not natural
            # lengths (SGLang records the same population -- requests that
            # finished inside decode results).
            status = getattr(request, "status", None)
            if status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                db.record_request(request.request_id, request)
        except Exception:
            logger.exception("HistoryReqLens decode-length backfill failed; ignoring.")
        return original_free_request(request, *args, **kwargs)

    scheduler._free_request = free_request_with_record


def _install_retraction_rewrap_hook(scheduler: Scheduler, db: HistoryReqLensDB) -> None:
    """Re-wrap ``scheduler.running`` before every ``schedule()`` call.

    Upstream drops the wrapper: finished requests are removed with
    ``self.running = remove_all(self.running, ...)`` (update_from_output and
    finish_requests), and ``remove_all`` returns a NEW plain list when more
    than one request is removed -- in RL rollout a batch of requests typically
    finishes in the same step, so ``scheduler.running`` silently degrades to
    ``list`` and the retraction victim choice falls back to LIFO. Instance-level
    schedule wrapping (same pattern as :func:`_install_record_hook`) restores
    the wrapper before the preemption code can run. Re-wrapping also covers any
    other upstream mechanism that reassigns ``self.running`` wholesale.
    """
    original_schedule = scheduler.schedule

    def schedule_with_retraction_order(*args, **kwargs):
        running = scheduler.running
        if not (isinstance(running, RetractOrderRunningList) and running.db is db):
            scheduler.running = RetractOrderRunningList(db, running)
        scheduler.running.clear_step_schedule()
        try:
            return original_schedule(*args, **kwargs)
        finally:
            # The victim pin and the cursor anchor must not outlive schedule():
            # an aborted preemption attempt or a raised schedule() would
            # otherwise leave a stale pin for the next bare pop() -- e.g. the
            # reset_prefix_cache drain -- to consume in the wrong order.
            scheduler.running.clear_step_schedule()

    scheduler.schedule = schedule_with_retraction_order


def _install_step_schedule_tracker(scheduler: Scheduler) -> None:
    """Track the scheduling cursor and the scheduled set of the current step.

    A successful ``kv_cache_manager.allocate_slots`` marks exactly the requests
    scheduled into the current step (both admission and the decode loop), which
    is the observable the retraction victim selection needs: the victim must
    not be part of this step's batch (see
    :meth:`RetractOrderRunningList._select_victim`). The attempt itself is
    recorded BEFORE the call so the victim search can anchor on the loop
    cursor even when the allocation fails -- the preemption point.
    """
    kv_cache_manager = scheduler.kv_cache_manager
    original_allocate_slots = kv_cache_manager.allocate_slots

    def allocate_slots_with_tracker(request, *args, **kwargs):
        running = scheduler.running
        if isinstance(running, RetractOrderRunningList):
            running.note_attempted(request)
        result = original_allocate_slots(request, *args, **kwargs)
        if result is not None and isinstance(running, RetractOrderRunningList):
            running.note_scheduled(request.request_id)
        return result

    kv_cache_manager.allocate_slots = allocate_slots_with_tracker


def install_history_req_lens_waiting_queue(
    scheduler: Scheduler,
    *,
    max_db_size: int,
    window_size: int,
) -> HistoryReqLensRequestQueue:
    """Install the HistoryReqLens queue and retract ordering on a newly constructed FCFS scheduler."""
    policy = scheduler.policy
    if policy != SchedulingPolicy.FCFS:
        raise ValueError(f"HistoryReqLens requires FCFS scheduling policy, got {policy!s}")

    if getattr(scheduler, "_history_req_lens_db", None) is not None:
        return scheduler.waiting

    waiting = scheduler.waiting
    if isinstance(waiting, HistoryReqLensRequestQueue):
        return waiting
    if waiting:
        raise RuntimeError("HistoryReqLens waiting queue must be installed before request admission.")

    db = HistoryReqLensDB(max_size=max_db_size, window_size=window_size)
    queue = HistoryReqLensRequestQueue(db=db, immediate_predicate=is_recovery_request)
    scheduler._history_req_lens_db = db
    tally = getattr(scheduler, "queued_workload_tally", None)
    scheduler.waiting = TalliedRequestQueue(queue, tally) if tally is not None else queue
    if not isinstance(scheduler.running, RetractOrderRunningList):
        scheduler.running = RetractOrderRunningList(db, scheduler.running)
    _install_record_hook(scheduler, db)
    _install_retraction_rewrap_hook(scheduler, db)
    _install_step_schedule_tracker(scheduler)
    logger.info(
        "HistoryReqLens waiting queue and retract ordering installed: max_db_size=%d, window_size=%d",
        max_db_size,
        window_size,
    )
    return queue


class HistoryReqLensScheduler(Scheduler):
    """Sync scheduler that installs the HistoryReqLens waiting queue."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        from vllm_ascend.ascend_config import init_ascend_config

        history_req_lens_config = init_ascend_config(self.vllm_config).scheduler_config.history_req_lens_config
        if history_req_lens_config.enabled:
            install_history_req_lens_waiting_queue(
                self,
                max_db_size=history_req_lens_config.max_db_size,
                window_size=history_req_lens_config.window_size,
            )


class HistoryReqLensAsyncScheduler(AsyncScheduler):
    """Async scheduler that installs the HistoryReqLens waiting queue."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        from vllm_ascend.ascend_config import init_ascend_config

        history_req_lens_config = init_ascend_config(self.vllm_config).scheduler_config.history_req_lens_config
        if history_req_lens_config.enabled:
            install_history_req_lens_waiting_queue(
                self,
                max_db_size=history_req_lens_config.max_db_size,
                window_size=history_req_lens_config.window_size,
            )
