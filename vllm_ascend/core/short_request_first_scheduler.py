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

from __future__ import annotations

import heapq
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from itertools import count
from typing import Literal, cast
from weakref import ref

from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    TalliedRequestQueue,
    create_request_queue,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.ascend_config import init_ascend_config


class _SJFRequestQueue(RequestQueue):
    """Order short prefills by token count at enqueue, then arrival and insertion order."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, float, int, Request]] = []
        self._sequence = count(1)

    def add_request(self, request: Request) -> None:
        heapq.heappush(self._heap, (request.num_tokens, request.arrival_time, next(self._sequence), request))

    def prepend_request(self, request: Request) -> None:
        # The scheduler collects skipped requests with appendleft. Restore
        # their order on exact ties, keeping size and arrival ahead of it.
        heapq.heappush(self._heap, (request.num_tokens, request.arrival_time, -next(self._sequence), request))

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.prepend_request(request)

    def peek_request(self) -> Request:
        return self._heap[0][-1]

    def pop_request(self) -> Request:
        return heapq.heappop(self._heap)[-1]

    def remove_request(self, request: Request) -> None:
        before = len(self)
        self.remove_requests([request])
        if len(self) == before:
            raise ValueError("Request not found in SJF queue")

    def remove_requests(self, requests: Iterable[Request]) -> None:
        removed = {r.request_id for r in requests}
        self._heap = [entry for entry in self._heap if entry[-1].request_id not in removed]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        return (entry[-1] for entry in sorted(self._heap))


class _IndexedFCFSRequestQueue(RequestQueue):
    """Keep cache order across V1's pop and batch return.

    V1 pops both admissions and skips. After a reorder, a weak reference
    reserves the original slot without keeping an admitted request alive.
    A skip fills that slot, or goes back to the front if peek passed it.
    """

    def __init__(self) -> None:
        self._items: OrderedDict[str, Request | ref[Request]] = OrderedDict()
        self._reserved: dict[ref[Request], str] = {}
        # Ranks belong to live IDs, or to the specific weak key of a slot
        # passed by peek. A replacement with the same ID cannot inherit it.
        self._position: dict[str | ref[Request], int] = {}
        self._sequence = count(1)

    def discard(self, key: ref[Request]) -> None:
        rid = self._reserved.pop(key, None)
        if rid is not None:
            del self._items[rid]
            self._position.pop(rid, None)
        else:
            self._position.pop(key, None)

    def add_request(self, request: Request) -> None:
        rid = request.request_id
        if self._position:
            self._position.pop(ref(request), None)
        if self._reserved:
            previous = self._items.get(rid)
            if isinstance(previous, ref):
                self.discard(previous)
        self._items[rid] = request

    def prepend_request(self, request: Request) -> None:
        self.add_request(request)
        self._items.move_to_end(request.request_id, last=False)
        self._position[request.request_id] = -next(self._sequence)

    def reserve(self, request: Request, key: ref[Request]) -> None:
        if self._position:
            self._reserved[key] = request.request_id
            self._items[request.request_id] = key

    def order_skips(self, skipped: list[Request], *, has_waiters: bool) -> None:
        # V1 returns skips in reverse dispatch order. Only the prepended
        # prefix needs ranks. Tail requests keep their relative order.
        ranks = self._position
        if ranks:
            for request in skipped:
                rank = ranks.pop(ref(request), None)
                if rank is not None:
                    ranks[request.request_id] = rank
            if len(skipped) > 1:
                end = next(self._sequence)
                skipped.sort(key=lambda r: ranks.get(r.request_id, end), reverse=True)
        # Once all waits restart together, physical and wait order agree.
        if not has_waiters:
            ranks.clear()
        else:
            for request in reversed(skipped):
                if request.request_id not in ranks:
                    ranks[request.request_id] = next(self._sequence)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            rid = request.request_id
            self._items[rid] = request
            if not self._reserved or self._reserved.pop(ref(request), None) is None:
                self._items.move_to_end(rid, last=False)
        # Slots that did not come back were successful admissions.
        for key, rid in self._reserved.items():
            if self._items.get(rid) is key:
                del self._items[rid]
                self._position.pop(rid, None)
        self._reserved.clear()

    def peek_request(self) -> Request:
        while self._items:
            request = next(iter(self._items.values()))
            if not isinstance(request, ref):
                return request
            # We passed this slot. Keep its rank only for this request object
            # so it can be restored ahead of all remaining slots if skipped.
            self._items.popitem(last=False)
            rid = self._reserved.pop(request)
            if rid in self._position:
                self._position[request] = self._position.pop(rid)
        raise IndexError("peek from an empty queue")

    def pop_request(self) -> Request:
        request = self.peek_request()
        self.remove_request(request)
        return request

    def remove_request(self, request: Request) -> None:
        # A reserved slot stays in order, but no longer counts as queued.
        if not self._reserved or self._items[request.request_id] is request:
            del self._items[request.request_id]
            if self._position:
                self._position.pop(request.request_id, None)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self._items.pop(request.request_id, None)
            self._position.pop(request.request_id, None)

    def contains_request(self, request: Request) -> bool:
        return self._items.get(request.request_id) is request

    def has_id(self, rid: str) -> bool:
        item = self._items.get(rid)
        return item is not None and not isinstance(item, ref)

    def __iter__(self) -> Iterator[Request]:
        if not self._reserved:
            return cast(Iterator[Request], iter(self._items.values()))
        return (r for r in self._items.values() if not isinstance(r, ref))

    def __len__(self) -> int:
        return len(self._items) - len(self._reserved)

    def __bool__(self) -> bool:
        return len(self._items) > len(self._reserved)


class ShortRequestFirstRequestQueue(RequestQueue):
    """Three-lane waiting queue with short-request priority and simple aging.

    The queue implements vLLM's standard ``RequestQueue`` contract directly.
    ``peek_request`` pins the selected request until the next queue mutation.
    An aged long request can be behind the head after cache-aware reordering.
    """

    STATS_LOG_INTERVAL_S = 5.0
    AGED_LONG_WARNING_STREAK = 3

    def __init__(
        self,
        policy: SchedulingPolicy,
        threshold: int,
        long_max_wait_ms: float,
        immediate_predicate: Callable[[Request], bool] | None = None,
        *,
        short_queue_policy: Literal["fcfs", "sjf"] = "fcfs",
        tally: QueuedWorkloadTally | None = None,
    ) -> None:
        self.policy = policy
        self.threshold = threshold
        self.long_max_wait_ms = long_max_wait_ms
        self.immediate_predicate = immediate_predicate
        self._immediate_queue = create_request_queue(policy, tally)
        if short_queue_policy == "sjf":
            sjf_queue = _SJFRequestQueue()
            self._short_queue: RequestQueue = sjf_queue if tally is None else TalliedRequestQueue(sjf_queue, tally)
        else:
            self._short_queue = create_request_queue(policy, tally)
        # TalliedRequestQueue forwards mutations but falls back to iteration
        # for membership. Check the same underlying index directly when aging.
        self._long_index = _IndexedFCFSRequestQueue() if long_max_wait_ms > 0 else None
        if self._long_index is None:
            self._long_queue = create_request_queue(policy, tally)
        else:
            self._long_queue = self._long_index if tally is None else TalliedRequestQueue(self._long_index, tally)
        # Cache order and wait order can differ. OrderedDict keeps the oldest
        # entry accessible in O(1) even after many successive head removals.
        # Weak keys preserve ages across cache reorders without retaining
        # cancellations or requests admitted instead of skipped.
        waits: OrderedDict[ref[Request], float] = OrderedDict()
        index = self._long_index

        def discard_wait(key: ref[Request]) -> None:
            waits.pop(key, None)
            if index is not None:
                index.discard(key)

        self._long_enqueue_at = waits
        self._discard_wait = discard_wait
        self._prepend_counters = {"immediate": 0, "short": 0, "long": 0}
        self._dispatch_counters = {"immediate": 0, "short": 0, "long": 0}
        # A late cancellation must match the queued object, even across
        # lanes. The indexed long queue already stores its requests by ID.
        self._short_by_id: dict[str, Request] = {}
        self._immediate_by_id: dict[str, Request] = {}
        self._plain_long_by_id: dict[str, Request] = {}
        self._pinned: tuple[RequestQueue, Request] | None = None
        self._aged_long_promotions = 0
        self._consecutive_aged_long_promotions = 0
        self._last_stats_log_at = time.monotonic()

    @property
    def _debug_logging_enabled(self) -> bool:
        return logger.isEnabledFor(logging.DEBUG)

    def _queue_name(self, queue: RequestQueue) -> str:
        if queue is self._immediate_queue:
            return "immediate"
        if queue is self._short_queue:
            return "short"
        if queue is self._long_queue:
            return "long"
        return "unknown"

    def _maybe_log_stats(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_stats_log_at) < self.STATS_LOG_INTERVAL_S:
            return
        self._last_stats_log_at = now
        logger.info(
            "ShortRequestFirst stats: threshold=%d long_max_wait_ms=%.3f "
            "sizes=(immediate=%d short=%d long=%d) "
            "prepends=%s dispatches=%s "
            "aged_long_promotions=%d consecutive_aged_long_promotions=%d",
            self.threshold,
            self.long_max_wait_ms,
            len(self._immediate_queue),
            len(self._short_queue),
            len(self._long_queue),
            self._prepend_counters,
            self._dispatch_counters,
            self._aged_long_promotions,
            self._consecutive_aged_long_promotions,
        )

    def _debug_state(
        self,
        event: str,
        request: Request | None = None,
        queue: RequestQueue | None = None,
        extra: str = "",
    ) -> None:
        if not self._debug_logging_enabled:
            return
        request_id = "-" if request is None else request.request_id
        prompt_tokens = -1 if request is None else request.num_prompt_tokens
        queue_name = "-" if queue is None else self._queue_name(queue)
        extra_suffix = f", {extra}" if extra else ""
        logger.debug(
            "ShortRequestFirst queue %s: request_id=%s, prompt_tokens=%d, target_queue=%s, "
            "sizes=(immediate=%d, short=%d, long=%d)%s",
            event,
            request_id,
            prompt_tokens,
            queue_name,
            len(self._immediate_queue),
            len(self._short_queue),
            len(self._long_queue),
            extra_suffix,
        )

    @property
    def num_immediate_requests(self) -> int:
        return len(self._immediate_queue)

    @property
    def num_short_requests(self) -> int:
        return len(self._short_queue)

    @property
    def num_long_requests(self) -> int:
        return len(self._long_queue)

    def _classify_queue(self, request: Request) -> RequestQueue:
        if self.immediate_predicate is not None and self.immediate_predicate(request):
            return self._immediate_queue
        if request.num_prompt_tokens <= self.threshold:
            return self._short_queue
        return self._long_queue

    def _aged_long_request(self) -> Request | None:
        assert self._long_index is not None
        # A bulk removal can mean cancellation or a cache reorder. Reordered
        # requests are back in the lane before the next selection.
        while self._long_enqueue_at:
            key, enqueued_at = next(iter(self._long_enqueue_at.items()))
            request = key()
            if request is not None and self._long_index.contains_request(request):
                wait_ms = (time.monotonic() - enqueued_at) * 1000.0
                return request if wait_ms >= self.long_max_wait_ms else None
            del self._long_enqueue_at[key]
        return None

    def _reset_degradation_streak(self) -> None:
        self._consecutive_aged_long_promotions = 0

    def _reset_degradation_streak_if_short_queue_empty(self) -> None:
        if self._consecutive_aged_long_promotions and not self._short_by_id:
            self._reset_degradation_streak()

    def _select_request(self) -> tuple[RequestQueue, Request]:
        if self._immediate_by_id:
            return self._immediate_queue, self._immediate_queue.peek_request()
        if self._short_by_id:
            if self._long_queue and self.long_max_wait_ms > 0:
                aged = self._aged_long_request()
                if aged is not None:
                    return self._long_queue, aged
            return self._short_queue, self._short_queue.peek_request()
        if self._long_queue:
            return self._long_queue, self._long_queue.peek_request()
        raise IndexError("empty ShortRequestFirst queue")

    def _index_for(self, queue: RequestQueue) -> dict[str, Request]:
        if queue is self._short_queue:
            return self._short_by_id
        if queue is self._immediate_queue:
            return self._immediate_by_id
        return self._plain_long_by_id

    def _remove_from_index(self, request: Request) -> RequestQueue | None:
        rid = request.request_id
        if self._long_index is not None and self._long_index.contains_request(request):
            return self._long_queue
        for queue in (self._short_queue, self._immediate_queue, self._long_queue):
            index = self._index_for(queue)
            if index.get(rid) is request:
                del index[rid]
                return queue
        return None

    def add_request(self, request: Request) -> None:
        self._clear_pin()
        queue = self._classify_queue(request)
        queue.add_request(request)
        if queue is self._long_queue and self._long_index is not None:
            key = ref(request, self._discard_wait)
            self._long_enqueue_at.pop(key, None)
            self._long_enqueue_at[key] = time.monotonic()
        else:
            self._index_for(queue)[request.request_id] = request
        self._debug_state("enqueue", request=request, queue=queue)
        self._maybe_log_stats()

    def pop_request(self) -> Request:
        queue, request = self._pinned or self._select_request()
        if queue is self._long_queue and self._long_index is not None:
            if self._short_by_id:
                # The oldest timer was selected ahead of a short request.
                key, _ = self._long_enqueue_at.popitem(last=False)
            else:
                key = ref(request, self._discard_wait)
                self._long_enqueue_at.pop(key)
            self._long_index.reserve(request, key)
            queue.remove_request(request)
        else:
            queue.pop_request()
            del self._index_for(queue)[request.request_id]
        return self._record_dispatch(queue, request)

    def _maybe_warn_degradation(self) -> None:
        if self._consecutive_aged_long_promotions < self.AGED_LONG_WARNING_STREAK:
            return
        logger.warning_once(
            "ShortRequestFirst scheduling is repeatedly promoting long requests ahead of waiting short requests "
            "and may degrade toward long-request priority. Consider increasing the short-request threshold "
            "or disabling this waiting-queue policy."
        )

    def _record_dispatch(self, queue: RequestQueue, request: Request) -> Request:
        self._clear_pin()
        self._dispatch_counters[self._queue_name(queue)] += 1
        event_name = "dispatch"
        if queue is self._short_queue:
            self._reset_degradation_streak()
        elif queue is self._long_queue and self.long_max_wait_ms > 0:
            if self._short_by_id:
                self._aged_long_promotions += 1
                self._consecutive_aged_long_promotions += 1
                self._maybe_warn_degradation()
            else:
                self._reset_degradation_streak()
        self._debug_state(event_name, request=request, queue=queue)
        self._maybe_log_stats()
        return request

    def peek_request(self) -> Request:
        if self._pinned is None:
            self._pinned = self._select_request()
        return self._pinned[1]

    def _prepend_request(self, request: Request, queue: RequestQueue) -> None:
        queue.prepend_request(request)
        self._prepend_counters[self._queue_name(queue)] += 1
        if queue is self._long_queue and self._long_index is not None:
            if ref(request) not in self._long_enqueue_at:
                self._long_enqueue_at[ref(request, self._discard_wait)] = time.monotonic()
        else:
            self._index_for(queue)[request.request_id] = request
        self._debug_state("prepend", request=request, queue=queue)

    def prepend_request(self, request: Request) -> None:
        self._clear_pin()
        self._prepend_request(request, self._classify_queue(request))
        self._maybe_log_stats()

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        self._clear_pin()
        skipped_longs = []
        for request in requests:
            queue = self._classify_queue(request)
            if queue is self._long_queue and self._long_index is not None:
                skipped_longs.append(request)
            else:
                self._prepend_request(request, queue)
        if skipped_longs:
            assert self._long_index is not None
            self._long_index.order_skips(skipped_longs, has_waiters=bool(self._long_enqueue_at))
            self._long_queue.prepend_requests(skipped_longs)
            self._prepend_counters["long"] += len(skipped_longs)
            if self._debug_logging_enabled:
                for request in skipped_longs:
                    self._debug_state("prepend", request=request, queue=self._long_queue)
            now = time.monotonic()
            for request in reversed(skipped_longs):
                self._long_enqueue_at.setdefault(ref(request, self._discard_wait), now)
        self._maybe_log_stats()

    def remove_request(self, request: Request) -> None:
        self._clear_pin()
        queue = self._remove_from_index(request)
        if queue is None:
            raise ValueError("request not found in ShortRequestFirst queue")
        queue.remove_request(request)
        if queue is self._long_queue and self.long_max_wait_ms > 0:
            self._long_enqueue_at.pop(ref(request), None)
        self._reset_degradation_streak_if_short_queue_empty()
        self._debug_state("remove", request=request, queue=queue)
        self._maybe_log_stats()

    def remove_requests(self, requests: Iterable[Request]) -> None:
        self._clear_pin()
        immediate: list[Request] = []
        short: list[Request] = []
        long: list[Request] = []
        for request in requests:
            queue = self._remove_from_index(request)
            if queue is self._short_queue:
                short.append(request)
            elif queue is self._immediate_queue:
                immediate.append(request)
            elif queue is self._long_queue:
                long.append(request)
        if immediate:
            self._immediate_queue.remove_requests(immediate)
        if len(short) == 1 and self._short_queue.peek_request() is short[0]:
            self._short_queue.pop_request()
        elif short:
            self._short_queue.remove_requests(short)
        if long:
            self._long_queue.remove_requests(long)
        if immediate or short or long:
            self._reset_degradation_streak_if_short_queue_empty()
            if self._debug_logging_enabled:
                self._debug_state("remove_batch", extra=f"count={len(immediate) + len(short) + len(long)}")
            self._maybe_log_stats()

    def __bool__(self) -> bool:
        return bool(self._short_by_id or self._immediate_by_id or self._long_queue)

    def __len__(self) -> int:
        return len(self._short_by_id) + len(self._immediate_by_id) + len(self._long_queue)

    def __iter__(self) -> Iterator[Request]:
        yield from self._immediate_queue
        yield from self._short_queue
        yield from self._long_queue

    def __contains__(self, request: object) -> bool:
        rid = getattr(request, "request_id", None)
        return rid is not None and (
            rid in self._short_by_id
            or rid in self._immediate_by_id
            or rid in self._plain_long_by_id
            or (self._long_index is not None and self._long_index.has_id(rid))
        )

    def _clear_pin(self) -> None:
        self._pinned = None


def is_recovery_request(request: Request) -> bool:
    """Return whether a request must resume ahead of fresh waiting work."""
    return (
        request.status == RequestStatus.PREEMPTED
        or getattr(request, "num_computed_tokens", 0) > 0
        or getattr(request, "num_output_tokens", 0) > 0
    )


def install_short_request_first_waiting_queue(
    scheduler: Scheduler,
    *,
    threshold: int,
    long_max_wait_ms: float,
    short_queue_policy: Literal["fcfs", "sjf"] = "fcfs",
) -> ShortRequestFirstRequestQueue:
    """Install the SRF queue on a newly constructed FCFS scheduler."""
    policy = scheduler.policy
    if policy != SchedulingPolicy.FCFS:
        raise ValueError(f"ShortRequestFirst requires FCFS scheduling policy, got {policy!s}")

    waiting = scheduler.waiting
    if isinstance(waiting, ShortRequestFirstRequestQueue):
        return waiting
    if waiting:
        raise RuntimeError("ShortRequestFirst waiting queue must be installed before request admission.")

    queue = ShortRequestFirstRequestQueue(
        policy=policy,
        threshold=threshold,
        long_max_wait_ms=long_max_wait_ms,
        immediate_predicate=is_recovery_request,
        short_queue_policy=short_queue_policy,
        tally=scheduler.queued_workload_tally,
    )
    if short_queue_policy == "sjf" and getattr(scheduler, "cache_aware_window", 0) > 0:
        scheduler.cache_aware_window = 0
        logger.warning(
            "Disabling cache-aware admission for ShortRequestFirst SJF, which orders short requests "
            "by length. Prefix caching is unchanged."
        )
    scheduler.waiting = queue
    logger.info(
        "ShortRequestFirst waiting queue installed: threshold=%d, long_max_wait_ms=%.3f",
        threshold,
        long_max_wait_ms,
    )
    return queue


class ShortRequestFirstScheduler(Scheduler):
    """Sync scheduler that installs the ShortRequestFirst waiting queue."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        short_request_first_config = init_ascend_config(self.vllm_config).scheduler_config.short_request_first_config
        if short_request_first_config.enabled:
            install_short_request_first_waiting_queue(
                self,
                threshold=short_request_first_config.threshold,
                long_max_wait_ms=short_request_first_config.long_max_wait_ms,
                short_queue_policy=short_request_first_config.short_queue_policy,
            )


class ShortRequestFirstAsyncScheduler(AsyncScheduler):
    """Async scheduler that installs the ShortRequestFirst waiting queue."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        short_request_first_config = init_ascend_config(self.vllm_config).scheduler_config.short_request_first_config
        if short_request_first_config.enabled:
            install_short_request_first_waiting_queue(
                self,
                threshold=short_request_first_config.threshold,
                long_max_wait_ms=short_request_first_config.long_max_wait_ms,
                short_queue_policy=short_request_first_config.short_queue_policy,
            )
