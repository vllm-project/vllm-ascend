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
from typing import Literal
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


class _IndexedFCFSRequestQueue(OrderedDict[Request, None], RequestQueue):
    """FCFS order with constant-time removal of a promoted non-head request."""

    def add_request(self, request: Request) -> None:
        self[request] = None

    def peek_request(self) -> Request:
        if not self:
            raise IndexError("peek from an empty queue")
        return next(iter(self))

    def pop_request(self) -> Request:
        if not self:
            raise IndexError("pop from an empty queue")
        return self.popitem(last=False)[0]

    def prepend_request(self, request: Request) -> None:
        self[request] = None
        self.move_to_end(request, last=False)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.prepend_request(request)

    def remove_request(self, request: Request) -> None:
        if request not in self:
            raise ValueError("Request not found in FCFS queue")
        del self[request]

    def remove_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.pop(request, None)

    def __bool__(self) -> bool:
        return len(self) > 0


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
        # cancellations. The cleanup callback captures only the age index.
        waits: OrderedDict[ref[Request], float] = OrderedDict()

        def discard_wait(key: ref[Request]) -> None:
            waits.pop(key, None)

        self._long_enqueue_at = waits
        self._discard_wait = discard_wait
        self._prepend_counters = {"immediate": 0, "short": 0, "long": 0}
        self._dispatch_counters = {"immediate": 0, "short": 0, "long": 0}
        self._queue_index: dict[str, RequestQueue] = {}
        self._pinned: tuple[RequestQueue, Request] | None = None
        self._aged_long_promotions = 0
        self._consecutive_aged_long_promotions = 0
        self._last_stats_log_at = time.monotonic()

    def _queues(self) -> tuple[RequestQueue, ...]:
        return (self._immediate_queue, self._short_queue, self._long_queue)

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
            if request is not None and request in self._long_index:
                wait_ms = (time.monotonic() - enqueued_at) * 1000.0
                return request if wait_ms >= self.long_max_wait_ms else None
            del self._long_enqueue_at[key]
        return None

    def _reset_degradation_streak(self) -> None:
        self._consecutive_aged_long_promotions = 0

    def _reset_degradation_streak_if_short_queue_empty(self) -> None:
        if not self._short_queue:
            self._reset_degradation_streak()

    def _select_request(self) -> tuple[RequestQueue, Request]:
        if self._immediate_queue:
            return self._immediate_queue, self._immediate_queue.peek_request()
        if self._short_queue:
            if self._long_queue and self.long_max_wait_ms > 0:
                aged = self._aged_long_request()
                if aged is not None:
                    return self._long_queue, aged
            return self._short_queue, self._short_queue.peek_request()
        if self._long_queue:
            return self._long_queue, self._long_queue.peek_request()
        raise IndexError("empty ShortRequestFirst queue")

    @staticmethod
    def _request_id(request: Request | object) -> str | None:
        return getattr(request, "request_id", None)

    def add_request(self, request: Request) -> None:
        self._clear_pin()
        queue = self._classify_queue(request)
        queue.add_request(request)
        self._queue_index[request.request_id] = queue
        if queue is self._long_queue and self.long_max_wait_ms > 0:
            key = ref(request, self._discard_wait)
            self._long_enqueue_at.pop(key, None)
            self._long_enqueue_at[key] = time.monotonic()
        self._debug_state("enqueue", request=request, queue=queue)
        self._maybe_log_stats()

    def pop_request(self) -> Request:
        queue, request = self._pinned or self._select_request()
        if queue is self._long_queue and self.long_max_wait_ms > 0:
            # The promoted request can be anywhere in cache order.
            queue.remove_request(request)
        else:
            queue.pop_request()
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
        self._queue_index.pop(request.request_id, None)
        self._dispatch_counters[self._queue_name(queue)] += 1
        event_name = "dispatch"
        if queue is self._short_queue:
            self._reset_degradation_streak()
        elif queue is self._long_queue and self.long_max_wait_ms > 0:
            self._long_enqueue_at.pop(ref(request))
            # Only an aged request can be selected ahead of waiting shorts.
            if self._short_queue:
                self._aged_long_promotions += 1
                self._consecutive_aged_long_promotions += 1
                self._maybe_warn_degradation()
            else:
                self._reset_degradation_streak()
        self._reset_degradation_streak_if_short_queue_empty()
        self._debug_state(event_name, request=request, queue=queue)
        self._maybe_log_stats()
        return request

    def peek_request(self) -> Request:
        if self._pinned is None:
            self._pinned = self._select_request()
        return self._pinned[1]

    def _prepend_request(self, request: Request) -> RequestQueue:
        queue = self._classify_queue(request)
        queue.prepend_request(request)
        self._queue_index[request.request_id] = queue
        self._prepend_counters[self._queue_name(queue)] += 1
        self._debug_state("prepend", request=request, queue=queue)
        self._maybe_log_stats()
        return queue

    def prepend_request(self, request: Request) -> None:
        self._clear_pin()
        queue = self._prepend_request(request)
        if queue is self._long_queue and self.long_max_wait_ms > 0:
            self._long_enqueue_at.setdefault(ref(request, self._discard_wait), time.monotonic())

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        self._clear_pin()
        # V1 collects skipped requests with appendleft. Prepending in that
        # order restores the lanes, but the new waits must start front to back.
        skipped_longs = []
        for request in requests:
            queue = self._prepend_request(request)
            if queue is self._long_queue and self.long_max_wait_ms > 0:
                skipped_longs.append(request)
        if skipped_longs:
            now = time.monotonic()
            for request in reversed(skipped_longs):
                self._long_enqueue_at.setdefault(ref(request, self._discard_wait), now)

    def remove_request(self, request: Request) -> None:
        self._clear_pin()
        queue = self._queue_index.get(request.request_id)
        if queue is None:
            raise ValueError("request not found in ShortRequestFirst queue")
        queue.remove_request(request)
        self._queue_index.pop(request.request_id, None)
        if queue is self._long_queue and self.long_max_wait_ms > 0:
            self._long_enqueue_at.pop(ref(request), None)
        self._reset_degradation_streak_if_short_queue_empty()
        self._debug_state("remove", request=request, queue=queue)
        self._maybe_log_stats()

    def remove_requests(self, requests: Iterable[Request]) -> None:
        self._clear_pin()
        queue_to_requests: dict[int, list[Request]] = {}
        queue_map = {id(q): q for q in self._queues()}
        removed_count = 0
        for request in requests:
            queue = self._queue_index.get(request.request_id)
            if queue is None:
                continue
            # A stale cancellation must not unindex a new long request with the same ID.
            if queue is self._long_queue and self._long_index is not None and request not in self._long_index:
                continue
            queue_to_requests.setdefault(id(queue), []).append(request)
        for queue_id, matched_requests in queue_to_requests.items():
            removed_count += len(matched_requests)
            queue = queue_map[queue_id]
            queue.remove_requests(matched_requests)
            for matched in matched_requests:
                self._queue_index.pop(matched.request_id, None)
        if removed_count:
            self._reset_degradation_streak_if_short_queue_empty()
            self._debug_state("remove_batch", extra=f"count={removed_count}")
            self._maybe_log_stats()

    def __bool__(self) -> bool:
        return len(self) > 0

    def __len__(self) -> int:
        return len(self._immediate_queue) + len(self._short_queue) + len(self._long_queue)

    def __iter__(self) -> Iterator[Request]:
        yield from self._immediate_queue
        yield from self._short_queue
        yield from self._long_queue

    def __contains__(self, request: object) -> bool:
        request_id = self._request_id(request)
        return request_id is not None and request_id in self._queue_index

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
