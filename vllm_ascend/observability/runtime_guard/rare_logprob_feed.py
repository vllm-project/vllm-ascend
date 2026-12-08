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

"""Background queue: wait rare logprobs ready, D2H, then pack+feed.

Separate from ActionQueue so feed completion does not contend with report/dump
jobs and a short ActionQueue cannot drop rare_chars feeds under high concurrency.
"""

from __future__ import annotations

import atexit
import contextlib
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

_MAXSIZE = 512


@dataclass
class RareLogprobBatch:
    """One step of device ``[rows, 2]`` = (top1_logprob, sampled_logprob) + ready event.

    ``device_token_ids`` is aligned 1:1 with ``device_logprobs`` rows (including
    ``-1`` pads under MTP / adaptive verification). ``slots_per_req`` is 1 for
    non-spec, ``1 + num_speculative_tokens`` for fixed-slot MTP, and ``0`` when
    spans come from ``cu_num_logits`` (adaptive verification).
    """

    device_logprobs: torch.Tensor
    ready_event: Any
    device_token_ids: torch.Tensor | None = None
    slots_per_req: int = 1
    cu_num_logits: list[int] | None = None


class RareLogprobFeedQueue:
    """One worker thread for rare_chars logprob wait / D2H / feed jobs."""

    def __init__(self, maxsize: int = _MAXSIZE) -> None:
        self._jobs: queue.Queue[Callable[[], None] | None] = queue.Queue(maxsize=maxsize)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        # S3: shutdown flag + stop window. The sentinel-through-a-full-FIFO
        # scheme could lose the sentinel (worker stuck forever on get()),
        # block stop() on ``_lock`` for up to 5s, and let submit() race a
        # second consumer onto the same FIFO (feed order corruption).
        self._shutdown = threading.Event()
        self._stopping = False
        self.dropped = 0
        self.submitted = 0
        # P5: ``+=`` is not atomic; two submitters can lose counts.
        self._count_lock = threading.Lock()

    # Back-compat for tests that touch the private queue attribute.
    @property
    def _q(self) -> queue.Queue[Callable[[], None] | None]:
        return self._jobs

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._shutdown.clear()
            self._stopping = False
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="rare-logprob-feed",
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception:
                self._thread = None
                raise
            self._started = True

    def stop(self) -> None:
        """Stop the worker without holding ``_lock`` across blocking calls.

        Sets the shutdown event, drains the queue (observability data is
        droppable), then joins. ``submit`` during the stop
        window returns False instead of racing a second worker onto the FIFO.

        Review Major 8: a drained job's ``finally`` never runs, so its feed
        pins would dangle until the ``max_deferred_waves`` force-clear
        backstop (unbounded request-state retention during shutdown). Jobs
        may carry a ``rare_drop`` attribute (set by the processor when the
        job is created) that finishes those pins and notes the stream gap;
        it is invoked here for every drained job.
        """
        with self._lock:
            if not self._started:
                return
            thread = self._thread
            self._thread = None
            self._started = False
            self._stopping = True
        self._shutdown.set()
        dropped_jobs = 0
        while True:
            try:
                job = self._jobs.get_nowait()
                dropped_jobs += 1
                drop = getattr(job, "rare_drop", None)
                if callable(drop):
                    with contextlib.suppress(Exception):
                        drop()
                self._jobs.task_done()
            except queue.Empty:
                break
        if dropped_jobs:
            logger.warning("[rare_logprob_feed] stop drained %d queued jobs (dropped)", dropped_jobs)
        if thread is not None:
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.warning("[rare_logprob_feed] worker did not stop within 5s")

    def qsize(self) -> int:
        return int(self._jobs.qsize())

    def submit(self, job: Callable[[], None]) -> bool:
        if self._stopping:
            # S3: stop window — reject instead of restarting a worker that
            # could race the still-draining old one onto the same FIFO.
            with self._count_lock:
                self.dropped += 1
            return False
        if self._started:
            # P5: lock-free fast path for the common steady state — plain bool
            # reads are atomic under CPython and the queue has its own lock.
            # Falling through to start() handles the not-yet-started case.
            try:
                self._jobs.put_nowait(job)
                with self._count_lock:
                    self.submitted += 1
                return True
            except queue.Full:
                with self._count_lock:
                    self.dropped += 1
                return False
        self.start()
        try:
            self._jobs.put_nowait(job)
            with self._count_lock:
                self.submitted += 1
            return True
        except queue.Full:
            with self._count_lock:
                self.dropped += 1
            return False

    def _worker_loop(self) -> None:
        try:
            while not self._shutdown.is_set():
                try:
                    item = self._jobs.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    if item is None:  # legacy sentinel; kept defensively
                        return
                    item()
                except Exception:
                    logger.exception("[rare_logprob_feed] job failed")
                finally:
                    self._jobs.task_done()
        finally:
            with self._lock:
                # Only the current worker may reset the slot: an old thread
                # exiting late (past stop/join) must not clear a newer worker.
                if self._thread is not None and threading.current_thread() is self._thread:
                    self._thread = None
                    self._started = False


_FEED_QUEUE: RareLogprobFeedQueue | None = None
_FEED_QUEUE_LOCK = threading.Lock()


def get_rare_logprob_feed_queue() -> RareLogprobFeedQueue:
    global _FEED_QUEUE
    with _FEED_QUEUE_LOCK:
        if _FEED_QUEUE is None:
            _FEED_QUEUE = RareLogprobFeedQueue()
        return _FEED_QUEUE


def shutdown_rare_logprob_feed_queue() -> None:
    """Stop the singleton feed worker and drop it (process teardown / tests)."""
    global _FEED_QUEUE
    with _FEED_QUEUE_LOCK:
        q = _FEED_QUEUE
        _FEED_QUEUE = None
    if q is not None:
        # P6: stop outside the module lock so concurrent
        # get_rare_logprob_feed_queue() callers are never blocked by the
        # (up to ~5s) join inside stop().
        q.stop()


atexit.register(shutdown_rare_logprob_feed_queue)
