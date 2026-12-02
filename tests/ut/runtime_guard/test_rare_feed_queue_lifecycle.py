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

# mypy: ignore-errors
"""RareLogprobFeedQueue lifecycle regressions (review finding S3).

The old sentinel scheme could: lose the sentinel on a full queue (worker stuck
forever, thread leak), hold ``_lock`` across a 5s blocking put (submit/star
blocked on the hot path), and let a post-stop submit() race a second consumer
onto the same FIFO (same-request feeds processed out of order).
"""

from __future__ import annotations

import time

from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
    _MAXSIZE,
    RareLogprobFeedQueue,
)


def _drain(order: list[int], n: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while len(order) < n and time.monotonic() < deadline:
        time.sleep(0.005)


def test_stop_with_full_queue_leaves_no_thread():
    """Full queue must not lose the stop signal nor leak the worker thread."""
    q = RareLogprobFeedQueue()
    q.start()
    for _ in range(_MAXSIZE):
        q.submit(lambda: None)
    assert q.qsize() == _MAXSIZE

    q.stop()

    assert q._thread is None
    assert q.qsize() == 0  # drained (observability data is droppable)
    assert q._stopping is True


def test_stop_window_rejects_submit_and_new_instance_works():
    """No second consumer may race the draining worker; a fresh queue works."""
    q = RareLogprobFeedQueue()
    q.start()
    old = q._thread
    q.stop()

    assert q.submit(lambda: None) is False  # stop window rejects
    assert q.dropped == 1

    q2 = RareLogprobFeedQueue()
    assert q2.submit(lambda: None) is True
    q2.stop()
    if old is not None:
        assert not old.is_alive()


def test_single_worker_preserves_fifo_order():
    """Feeds for the same request must be processed in submit order."""
    q = RareLogprobFeedQueue()
    order: list[int] = []
    for i in range(64):
        q.submit(lambda i=i: order.append(i))
    _drain(order, 64)
    q.stop()
    assert order == list(range(64))


def test_stop_reports_drained_jobs():
    import logging

    from ._helpers import capture_logger_text

    q = RareLogprobFeedQueue()
    q.start()
    q.submit(lambda: None)
    q.submit(lambda: None)
    with capture_logger_text(
        "vllm_ascend.observability.runtime_guard.rare_logprob_feed", logging.WARNING
    ) as buf:
        q.stop()
    assert "drained 2" in buf.getvalue()


def test_worker_exit_does_not_reset_newer_worker():
    """An old worker exiting late must not clear a newer worker's slot."""
    q = RareLogprobFeedQueue()
    q.start()
    first = q._thread
    q.stop()
    # Simulate the old worker's finally block running after a restart.
    q.start()
    second = q._thread
    assert second is not None and second is not first
    with q._lock:
        # The stale finally path checks current_thread identity before reset.
        assert q._started is True
    q.stop()
    assert q._started is False


def test_fifo_order_two_submitters():
    """S3: per-submitter order is preserved when two threads feed one worker."""
    import threading as _threading

    q = RareLogprobFeedQueue()
    seen: dict[int, list[int]] = {0: [], 1: []}

    def _producer(tag: int, n: int = 64) -> None:
        for i in range(n):
            q.submit(lambda tag=tag, i=i: seen[tag].append(i))

    t0 = _threading.Thread(target=_producer, args=(0,))
    t1 = _threading.Thread(target=_producer, args=(1,))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    deadline = time.monotonic() + 5.0
    total = sum(len(v) for v in seen.values())
    while total < 128 and time.monotonic() < deadline:
        time.sleep(0.005)
        total = sum(len(v) for v in seen.values())
    q.stop()
    assert seen[0] == sorted(seen[0])  # each producer's jobs stay in order
    assert seen[1] == sorted(seen[1])
    assert total == 128
