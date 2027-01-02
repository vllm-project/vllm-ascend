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
"""Unit tests for the ShortRequestFirst waiting queue."""

from collections import deque
from unittest.mock import Mock, patch

import pytest
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy

from vllm_ascend.core.short_request_first_scheduler import ShortRequestFirstRequestQueue, _SJFRequestQueue

THRESHOLD = 256


def make_request(request_id: str, prompt_len: int, **extra) -> Mock:
    return Mock(request_id=request_id, num_prompt_tokens=prompt_len, **extra)


def make_queue(
    long_max_wait_ms: float = 0.0,
    threshold: int = THRESHOLD,
    immediate_predicate=None,
) -> ShortRequestFirstRequestQueue:
    return ShortRequestFirstRequestQueue(
        policy=SchedulingPolicy.FCFS,
        threshold=threshold,
        long_max_wait_ms=long_max_wait_ms,
        immediate_predicate=immediate_predicate,
    )


def short_req(rid="short", n=10):
    return make_request(rid, n)


def long_req(rid="long", n=THRESHOLD + 1000):
    return make_request(rid, n)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


def test_classify_short_and_long_by_threshold():
    q = make_queue(threshold=256)
    q.add_request(short_req("s", 256))
    q.add_request(long_req("l", 257))
    assert q.num_short_requests == 1
    assert q.num_long_requests == 1
    assert q.num_immediate_requests == 0


def test_immediate_predicate_routes_to_immediate_queue():
    q = make_queue(immediate_predicate=lambda r: r.request_id == "hot")
    q.add_request(make_request("hot", 5))
    assert q.num_immediate_requests == 1
    assert q.num_short_requests == 0


def test_dispatch_priority_immediate_then_short_then_long():
    q = make_queue(immediate_predicate=lambda request: request.request_id == "imm")
    q.add_request(long_req("l"))
    q.add_request(short_req("s"))
    q.add_request(make_request("imm", 5))

    assert q.pop_request().request_id == "imm"
    assert q.pop_request().request_id == "s"
    assert q.pop_request().request_id == "l"


def test_short_runs_before_long_without_aging():
    q = make_queue()
    q.add_request(long_req("l"))
    q.add_request(short_req("s"))
    assert q.peek_request().request_id == "s"


@pytest.mark.parametrize("wrapped", [False, True], ids=["heap", "srf"])
def test_sjf_snapshots_size_and_breaks_ties_by_arrival_then_insertion(wrapped):
    q = (
        ShortRequestFirstRequestQueue(SchedulingPolicy.FCFS, THRESHOLD, 0.0, short_queue_policy="sjf")
        if wrapped
        else _SJFRequestQueue()
    )
    later = make_request("a", 8, num_tokens=8, arrival_time=2.0)
    first = make_request("z", 8, num_tokens=8, arrival_time=1.0)
    second = make_request("b", 8, num_tokens=8, arrival_time=1.0)
    tiny = make_request("tiny", 2, num_tokens=2, arrival_time=3.0)
    for req in (later, first, second, tiny):
        q.add_request(req)

    tiny.num_tokens = 12
    assert list(q) == [tiny, first, second, later]
    assert q.peek_request() is q.pop_request() is tiny
    q.prepend_request(tiny)
    assert q.peek_request() is first
    skipped = FCFSRequestQueue()
    skipped.prepend_request(q.pop_request())
    skipped.prepend_request(q.pop_request())
    q.prepend_requests(skipped)
    assert list(q) == [first, second, later, tiny]
    q.remove_request(first)
    with pytest.raises(ValueError, match="not found"):
        q.remove_request(first)
    assert list(q) == [second, later, tiny]
    q.remove_requests([second, tiny])
    assert q.pop_request() is later
    assert not q


def test_sjf_respects_recovery_and_long_wait_promotion():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = ShortRequestFirstRequestQueue(
            SchedulingPolicy.FCFS, THRESHOLD, 100.0, lambda r: r.request_id == "resume", short_queue_policy="sjf"
        )
        q.add_request(long_req("aged"))
        q.add_request(make_request("larger", 64, num_tokens=64, arrival_time=1.0))
        q.add_request(make_request("smaller", 4, num_tokens=4, arrival_time=2.0))
        q.add_request(long_req("resume"))
        clock.advance(0.2)
        assert [q.pop_request().request_id for _ in range(4)] == ["resume", "aged", "smaller", "larger"]


def test_aged_long_promotes_over_short_after_wait():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=100.0)
        q.add_request(long_req("l"))
        q.add_request(short_req("s"))

        clock.advance(0.15)
        assert q.peek_request().request_id == "l"


def test_long_wait_does_not_transfer_to_reused_id_or_survive_dispatch():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=100)
        cancelled = long_req()
        q.add_request(cancelled)
        clock.advance(0.2)
        q.remove_requests([cancelled])
        fresh = long_req()
        q.prepend_request(fresh)
        q.remove_requests([cancelled])
        assert fresh in q
        q.add_request(short_req())
        assert q.pop_request().request_id == "short"
        clock.advance(0.2)
        assert q.pop_request() is fresh
        q.prepend_request(fresh)
        q.add_request(short_req())
        assert q.pop_request().request_id == "short"


def test_cancel_pinned_long_and_readd_starts_a_new_wait():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=100)
        old = long_req("old")
        q.add_request(old)
        clock.advance(0.2)
        q.prepend_request(long_req("new"))
        q.add_request(short_req())
        assert q.peek_request() is old
        q.remove_requests([old])
        q.add_request(old)
        assert q.pop_request().request_id == "short"


@pytest.mark.parametrize("policy", ["fcfs", "sjf"])
def test_skipped_long_requests_age_in_restored_order(policy):
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = ShortRequestFirstRequestQueue(SchedulingPolicy.FCFS, THRESHOLD, 100, short_queue_policy=policy)
        first, second = long_req("B0"), long_req("B1")
        short = make_request("short", 8, num_tokens=8, arrival_time=1.0)
        q.add_request(first)
        q.add_request(second)
        clock.advance(0.2)

        # V1 collects blocked requests with appendleft before restoring the batch.
        skipped: deque[Mock] = deque()
        skipped.appendleft(q.pop_request())
        skipped.appendleft(q.pop_request())
        q.prepend_requests(skipped)
        assert list(q) == [first, second]
        q.add_request(short)
        assert q.pop_request() is short

        clock.advance(0.2)
        q.add_request(short)
        assert q.peek_request() is q.pop_request() is first
        assert q.pop_request() is second
        assert q.pop_request() is short


def test_restore_only_skipped_promotions_in_cache_order():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        queue = make_queue(long_max_wait_ms=100)
        first, admitted, last, warm = [long_req(rid) for rid in ("first", "admitted", "last", "warm")]
        for request in (first, admitted, last):
            queue.add_request(request)
        clock.advance(0.2)
        queue.add_request(warm)
        queue.remove_requests([first, admitted, last, warm])
        for request in (first, admitted, last, warm):
            queue.prepend_request(request)
        short = short_req()
        queue.add_request(short)
        assert [queue.pop_request() for _ in range(3)] == [first, admitted, last]
        queue.prepend_requests([last, first])
        assert list(queue) == [short, warm, last, first]
        assert queue.pop_request() is short
        assert queue.pop_request() is warm
        clock.advance(0.2)
        queue.add_request(short)
        assert queue.pop_request() is last
        assert queue.pop_request() is first


def test_skipping_an_aged_batch_does_not_rescan_the_long_queue():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=100)
        batch = [long_req(str(i)) for i in range(64)]
        q.prepend_requests(reversed(batch))
        q.add_request(short_req())
        clock.advance(0.2)

        # Count visits during a single blocked step, independent of CPU speed.
        visits = 0
        lane_type = type(q._long_queue)
        iterate = lane_type.__iter__

        def count_visits(lane):
            nonlocal visits
            for request in iterate(lane):
                if lane is q._long_queue:
                    visits += 1
                yield request

        skipped: deque[Mock] = deque()
        with patch.object(lane_type, "__iter__", count_visits):
            for _ in batch:
                request = q.peek_request()
                assert q.pop_request() is request
                skipped.appendleft(request)
        assert visits <= len(batch)
        assert list(reversed(skipped)) == batch
        q.prepend_requests(skipped)
        assert q.pop_request().request_id == "short"


def test_no_aging_when_long_max_wait_is_zero():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=0.0)
        q.add_request(long_req("l"))
        q.add_request(short_req("s"))

        clock.advance(10.0)
        assert q.peek_request().request_id == "s"


def test_peek_pins_the_selected_lane_until_pop():
    clock = FakeClock()
    with patch("vllm_ascend.core.short_request_first_scheduler.time", clock):
        q = make_queue(long_max_wait_ms=100.0)
        q.add_request(long_req("l"))
        q.add_request(short_req("s"))

        assert q.peek_request().request_id == "s"
        clock.advance(0.2)

        assert q.pop_request().request_id == "s"
        assert q.pop_request().request_id == "l"


def test_repeated_aged_long_promotions_trigger_warning_and_reset_after_short_dispatch():
    clock = FakeClock()
    with (
        patch("vllm_ascend.core.short_request_first_scheduler.time", clock),
        patch("vllm_ascend.core.short_request_first_scheduler.logger.warning_once") as mock_warning_once,
    ):
        q = make_queue(long_max_wait_ms=100.0)
        q.add_request(long_req("l0"))
        q.add_request(long_req("l1"))
        q.add_request(long_req("l2"))
        q.add_request(short_req("s0"))

        clock.advance(0.2)
        for i in range(3):
            assert q.peek_request().request_id == f"l{i}"
            q.pop_request()

        mock_warning_once.assert_called_once()
        assert q._consecutive_aged_long_promotions == 3

        assert q.peek_request().request_id == "s0"
        q.pop_request()
        assert q._consecutive_aged_long_promotions == 0


def test_stats_log_is_emitted_every_five_seconds():
    clock = FakeClock()
    with (
        patch("vllm_ascend.core.short_request_first_scheduler.time", clock),
        patch("vllm_ascend.core.short_request_first_scheduler.logger.info") as mock_info,
    ):
        q = make_queue()
        q.add_request(short_req("s0"))
        assert mock_info.call_count == 0

        clock.advance(5.1)
        q.add_request(long_req("l0"))
        assert mock_info.call_count == 1

        clock.advance(1.0)
        q.pop_request()
        assert mock_info.call_count == 1

        clock.advance(5.1)
        q.pop_request()
        assert mock_info.call_count == 2
