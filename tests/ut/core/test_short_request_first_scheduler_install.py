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
"""Tests for installing ShortRequestFirst on a standard scheduler."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import RequestStatus

from vllm_ascend.core.short_request_first_scheduler import (
    ShortRequestFirstAsyncScheduler,
    ShortRequestFirstRequestQueue,
    ShortRequestFirstScheduler,
    install_short_request_first_waiting_queue,
)


def make_scheduler(policy: SchedulingPolicy = SchedulingPolicy.FCFS, *, tally: QueuedWorkloadTally | None = None):
    return SimpleNamespace(
        policy=policy,
        queued_workload_tally=tally,
        waiting=create_request_queue(policy, tally),
    )


def make_request(
    request_id: str,
    prompt_len: int,
    computed: int = 0,
    *,
    status: RequestStatus = RequestStatus.WAITING,
    num_output_tokens: int = 0,
) -> Mock:
    return Mock(
        request_id=request_id,
        num_prompt_tokens=prompt_len,
        num_tokens=prompt_len + num_output_tokens,
        arrival_time=1.0,
        num_computed_tokens=computed,
        status=status,
        num_output_tokens=num_output_tokens,
    )


def test_installs_queue_on_empty_fcfs_scheduler():
    scheduler = make_scheduler()

    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )

    assert isinstance(queue, ShortRequestFirstRequestQueue)
    assert scheduler.waiting is queue


@pytest.mark.parametrize("policy,window,expected", [("sjf", 3, 0), ("fcfs", 3, 3), ("sjf", 0, 0)])
def test_cache_aware_admission_window(policy, window, expected):
    scheduler = make_scheduler()
    scheduler.cache_aware_window = window
    scheduler.cache_config = SimpleNamespace(enable_prefix_caching=True)

    with patch("vllm_ascend.core.short_request_first_scheduler.logger.warning") as warning:
        install_short_request_first_waiting_queue(
            scheduler, threshold=256, long_max_wait_ms=100, short_queue_policy=policy
        )

    assert scheduler.cache_aware_window == expected
    assert scheduler.cache_config.enable_prefix_caching
    assert warning.called == (window != expected)


@pytest.mark.parametrize("policy", ["fcfs", "sjf"])
def test_install_preserves_queued_workload_across_all_lanes(policy):
    tally = QueuedWorkloadTally()
    scheduler = make_scheduler(tally=tally)
    queue = install_short_request_first_waiting_queue(
        scheduler, threshold=256, long_max_wait_ms=0.0, short_queue_policy=policy
    )
    short = make_request("short", 128)
    long = make_request("long", 1024)
    recovery = make_request("recovery", 512, computed=384, status=RequestStatus.PREEMPTED)

    queue.add_request(long)
    queue.add_request(short)
    queue.prepend_request(recovery)
    workload = tally.summary()
    assert (workload.num_prefill_requests, workload.sum_prefill_tokens) == (2, 1152)
    assert (workload.num_decode_requests, workload.sum_decode_kv_tokens) == (1, 384)

    assert queue.pop_request() is recovery
    assert tally.summary().num_decode_requests == 0
    assert queue.pop_request() is short
    assert tally.summary().sum_prefill_tokens == 1024
    queue.remove_requests([long])
    assert tally.summary().num_prefill_requests == 0


def test_cached_long_request_ages_across_fcfs_reorders():
    scheduler = make_scheduler()
    scheduler.cache_aware_window = 2
    scheduler.cache_aware_threshold = 0.5
    long = make_request("long", 1281)
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=0.75, get_num_cached_tokens=lambda req: 1280 if req is long else 0
    )
    with patch("vllm_ascend.core.short_request_first_scheduler.time") as clock:
        clock.monotonic.return_value = 0.0
        queue = install_short_request_first_waiting_queue(scheduler, threshold=640, long_max_wait_ms=100)
        queue.add_request(long)
        for step in range(1, 5):
            clock.monotonic.return_value = step * 0.03
            short = make_request(f"short-{step}", 639)
            queue.add_request(short)
            # The cached long prompt sorts before the cold short prompt in
            # every window, but SRF still visits the short lane first.
            Scheduler._reorder_waiting_by_cached_prefix(scheduler)
            assert queue.pop_request() is (short if step < 4 else long)


@pytest.mark.parametrize(
    "now, short_waiting, expected",
    [
        (0.120, True, "cold"),
        (0.210, True, "cold"),
        (0.120, False, "warm"),
    ],
)
def test_oldest_long_request_promoted_after_cache_reorder(now, short_waiting, expected):
    scheduler = make_scheduler()
    scheduler.cache_aware_window = 3
    scheduler.cache_aware_threshold = 0.5
    cold = make_request("cold", 1281)
    warm = make_request("warm", 1281)
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=0.75, get_num_cached_tokens=lambda req: 640 if req is warm else 0
    )

    with patch("vllm_ascend.core.short_request_first_scheduler.time") as clock:
        clock.monotonic.return_value = 0.0
        queue = install_short_request_first_waiting_queue(scheduler, threshold=640, long_max_wait_ms=100)
        queue.add_request(cold)
        clock.monotonic.return_value = 0.090
        queue.add_request(warm)
        short = make_request("short", 639)
        queue.add_request(short)
        Scheduler._reorder_waiting_by_cached_prefix(scheduler)
        assert queue.pop_request() is short
        assert list(queue) == [warm, cold]

        clock.monotonic.return_value = now
        if short_waiting:
            queue.add_request(make_request("next-short", 639))
        Scheduler._reorder_waiting_by_cached_prefix(scheduler)
        selected = queue.peek_request()
        assert selected.request_id == expected
        assert list(queue)[-2:] == [warm, cold]
        assert queue.pop_request() is selected
        assert list(queue)[-1] is (warm if selected is cold else cold)


@pytest.mark.parametrize("also_skip_warm", [False, True])
def test_skipped_promotion_preserves_cache_order(also_skip_warm):
    tally = QueuedWorkloadTally()
    scheduler = make_scheduler(tally=tally)
    scheduler.cache_aware_window = 3
    scheduler.cache_aware_threshold = 0.5
    cold, warm = make_request("cold", 1024), make_request("warm", 513)
    short = make_request("short", 128)
    scheduler.kv_cache_manager = SimpleNamespace(
        usage=0.75, get_num_cached_tokens=lambda req: 512 if req is warm else 0
    )

    with patch("vllm_ascend.core.short_request_first_scheduler.time") as clock:
        clock.monotonic.return_value = 0.0
        queue = install_short_request_first_waiting_queue(scheduler, threshold=256, long_max_wait_ms=100)
        queue.add_request(cold)
        clock.monotonic.return_value = 0.125
        queue.add_request(warm)
        queue.add_request(short)
        Scheduler._reorder_waiting_by_cached_prefix(scheduler)
        assert list(queue) == [short, warm, cold]
        tail = make_request("tail", 768)
        queue.add_request(tail)

        # max_loras blocks the promoted request. V1 collects skips with appendleft.
        skipped = [queue.pop_request()]
        assert skipped == [cold]
        assert queue.pop_request() is short
        if also_skip_warm:
            skipped.insert(0, queue.pop_request())
            # Advance beyond both temporarily empty slots.
            assert queue.peek_request() is tail
        queue.prepend_requests(skipped)

        scheduler.kv_cache_manager.usage = 0.0
        Scheduler._reorder_waiting_by_cached_prefix(scheduler)
        assert list(queue) == [warm, cold, tail]
        assert tally.summary().sum_prefill_tokens == warm.num_tokens + cold.num_tokens + tail.num_tokens
        queue.remove_request(tail)
        if also_skip_warm:
            # Equal new waits must break ties in the restored cache order.
            clock.monotonic.return_value = 0.250
            queue.add_request(short)
        assert queue.pop_request() is warm
        assert queue.pop_request() is cold


def test_long_promotion_keeps_workload_without_scanning_tallied_queue():
    tally = QueuedWorkloadTally()
    scheduler = make_scheduler(tally=tally)
    queue = install_short_request_first_waiting_queue(scheduler, threshold=256, long_max_wait_ms=100)
    old = make_request("old", 1024)
    warm = make_request("warm", 512)
    short = make_request("short", 128)
    with patch("vllm_ascend.core.short_request_first_scheduler.time") as clock:
        clock.monotonic.return_value = 0.0
        queue.add_request(old)
        queue.add_request(warm)
        queue.add_request(short)
        queue.remove_requests([old, warm])
        queue.prepend_requests([old, warm])
        assert list(queue) == [short, warm, old]
        assert tally.summary().sum_prefill_tokens == 1664

        clock.monotonic.return_value = 0.2
        with patch.object(type(queue._long_queue), "__iter__", side_effect=AssertionError("scanned the queue")):
            assert queue.peek_request() is old
            assert queue.pop_request() is old
        assert tally.summary().sum_prefill_tokens == 640
        queue.remove_requests([warm])
        assert queue.pop_request() is short
        assert tally.summary().num_prefill_requests == 0


@pytest.mark.parametrize(
    "policy, length, computed", [("fcfs", 1024, 0), ("fcfs", 64, 0), ("sjf", 64, 0), ("fcfs", 64, 16), ("sjf", 64, 16)]
)
def test_tallied_queue_ignores_stale_bulk_cancel_after_id_reuse(policy, length, computed):
    tally = QueuedWorkloadTally()
    queue = install_short_request_first_waiting_queue(
        make_scheduler(tally=tally), threshold=256, long_max_wait_ms=100, short_queue_policy=policy
    )
    cancelled = make_request("same", 512)
    replacement = make_request("same", length, computed=computed)
    queue.add_request(cancelled)
    queue.remove_requests([cancelled])
    queue.add_request(replacement)
    queue.remove_requests([cancelled])
    assert list(queue) == [replacement]
    assert replacement in queue
    if not computed:
        assert tally.summary().sum_prefill_tokens == length
    queue.remove_request(replacement)
    assert not queue
    assert tally.summary().num_prefill_requests == tally.summary().num_decode_requests == 0


def test_install_is_idempotent():
    scheduler = make_scheduler()
    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )

    assert (
        install_short_request_first_waiting_queue(
            scheduler,
            threshold=128,
            long_max_wait_ms=1.0,
        )
        is queue
    )


def test_rejects_non_fcfs_scheduler():
    scheduler = make_scheduler(SchedulingPolicy.PRIORITY)

    with pytest.raises(ValueError, match="requires FCFS"):
        install_short_request_first_waiting_queue(
            scheduler,
            threshold=256,
            long_max_wait_ms=0.0,
        )


def test_rejects_installation_after_request_admission():
    scheduler = make_scheduler()
    scheduler.waiting.add_request(make_request("already-waiting", 10))

    with pytest.raises(RuntimeError, match="before request admission"):
        install_short_request_first_waiting_queue(
            scheduler,
            threshold=256,
            long_max_wait_ms=0.0,
        )


@pytest.mark.parametrize(
    "enabled,policy,expected", [(False, "sjf", "long"), (True, "fcfs", "first"), (True, "sjf", "tiny")]
)
@pytest.mark.parametrize(
    ("scheduler_cls", "base_cls"),
    [(ShortRequestFirstScheduler, Scheduler), (ShortRequestFirstAsyncScheduler, AsyncScheduler)],
)
def test_scheduler_only_installs_queue_when_enabled(enabled, policy, expected, scheduler_cls, base_cls):
    vllm_config = SimpleNamespace()
    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            short_request_first_config=SimpleNamespace(
                enabled=enabled,
                threshold=256,
                long_max_wait_ms=0.0,
                short_queue_policy=policy,
            )
        )
    )

    def initialize_scheduler(scheduler, *args, **kwargs):
        scheduler.vllm_config = kwargs["vllm_config"]
        scheduler.policy = SchedulingPolicy.FCFS
        scheduler.queued_workload_tally = None
        scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)

    with (
        patch.object(base_cls, "__init__", initialize_scheduler),
        patch("vllm_ascend.core.short_request_first_scheduler.init_ascend_config", return_value=ascend_config),
    ):
        scheduler = scheduler_cls(vllm_config=vllm_config)

    assert isinstance(scheduler.waiting, ShortRequestFirstRequestQueue) is enabled
    scheduler.waiting.add_request(make_request("long", 1024))
    scheduler.waiting.add_request(make_request("first", 32))
    scheduler.waiting.add_request(make_request("tiny", 4))
    assert scheduler.waiting.pop_request().request_id == expected


@pytest.mark.parametrize(
    ("scheduler_cls", "base_cls"),
    [(ShortRequestFirstScheduler, Scheduler), (ShortRequestFirstAsyncScheduler, AsyncScheduler)],
)
def test_scheduler_preserves_upstream_schedule(scheduler_cls, base_cls):
    assert scheduler_cls.schedule is base_cls.schedule


@pytest.mark.parametrize(
    "scheduler_request",
    [
        make_request("preempted", 1024, status=RequestStatus.PREEMPTED),
        make_request("computed", 1024, computed=1),
        make_request("output", 1024, num_output_tokens=1),
    ],
)
def test_recovery_requests_use_immediate_lane(scheduler_request):
    scheduler = make_scheduler()
    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )
    queue.add_request(scheduler_request)

    assert queue.num_immediate_requests == 1
    assert queue.pop_request() is scheduler_request
