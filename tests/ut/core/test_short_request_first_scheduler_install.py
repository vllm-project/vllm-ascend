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
        num_tokens=prompt_len + num_output_tokens,
        num_prompt_tokens=prompt_len,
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


def test_install_preserves_queued_workload_across_all_lanes():
    tally = QueuedWorkloadTally()
    scheduler = make_scheduler(tally=tally)
    queue = install_short_request_first_waiting_queue(scheduler, threshold=256, long_max_wait_ms=0.0)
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


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    ("scheduler_cls", "base_cls"),
    [(ShortRequestFirstScheduler, Scheduler), (ShortRequestFirstAsyncScheduler, AsyncScheduler)],
)
def test_scheduler_only_installs_queue_when_enabled(enabled, scheduler_cls, base_cls):
    vllm_config = SimpleNamespace()
    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            short_request_first_config=SimpleNamespace(
                enabled=enabled,
                threshold=256,
                long_max_wait_ms=0.0,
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
    scheduler.waiting.add_request(make_request("short", 128))
    assert scheduler.waiting.pop_request().request_id == ("short" if enabled else "long")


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
