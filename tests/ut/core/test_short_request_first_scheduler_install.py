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
from vllm.v1.request import RequestStatus

from vllm_ascend.core.short_request_first_scheduler import (
    ShortRequestFirstAsyncScheduler,
    ShortRequestFirstRequestQueue,
    install_short_request_first_waiting_queue,
)


def make_scheduler(policy: SchedulingPolicy = SchedulingPolicy.FCFS):
    return SimpleNamespace(
        policy=policy,
        waiting=create_request_queue(policy),
    )


def make_request(
    request_id: str,
    prompt_len: int,
    computed: int = 0,
    *,
    status: RequestStatus = RequestStatus.WAITING,
    num_output_tokens: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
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
def test_async_scheduler_only_installs_queue_when_enabled(enabled):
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

    def initialize_async_scheduler(scheduler, *args, **kwargs):
        scheduler.vllm_config = kwargs["vllm_config"]
        scheduler.policy = SchedulingPolicy.FCFS
        scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)

    with (
        patch.object(AsyncScheduler, "__init__", initialize_async_scheduler),
        patch("vllm_ascend.ascend_config.init_ascend_config", return_value=ascend_config),
    ):
        scheduler = ShortRequestFirstAsyncScheduler(vllm_config=vllm_config)

    assert isinstance(scheduler.waiting, ShortRequestFirstRequestQueue) is enabled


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


def test_installed_queue_prioritizes_prefix_cached_long_prompts_by_uncached_tokens():
    cached_by_hash = {
        ("cold",): 0,
        ("warm-192",): 8000,
        ("warm-256",): 7936,
        ("warm-257",): 7935,
        ("warm-full",): 8191,
    }
    find_calls: list[tuple[object, int, int]] = []

    def find_longest_cache_hit(block_hashes, max_hit_len, num_tokens):
        find_calls.append((block_hashes, max_hit_len, num_tokens))
        return (), min(cached_by_hash[block_hashes], max_hit_len), 0

    get_computed_blocks = Mock()
    emit_cached_block_events = Mock()
    scheduler = make_scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda _req: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=find_longest_cache_hit),
        get_computed_blocks=get_computed_blocks,
        emit_cached_block_events=emit_cached_block_events,
    )
    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )

    def make_cached_req(rid: str, prompt_len: int, hashes: tuple[str, ...]):
        return SimpleNamespace(
            request_id=rid,
            num_prompt_tokens=prompt_len,
            num_tokens=prompt_len,
            num_computed_tokens=0,
            num_output_tokens=0,
            status=RequestStatus.WAITING,
            block_hashes=hashes,
            get_max_cache_hit_length=lambda: prompt_len - 1,
        )

    queue.add_request(make_cached_req("short-128", 128, ("short-128-unprobed",)))
    queue.add_request(make_cached_req("short-256", 256, ("short-256-unprobed",)))
    queue.add_request(make_cached_req("cold", 4096, ("cold",)))
    queue.add_request(make_cached_req("warm-257", 8192, ("warm-257",)))
    queue.add_request(make_cached_req("warm-192", 8192, ("warm-192",)))
    queue.add_request(make_cached_req("warm-256", 8192, ("warm-256",)))
    queue.add_request(make_cached_req("warm-full", 8192, ("warm-full",)))

    assert len(find_calls) == 5
    get_computed_blocks.assert_not_called()
    emit_cached_block_events.assert_not_called()
    assert queue.num_short_requests == 5
    assert queue.num_long_requests == 2
    assert [queue.pop_request().request_id for _ in range(7)] == [
        "short-128",
        "short-256",
        "warm-192",
        "warm-256",
        "warm-full",
        "cold",
        "warm-257",
    ]


def test_installed_queue_falls_back_when_prefix_cache_disabled_or_lightweight_request():
    find_mock = Mock(side_effect=RuntimeError("coordinator probe failure"))
    scheduler = make_scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda req: getattr(req, "allow_lookup", False),
        coordinator=SimpleNamespace(find_longest_cache_hit=find_mock),
        get_num_cached_tokens=lambda _req: 8000,
    )
    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )

    disabled_req = SimpleNamespace(
        request_id="lookup-disabled",
        num_prompt_tokens=8192,
        num_computed_tokens=0,
        num_output_tokens=0,
        status=RequestStatus.WAITING,
        allow_lookup=False,
        block_hashes=("h",),
        get_max_cache_hit_length=lambda: 8191,
    )
    fallback_getter_req = SimpleNamespace(
        request_id="getter-fallback",
        num_prompt_tokens=8192,
        num_computed_tokens=0,
        num_output_tokens=0,
        status=RequestStatus.WAITING,
        allow_lookup=True,
    )
    probe_error_req = SimpleNamespace(
        request_id="probe-error",
        num_prompt_tokens=8192,
        num_computed_tokens=0,
        num_output_tokens=0,
        status=RequestStatus.WAITING,
        allow_lookup=True,
        block_hashes=("err",),
        get_max_cache_hit_length=lambda: 8191,
    )
    queue.add_request(disabled_req)
    find_mock.assert_not_called()
    queue.add_request(fallback_getter_req)
    find_mock.assert_not_called()
    queue.add_request(probe_error_req)
    assert find_mock.call_count == 1

    assert queue.num_long_requests == 2
    assert queue.num_short_requests == 1
    assert queue.pop_request().request_id == "getter-fallback"
    assert queue.pop_request().request_id == "lookup-disabled"
    assert queue.pop_request().request_id == "probe-error"


def test_installed_queue_supports_two_arg_two_tuple_v0340_coordinator_signature():
    calls: list[tuple[object, int]] = []

    def two_arg_find_longest_cache_hit(block_hashes, max_cache_hit_length):
        calls.append((block_hashes, max_cache_hit_length))
        hit = 8000 if block_hashes == ("warm",) else 0
        return ((), min(hit, max_cache_hit_length))

    scheduler = make_scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda _req: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=two_arg_find_longest_cache_hit),
    )
    queue = install_short_request_first_waiting_queue(
        scheduler,
        threshold=256,
        long_max_wait_ms=0.0,
    )

    def make_req(rid: str, hashes: tuple[str, ...]):
        return SimpleNamespace(
            request_id=rid,
            num_prompt_tokens=8192,
            num_tokens=8192,
            num_computed_tokens=0,
            num_output_tokens=0,
            status=RequestStatus.WAITING,
            block_hashes=hashes,
            get_max_cache_hit_length=lambda: 8191,
        )

    queue.add_request(make_req("cold", ("cold",)))
    queue.add_request(make_req("warm", ("warm",)))

    assert calls == [(("cold",), 8191), (("warm",), 8191)]
    assert queue.num_short_requests == 1
    assert queue.num_long_requests == 1
    assert [queue.pop_request().request_id for _ in range(2)] == ["warm", "cold"]
