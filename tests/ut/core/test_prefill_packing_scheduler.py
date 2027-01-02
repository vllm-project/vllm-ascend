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
"""Unit tests for PrefillPackingScheduler and PrefillPackingAsyncScheduler."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_ascend.ascend_config import PrefillPackingConfig, SchedulerConfig
from vllm_ascend.core.prefill_packing_scheduler import (
    PrefillPackingAsyncScheduler,
    PrefillPackingScheduler,
    balanced_chunk_size,
    is_prefill_packing_scheduler,
)
from vllm_ascend.platform import _configure_scheduler

pytestmark = pytest.mark.cpu_test


@dataclass(eq=False)
class _FakeRequest:
    request_id: str
    num_prompt_tokens: int
    num_tokens: int
    num_tokens_with_spec: int
    num_output_placeholders: int = 0
    num_output_placeholder_steps: int = 0
    num_computed_tokens: int = 0
    max_tokens: int = 16
    status: RequestStatus = RequestStatus.WAITING
    next_decode_eligible_step: int = 0


def _make_req(
    req_id: str,
    num_prompt_tokens: int,
    *,
    num_computed_tokens: int = 0,
    num_output_tokens: int = 0,
    status: RequestStatus = RequestStatus.WAITING,
) -> _FakeRequest:
    num_tokens = num_prompt_tokens + num_output_tokens
    return _FakeRequest(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=num_tokens,
        num_tokens_with_spec=num_tokens,
        num_computed_tokens=num_computed_tokens,
        status=status,
    )


def _make_scheduler(
    *,
    max_num_batched_tokens: int = 1024,
    max_num_running_reqs: int = 16,
    whole_request_packing: bool = True,
    lookahead_window: int = 0,
    max_skips: int = 2,
    balanced_chunk_min_budget: int = 0,
    cached_tokens: dict[str, int] | None = None,
) -> PrefillPackingScheduler:
    sched = object.__new__(PrefillPackingScheduler)
    sched.max_num_scheduled_tokens = max_num_batched_tokens
    sched.max_num_running_reqs = max_num_running_reqs
    sched.max_num_active_reqs = max_num_running_reqs
    sched.running = []
    sched.waiting = FCFSRequestQueue()
    sched.kv_holding_waiting = FCFSRequestQueue()
    sched.async_kv_waiting = FCFSRequestQueue()
    sched.is_mm_encoder_only = False
    sched.current_step = 0
    sched.num_sampled_tokens_per_step = 1
    sched.num_waiting_for_streaming_input = 0
    sched.scheduler_config = SimpleNamespace(
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
    )
    cached_map = cached_tokens or {}
    sched.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda req: cached_map.get(req.request_id, 0))
    sched._prefill_packing_config = PrefillPackingConfig(
        enabled=True,
        whole_request_packing=whole_request_packing,
        lookahead_window=lookahead_window,
        max_skips=max_skips,
        balanced_chunk_min_budget=balanced_chunk_min_budget,
    )
    sched._prefill_pack_skips = {}
    return sched


def _fake_upstream_schedule(sched: PrefillPackingScheduler, _throttle_prefills: bool = False) -> SchedulerOutput:
    """Minimal faithful model of upstream Scheduler.schedule() token-budget consumption."""
    budget = sched.max_num_scheduled_tokens
    scheduled_new: list[NewRequestData] = []
    num_scheduled: dict[str, int] = {}

    for req in list(sched.running):
        if budget <= 0:
            break
        need = req.num_tokens - req.num_computed_tokens
        take = min(need, budget)
        if take > 0:
            req.num_computed_tokens += take
            budget -= take
            num_scheduled[req.request_id] = take

    while sched.waiting and budget > 0 and len(sched.running) < sched.max_num_running_reqs:
        req = sched.waiting.pop_request()
        cached = sched.kv_cache_manager.get_num_cached_tokens(req) if req.num_computed_tokens == 0 else 0
        computed = req.num_computed_tokens + cached
        need = max(1, req.num_tokens - computed)
        take = min(need, budget)
        req.num_computed_tokens = computed + take
        req.status = RequestStatus.RUNNING
        sched.running.append(req)
        budget -= take
        num_scheduled[req.request_id] = take
        scheduled_new.append(SimpleNamespace(req_id=req.request_id))

    return SimpleNamespace(
        scheduled_new_reqs=scheduled_new,
        num_scheduled_tokens=num_scheduled,
        finished_req_ids=set(),
    )


@pytest.mark.parametrize(
    ("num_tokens", "budget", "min_budget", "expected"),
    [
        (33300, 32768, 0, 33300),
        (33300, 2048, 4096, 33300),
        (16384, 32768, 4096, 16384),
        (32768, 32768, 4096, 32768),
        (33300, 32768, 4096, 16650),
        (32769, 32768, 4096, 16385),
        (70000, 32768, 4096, 23334),
        (46666, 32768, 4096, 23333),
        (23333, 32768, 4096, 23333),
    ],
)
def test_balanced_chunk_size(num_tokens: int, budget: int, min_budget: int, expected: int) -> None:
    assert balanced_chunk_size(num_tokens, budget, min_budget) == expected


def test_prefill_packing_config_defaults_and_validation() -> None:
    sched_cfg = SchedulerConfig.from_additional_config({})
    cfg = sched_cfg.prefill_packing_config
    assert cfg.enabled is False
    assert cfg.whole_request_packing is True
    assert cfg.lookahead_window == 0
    assert cfg.max_skips == 2
    assert cfg.balanced_chunk_min_budget == 0

    with pytest.raises(ValueError, match="lookahead_window"):
        PrefillPackingConfig(enabled=True, lookahead_window=-1)
    with pytest.raises(ValueError, match="max_skips"):
        PrefillPackingConfig(enabled=True, max_skips=-1)
    with pytest.raises(ValueError, match="balanced_chunk_min_budget"):
        PrefillPackingConfig(enabled=True, balanced_chunk_min_budget=-1)


def test_platform_configure_scheduler_selects_and_validates_prefill_packing() -> None:
    def _build_vllm_config(*, async_scheduling: bool = False, policy: str = "fcfs", kv_role: str | None = None):
        kv_cfg = SimpleNamespace(kv_role=kv_role) if kv_role is not None else None
        return SimpleNamespace(
            additional_config={},
            kv_transfer_config=kv_cfg,
            parallel_config=SimpleNamespace(data_parallel_size=1, nnodes_within_dp=1),
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            scheduler_config=SimpleNamespace(
                policy=policy,
                async_scheduling=async_scheduling,
                scheduler_cls="vllm.v1.core.sched.scheduler.Scheduler",
            ),
        )

    ascend_cfg = SimpleNamespace(
        scheduler_config=SchedulerConfig.from_additional_config(
            {"scheduler_config": {"prefill_packing_config": {"enabled": True, "balanced_chunk_min_budget": 4096}}}
        )
    )

    vllm_sync = _build_vllm_config(async_scheduling=False, kv_role="kv_producer")
    _configure_scheduler(vllm_sync, ascend_cfg)
    assert vllm_sync.scheduler_config.scheduler_cls == (
        "vllm_ascend.core.prefill_packing_scheduler.PrefillPackingScheduler"
    )
    assert is_prefill_packing_scheduler(vllm_sync.scheduler_config.scheduler_cls)
    assert is_prefill_packing_scheduler(PrefillPackingAsyncScheduler)

    vllm_async = _build_vllm_config(async_scheduling=True, kv_role="kv_producer")
    _configure_scheduler(vllm_async, ascend_cfg)
    assert vllm_async.scheduler_config.scheduler_cls == (
        "vllm_ascend.core.prefill_packing_scheduler.PrefillPackingAsyncScheduler"
    )

    with pytest.raises(ValueError, match="kv_consumer"):
        _configure_scheduler(_build_vllm_config(kv_role="kv_consumer"), ascend_cfg)

    with pytest.raises(ValueError, match="policy='fcfs'"):
        _configure_scheduler(_build_vllm_config(policy="priority"), ascend_cfg)

    conflict_cfg = SimpleNamespace(
        scheduler_config=SchedulerConfig.from_additional_config(
            {
                "scheduler_config": {
                    "prefill_packing_config": {"enabled": True},
                    "short_request_first_config": {"enabled": True},
                }
            }
        )
    )
    with pytest.raises(ValueError, match="short_request_first_config"):
        _configure_scheduler(_build_vllm_config(), conflict_cfg)

    balance_conflict_cfg = SimpleNamespace(
        scheduler_config=SchedulerConfig.from_additional_config(
            {
                "scheduler_config": {
                    "prefill_packing_config": {"enabled": True},
                    "enable_balance_scheduling": True,
                }
            }
        )
    )
    with pytest.raises(ValueError, match="enable_balance_scheduling"):
        _configure_scheduler(_build_vllm_config(), balance_conflict_cfg)


def test_whole_request_prefill_packing_avoids_tail_split() -> None:
    sched = _make_scheduler(max_num_batched_tokens=1024, whole_request_packing=True, lookahead_window=0)
    sched.waiting.add_request(_make_req("r1", 600))
    sched.waiting.add_request(_make_req("r2", 600))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out = sched.schedule()

    assert out.num_scheduled_tokens == {"r1": 600}
    assert sched.waiting.peek_request().request_id == "r2"
    assert sched.max_num_scheduled_tokens == 1024


def test_bounded_lookahead_and_aging_prevent_starvation() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=1024,
        whole_request_packing=True,
        lookahead_window=2,
        max_skips=1,
    )
    sched.waiting.add_request(_make_req("r1", 600))
    sched.waiting.add_request(_make_req("r_big", 600))
    sched.waiting.add_request(_make_req("r_small", 300))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out1 = sched.schedule()

    # r_big does not fit in the remaining 424 tokens, so lookahead skips it once and packs r_small.
    assert out1.num_scheduled_tokens == {"r1": 600, "r_small": 300}
    assert sched._prefill_pack_skips == {"r_big": 1}
    assert sched.waiting.peek_request().request_id == "r_big"

    # Next step: simulate a running prefill consuming 600 tokens and another small request behind r_big.
    # Because r_big already reached max_skips=1, it must NOT be skipped a second time.
    sched.running = [_make_req("r_run", 600, status=RequestStatus.RUNNING)]
    sched.waiting.add_request(_make_req("r_small2", 200))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out2 = sched.schedule()

    assert out2.num_scheduled_tokens == {"r_run": 600}
    assert sched.waiting.peek_request().request_id == "r_big"
    assert sched._prefill_pack_skips == {"r_big": 1}


def test_lookahead_does_not_charge_skip_when_no_later_request_fits() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=1024,
        whole_request_packing=True,
        lookahead_window=2,
        max_skips=1,
    )
    sched.waiting.add_request(_make_req("r1", 600))
    sched.waiting.add_request(_make_req("r_big1", 700))
    sched.waiting.add_request(_make_req("r_big2", 700))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out = sched.schedule()

    assert out.num_scheduled_tokens == {"r1": 600}
    assert sched._prefill_pack_skips == {}
    assert [r.request_id for r in sched.waiting] == ["r_big1", "r_big2"]


def test_balanced_chunk_splitting_across_multi_chunk_prefill() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=32768,
        whole_request_packing=True,
        balanced_chunk_min_budget=4096,
    )
    sched.waiting.add_request(_make_req("r_long", 70000))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        step1 = sched.schedule()
        step2 = sched.schedule()
        step3 = sched.schedule()

    assert step1.num_scheduled_tokens == {"r_long": 23334}
    assert step2.num_scheduled_tokens == {"r_long": 23333}
    assert step3.num_scheduled_tokens == {"r_long": 23333}
    assert sched.max_num_scheduled_tokens == 32768


def test_decode_only_step_still_admits_over_budget_prompt() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=1024,
        whole_request_packing=True,
        balanced_chunk_min_budget=256,
    )
    sched.running = [
        _make_req("r_dec", 100, num_computed_tokens=100, num_output_tokens=1, status=RequestStatus.RUNNING)
    ]
    sched.waiting.add_request(_make_req("r_huge", 2000))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out = sched.schedule()

    # Decode takes 1 token; remaining budget is 1023; balanced split of 2000 over 1023 is 1000.
    assert out.num_scheduled_tokens == {"r_dec": 1, "r_huge": 1000}
    assert sched.max_num_scheduled_tokens == 1024


def test_prefix_cache_hit_allows_whole_request_packing() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=1024,
        whole_request_packing=True,
        cached_tokens={"r2": 900},
    )
    sched.waiting.add_request(_make_req("r1", 600))
    sched.waiting.add_request(_make_req("r2", 1200))

    with patch.object(Scheduler, "schedule", autospec=True, side_effect=_fake_upstream_schedule):
        out = sched.schedule()

    # r2 has 900 cached prefix tokens, so only 300 uncached tokens remain and fit whole in 424.
    assert out.num_scheduled_tokens == {"r1": 600, "r2": 300}


def test_budget_and_queue_restored_on_schedule_exception() -> None:
    sched = _make_scheduler(
        max_num_batched_tokens=1024,
        whole_request_packing=True,
        lookahead_window=2,
        max_skips=2,
    )
    sched.waiting.add_request(_make_req("r1", 600))
    sched.waiting.add_request(_make_req("r_big", 600))
    sched.waiting.add_request(_make_req("r_small", 300))

    def _boom(current: PrefillPackingScheduler, _throttle: bool = False) -> SchedulerOutput:
        assert current.max_num_scheduled_tokens == 900
        raise RuntimeError("boom")

    with patch.object(Scheduler, "schedule", _boom), pytest.raises(RuntimeError, match="boom"):
        sched.schedule()

    assert sched.max_num_scheduled_tokens == 1024
    assert [r.request_id for r in sched.waiting] == ["r1", "r_big", "r_small"]
    assert sched._prefill_pack_skips == {}


def test_async_scheduler_subclass_delegates_and_restores_budget() -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    sched = object.__new__(PrefillPackingAsyncScheduler)
    sched.max_num_scheduled_tokens = 1024
    sched.max_num_running_reqs = 16
    sched.max_num_active_reqs = 16
    sched.running = []
    sched.waiting = FCFSRequestQueue()
    sched.kv_holding_waiting = FCFSRequestQueue()
    sched.async_kv_waiting = FCFSRequestQueue()
    sched.is_mm_encoder_only = False
    sched.current_step = 0
    sched.num_sampled_tokens_per_step = 1
    sched.num_waiting_for_streaming_input = 0
    sched.scheduler_config = SimpleNamespace(
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
    )
    sched.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda _req: 0)
    sched._prefill_packing_config = PrefillPackingConfig(
        enabled=True,
        whole_request_packing=True,
        balanced_chunk_min_budget=256,
    )
    sched._prefill_pack_skips = {}
    sched.waiting.add_request(_make_req("r_long", 1100))

    observed: list[tuple[int, bool]] = []

    def _fake_async_schedule(current: PrefillPackingAsyncScheduler, throttle: bool = False) -> SchedulerOutput:
        observed.append((current.max_num_scheduled_tokens, throttle))
        return _fake_upstream_schedule(current, throttle)

    with patch.object(AsyncScheduler, "schedule", _fake_async_schedule):
        out = sched.schedule(throttle_prefills=True)

    assert observed == [(550, True)]
    assert out.num_scheduled_tokens == {"r_long": 550}
    assert sched.max_num_scheduled_tokens == 1024


def test_async_decode_cadence_accounts_for_next_step_increment() -> None:
    """AsyncScheduler sets next_decode_eligible_step = current_step + decode_stagger.

    Because Scheduler.schedule() increments current_step at entry, a PP=1 decode
    with next_decode_eligible_step == current_step + 1 MUST be counted in the
    upcoming step budget, whereas a PP=2 decode awaiting current_step + 2 must not.
    """
    sched = _make_scheduler(max_num_batched_tokens=4096, whole_request_packing=True)
    sched.current_step = 1

    # Eligible on next step (step 2): 1 placeholder token will be scheduled.
    r_pp1 = _make_req("r_pp1", 2400, num_computed_tokens=2400, status=RequestStatus.RUNNING)
    r_pp1.num_output_placeholders = 1
    r_pp1.num_output_placeholder_steps = 1
    r_pp1.next_decode_eligible_step = 2

    # Not yet eligible on step 2 (PP=2 cadence -> eligible on step 3).
    r_pp2_wait = _make_req("r_pp2_wait", 2400, num_computed_tokens=2400, status=RequestStatus.RUNNING)
    r_pp2_wait.num_output_placeholders = 1
    r_pp2_wait.num_output_placeholder_steps = 1
    r_pp2_wait.next_decode_eligible_step = 3

    sched.running = [r_pp1, r_pp2_wait]
    sched.waiting.add_request(_make_req("r_wait1", 2400))
    sched.waiting.add_request(_make_req("r_wait2", 2400))

    observed_budget: list[int] = []

    def _step_aware_schedule(current: PrefillPackingScheduler, _throttle: bool = False) -> SchedulerOutput:
        current.current_step += 1
        observed_budget.append(current.max_num_scheduled_tokens)
        budget = current.max_num_scheduled_tokens
        num_scheduled: dict[str, int] = {}
        scheduled_new: list[NewRequestData] = []
        for req in list(current.running):
            if current.current_step < req.next_decode_eligible_step:
                continue
            need = req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens
            take = min(need, budget)
            req.num_computed_tokens += take
            budget -= take
            num_scheduled[req.request_id] = take
        while current.waiting and budget > 0:
            req = current.waiting.pop_request()
            take = min(req.num_tokens, budget)
            req.num_computed_tokens += take
            req.status = RequestStatus.RUNNING
            current.running.append(req)
            budget -= take
            num_scheduled[req.request_id] = take
            scheduled_new.append(SimpleNamespace(req_id=req.request_id))
        return SimpleNamespace(
            scheduled_new_reqs=scheduled_new,
            num_scheduled_tokens=num_scheduled,
            finished_req_ids=set(),
        )

    with patch.object(Scheduler, "schedule", _step_aware_schedule):
        out = sched.schedule()

    # Budget includes r_pp1 (1) + r_wait1 (2400) = 2401, excluding r_pp2_wait; r_wait1 is NOT split.
    assert observed_budget == [2401]
    assert out.num_scheduled_tokens == {"r_pp1": 1, "r_wait1": 2400}
    assert sched.waiting.peek_request().request_id == "r_wait2"
    assert sched.max_num_scheduled_tokens == 4096


@pytest.mark.parametrize("sched_cls", [PrefillPackingScheduler, PrefillPackingAsyncScheduler])
def test_finish_requests_preserves_none_iterable_and_return_contract(sched_cls: type) -> None:
    sched = object.__new__(sched_cls)
    sched._prefill_pack_skips = {"r1": 1, "r2": 2, "r3": 1}

    calls: list[tuple[object, RequestStatus]] = []
    expected_r1 = [_make_req("r1", 100)]
    expected_gen = [_make_req("r2", 100)]
    expected_all = [_make_req("r3", 100)]
    returns = iter([expected_r1, expected_gen, expected_all])

    def _fake_finish(_self, request_ids, finished_status):
        calls.append((request_ids, finished_status))
        return next(returns)

    with patch.object(Scheduler, "finish_requests", _fake_finish):
        # Single str request ID
        res1 = sched.finish_requests("r1", RequestStatus.FINISHED_ABORTED)
        assert res1 is expected_r1
        assert sched._prefill_pack_skips == {"r2": 2, "r3": 1}

        # One-shot generator iterable must not be exhausted before super().finish_requests
        res2 = sched.finish_requests((rid for rid in ("r2",)), RequestStatus.FINISHED_ABORTED)
        assert res2 is expected_gen
        assert sched._prefill_pack_skips == {"r3": 1}

        # request_ids=None (e.g. pause_generation(mode="abort") / shutdown deadline)
        res3 = sched.finish_requests(None, RequestStatus.FINISHED_ABORTED)
        assert res3 is expected_all
        assert sched._prefill_pack_skips == {}

    assert calls == [
        ("r1", RequestStatus.FINISHED_ABORTED),
        (["r2"], RequestStatus.FINISHED_ABORTED),
        (None, RequestStatus.FINISHED_ABORTED),
    ]
