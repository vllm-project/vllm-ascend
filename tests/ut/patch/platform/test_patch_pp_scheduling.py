# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the v0.34 PP queue without starting a model or NPU worker."""

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.request import RequestStatus

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.patch.platform import patch_pp_scheduling as pp


def _scheduler(dp=1):
    scheduler = object.__new__(AsyncScheduler)
    scheduler.parallel_config = SimpleNamespace(pipeline_parallel_size=4, data_parallel_size=dp)
    scheduler.scheduler_config = SimpleNamespace(enable_chunked_prefill=True, disable_chunked_mm_input=False)
    scheduler.need_mamba_block_aligned_split = False
    scheduler.max_num_scheduled_tokens = 512
    scheduler.num_prefill_lookahead = 1
    scheduler.current_step = 1
    scheduler.running = []
    scheduler._inflight_prefills = set()
    scheduler.waiting = []
    scheduler.async_kv_waiting = []
    scheduler.kv_holding_waiting = []
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.get_num_cached_tokens.return_value = 0
    scheduler.has_requests = Mock(return_value=True)
    scheduler.schedule = Mock(return_value=SimpleNamespace(total_num_scheduled_tokens=0))
    scheduler.update_from_output = Mock(return_value={})
    return scheduler


def _engine(scheduler):
    core = MagicMock(spec=EngineCoreProc)
    core.scheduler = scheduler
    core.input_queue = Queue()
    core._deferred_inputs = deque()
    core.batch_queue_size = 5
    core.batch_queue = deque(maxlen=5)
    core.is_mm_encoder_only = core.is_pooling_model = False
    core._should_throttle_prefills.return_value = False
    core.log_error_detail.return_value = nullcontext()
    core.capture_iteration_details.return_value = nullcontext()
    core._wait_for_output.return_value = object()
    core.model_executor = MagicMock()
    return core


def test_config_and_registration():
    assert SchedulerConfig.from_additional_config({}).pp_microbatch_min_tokens == 4096
    config = SchedulerConfig.from_additional_config({"scheduler_config": {"pp_microbatch_min_tokens": 0}})
    assert config.pp_microbatch_min_tokens == 0
    with pytest.raises(ValueError):
        SchedulerConfig.from_additional_config({"scheduler_config": {"pp_microbatch_min_tokens": -1}})
    step = EngineCore.step_with_batch_queue
    pp._apply_patch()
    assert EngineCore.step_with_batch_queue is step


def test_skip_native_implementation(monkeypatch):
    original = Mock(spec=[])
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", original)
    monkeypatch.setattr(EngineCore, "_wait_for_new_request", Mock(), raising=False)
    pp._apply_patch()
    assert EngineCore.step_with_batch_queue is original


def test_single_stage_and_custom_scheduler_keep_original_step(monkeypatch):
    class CustomScheduler(AsyncScheduler):
        pass

    original = Mock(spec=[])
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", original)
    monkeypatch.setattr(pp.Scheduler, "add_request", pp.Scheduler.add_request)
    pp._apply_patch()
    scheduler = _scheduler()
    scheduler.parallel_config.pipeline_parallel_size = 1
    for instance in (scheduler, object.__new__(CustomScheduler)):
        core = _engine(instance)
        assert EngineCore.step_with_batch_queue(core) is original.return_value
        original.assert_called_once_with(core)
        original.reset_mock()
        assert not hasattr(instance, "_ascend_pp_state")


@pytest.mark.parametrize("dp,expected", [(1, True), (2, False)])
def test_admit_only_on_single_dp_rank(monkeypatch, dp, expected):
    scheduler = _scheduler(dp)
    core = _engine(scheduler)
    monkeypatch.setattr(pp, "get_ascend_config", lambda: SimpleNamespace(scheduler_config=SchedulerConfig()))
    oldest = MagicMock()
    oldest.poll.side_effect = [False, True]
    core.batch_queue.append((oldest, SimpleNamespace(total_num_scheduled_tokens=1), Future()))
    core.input_queue.put((EngineCoreRequestType.ADD, "next"))
    assert EngineCore.step_with_batch_queue(core) == (None, False)
    assert len(core.batch_queue) == 2
    assert core._handle_client_request.called == expected
    core._wait_for_output.assert_not_called()
    if expected:
        # With no new work, do not replace the pending empty step by another.
        assert EngineCore.step_with_batch_queue(core) == ({}, False)
        scheduler.schedule.assert_called_once()
        assert scheduler._ascend_pp_state.idle is None


def test_add_clears_pending_idle_step():
    scheduler = _scheduler()
    scheduler._ascend_pp_state = pp._PPState(scheduler, 0)
    scheduler._ascend_pp_state.schedule(scheduler, False)
    assert scheduler._ascend_pp_state.idle is not None
    scheduler.requests = {}
    scheduler.connector = None
    scheduler.log_stats = False
    scheduler.spec_decode_metrics_level = "none"
    scheduler._enqueue_waiting_request = Mock()
    scheduler.add_request(SimpleNamespace(request_id="new", resumable=False))
    assert scheduler._ascend_pp_state.idle is None


@pytest.mark.parametrize("max_tokens,skip_idle", [(1, True), (4, False)])
def test_preserve_decode_cadence(max_tokens, skip_idle):
    scheduler = _scheduler()
    scheduler.running.append(
        SimpleNamespace(
            num_output_placeholders=1,
            num_computed_tokens=16,
            num_prompt_tokens=16,
            max_tokens=max_tokens,
            next_decode_eligible_step=4,
        )
    )
    state = pp._PPState(scheduler, 0)
    output = state.schedule(scheduler, False)
    assert (state.idle is output) == skip_idle


def test_deferred_sampling_is_not_interrupted():
    scheduler = _scheduler()
    scheduler.schedule.return_value = SimpleNamespace(
        total_num_scheduled_tokens=1, pending_structured_output_tokens=True
    )
    scheduler.get_grammar_bitmask = Mock(return_value="mask")
    scheduler.update_draft_token_ids_in_output = Mock()
    core = _engine(scheduler)
    core.check_for_draft_tokens = True
    core.batch_queue.append((Future(), SimpleNamespace(total_num_scheduled_tokens=1), Future()))
    core.input_queue.put((EngineCoreRequestType.ADD, "next"))
    assert pp._pp_step(core, pp._PPState(scheduler, 0)) == ({}, True)
    core._handle_client_request.assert_not_called()
    core.model_executor.sample_tokens.assert_called_once_with("mask", non_block=True)
    scheduler.update_draft_token_ids_in_output.assert_called_once()
    assert core.batch_queue[0][1] is scheduler.schedule.return_value


def test_late_add_and_input_barrier(monkeypatch):
    core = _engine(_scheduler())
    future = MagicMock()
    future.poll.side_effect = [False, False, False, True]
    monkeypatch.setattr(pp.engine_core, "_INPUT_SPIN_DURATION_S", 0.0)
    add = (EngineCoreRequestType.ADD, "new")
    monkeypatch.setattr(pp.time, "sleep", lambda _: core.input_queue.put(add))
    assert pp._wait_for_add(core, future)
    core._handle_client_request.assert_called_once_with(*add)
    barrier = (EngineCoreRequestType.UTILITY, None)
    core.input_queue.put(barrier)
    core.input_queue.put(add)
    assert not pp._wait_for_add(core, future)
    assert list(core._deferred_inputs) == [barrier]
    assert core.input_queue.get_nowait() == add
    assert not pp._wait_for_add(core, Future())


def test_prefill_budget_and_restore_on_error():
    scheduler = _scheduler()
    scheduler.waiting = [Mock(num_tokens=400)]
    state = pp._PPState(scheduler, 64)
    budgets = []

    def schedule(throttle):
        budgets.append(scheduler.max_num_scheduled_tokens)
        raise RuntimeError("connector failure")

    scheduler.schedule = schedule
    with pytest.raises(RuntimeError, match="connector failure"):
        state.schedule(scheduler, False)
    assert budgets == [100]
    assert scheduler.max_num_scheduled_tokens == 512


def test_prefill_cap_counts_running_decode_and_waiting_queues():
    scheduler = _scheduler()
    scheduler._inflight_prefills = {Mock(status=RequestStatus.RUNNING, num_tokens=400, num_computed_tokens=200)}
    scheduler.async_kv_waiting.append(Mock(num_tokens=100))
    scheduler.kv_holding_waiting.append(Mock(num_tokens=100))
    scheduler.running = [
        Mock(num_computed_tokens=32, num_prompt_tokens=32, num_output_placeholders=0, spec_token_ids=[1, 2])
    ]
    cap = pp._PrefillCap(scheduler, 64)
    assert cap.budget(scheduler, 512) == 103
    assert cap.budget(scheduler, 96) == 96
    scheduler._inflight_prefills.clear()
    scheduler.async_kv_waiting.clear()
    scheduler.kv_holding_waiting.clear()
    assert cap.budget(scheduler, 512) == 512
    scheduler.num_prefill_lookahead = 80
    scheduler.waiting.append(Mock(num_tokens=4))
    assert cap.budget(scheduler, 512) == 83


def test_prefix_cache_grows_and_reserves_last_token():
    scheduler = _scheduler()
    cache = scheduler.kv_cache_manager
    cache.block_pool.hash_block_size = 16
    group = Mock(spec=pp.FullAttentionManager, block_size=16, kv_cache_group_id=1)
    cache.coordinator.single_type_managers = [group]
    cache.block_pool.get_cached_block.return_value = None
    request = Mock(num_tokens=64, block_hashes=list(range(4)))
    scheduler.waiting = [request]
    cap = pp._PrefillCap(scheduler, 1)
    assert cap.budget(scheduler, 512) == cap.budget(scheduler, 512) == 16
    cache.get_num_cached_tokens.assert_called_once()
    cache.block_pool.get_cached_block.return_value = [object()]
    cache.get_num_cached_tokens.return_value = 48
    assert cap.budget(scheduler, 512) == 4
    assert cap._extend_prefix(request, 0) == 48
    assert cache.get_num_cached_tokens.call_count == 2


def test_cap_opt_out_and_incompatible_layouts():
    scheduler = _scheduler()
    assert pp._PPState(scheduler, 0).cap is None
    scheduler.scheduler_config.enable_chunked_prefill = False
    assert pp._PPState(scheduler, 16).cap is None
    scheduler.scheduler_config.enable_chunked_prefill = True
    scheduler.scheduler_config.disable_chunked_mm_input = True
    assert pp._PPState(scheduler, 16).cap is None
    scheduler.scheduler_config.disable_chunked_mm_input = False
    scheduler.need_mamba_block_aligned_split = True
    assert pp._PPState(scheduler, 16).cap is None
