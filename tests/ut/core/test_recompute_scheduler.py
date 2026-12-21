# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.core.test_score_encoder_cache_scheduler import _request as make_mm_request
from tests.ut.kv_offload.utils import create_model_runner_output, create_request
from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBPolicyMixin
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeReqInfo,
    RecomputeScheduler,
    RecomputeSchedulerConfig,
    _normalize_encoder_schedule_result,
)
from vllm_ascend.ec_manager.score_ec_manager import ScoreEncoderCacheManager


@pytest.fixture(autouse=True)
def _finegrained_tp_config(monkeypatch):
    # _preempt_or_recompute reads the live AscendConfig singleton; default it to off.
    finegrained_tp_config = FinegrainedTPConfig()
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=finegrained_tp_config),
    )
    return finegrained_tp_config


def _make_preempt_scheduler(*, connector=None):
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.connector = connector
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.get_block_ids.return_value = ([3, 4],)
    scheduler._recomputed_reqs = []
    return scheduler


def test_recompute_scheduler_keeps_local_schedule_for_ascend_spec_padding():
    assert RecomputeScheduler.schedule is not Scheduler.schedule
    assert RecomputeScheduler.update_from_output is not Scheduler.update_from_output


def test_recompute_scheduler_config_picks_sync_and_async_class():
    vllm_config = make_dyntra_test_config()

    vllm_config.scheduler_config.async_scheduling = False
    sync_config = RecomputeSchedulerConfig.initialize_from_config(vllm_config)
    assert sync_config.scheduler_cls == ("vllm_ascend.core.recompute_scheduler.RecomputeScheduler")

    vllm_config.scheduler_config.async_scheduling = True
    async_config = RecomputeSchedulerConfig.initialize_from_config(vllm_config)
    assert async_config.scheduler_cls == ("vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler")


def test_preempt_offloads_before_upstream_releases_blocks():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = True
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )

    def assert_offload_completed_before_release(*args, **kwargs):
        connector.update_state_before_preempt.assert_called_once_with(
            request,
            ([3, 4],),
            17,
        )

    with patch.object(
        Scheduler,
        "_preempt_request",
        side_effect=assert_offload_completed_before_release,
    ) as upstream_preempt:
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
            drop_stale_output=True,
        )

    assert locally_preempted
    scheduler.kv_cache_manager.get_block_ids.assert_called_once_with("req-1")
    upstream_preempt.assert_called_once_with(
        request,
        1.5,
        drop_stale_output=True,
    )


@pytest.mark.parametrize("connector", [None, MagicMock(spec=[])])
def test_preempt_without_offload_hook_sends_request_back_to_p(connector):
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=2,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    scheduler.kv_cache_manager.get_block_ids.assert_not_called()
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once_with(
        "req-1",
        RequestStatus.FINISHED_ABORTED,
    )
    assert scheduler._recomputed_reqs == [RecomputeReqInfo("req-1", 2)]


def test_preempt_offload_failure_sends_request_back_to_p():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


@pytest.mark.parametrize(
    "size_field",
    [
        "oproj_tensor_parallel_size",
        "mlp_tensor_parallel_size",
        "shared_expert_tensor_parallel_size",
        "qkv_iproj_tensor_parallel_size",
        "gproj_tensor_parallel_size",
    ],
)
@pytest.mark.parametrize("raises", [False, True])
def test_preempt_offload_failure_aborts_with_graph_required(_finegrained_tp_config, size_field, raises):
    setattr(_finegrained_tp_config, size_field, 2)
    connector = MagicMock()
    # The hook returns False when capacity is insufficient.
    connector.update_state_before_preempt.return_value = False
    if raises:
        connector.update_state_before_preempt.side_effect = RuntimeError("offload failed")
    scheduler = _make_preempt_scheduler(connector=connector)
    scheduler.vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="kimi_k31", linear_attn_config={"num_heads": 4}
    )
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.error") as error,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    error.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once_with(
        "req-1",
        RequestStatus.FINISHED_ABORTED,
    )
    # Not recorded for recomputation: the request must not be sent back to P.
    assert scheduler._recomputed_reqs == []


def test_reset_preemption_skips_offload():
    connector = MagicMock()
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(request_id="req-1", num_computed_tokens=17)

    with patch.object(Scheduler, "_preempt_request") as upstream_preempt:
        scheduler._preempt_request(request, 1.5, drop_stale_output=True)

    connector.update_state_before_preempt.assert_not_called()
    scheduler.kv_cache_manager.get_block_ids.assert_not_called()
    upstream_preempt.assert_called_once_with(
        request,
        1.5,
        drop_stale_output=True,
    )


def test_preempt_without_computed_kv_still_uses_recompute_fallback():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=0,
    )

    scheduler.finish_requests = MagicMock(return_value=[request])

    with patch.object(Scheduler, "_preempt_request") as upstream_preempt:
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    connector.update_state_before_preempt.assert_called_once_with(
        request,
        ([3, 4],),
        0,
    )
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


def test_preempt_offload_exception_uses_recompute_fallback():
    connector = MagicMock()
    connector.update_state_before_preempt.side_effect = RuntimeError("offload failed")
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(request, 1.5)

    assert not locally_preempted
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


def test_recomputed_output_precedes_regular_output():
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler_output = SimpleNamespace(recomputed_reqs=[RecomputeReqInfo("recomputed-request", 0)])
    regular_output = EngineCoreOutput(
        request_id="regular-request",
        new_token_ids=[1],
    )
    upstream_outputs = {0: EngineCoreOutputs(outputs=[regular_output])}

    with patch.object(
        Scheduler,
        "update_from_output",
        return_value=upstream_outputs,
    ):
        outputs = scheduler.update_from_output(
            scheduler_output,
            MagicMock(),
        )

    assert [output.request_id for output in outputs[0].outputs] == [
        "recomputed-request",
        "regular-request",
    ]
    assert outputs[0].outputs[0].stop_reason == "recomputed"


def test_recompute_scheduler_variants_keep_offload_preemption():
    assert issubclass(AsyncRecomputeScheduler, RecomputeScheduler)
    assert issubclass(DyntraLBRecomputeScheduler, RecomputeScheduler)
    assert issubclass(DyntraLBRecomputeScheduler, DyntraLBPolicyMixin)
    assert issubclass(AsyncDyntraLBRecomputeScheduler, AsyncRecomputeScheduler)
    assert issubclass(AsyncDyntraLBRecomputeScheduler, DyntraLBPolicyMixin)


def _make_schedule_test_scheduler():
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    return create_dyntra_lb_scheduler(config, scheduler_cls=RecomputeScheduler)


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
@pytest.mark.parametrize("pending_connector_free", [False, True])
def test_schedule_does_not_preempt_when_blocks_cannot_be_reused(policy, pending_connector_free):
    scheduler = _make_schedule_test_scheduler()
    requests = [create_request(request_id=i) for i in (1, 2)]
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output(requests))
    scheduler.policy = policy
    scheduler.defer_block_free = True
    scheduler.processed_step_seq = 0
    for request in requests:
        # Test the connector guard and the in-flight-step guard independently.
        request.last_sched_seq = 0 if pending_connector_free else 1
    connector = MagicMock()
    connector.has_pending_block_frees.return_value = pending_connector_free
    scheduler.connector = connector
    original_running = list(scheduler.running)
    original_blocks = [scheduler.kv_cache_manager.get_block_ids(r.request_id) for r in requests]

    with (
        patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None),
        patch.object(scheduler, "_preempt_or_recompute") as preempt,
    ):
        output = scheduler.schedule()

    preempt.assert_not_called()
    connector.update_state_before_preempt.assert_not_called()
    assert scheduler.running == original_running
    assert [scheduler.kv_cache_manager.get_block_ids(r.request_id) for r in requests] == original_blocks
    assert all(r.status == RequestStatus.RUNNING for r in requests)
    assert not output.num_scheduled_tokens
    assert not output.recomputed_reqs


@pytest.mark.parametrize("resume_with_retained_kv", [False, True])
def test_schedule_waits_for_encoder_cache_on_running_and_resumed_requests(resume_with_retained_kv):
    scheduler = _make_schedule_test_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output([request]))
    if resume_with_retained_kv:
        scheduler.running.remove(request)
        request.status = RequestStatus.PREEMPTED
        scheduler.waiting.add_request(request)
    else:
        # Async running requests must exclude output placeholders from the offset.
        request.num_output_placeholders = 1
    request.mm_features = [MagicMock()]
    connector = MagicMock()
    connector.ensure_cache_available.return_value = False
    scheduler.ec_connector = connector
    original_computed = request.num_computed_tokens

    with patch.object(scheduler.kv_cache_manager, "allocate_slots") as allocate:
        output = scheduler.schedule()

    allocate.assert_not_called()
    expected_offset = original_computed - request.num_output_placeholders
    connector.ensure_cache_available.assert_called_once_with(request, expected_offset)
    assert request.num_computed_tokens == original_computed
    assert request.request_id not in output.num_scheduled_tokens
    if resume_with_retained_kv:
        assert request in scheduler.kv_holding_waiting
        assert request.status == RequestStatus.PREEMPTED
    else:
        assert request in scheduler.running
        assert request.status == RequestStatus.RUNNING


def test_first_request_preserves_ascend_speculative_padding_without_cached_tokens():
    scheduler = _make_schedule_test_scheduler()
    scheduler.num_spec_tokens = 2
    scheduler.num_lookahead_tokens = 2
    scheduler.dynamic_sd_lookup = None
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == 3
    assert output.scheduled_spec_decode_tokens[request.request_id] == [-1, -1]


def _graph_tail_scheduler(tp_config, *, max_model_len=14, scheduler_cls=RecomputeScheduler):
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls)
    scheduler.max_model_len = max_model_len
    scheduler.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    scheduler.num_spec_tokens = scheduler.num_lookahead_tokens = 3
    scheduler.dynamic_sd_lookup = None
    tp_config.oproj_tensor_parallel_size = 2
    return scheduler


def test_graph_tail_only_fails_short_request_and_keeps_next_request(_finegrained_tp_config):
    scheduler = _graph_tail_scheduler(_finegrained_tp_config)
    short = create_request(request_id=1, num_tokens=10)
    fits = create_request(request_id=2, num_tokens=9)
    short.client_index = 2
    for request in (short, fits):
        scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), create_model_runner_output([short, fits]))
    for request in (short, fits):
        request.spec_token_ids = [1, 2, 3]

    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {fits.request_id: 4}
    assert step.finished_req_ids == {short.request_id}
    assert short.status == RequestStatus.FINISHED_ERROR
    assert short.request_id not in scheduler.requests
    assert scheduler.running == [fits]
    outputs = scheduler.update_from_output(step, create_model_runner_output([fits]))
    assert outputs[0].outputs[0].request_id == fits.request_id
    (error,) = outputs[2].outputs
    assert error.request_id == short.request_id
    assert error.finish_reason == FinishReason.ERROR
    assert error.new_token_ids == []
    assert error.error.code == "finegrained_tp_decode_length"
    assert "num_computed_tokens=10" in error.error.message


def test_graph_tail_first_step_returns_error_even_with_empty_batch(_finegrained_tp_config):
    scheduler = _graph_tail_scheduler(_finegrained_tp_config, max_model_len=4)
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    step = scheduler.schedule()
    assert not step.num_scheduled_tokens
    assert not scheduler.waiting
    assert step.finished_req_ids == {request.request_id}
    outputs = scheduler.update_from_output(step, create_model_runner_output([]))
    assert outputs[0].outputs[0].finish_reason == FinishReason.ERROR
    assert not scheduler.schedule().graph_errors


def test_graph_tail_waits_for_pending_verification(_finegrained_tp_config):
    scheduler = _graph_tail_scheduler(_finegrained_tp_config)
    request = create_request(request_id=1, num_tokens=10)
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert request.num_in_flight_tokens
    pending = scheduler.schedule()
    assert not pending.graph_errors and not pending.num_scheduled_tokens
    assert request in scheduler.running
    scheduler.update_from_output(first, create_model_runner_output([request]))
    scheduler.update_from_output(pending, create_model_runner_output([]))
    assert scheduler.schedule().finished_req_ids == {request.request_id}


def test_graph_tail_async_draft_rejection_restores_room(_finegrained_tp_config):
    scheduler = _graph_tail_scheduler(_finegrained_tp_config, scheduler_cls=AsyncRecomputeScheduler)
    request = create_request(request_id=1, num_tokens=6)
    scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), create_model_runner_output([request]))
    verification = scheduler.schedule()
    assert verification.num_scheduled_tokens == {request.request_id: 4}
    assert request.num_computed_tokens == 10
    pending = scheduler.schedule()
    assert not pending.graph_errors and not pending.num_scheduled_tokens
    # Only the sampled token is returned, so all three drafts are rejected.
    scheduler.update_from_output(verification, create_model_runner_output([request]))
    scheduler.update_from_output(pending, create_model_runner_output([]))
    assert request.num_computed_tokens == 7
    assert scheduler.schedule().num_scheduled_tokens == {request.request_id: 4}


@pytest.mark.parametrize("case", ["no_tp", "mixed_graph", "dynamic", "adaptive"])
def test_graph_tail_preserves_other_modes(_finegrained_tp_config, case):
    scheduler = _graph_tail_scheduler(_finegrained_tp_config, max_model_len=4)
    if case == "no_tp":
        _finegrained_tp_config.oproj_tensor_parallel_size = 1
    elif case == "mixed_graph":
        scheduler.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    elif case == "dynamic":
        scheduler.dynamic_sd_lookup = [0, 2]
    else:
        scheduler.vllm_config.speculative_config = SimpleNamespace(
            enable_adaptive_verification=True, max_num_new_slots_for_drafting=3
        )
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    step = scheduler.schedule()
    assert not step.graph_errors
    assert step.num_scheduled_tokens == {request.request_id: 1}


def _make_mm_recompute_scheduler():
    config = make_dyntra_test_config(block_size=16)
    config.kv_transfer_config = None
    config.cache_config.enable_prefix_caching = False
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=RecomputeScheduler)
    config.model_config.hf_config.vision_config = SimpleNamespace(num_heads=1, hidden_size=1, intermediate_size=1)
    config.ec_manager_config.manager_config = {"cpu_cache_slots": 8}
    scheduler.encoder_cache_manager = ScoreEncoderCacheManager(8, config)
    scheduler.max_num_encoder_input_tokens = 32
    return scheduler


@pytest.mark.skipif(
    not hasattr(Scheduler, "_allocate_encoder_inputs"), reason="Requires the main duplicate-reference API"
)
def test_waiting_multimodal_duplicate_cache_tracking():
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 8
    request = make_mm_request("mm", [("shared", [True, True]), ("shared", [True, True])])
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.scheduled_encoder_inputs[request.request_id] == [0]
    manager = scheduler.encoder_cache_manager
    assert manager.request_cached_ids[request.request_id] == {0, 1}
    assert manager.cpu_num_free_slots == 6
    # Diagnostic manager payload, not a field transported by native MRv2.
    output.ec_manager_metadata = manager.get_manager_metadata()
    assert output.ec_manager_metadata.cpu_get_encoder_mm_hashes == []
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    assert not manager.cached["shared"]
    manager._check_invariant()


@pytest.mark.skipif(
    not hasattr(Scheduler, "_allocate_encoder_inputs"), reason="Requires the main duplicate-reference API"
)
def test_running_multimodal_duplicate_cache_tracking():
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 2
    request = make_mm_request("mm", [("first", [True, True]), ("shared", [True, True]), ("shared", [True, True])])
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert first.scheduled_encoder_inputs[request.request_id] == [0]
    runner_output = create_model_runner_output([request])
    runner_output.sampled_token_ids = [[]]
    scheduler.update_from_output(first, runner_output)
    assert request in scheduler.running
    scheduler.max_num_scheduled_tokens = 4
    with patch.object(scheduler, "_allocate_encoder_inputs", wraps=scheduler._allocate_encoder_inputs) as allocate:
        output = scheduler.schedule()

    assert output.scheduled_encoder_inputs[request.request_id] == [1]
    allocate.assert_called_once_with(request, [1], [2])
    manager = scheduler.encoder_cache_manager
    assert {1, 2} <= manager.request_cached_ids[request.request_id]
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    assert not manager.cached["shared"]
    manager._check_invariant()


@pytest.mark.parametrize("result", [([1], 8, 16, [2]), ([1], 8, 16, [2], [3])])
def test_normalize_encoder_schedule_result_preserves_contract(result):
    normalized = _normalize_encoder_schedule_result(result)
    assert normalized[:4] == result[:4]
    assert normalized[4] == (result[4] if len(result) == 5 else [])
    if len(result) == 5:
        assert normalized is result


@pytest.mark.parametrize("with_connector", [False, True])
def test_release_encoder_allocation_preserves_notifications(monkeypatch, with_connector):
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", None, raising=False)
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.encoder_cache_manager = MagicMock()
    scheduler.ec_connector = MagicMock() if with_connector else None
    request = SimpleNamespace(request_id="mm")

    scheduler._allocate_encoder_inputs(request, [0, 2], [])

    assert scheduler.encoder_cache_manager.allocate.call_args_list == [call(request, 0), call(request, 2)]
    if scheduler.ec_connector is not None:
        assert scheduler.ec_connector.update_state_after_alloc.call_args_list == [call(request, 0), call(request, 2)]


@pytest.mark.parametrize("running", [False, True])
def test_release_encoder_contract_in_both_schedule_paths(monkeypatch, running):
    original_schedule = Scheduler._try_schedule_encoder_inputs

    def release_schedule(*args, **kwargs):
        result = original_schedule(*args, **kwargs)
        if len(result) == 5:
            assert result[4] == []
        return result[:4]

    monkeypatch.setattr(Scheduler, "_try_schedule_encoder_inputs", release_schedule)
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", None, raising=False)
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 2 if running else 8
    request = make_mm_request("mm", [("first", [True, True]), ("second", [True, True])])
    scheduler.add_request(request)
    output = scheduler.schedule()
    if running:
        assert output.scheduled_encoder_inputs[request.request_id] == [0]
        runner_output = create_model_runner_output([request])
        runner_output.sampled_token_ids = [[]]
        scheduler.update_from_output(output, runner_output)
        assert request in scheduler.running
        scheduler.max_num_scheduled_tokens = 4
        output = scheduler.schedule()
    assert output.scheduled_encoder_inputs[request.request_id] == ([1] if running else [0, 1])
    manager = scheduler.encoder_cache_manager
    assert 1 in manager.request_cached_ids[request.request_id]
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    manager._check_invariant()


def test_main_encoder_allocation_uses_native_helper(monkeypatch):
    native_allocate = MagicMock()
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", native_allocate, raising=False)
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.encoder_cache_manager = MagicMock()
    scheduler.ec_connector = MagicMock()
    request = SimpleNamespace(request_id="mm")

    scheduler._allocate_encoder_inputs(request, [1], [2])

    native_allocate.assert_called_once_with(request, [1], [2])
    scheduler.encoder_cache_manager.allocate.assert_not_called()
    scheduler.ec_connector.update_state_after_alloc.assert_not_called()
