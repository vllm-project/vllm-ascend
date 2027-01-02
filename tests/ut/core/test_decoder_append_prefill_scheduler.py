# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow tests executing scheduler modules with fake cache/worker I/O.

Imports the real scheduler, platform, and offload modules so coverage tools
instrument the executed paths while mocking hardware and model construction.
These tests do not establish NPU or API support.
"""

import time
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock

import pytest
import torch
import vllm.v1.core.sched.scheduler as sched_base_mod
import vllm.v1.kv_cache_interface as kv_cache_interface
from vllm.config import AttentionConfig, CompilationConfig, ParallelConfig
from vllm.distributed.aux_output_connector import connector as aux_connector
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request as NativeRequest
from vllm.v1.request import RequestStatus

from vllm_ascend import platform
from vllm_ascend.core import decoder_append_prefill_scheduler as append_sched_mod
from vllm_ascend.core import recompute_scheduler as recompute_sched_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import (
    PreemptOffloadScheduler,
)
from vllm_ascend.utils import vllm_version_is


class Output(SimpleNamespace):
    encoder_cache_epoch = 0
    encoder_cache_events = None

    def __init__(self, **kwargs):
        super().__init__(outputs=[], has_structured_output_requests=False, pending_structured_output_tokens=False)
        self.__dict__.update(kwargs)


class TestRequest(SimpleNamespace):
    __test__ = False
    __hash__: ClassVar[Any] = object.__hash__
    prefill_remaining_token_num: int | None = None
    prefill_progress_report_interval: int = 0
    has_failed_kv_load: bool = False

    if not vllm_version_is("0.36.0"):
        pending_spec_decode_steps = None
        take_spec_decode_stats = NativeRequest.take_spec_decode_stats

    def is_finished(self):
        return self.status.is_finished(self.status)

    def get_finished_reason(self):
        return "stop"

    def append_output_token_ids(self, token):
        self.num_output_tokens += 1
        self.num_tokens += 1

    def take_prefill_stats(self):
        return None

    def take_events(self):
        return ["queued"]


@pytest.fixture
def scheduler_dependencies(monkeypatch):
    fake_new_request_data = SimpleNamespace(from_request=lambda request, *args, **kwargs: request)
    noop_context = lambda *args: nullcontext()

    monkeypatch.setattr(
        sched_base_mod,
        "KVCacheManager",
        lambda **kwargs: Mock(
            coordinator=Mock(single_type_managers=[]),
            kv_cache_config=kwargs["kv_cache_config"],
            group_block_sizes=(16,),
            enable_partial_hash_hits=False,
            num_recyclable_hit_blocks=Mock(return_value=0),
        ),
    )
    monkeypatch.setattr(sched_base_mod, "EventPublisherFactory", SimpleNamespace(create=lambda *args: Mock()))
    monkeypatch.setattr(
        sched_base_mod,
        "EncoderCacheManager",
        SimpleNamespace(create_manager=lambda **kwargs: Mock()),
    )
    monkeypatch.setattr(sched_base_mod, "NewRequestData", fake_new_request_data)
    monkeypatch.setattr(sched_base_mod, "check_stop", lambda request, max_model_len: False)
    monkeypatch.setattr(sched_base_mod, "record_function_or_nullcontext", noop_context)

    monkeypatch.setattr(recompute_sched_mod, "NewRequestData", fake_new_request_data)
    monkeypatch.setattr(recompute_sched_mod, "record_function_or_nullcontext", noop_context)
    monkeypatch.setattr(
        recompute_sched_mod,
        "get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=SimpleNamespace(requires_graph=lambda config: False)),
    )

    for name in ("skip_reading_external_kv", "get_max_cache_hit_length"):
        member = getattr(NativeRequest, name, None)
        if member is not None:
            monkeypatch.setattr(TestRequest, name, member, raising=False)


@pytest.fixture(
    params=[
        append_sched_mod.DecoderAppendPrefillScheduler,
        append_sched_mod.AsyncDecoderAppendPrefillScheduler,
        append_sched_mod.DecoderAppendPrefillRecomputeScheduler,
        append_sched_mod.AsyncDecoderAppendPrefillRecomputeScheduler,
    ]
)
def scheduler(scheduler_dependencies, request):
    return make_scheduler(request.param)


def make_scheduler(cls):
    # Execute the real installed Scheduler constructor. Only its cache/event
    # factories are faked, so release-only missing fields cannot be hidden by
    # populating an object created with __new__.
    config = SimpleNamespace(
        additional_config={},
        attention_config=AttentionConfig(),
        compilation_config=CompilationConfig(),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            prefill_schedule_interval=1,
            max_num_active_seqs=None,
            max_async_kv_loads_per_step=0,
            max_num_inflight_kv_loads=None,
            max_num_scheduled_tokens=None,
            max_num_batched_tokens=64,
            long_prefill_token_threshold=0,
            long_prefill_token_threshold_adaptive=False,
            enable_chunked_prefill=True,
            enable_prefill_hold=False,
            policy="fcfs",
            watermark=0.0,
            scheduler_reserve_full_isl=False,
            cache_aware_admission_window=0,
            cache_aware_admission_threshold=0.5,
            enable_prefill_progress=False,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=128,
            cache_dtype="auto",
            enable_prefix_caching=True,
            enable_mamba_shared_prefix_checkpoint=False,
            mamba_cache_mode="none",
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            uses_mrope=False,
            is_encoder_decoder=False,
            supports_multimodal_inputs=False,
            max_model_len=256,
            runner_type="generate",
            is_diffusion=False,
            return_sampling_mask=False,
        ),
        parallel_config=ParallelConfig(),
        observability_config=SimpleNamespace(
            per_request_spec_decode_metrics=None,
            kv_cache_metrics=False,
            enable_mfu_metrics=False,
            enable_logging_iteration_details=False,
        ),
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=SimpleNamespace(enabled=False),
        profiler_config=SimpleNamespace(profiler=None),
        watermark_config=None,
        kv_events_config=None,
        ec_events_config=None,
        lora_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        num_scheduled_spec_tokens=0,
        num_speculative_tokens=0,
        num_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        num_prefill_lookahead_tokens=1,
        max_in_flight_tokens=0,
        is_mm_encoder_only=False,
    )
    scheduler = cls(
        vllm_config=config,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    prefix_replay_tokens=0,
                    kv_cache_spec=SimpleNamespace(prefix_replay_tokens=0),
                    manager_cls=FullAttentionManager,
                    manager_config=SimpleNamespace(params=None),
                )
            ],
            has_mamba_layers=False,
            needs_kv_cache_zeroing=False,
            hisparse_host_num_blocks=None,
        ),
        structured_output_manager=Mock(accept_tokens=Mock(return_value=True)),
        block_size=16,
        include_finished_set=True,
    )
    empty_blocks = SimpleNamespace(
        get_block_ids=lambda *, packed=False: (array("i"),) if packed else ([],), blocks=([],)
    )
    manager = scheduler.kv_cache_manager
    manager.get_blocks.return_value = empty_blocks
    manager.get_block_ids.return_value = ([],)
    manager.get_block_ids_for_computed_tokens.return_value = ([],)
    manager.empty_kv_cache_blocks = empty_blocks
    manager.get_computed_blocks.return_value = (empty_blocks, 0, 0)
    manager.defers_hit.return_value = False
    manager.allocate_slots.return_value = empty_blocks
    if vllm_version_is("0.36.0"):
        manager.coordinator.get_num_blocks_to_allocate.return_value = 0
    else:
        manager.get_request_remaining_blocks.return_value = 0
    manager.get_num_common_prefix_blocks.return_value = [0]
    manager.take_boundary_state_offloads.return_value = {}
    manager.take_kv_cache_block_copies.return_value = ([], [])
    manager.take_mamba_prefill_checkpoints.return_value = ([], [])
    manager.take_events.return_value = None
    scheduler._make_cached_request_data = Mock(return_value=None)
    scheduler._get_new_block_ids_to_zero = Mock(return_value=None)
    scheduler.make_stats = Mock(return_value=None)
    return scheduler


def enqueue(scheduler, request_id="miss", *, marked=True, hits=0, output_tokens=0):
    request = TestRequest(
        request_id=request_id,
        sampling_params=SimpleNamespace(
            extra_args={"require_decoder_cache_hit": 1} if marked else {}, num_logprobs=None
        ),
        status=RequestStatus.PREEMPTED if output_tokens else RequestStatus.WAITING,
        num_computed_tokens=0,
        num_stale_output_tokens=0,
        num_in_flight_tokens=0,
        num_output_placeholders=0,
        num_output_placeholder_steps=0,
        next_decode_eligible_step=0,
        drop_stale_output=False,
        lora_request=None,
        shared_prefix_boundary=0,
        num_tokens=32,
        num_prompt_tokens=32,
        _all_token_ids=[0] * 32,
        prefill_token_ids=[0] * 32,
        prefill_stats=None,
        aux_objects=None,
        has_encoder_inputs=False,
        num_output_tokens=output_tokens,
        max_tokens=128,
        client_index=2,
        trace_headers={"trace": "test"},
        num_preemptions=int(bool(output_tokens)),
        is_prefill_chunk=True,
        use_structured_output=False,
        spec_token_ids=[],
        resumable=False,
        block_hashes=[],
        mm_features=[],
        req_id=request_id,
        last_sched_seq=0,
        pooling_params=None,
        stop_reason=None,
        num_nans_in_logits=0,
        spec_decode_metrics=None,
    )
    if hasattr(NativeRequest, "skip_reading_external_kv"):
        request.prefix_cache_hit_limit = None
    else:
        request.skip_reading_prefix_cache = False
    scheduler.requests[request_id] = request
    scheduler.waiting.add_request(request)
    scheduler.kv_cache_manager.get_computed_blocks.return_value = (
        scheduler.kv_cache_manager.empty_kv_cache_blocks,
        hits,
        0,
    )
    return request


def empty_model_output():
    return ModelRunnerOutput(req_ids=[])


@pytest.mark.parametrize("hits,replay_tokens", [(0, 0), (16, 16), (16, 32)])
def test_miss_is_not_allocated_and_zero_token_batch_finishes(scheduler, hits, replay_tokens):
    scheduler.prefix_replay_tokens = replay_tokens
    req = enqueue(scheduler, hits=hits)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {}
    assert output.total_num_scheduled_tokens == 0
    scheduler.kv_cache_manager.allocate_slots.assert_not_called()
    results = scheduler.update_from_output(output, empty_model_output())
    terminal = results[2].outputs[0]
    assert (terminal.request_id, terminal.new_token_ids, terminal.stop_reason) == ("miss", [], -1)
    assert terminal.trace_headers == req.trace_headers
    assert terminal.events == ["queued"]
    assert results[2].finished_requests == {"miss"}
    assert not scheduler.requests and not scheduler.waiting and not scheduler.kv_holding_waiting
    assert not scheduler.deferred_waiting
    scheduler.kv_cache_manager.free.assert_called_once_with(req)


@pytest.mark.parametrize("marked,hits,expected_tokens", [(False, 0, 32), (True, 16, 16)])
def test_normal_or_resident_request_is_scheduled(scheduler, marked, hits, expected_tokens):
    req = enqueue(scheduler, marked=marked, hits=hits)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"miss": expected_tokens}
    assert scheduler.kv_cache_manager.allocate_slots.call_args.kwargs["num_new_computed_tokens"] == hits
    assert req.num_in_flight_tokens == expected_tokens
    expected_placeholders = int(isinstance(scheduler, AsyncScheduler))
    assert req.num_output_placeholders == expected_placeholders


def test_connector_cannot_rescue_a_local_miss(scheduler):
    enqueue(scheduler)
    scheduler.connector = Mock(supports_divergent_local_hybrid_hits=True)
    scheduler.connector.get_num_new_matched_tokens.return_value = (32, True)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {}
    scheduler.connector.get_num_new_matched_tokens.assert_not_called()
    scheduler.kv_cache_manager.get_computed_blocks_for_connector.assert_not_called()
    scheduler.connector.update_state_after_alloc.assert_not_called()


def test_allocation_retry_rechecks_residency(scheduler):
    enqueue(scheduler, hits=16)
    scheduler.kv_cache_manager.allocate_slots.return_value = None
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {}
    scheduler.kv_cache_manager.get_computed_blocks.return_value = (
        scheduler.kv_cache_manager.empty_kv_cache_blocks,
        0,
        0,
    )
    second = scheduler.schedule()
    assert scheduler.kv_cache_manager.allocate_slots.call_count == 1
    assert not scheduler.update_from_output(first, empty_model_output())
    assert scheduler.update_from_output(second, empty_model_output())[2].outputs[0].stop_reason == -1


def test_pending_rejection_waits_for_its_own_batch(scheduler):
    first = scheduler.schedule()
    enqueue(scheduler)
    rejected = scheduler.schedule()
    later = scheduler.schedule()
    assert not scheduler.update_from_output(first, empty_model_output())
    assert "miss" in scheduler.requests
    assert later.num_scheduled_tokens == {}
    assert scheduler.kv_cache_manager.get_computed_blocks.call_count == 1
    assert scheduler.update_from_output(rejected, empty_model_output())[2].outputs[0].stop_reason == -1
    assert not scheduler.update_from_output(later, empty_model_output())


def test_aborted_request_does_not_reject_reused_id(scheduler):
    req = enqueue(scheduler)
    output = scheduler.schedule()
    scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    replacement = enqueue(scheduler, req.request_id, marked=False)
    results = scheduler.update_from_output(output, empty_model_output())
    assert all(not result.outputs for result in results.values())
    assert req.status == RequestStatus.FINISHED_ABORTED
    assert scheduler.requests[req.request_id] is replacement
    assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 32}


def test_inflight_preempted_output_is_delivered_before_cache_loss(scheduler):
    req = enqueue(scheduler, hits=16)
    first = scheduler.schedule()
    scheduler.running.remove(req)
    scheduler._preempt_request(req, time.monotonic())
    scheduler.kv_cache_manager.get_computed_blocks.return_value = (
        scheduler.kv_cache_manager.empty_kv_cache_blocks,
        0,
        0,
    )
    waiting = scheduler.schedule()
    assert not scheduler._pending_decoder_cache_rejections
    model_output = empty_model_output()
    model_output.sampled_token_ids = [[42]]
    model_output.req_ids = ["miss"]
    result = scheduler.update_from_output(first, model_output)
    assert result[2].outputs[0].new_token_ids == [42]
    assert req.num_stale_output_tokens == req.num_output_placeholders == 0
    assert not scheduler.update_from_output(waiting, empty_model_output())
    rejected = scheduler.schedule()
    result = scheduler.update_from_output(rejected, empty_model_output())
    assert result[2].outputs[0].stop_reason == -2
    assert result[2].outputs[0].new_token_ids == []


def test_mixed_batch_delivers_normal_output_and_rejection(scheduler):
    enqueue(scheduler)
    normal = enqueue(scheduler, "normal", hits=16)
    empty = scheduler.kv_cache_manager.empty_kv_cache_blocks
    scheduler.kv_cache_manager.get_computed_blocks.side_effect = [(empty, 0, 0), (empty, 16, 0)]
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"normal": 16}
    model_output = empty_model_output()
    model_output.sampled_token_ids = [[42]]
    model_output.req_ids = ["normal"]
    result = scheduler.update_from_output(output, model_output)
    assert [(item.request_id, item.new_token_ids) for item in result[2].outputs] == [("normal", [42]), ("miss", [])]
    assert scheduler.running == [normal]
    assert set(scheduler.requests) == {"normal"}
    if isinstance(scheduler, AsyncScheduler):
        assert normal.num_output_placeholders == 0
        scheduler.kv_cache_manager.cache_blocks.assert_called_once_with(normal, 32)


@pytest.fixture(
    params=[
        append_sched_mod.DecoderAppendPrefillRecomputeScheduler,
        append_sched_mod.AsyncDecoderAppendPrefillRecomputeScheduler,
    ]
)
def combined(scheduler_dependencies, request):
    return make_scheduler(request.param)


def recovery_connector(*, pending=False, available=True):
    return Mock(
        has_preempted_request=Mock(return_value=available),
        get_num_new_matched_tokens=Mock(return_value=(None, False) if pending else (16, True)),
        requires_kv_delivery=False,
        request_finished=Mock(return_value=(False, None)),
        take_events=Mock(return_value=[]),
    )


@pytest.mark.parametrize("pending", [False, True])
def test_recompute_restores_same_request_without_local_hit(combined, pending):
    req = enqueue(combined, output_tokens=1)
    combined.connector = recovery_connector(pending=pending)
    result = combined.schedule()
    assert not result.num_scheduled_tokens
    assert not combined._pending_decoder_cache_rejections
    combined.connector.get_num_new_matched_tokens.assert_called_once_with(req, 0)
    if pending:
        combined.kv_cache_manager.allocate_slots.assert_not_called()
    else:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert combined.kv_cache_manager.allocate_slots.call_args.kwargs["delay_cache_blocks"]
        assert req.num_computed_tokens == 16


def test_recompute_does_not_treat_preemption_count_as_recovery_state(combined):
    enqueue(combined, output_tokens=1)
    combined.connector = recovery_connector(available=False)
    batch = combined.schedule()
    combined.connector.get_num_new_matched_tokens.assert_not_called()
    result = combined.update_from_output(batch, empty_model_output())
    assert result[2].outputs[0].stop_reason == -2
    assert result[2].outputs[0].new_token_ids == []


@pytest.mark.parametrize("outputs", [0, 1])
def test_failed_restore_terminates_without_scheduling_local_recompute(combined, outputs):
    req = enqueue(combined, output_tokens=outputs)
    req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req.num_preemptions = 1
    combined.waiting.remove_request(req)
    combined.kv_holding_waiting.add_request(req)
    combined.deferred_waiting.add(req)
    combined.connector = recovery_connector(available=False)
    combined.failed_recving_kv_req_ids = {req.request_id}
    combined.finished_recving_kv_req_ids = {req.request_id}
    combined.needs_kv_cache_zeroing = False
    batch = combined.schedule()
    assert not batch.num_scheduled_tokens
    result = combined.update_from_output(batch, empty_model_output())
    assert result[2].outputs[0].stop_reason == (-2 if outputs else -1)
    combined.kv_cache_manager.allocate_slots.assert_not_called()
    assert not combined.waiting and not combined.kv_holding_waiting and not combined.deferred_waiting


@pytest.mark.parametrize("decode_first", [False, True])
def test_combined_mixed_batch_preserves_recompute_padding_in_either_order(combined, decode_first):
    combined.num_spec_tokens = 2
    combined._spec_token_placeholders = [-1, -1]
    names = ["decode", "append"] if decode_first else ["append", "decode"]
    for name in names:
        req = enqueue(combined, name, hits=16)
        if name == "decode":
            req.num_tokens = req.num_prompt_tokens = 17
    batch = combined.schedule()
    assert batch.num_scheduled_tokens == {"decode": 3, "append": 16}
    assert batch.scheduled_spec_decode_tokens == {"decode": [-1, -1]}
    allocations = {
        call.args[0].request_id: call.args[1] for call in combined.kv_cache_manager.allocate_slots.call_args_list
    }
    assert allocations == {"decode": 3, "append": 16}


@pytest.fixture
def platform_runtime(monkeypatch):
    monkeypatch.setattr(platform, "logger", Mock())
    monkeypatch.setattr(platform, "refresh_block_size", Mock())
    monkeypatch.setattr(platform, "_downgrade_swa_bounded_replay", Mock())
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    monkeypatch.setattr(
        recompute_sched_mod.RecomputeSchedulerConfig,
        "initialize_from_config",
        classmethod(lambda cls, config: SimpleNamespace(**vars(config.scheduler_config))),
    )
    return platform


def make_platform_config(*, async_enabled=False, role="kv_consumer", recompute=False):
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_prefix_caching=True, cache_dtype="auto"),
        kv_transfer_config=SimpleNamespace(kv_role=role, kv_connector="TestConnector", has_connector=lambda _: False),
        scheduler_config=SimpleNamespace(scheduler_cls=None, async_scheduling=async_enabled, policy="fcfs"),
        parallel_config=SimpleNamespace(data_parallel_size=1, nnodes_within_dp=1, worker_cls="test.Worker"),
    )
    policies = SimpleNamespace(
        recompute_scheduler_enable=recompute,
        decoder_append_prefill_enable=True,
        **{
            key: SimpleNamespace(enabled=False)
            for key in (
                "dyntra_lb_config",
                "short_request_first_config",
                "batch_job_sched_config",
            )
        },
    )
    return config, SimpleNamespace(
        scheduler_config=policies,
        finegrained_tp_config=SimpleNamespace(requires_graph=lambda config: False),
    )


@pytest.mark.parametrize("evict_before_b", [False, True])
def test_restored_a_finishes_and_b_reuses_new_npu_blocks(combined, evict_before_b, monkeypatch):
    """Exercise real offload metadata, hash registration and eviction; no device I/O."""
    pool = BlockPool(6, enable_caching=True, hash_block_size=16)
    cpu_pool = BlockPool(6, enable_caching=True, hash_block_size=16)
    req = enqueue(combined, "A", hits=16)
    req.block_hashes = [b"prefix-0", b"prefix-1"]
    req.num_tokens = req.num_prompt_tokens = 33
    old = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, old, 0, 2, 16, 0)
    manager = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    kv_manager = KVCacheManager.__new__(KVCacheManager)
    kv_manager.block_pool = pool
    manager.bind_kv_cache_manager(kv_manager)
    spec = kv_cache_interface.AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    group = kv_cache_interface.KVCacheGroup.from_layers({"layer.0": FullAttentionManager.layer_config(spec)})
    manager.__dict__.update(
        cpu_block_pool=cpu_pool,
        enable_offload_prefix_caching=True,
        cpu_kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        _group_is_mamba=[False],
        _group_is_sliding_window=[False],
        _group_has_mamba_conv=[False],
        dcp_world_size=1,
        num_spec_tokens=0,
        _preempted_req_states={},
        _pending_hash_blocks={},
        _preempt_store_event_to_blocks={},
        _preempt_store_event_to_reqs={},
        _preempt_load_event_to_reqs={},
    )
    tables = {"A": old}
    combined.kv_cache_manager.free.side_effect = lambda request: pool.free_blocks(tables.pop(request.request_id, []))
    combined.kv_cache_manager.get_block_ids.side_effect = lambda request_id: ([b.block_id for b in tables[request_id]],)
    combined.waiting.pop_request()
    req.status = RequestStatus.RUNNING
    req.num_computed_tokens = 32
    combined.connector = recovery_connector()
    combined.connector.update_state_before_preempt.side_effect = manager.update_state_before_preempt
    combined.connector.has_preempted_request.side_effect = manager.has_preempted_request
    combined.connector.get_num_new_matched_tokens.side_effect = manager.get_num_new_matched_tokens
    assert combined._preempt_or_recompute(req, 1.0)
    state = manager._preempted_req_states["A"]
    cpu_block = cpu_pool.blocks[state.cpu_block_ids[0][0]]
    assert cpu_block.block_hash_num_tokens == old[0].block_hash_num_tokens
    assert cpu_pool.get_cached_block(req.block_hashes[0], [0]) is None
    # Complete the simulated D2H event before allowing the source to be reused.
    manager._preempt_store_event_to_blocks[0] = state.store_transfer_meta
    manager._preempt_store_event_to_reqs[0] = ["A"]
    manager._process_preempt_store_event(0)
    assert state.ready
    assert cpu_pool.get_cached_block(req.block_hashes[0], [0]) == [cpu_block]
    unrelated = pool.get_new_blocks(pool.get_num_free_blocks())
    assert pool.get_cached_block(req.block_hashes[0], [0]) is None
    # Release different blocks for restore, retaining A's old IDs elsewhere.
    reusable = [block for block in unrelated if block not in old][:2]
    pool.free_blocks(reusable)
    restored = pool.get_new_blocks(2)
    assert not {b.block_id for b in old} & {b.block_id for b in restored}
    tables["A"] = restored
    assert manager.get_num_new_matched_tokens(req, 0) == (32, True)
    manager.update_state_after_alloc(req, SimpleNamespace(get_block_ids=lambda: ([b.block_id for b in restored],)), 32)
    assert all(block.ref_cnt == 2 for block in restored)  # Request + H2D hold.
    state.load_event = 1
    manager._preempt_load_event_to_reqs[1] = ["A"]
    manager._cleanup_preempt_load_request("A")
    assert all(block.ref_cnt == 1 for block in restored)
    assert not manager.has_preempted_request("A")
    # Real Scheduler restore path must register the newly allocated NPU blocks.
    combined.kv_cache_manager.cache_blocks.side_effect = lambda request, tokens: pool.cache_full_blocks(
        request, tables[request.request_id], 0, tokens // 16, 16, 0
    )
    req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req.num_computed_tokens = 32
    combined.finished_recving_kv_req_ids = {"A"}
    combined.failed_recving_kv_req_ids = set()
    combined.rejected_requests = []
    combined._update_waiting_for_remote_kv(req)
    assert pool.get_cached_block(req.block_hashes[0], [0]) == [restored[0]]
    # Terminal decode output follows the real Scheduler completion path.
    combined.waiting.pop_request()
    req.status = RequestStatus.RUNNING
    req.resumable = False
    req.spec_decode_metrics = None
    req.num_in_flight_tokens = 1
    req.num_output_placeholders = int(isinstance(combined, AsyncScheduler))
    combined.running = [req]
    # The restored prefix is already registered; subsequent cache calls need
    # only track full blocks beyond it (none in this one-token completion).
    combined.kv_cache_manager.cache_blocks.side_effect = None

    def stop(request, max_model_len):
        request.status = RequestStatus.FINISHED_STOPPED
        return True

    monkeypatch.setattr(sched_base_mod, "check_stop", stop)
    output = empty_model_output()
    output.sampled_token_ids = [[42]]
    output.req_ids = ["A"]
    combined.update_from_output(
        Output(
            num_scheduled_tokens={"A": 1},
            total_num_scheduled_tokens=1,
            recomputed_reqs=None,
            scheduled_spec_decode_tokens={},
        ),
        output,
    )
    assert "A" not in combined.requests
    assert all(block.ref_cnt == 0 for block in restored)
    if evict_before_b:
        pool.get_new_blocks(pool.get_num_free_blocks())
    # B's actual APC lookup traverses real hashes and the real block pool.
    if hasattr(kv_cache_interface, "ManagerConfig"):
        lookup_args = (
            spec.block_size,
            kv_cache_interface.ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        )
    else:
        lookup_args = (spec, False)
    blocks, hits = FullAttentionManager.find_longest_cache_hit(req.block_hashes, 32, [0], pool, *lookup_args, 16)
    assert hits == (0 if evict_before_b else 32)
    b = enqueue(combined, "B", hits=hits)
    combined.kv_cache_manager.get_computed_blocks.return_value = (SimpleNamespace(blocks=blocks), hits, 0)
    b.num_tokens = b.num_prompt_tokens = 48
    result = combined.schedule()
    assert result.num_scheduled_tokens == ({} if evict_before_b else {"B": 16})
    assert bool(combined._pending_decoder_cache_rejections) == evict_before_b
    if evict_before_b:
        combined.connector.get_num_new_matched_tokens.assert_not_called()
    else:
        combined.connector.get_num_new_matched_tokens.assert_called_once_with(b, 32)


@pytest.mark.parametrize("async_enabled", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_append_prefill_selects_decoder_scheduler(platform_runtime, async_enabled, recompute):
    config, ascend_config = make_platform_config(async_enabled=async_enabled, recompute=recompute)
    platform_runtime._configure_scheduler(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    name = "DecoderAppendPrefillRecomputeScheduler" if recompute else "DecoderAppendPrefillScheduler"
    if async_enabled:
        name = f"Async{name}"
    assert config.scheduler_config.scheduler_cls == f"vllm_ascend.core.decoder_append_prefill_scheduler.{name}"


def test_append_prefill_rejects_prefiller(platform_runtime):
    config, ascend_config = make_platform_config(role="kv_producer")
    with pytest.raises(ValueError, match="Decoder append-prefill is only supported on PD-disaggregated D nodes"):
        platform_runtime._configure_scheduler(config, ascend_config)


@pytest.mark.parametrize(
    "alignment, prompt_len, aux_limit, expected_bound",
    [(1, 32, 0, 0), (16, 17, None, 15), (16, 32, 0, 0), (16, 32, 16, 15)],
)
def test_local_admission_obeys_prefix_limits(scheduler, alignment, prompt_len, aux_limit, expected_bound):
    if alignment > 1:
        if not hasattr(scheduler, "prefill_chunk_alignment"):
            pytest.skip("This vLLM version does not align prefill chunks")
        scheduler.prefill_chunk_alignment = alignment
    req = enqueue(scheduler, hits=16)
    req.num_tokens = req.num_prompt_tokens = prompt_len
    manager = scheduler.kv_cache_manager
    if aux_limit is not None:
        scheduler.aux_output_connector = Mock(max_cache_hit=Mock(return_value=aux_limit))

    def computed_blocks(request, bound=None):
        # One cached block is usable only when the whole block fits.
        usable_tokens = 16 if bound is None or bound >= 16 else 0
        return manager.empty_kv_cache_blocks, usable_tokens, 0

    manager.get_computed_blocks.side_effect = computed_blocks
    output = scheduler.schedule()
    manager.get_computed_blocks.assert_called_once_with(req, expected_bound)
    assert not output.num_scheduled_tokens
    manager.allocate_slots.assert_not_called()
    assert scheduler.update_from_output(output, empty_model_output())[2].outputs[0].stop_reason == -1


def test_recompute_builds_auxiliary_metadata_for_local_hit(combined):
    req = enqueue(combined, "hit", hits=16)
    req.sampling_params.routed_experts_prompt_start = 0
    req.block_hashes = [b"a", b"b", b"c", b"d"]
    manager = combined.kv_cache_manager
    if vllm_version_is("0.36.0"):
        manager.block_pool.hash_block_size = 8
        manager.block_pool.get_cached_block.side_effect = [[object()], None]
        manager.coordinator.full_attention_group_id = 0
        manager.coordinator.single_type_managers = [SimpleNamespace(block_size=16, block_pool=manager.block_pool)]
    else:
        manager.hash_block_size = 8
        manager.has_cached_block.side_effect = [True, False]
    connector_cls = getattr(
        aux_connector, "InlineAuxOutputSchedulerConnector", aux_connector.AuxOutputSchedulerConnector
    )
    combined.aux_output_connector = connector_cls(manager, num_objects=4)

    # Schedule through token 24. Building metadata after advancing the request
    # would also publish the fourth hash, for tokens this step hasn't computed.
    combined.max_num_scheduled_tokens = 8
    output = combined.schedule()
    assert output.num_scheduled_tokens == {req.request_id: 8}
    metadata = output.aux_output_connector_metadata
    assert metadata is not None
    assert metadata.requests == {req.request_id: 0}
    assert list(metadata.block_hashes[req.request_id]) == req.block_hashes[:3]
