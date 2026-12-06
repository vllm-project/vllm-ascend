# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow tests executing scheduler modules with fake cache/worker I/O.

Imports the real scheduler, platform, and offload modules so coverage tools
instrument the executed paths while mocking hardware and model construction.
These tests do not establish NPU or API support.
"""

import ast
import hashlib
import importlib
import json
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock

import pytest
import torch
import vllm.v1.core.sched.output as sched_output_mod
import vllm.v1.core.sched.scheduler as sched_base_mod
from vllm.config.scheduler import SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request as NativeRequest
from vllm.v1.request import RequestStatus

from vllm_ascend import platform
from vllm_ascend.core import recompute_scheduler as recompute_sched_mod
from vllm_ascend.core import scheduler_output as ascend_sched_output_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import (
    PreemptOffloadScheduler,
)

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/core/decoder_append_prefill_scheduler.py"
COPY_BASELINE_VLLM_REVISION = "c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15"
# Generated independently from Scheduler.schedule in the declared copy baseline.
# Decoder Append-Prefill targets the verified vLLM main revision above.
COPY_BASELINE_SCHEDULE_SHA256 = "4b33217bfdf8ae52504df41940dff136531e2b6002494fc4df16037215294d96"


class Output(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(outputs=[], has_structured_output_requests=False, pending_structured_output_tokens=False)
        self.__dict__.update(kwargs)


class TestRequest(SimpleNamespace):
    __test__ = False
    __hash__: ClassVar[Any] = object.__hash__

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
def runtime(monkeypatch):
    # The release CPU lane lacks the verified main scheduler's output API.
    if not hasattr(sched_output_mod, "IterationDetails"):
        pytest.skip("Scheduler runtime tests require the verified vLLM main API (IterationDetails).")

    append_sched_mod = importlib.import_module("vllm_ascend.core.decoder_append_prefill_scheduler")
    fake_new_request_data = SimpleNamespace(from_request=lambda request, *args, **kwargs: request)
    noop_context = lambda *args: nullcontext()

    monkeypatch.setattr(
        sched_base_mod,
        "KVCacheManager",
        lambda **kwargs: Mock(coordinator=SimpleNamespace(single_type_managers=[])),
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
    monkeypatch.setattr(recompute_sched_mod, "vllm_version_is", lambda version: False)
    monkeypatch.setattr(ascend_sched_output_mod, "vllm_version_is", lambda version: False)
    monkeypatch.setattr(
        recompute_sched_mod,
        "get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=SimpleNamespace(requires_graph=lambda config: False)),
    )

    monkeypatch.setattr(append_sched_mod, "NewRequestData", fake_new_request_data)
    monkeypatch.setattr(append_sched_mod, "record_function_or_nullcontext", noop_context)

    for name in ("skip_reading_external_kv", "get_max_cache_hit_length"):
        member = getattr(NativeRequest, name, None)
        if member is not None:
            monkeypatch.setattr(TestRequest, name, member, raising=False)

    return SimpleNamespace(
        AsyncDecoderAppendPrefillRecomputeScheduler=append_sched_mod.AsyncDecoderAppendPrefillRecomputeScheduler,
        AsyncDecoderAppendPrefillScheduler=append_sched_mod.AsyncDecoderAppendPrefillScheduler,
        AsyncDyntraLBRecomputeScheduler=recompute_sched_mod.AsyncDyntraLBRecomputeScheduler,
        AsyncRecomputeScheduler=recompute_sched_mod.AsyncRecomputeScheduler,
        AsyncScheduler=AsyncScheduler,
        DecoderAppendPrefillRecomputeScheduler=append_sched_mod.DecoderAppendPrefillRecomputeScheduler,
        DecoderAppendPrefillScheduler=append_sched_mod.DecoderAppendPrefillScheduler,
        DyntraLBRecomputeScheduler=recompute_sched_mod.DyntraLBRecomputeScheduler,
        FCFSRequestQueue=FCFSRequestQueue,
        NativeRequest=NativeRequest,
        PauseState=PauseState,
        RecomputeScheduler=recompute_sched_mod.RecomputeScheduler,
        RequestStatus=RequestStatus,
        Scheduler=sched_base_mod.Scheduler,
        SchedulerOutput=sched_output_mod.SchedulerOutput,
        SchedulingPolicy=SchedulingPolicy,
    )


@pytest.fixture(
    params=[
        "DecoderAppendPrefillScheduler",
        "AsyncDecoderAppendPrefillScheduler",
        "DecoderAppendPrefillRecomputeScheduler",
        "AsyncDecoderAppendPrefillRecomputeScheduler",
    ]
)
def scheduler(runtime, request):
    return make_scheduler(runtime, request.param)


@pytest.fixture(params=["DecoderAppendPrefillScheduler", "AsyncDecoderAppendPrefillScheduler"])
def ordinary_scheduler(runtime, request):
    return make_scheduler(runtime, request.param)


def make_scheduler(runtime, class_name):
    cls = getattr(runtime, class_name)
    # Execute the real installed Scheduler constructor. Only its cache/event
    # factories are faked, so release-only missing fields cannot be hidden by
    # populating an object created with __new__.
    config = SimpleNamespace(
        additional_config={},
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            max_num_active_seqs=None,
            max_async_kv_loads_per_step=0,
            max_num_inflight_kv_loads=None,
            max_num_scheduled_tokens=None,
            max_num_batched_tokens=64,
            long_prefill_token_threshold=0,
            long_prefill_token_threshold_adaptive=False,
            enable_chunked_prefill=True,
            policy="fcfs",
            watermark=0.0,
            scheduler_reserve_full_isl=False,
            cache_aware_admission_window=0,
            cache_aware_admission_threshold=0.5,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=128,
            enable_prefix_caching=True,
            enable_mamba_shared_prefix_checkpoint=False,
            mamba_cache_mode="none",
        ),
        model_config=SimpleNamespace(
            uses_mrope=False,
            is_encoder_decoder=False,
            supports_multimodal_inputs=False,
            max_model_len=256,
            runner_type="generate",
            is_diffusion=False,
            return_sampling_mask=False,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            data_parallel_index=0,
        ),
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
        lora_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        num_scheduled_spec_tokens=0,
        num_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        num_prefill_lookahead_tokens=1,
        max_in_flight_tokens=0,
        is_mm_encoder_only=False,
    )
    scheduler = cls(
        vllm_config=config,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[],
            has_mamba_layers=False,
            needs_kv_cache_zeroing=False,
            hisparse_host_num_blocks=None,
        ),
        structured_output_manager=Mock(accept_tokens=Mock(return_value=True)),
        block_size=16,
        include_finished_set=True,
    )
    empty_blocks = SimpleNamespace(get_block_ids=lambda: ([],), blocks=([],))
    scheduler.__dict__.update(
        current_step=0,
        max_num_scheduled_tokens=64,
        _pause_state=runtime.PauseState.UNPAUSED,
        max_num_encoder_input_tokens=0,
        running=[],
        waiting=runtime.FCFSRequestQueue(),
        kv_holding_waiting=runtime.FCFSRequestQueue(),
        deferred_waiting=set(),
        policy=runtime.SchedulingPolicy.FCFS,
        kv_cache_manager=Mock(),
        prefill_capacity_bound=False,
        max_num_active_reqs=16,
        max_num_running_reqs=16,
        num_waiting_for_streaming_input=0,
        lora_config=None,
        connector=None,
        requires_kv_delivery=False,
        connector_prefix_cache_stats=None,
        needs_kv_cache_zeroing=False,
        ec_connector=None,
        aux_output_connector=None,
        prefix_replay_tokens=0,
        prefix_replay_group_ids=(),
        adaptive_long_prefill_threshold=False,
        _kv_fetch_counts={"waiting_to_start": 0, "in_progress": 0, "completed_waiting": 0},
        _kv_fetch_stages={},
        num_lookahead_tokens=0,
        is_encoder_decoder=False,
        need_mamba_block_aligned_split=False,
        scheduler_reserve_full_isl=False,
        num_spec_tokens=0,
        num_sampled_tokens_per_step=1,
        num_prefill_lookahead=1,
        max_model_len=256,
        block_size=16,
        log_stats=False,
        return_sampling_mask=False,
        is_mm_encoder_only=False,
        structured_output_manager=Mock(accept_tokens=Mock(return_value=True)),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[None], hisparse_host_num_blocks=None),
        model_uses_mrope=False,
        reset_preempted_req_ids=set(),
        finished_req_ids=set(),
        finished_req_ids_dict=defaultdict(set),
        encoder_cache_manager=Mock(),
        dynamic_sd_lookup=None,
        defer_block_free=False,
        sched_step_seq=0,
        processed_step_seq=0,
        deferred_frees=deque(),
        _inflight_prefills=set(),
        requests={},
        _pending_decoder_cache_rejections={},
        _decoder_cache_rejection_batches={},
        perf_metrics=None,
        grammar_compile_error_reqs={},
        encoder_cache_mismatch_reqs=set(),
        kv_event_publisher=Mock(),
    )
    manager = scheduler.kv_cache_manager
    manager.get_blocks.return_value = empty_blocks
    manager.get_block_ids.return_value = ([],)
    manager.get_block_ids_for_computed_tokens.return_value = ([],)
    manager.empty_kv_cache_blocks = empty_blocks
    manager.get_computed_blocks.return_value = (empty_blocks, 0, 0)
    manager.allocate_slots.return_value = empty_blocks
    manager.coordinator.get_num_blocks_to_allocate.return_value = 0
    manager.get_num_common_prefix_blocks.return_value = [0]
    manager.take_boundary_state_offloads.return_value = {}
    manager.take_kv_cache_block_copies.return_value = ([], [])
    manager.take_events.return_value = None
    scheduler._make_cached_request_data = Mock(return_value=None)
    scheduler._get_new_block_ids_to_zero = Mock(return_value=None)
    scheduler.make_stats = Mock(return_value=None)
    return scheduler


def enqueue(runtime, scheduler, request_id="miss", *, marked=True, hits=0, output_tokens=0):
    request = TestRequest(
        request_id=request_id,
        sampling_params=SimpleNamespace(
            extra_args={"require_decoder_cache_hit": 1} if marked else {}, num_logprobs=None
        ),
        status=runtime.RequestStatus.PREEMPTED if output_tokens else runtime.RequestStatus.WAITING,
        num_computed_tokens=0,
        num_stale_output_tokens=0,
        num_in_flight_tokens=0,
        num_output_placeholders=0,
        next_decode_eligible_step=0,
        drop_stale_output=False,
        lora_request=None,
        shared_prefix_boundary=0,
        num_tokens=32,
        num_prompt_tokens=32,
        _all_token_ids=[0] * 32,
        prefill_token_ids=[0] * 32,
        prefill_stats=None,
        has_encoder_inputs=False,
        num_output_tokens=output_tokens,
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
    )
    if hasattr(runtime.NativeRequest, "skip_reading_external_kv"):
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
    return SimpleNamespace(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        ec_connector_output=None,
        cudagraph_stats=None,
    )


@pytest.mark.parametrize("hits,replay_tokens", [(0, 0), (16, 16), (16, 32)])
def test_miss_is_not_allocated_and_zero_token_batch_finishes(runtime, scheduler, hits, replay_tokens):
    scheduler.prefix_replay_tokens = replay_tokens
    req = enqueue(runtime, scheduler, hits=hits)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {}
    assert output.total_num_scheduled_tokens == 0
    scheduler.kv_cache_manager.allocate_slots.assert_not_called()
    results = scheduler.update_from_output(output, empty_model_output())
    terminal = results[2].outputs[0]
    assert (terminal.request_id, terminal.new_token_ids, terminal.stop_reason) == ("miss", [], "decoder_cache_miss")
    assert terminal.trace_headers == req.trace_headers
    assert terminal.events == ["queued"]
    assert results[2].finished_requests == {"miss"}
    assert not scheduler.requests and not scheduler.waiting and not scheduler.kv_holding_waiting
    assert not scheduler.deferred_waiting
    scheduler.kv_cache_manager.free.assert_called_once_with(req)
    assert not scheduler._pending_decoder_cache_rejections
    assert not scheduler._decoder_cache_rejection_batches


@pytest.mark.parametrize("marked,hits,expected_tokens", [(False, 0, 32), (True, 16, 16)])
def test_normal_or_resident_request_is_scheduled(runtime, scheduler, marked, hits, expected_tokens):
    req = enqueue(runtime, scheduler, marked=marked, hits=hits)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"miss": expected_tokens}
    assert scheduler.kv_cache_manager.allocate_slots.call_args.kwargs["num_new_computed_tokens"] == hits
    assert not scheduler._pending_decoder_cache_rejections
    assert req.num_in_flight_tokens == expected_tokens
    expected_placeholders = int(isinstance(scheduler, runtime.AsyncScheduler))
    assert req.num_output_placeholders == expected_placeholders


def test_connector_cannot_rescue_a_local_miss(runtime, scheduler):
    enqueue(runtime, scheduler)
    scheduler.connector = Mock(supports_divergent_local_hybrid_hits=True)
    scheduler.connector.get_num_new_matched_tokens.return_value = (32, True)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {}
    scheduler.connector.get_num_new_matched_tokens.assert_not_called()
    scheduler.kv_cache_manager.get_computed_blocks_for_connector.assert_not_called()
    scheduler.connector.update_state_after_alloc.assert_not_called()


def test_marked_hit_preserves_connector_matching_contract(runtime, scheduler):
    req = enqueue(runtime, scheduler, hits=16)
    scheduler.connector = Mock(supports_divergent_local_hybrid_hits=True)
    # Mooncake returns no external match without remote-prefill parameters.
    scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)
    scheduler.connector_prefix_cache_stats = None
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"miss": 16}
    scheduler.connector.get_num_new_matched_tokens.assert_called_once_with(req, 16)
    scheduler.connector.update_state_after_alloc.assert_called_once()


def test_allocation_retry_rechecks_residency(runtime, scheduler):
    enqueue(runtime, scheduler, hits=16)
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
    assert scheduler.update_from_output(second, empty_model_output())[2].outputs[0].stop_reason == "decoder_cache_miss"


def test_pending_rejection_waits_for_its_own_batch(runtime, scheduler):
    first = scheduler.schedule()
    enqueue(runtime, scheduler)
    rejected = scheduler.schedule()
    later = scheduler.schedule()
    assert not scheduler.update_from_output(first, empty_model_output())
    assert "miss" in scheduler.requests
    assert later.num_scheduled_tokens == {}
    assert scheduler.kv_cache_manager.get_computed_blocks.call_count == 1
    assert (
        scheduler.update_from_output(rejected, empty_model_output())[2].outputs[0].stop_reason == "decoder_cache_miss"
    )
    assert not scheduler.update_from_output(later, empty_model_output())


def test_aborted_request_does_not_emit_rejection(runtime, scheduler):
    req = enqueue(runtime, scheduler)
    output = scheduler.schedule()
    scheduler.finish_requests("miss", runtime.RequestStatus.FINISHED_ABORTED)
    results = scheduler.update_from_output(output, empty_model_output())
    assert all(not result.outputs for result in results.values())
    assert req.status == runtime.RequestStatus.FINISHED_ABORTED
    assert not scheduler.requests


def test_deliverable_stale_output_defers_admission(runtime, scheduler):
    req = enqueue(runtime, scheduler)
    req.num_stale_output_tokens = 1
    output = scheduler.schedule()
    scheduler.kv_cache_manager.get_computed_blocks.assert_not_called()
    assert not scheduler.update_from_output(output, empty_model_output())
    req.num_stale_output_tokens = 0
    req.num_output_tokens = 1
    output = scheduler.schedule()
    assert (
        scheduler.update_from_output(output, empty_model_output())[2].outputs[0].stop_reason
        == "decoder_cache_lost_after_output"
    )


def test_cache_miss_is_deferred_while_kv_holding_request_is_admitted(runtime, scheduler):
    miss = enqueue(runtime, scheduler)
    held = enqueue(runtime, scheduler, "held", marked=False)
    scheduler.waiting.remove_request(held)
    held.status = runtime.RequestStatus.PREEMPTED
    held.num_computed_tokens = 16
    scheduler.kv_holding_waiting.add_request(held)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"held": 16}
    assert scheduler.running == [held]
    assert list(scheduler.waiting) == [miss]
    assert not scheduler.kv_holding_waiting
    assert scheduler.deferred_waiting == {miss}
    assert scheduler._pending_decoder_cache_rejections == {miss.request_id: miss}
    assert scheduler._decoder_cache_rejection_batches[id(output)] == [miss]
    model_output = empty_model_output()
    model_output.req_ids = ["held"]
    result = scheduler.update_from_output(output, model_output)
    assert [item.request_id for item in result[2].outputs] == ["miss"]
    assert not scheduler.waiting and not scheduler.kv_holding_waiting and not scheduler.deferred_waiting


def canonical_ast(node):
    if isinstance(node, ast.AST):
        # Python 3.12 added empty type_params fields to FunctionDef.
        return [
            type(node).__name__,
            [(name, canonical_ast(value)) for name, value in ast.iter_fields(node) if name != "type_params" or value],
        ]
    if isinstance(node, list):
        return [canonical_ast(value) for value in node]
    return node


def test_only_documented_admission_deltas_change_schedule():
    """Check the feature's declared copy baseline, independent of the lane."""
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DecoderAppendPrefillScheduler")
    schedule = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "schedule")

    class StripAdmission(ast.NodeTransformer):
        def visit_AnnAssign(self, node):
            if ast.unparse(node.target) == "self.rejected_requests":
                return None
            return self.generic_visit(node)

        def visit_If(self, node):
            condition = ast.unparse(node.test)
            if "_is_pending_decoder_cache_rejection" in condition or "_should_reject_decoder_cache_miss" in condition:
                return None
            return self.generic_visit(node)

        def visit_Expr(self, node):
            call = node.value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "_record_decoder_cache_rejections"
            ):
                return None
            return self.generic_visit(node)

    actual = StripAdmission().visit(schedule)
    docstring = ast.get_docstring(tree)
    assert docstring is not None and COPY_BASELINE_VLLM_REVISION in docstring
    encoded = json.dumps(canonical_ast(actual), separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == COPY_BASELINE_SCHEDULE_SHA256


def test_inflight_preempted_output_is_delivered_before_cache_loss(runtime, scheduler):
    req = enqueue(runtime, scheduler, hits=16)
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
    assert result[2].outputs[0].stop_reason == "decoder_cache_lost_after_output"
    assert result[2].outputs[0].new_token_ids == []


def test_mixed_batch_delivers_normal_output_and_rejection(runtime, scheduler):
    enqueue(runtime, scheduler)
    normal = enqueue(runtime, scheduler, "normal", marked=False)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"normal": 32}
    model_output = empty_model_output()
    model_output.sampled_token_ids = [[42]]
    model_output.req_ids = ["normal"]
    result = scheduler.update_from_output(output, model_output)
    assert [(item.request_id, item.new_token_ids) for item in result[2].outputs] == [("normal", [42]), ("miss", [])]
    assert scheduler.running == [normal]
    assert set(scheduler.requests) == {"normal"}
    if isinstance(scheduler, runtime.AsyncScheduler):
        assert normal.num_output_placeholders == 0
        scheduler.kv_cache_manager.cache_blocks.assert_called_once_with(normal, 32)


@pytest.fixture(params=["DecoderAppendPrefillRecomputeScheduler", "AsyncDecoderAppendPrefillRecomputeScheduler"])
def combined(runtime, request):
    return make_scheduler(runtime, request.param)


def recovery_connector(*, pending=False, available=True):
    return Mock(
        has_preempted_request=Mock(return_value=available),
        get_num_new_matched_tokens=Mock(return_value=(None, False) if pending else (16, True)),
        requires_kv_delivery=False,
        request_finished=Mock(return_value=(False, None)),
        take_events=Mock(return_value=None),
    )


@pytest.mark.parametrize("pending", [False, True])
def test_recompute_restores_same_request_without_local_hit(runtime, combined, pending):
    req = enqueue(runtime, combined, output_tokens=1)
    combined.connector = recovery_connector(pending=pending)
    result = combined.schedule()
    assert not result.num_scheduled_tokens
    assert not combined._pending_decoder_cache_rejections
    combined.connector.get_num_new_matched_tokens.assert_called_once_with(req, 0)
    if pending:
        combined.kv_cache_manager.allocate_slots.assert_not_called()
    else:
        assert req.status == runtime.RequestStatus.WAITING_FOR_REMOTE_KVS
        assert combined.kv_cache_manager.allocate_slots.call_args.kwargs["delay_cache_blocks"]
        assert req.num_computed_tokens == 16


def test_recompute_does_not_treat_preemption_count_as_recovery_state(runtime, combined):
    enqueue(runtime, combined, output_tokens=1)
    combined.connector = recovery_connector(available=False)
    batch = combined.schedule()
    combined.connector.get_num_new_matched_tokens.assert_not_called()
    result = combined.update_from_output(batch, empty_model_output())
    assert result[2].outputs[0].stop_reason == "decoder_cache_lost_after_output"
    assert result[2].outputs[0].new_token_ids == []


@pytest.mark.parametrize("offload", ["saved", "full", "exception"])
def test_recompute_preemption_keeps_base_offload_and_failure_protocol(runtime, combined, offload):
    req = enqueue(runtime, combined, hits=16)
    combined.schedule()
    combined.running.remove(req)
    combined.connector = recovery_connector()
    hook = combined.connector.update_state_before_preempt
    hook.return_value = offload == "saved"
    if offload == "exception":
        hook.side_effect = RuntimeError("CPU offload failed")
    combined._recomputed_reqs = []
    combined.rejected_requests = []
    saved = combined._preempt_or_recompute(req, 1.0)
    assert saved == (offload == "saved")
    if saved:
        assert req.status == runtime.RequestStatus.PREEMPTED
        assert not combined.rejected_requests and not combined._recomputed_reqs
        return
    batch = Output(recomputed_reqs=combined._recomputed_reqs, num_scheduled_tokens={}, total_num_scheduled_tokens=0)
    # The legacy base scheduler still reports return-to-P on offload failure.
    # The proxy rejects this signal for Decoder-local requests without replay.
    assert not combined.rejected_requests
    result = combined.update_from_output(batch, empty_model_output())
    assert [out.stop_reason for out in result[2].outputs] == ["recomputed"]
    assert req.request_id not in combined.requests


@pytest.mark.parametrize("outputs", [0, 1])
def test_failed_restore_terminates_without_scheduling_local_recompute(runtime, combined, outputs):
    req = enqueue(runtime, combined, output_tokens=outputs)
    req.status = runtime.RequestStatus.WAITING_FOR_REMOTE_KVS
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
    assert result[2].outputs[0].stop_reason == ("decoder_cache_lost_after_output" if outputs else "decoder_cache_miss")
    combined.kv_cache_manager.allocate_slots.assert_not_called()
    assert not combined.waiting and not combined.kv_holding_waiting and not combined.deferred_waiting


@pytest.mark.parametrize("decode_first", [False, True])
def test_combined_mixed_batch_preserves_recompute_padding_in_either_order(runtime, combined, decode_first):
    combined.num_spec_tokens = 2
    combined._spec_token_placeholders = [-1, -1]
    names = ["decode", "append"] if decode_first else ["append", "decode"]
    for name in names:
        req = enqueue(runtime, combined, name, hits=16)
        if name == "decode":
            req.num_tokens = req.num_prompt_tokens = 17
    batch = combined.schedule()
    assert batch.num_scheduled_tokens == {"decode": 3, "append": 16}
    assert batch.scheduled_spec_decode_tokens == {"decode": [-1, -1]}
    allocations = {
        call.args[0].request_id: call.args[1] for call in combined.kv_cache_manager.allocate_slots.call_args_list
    }
    assert allocations == {"decode": 3, "append": 16}


def test_plain_recompute_still_pads_first_decode(runtime):
    scheduler = make_scheduler(runtime, "RecomputeScheduler")
    scheduler.num_spec_tokens = 2
    req = enqueue(runtime, scheduler, marked=False, hits=16)
    req.num_tokens = req.num_prompt_tokens = 17
    assert scheduler.schedule().num_scheduled_tokens == {req.request_id: 3}


@pytest.fixture
def platform_runtime(monkeypatch):
    monkeypatch.setattr(platform, "logger", Mock())
    monkeypatch.setattr(platform, "_validate_kv_load_failure_policy", lambda config: None)
    monkeypatch.setattr(platform, "refresh_block_size", Mock())
    monkeypatch.setattr(platform, "_downgrade_swa_bounded_replay", Mock())
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    monkeypatch.setattr(
        recompute_sched_mod.RecomputeSchedulerConfig,
        "initialize_from_config",
        classmethod(lambda cls, config: SimpleNamespace(**vars(config.scheduler_config))),
    )
    return platform


def make_platform_config(
    *, async_enabled=False, role="kv_consumer", selected=None, recompute=False, dyntra=False, append_prefill=False
):
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None
        if role is None
        else SimpleNamespace(kv_role=role, kv_connector="TestConnector", has_connector=lambda _: False),
        scheduler_config=SimpleNamespace(scheduler_cls=selected, async_scheduling=async_enabled, policy="fcfs"),
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if dyntra else 1, nnodes_within_dp=1, worker_cls="test.Worker"
        ),
    )
    policies = SimpleNamespace(
        enable_balance_scheduling=False,
        recompute_scheduler_enable=recompute,
        decoder_append_prefill_enable=append_prefill,
        **{
            key: SimpleNamespace(enabled=False)
            for key in (
                "dyntra_lb_config",
                "short_request_first_config",
                "batch_job_sched_config",
            )
        },
    )
    policies.dyntra_lb_config.enabled = dyntra
    return config, SimpleNamespace(
        scheduler_config=policies,
        finegrained_tp_config=SimpleNamespace(requires_graph=lambda config: False),
    )


@pytest.mark.parametrize(
    ("async_enabled", "as_type", "combined_selected"),
    [(False, False, False), (False, True, True), (True, False, True), (True, True, False)],
)
def test_platform_combines_explicit_append_scheduler(platform_runtime, async_enabled, as_type, combined_selected):
    name = "DecoderAppendPrefillRecomputeScheduler" if combined_selected else "DecoderAppendPrefillScheduler"
    if async_enabled:
        name = f"Async{name}"
    module = "vllm_ascend.core.decoder_append_prefill_scheduler"
    selected = type(name, (), {"__module__": module}) if as_type else f"{module}.{name}"
    config, ascend_config = make_platform_config(async_enabled=async_enabled, selected=selected, recompute=True)
    platform_runtime._check_ascend_config(config, ascend_config)
    assert config.scheduler_config.scheduler_cls.endswith(
        ".AsyncDecoderAppendPrefillRecomputeScheduler" if async_enabled else ".DecoderAppendPrefillRecomputeScheduler"
    )


@pytest.mark.parametrize(
    ("name", "async_enabled", "recompute", "reason"),
    [
        ("DecoderAppendPrefillRecomputeScheduler", False, False, "requires recompute_scheduler_enable"),
        ("DecoderAppendPrefillScheduler", True, True, "matching async_scheduling"),
    ],
)
def test_platform_rejects_invalid_explicit_append_scheduler(platform_runtime, name, async_enabled, recompute, reason):
    selected = f"vllm_ascend.core.decoder_append_prefill_scheduler.{name}"
    config, ascend_config = make_platform_config(async_enabled=async_enabled, selected=selected, recompute=recompute)
    with pytest.raises(ValueError, match=reason):
        platform_runtime._check_ascend_config(config, ascend_config)


@pytest.mark.parametrize("composite", [False, True])
def test_combined_scheduler_reports_actual_recovery_state(combined, cache_runtime, composite):
    manager = cache_runtime.PreemptOffloadScheduler.__new__(cache_runtime.PreemptOffloadScheduler)
    manager._preempted_req_states = {"A": SimpleNamespace(ready=False)}
    provider = SimpleNamespace(has_preempted_request=Mock(wraps=manager.has_preempted_request))
    connector: Any = provider
    if composite:
        connector = MultiConnector.__new__(MultiConnector)
        connector._connectors = [object(), provider]  # type: ignore[list-item]
    combined.connector = connector

    request = SimpleNamespace(request_id="A", num_preemptions=1)
    # Recovery state may exist while its D2H store is still pending.
    assert combined._is_restoring_decoder_request(request)
    request.request_id = "B"
    assert not combined._is_restoring_decoder_request(request)

    request.request_id = "A"
    request.num_preemptions = 0
    provider.has_preempted_request.reset_mock()
    assert not combined._is_restoring_decoder_request(request)
    provider.has_preempted_request.assert_not_called()

    request.num_preemptions = 1
    manager._preempted_req_states.clear()
    assert not combined._is_restoring_decoder_request(request)
    combined.connector = object()
    assert not combined._is_restoring_decoder_request(request)


@pytest.fixture
def cache_runtime():
    """Provide real CPU block-pool and preempt-offload classes."""
    return SimpleNamespace(
        BlockPool=BlockPool,
        FullAttentionManager=FullAttentionManager,
        FullAttentionSpec=FullAttentionSpec,
        PreemptOffloadScheduler=PreemptOffloadScheduler,
    )


@pytest.mark.parametrize("evict_before_b", [False, True])
def test_restored_a_finishes_and_b_reuses_new_npu_blocks(runtime, combined, cache_runtime, evict_before_b):
    """Exercise real offload metadata, hash registration and eviction; no device I/O."""
    cr = cache_runtime
    pool = cr.BlockPool(6, enable_caching=True, hash_block_size=16)
    cpu_pool = cr.BlockPool(6, enable_caching=True, hash_block_size=16)
    req = enqueue(runtime, combined, "A", hits=16)
    req.block_hashes = [b"prefix-0", b"prefix-1"]
    req.num_tokens = req.num_prompt_tokens = 33
    old = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, old, 0, 2, 16, 0)
    manager = cr.PreemptOffloadScheduler.__new__(cr.PreemptOffloadScheduler)
    spec = cr.FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    manager.__dict__.update(
        _gpu_block_pool=pool,
        cpu_block_pool=cpu_pool,
        enable_offload_prefix_caching=True,
        cpu_kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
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
    req.status = runtime.RequestStatus.RUNNING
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
    req.status = runtime.RequestStatus.WAITING_FOR_REMOTE_KVS
    req.num_computed_tokens = 32
    combined.finished_recving_kv_req_ids = {"A"}
    combined.failed_recving_kv_req_ids = set()
    combined.rejected_requests = []
    combined._update_waiting_for_remote_kv(req)
    assert pool.get_cached_block(req.block_hashes[0], [0]) == [restored[0]]
    # Terminal decode output follows the real Scheduler completion path.
    combined.waiting.pop_request()
    req.status = runtime.RequestStatus.RUNNING
    req.resumable = False
    req.spec_decode_metrics = None
    req.num_in_flight_tokens = 1
    req.num_output_placeholders = int(isinstance(combined, runtime.AsyncScheduler))
    combined.running = [req]
    # The restored prefix is already registered; subsequent cache calls need
    # only track full blocks beyond it (none in this one-token completion).
    combined.kv_cache_manager.cache_blocks.side_effect = None
    old_check_stop = runtime.Scheduler._update_request_with_output.__globals__["check_stop"]

    def stop(request, max_model_len):
        request.status = runtime.RequestStatus.FINISHED_STOPPED
        return True

    runtime.Scheduler._update_request_with_output.__globals__["check_stop"] = stop
    output = empty_model_output()
    output.sampled_token_ids = [[42]]
    output.req_ids = ["A"]
    try:
        combined.update_from_output(
            Output(
                num_scheduled_tokens={"A": 1},
                total_num_scheduled_tokens=1,
                recomputed_reqs=None,
                scheduled_spec_decode_tokens={},
            ),
            output,
        )
    finally:
        runtime.Scheduler._update_request_with_output.__globals__["check_stop"] = old_check_stop
    assert "A" not in combined.requests
    assert all(block.ref_cnt == 0 for block in restored)
    if evict_before_b:
        pool.get_new_blocks(pool.get_num_free_blocks())
    # B's actual APC lookup traverses real hashes and the real block pool.
    blocks, hits = cr.FullAttentionManager.find_longest_cache_hit(req.block_hashes, 32, [0], pool, spec, False, 16)
    assert hits == (0 if evict_before_b else 32)
    b = enqueue(runtime, combined, "B", hits=hits)
    combined.kv_cache_manager.get_computed_blocks.return_value = (SimpleNamespace(blocks=blocks), hits, 0)
    b.num_tokens = b.num_prompt_tokens = 48
    result = combined.schedule()
    assert result.num_scheduled_tokens == ({} if evict_before_b else {"B": 16})
    assert bool(combined._pending_decoder_cache_rejections) == evict_before_b
    if evict_before_b:
        combined.connector.get_num_new_matched_tokens.assert_not_called()
    else:
        combined.connector.get_num_new_matched_tokens.assert_called_once_with(b, 32)


@pytest.fixture
def upstream_scheduler_selector():
    return SchedulerConfig.get_scheduler_cls


@pytest.mark.parametrize("async_enabled,role", [(False, None), (True, "kv_consumer")])
def test_unspecified_scheduler_uses_upstream_default(
    platform_runtime, upstream_scheduler_selector, async_enabled, role
):
    config, ascend_config = make_platform_config(async_enabled=async_enabled, role=role)
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    assert config.scheduler_config.scheduler_cls is None
    assert upstream_scheduler_selector(config.scheduler_config) is (
        AsyncScheduler if async_enabled else sched_base_mod.Scheduler
    )


@pytest.mark.parametrize("async_enabled,role,as_type", [(False, "kv_consumer", False), (True, "kv_producer", True)])
def test_custom_scheduler_without_recompute_is_preserved(platform_runtime, async_enabled, role, as_type):
    selected = type("Scheduler", (), {"__module__": "custom"}) if as_type else "custom.Scheduler"
    config, ascend_config = make_platform_config(async_enabled=async_enabled, role=role, selected=selected)
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    assert config.scheduler_config.scheduler_cls is selected


@pytest.mark.parametrize("async_enabled,as_type", [(False, False), (True, True)])
def test_explicit_append_scheduler_without_recompute_is_preserved(platform_runtime, async_enabled, as_type):
    name = "AsyncDecoderAppendPrefillScheduler" if async_enabled else "DecoderAppendPrefillScheduler"
    module = "vllm_ascend.core.decoder_append_prefill_scheduler"
    selected = type(name, (), {"__module__": module}) if as_type else f"{module}.{name}"
    config, ascend_config = make_platform_config(async_enabled=async_enabled, selected=selected)
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    assert config.scheduler_config.scheduler_cls is selected


@pytest.mark.parametrize(
    "name,selection",
    [
        ("RecomputeScheduler", "default"),
        ("AsyncRecomputeScheduler", "path"),
        ("DyntraLBRecomputeScheduler", "class"),
        ("AsyncDyntraLBRecomputeScheduler", "default"),
    ],
)
def test_existing_recompute_configuration_does_not_enable_admission(platform_runtime, name, selection):
    module = "vllm_ascend.core.recompute_scheduler"
    selected: str | type | None = None
    if selection == "path":
        selected = f"{module}.{name}"
    elif selection == "class":
        selected = type(name, (), {"__module__": module})
    config, ascend_config = make_platform_config(
        async_enabled=name.startswith("Async"), selected=selected, recompute=True, dyntra="DyntraLB" in name
    )
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    assert config.scheduler_config.scheduler_cls == f"{module}.{name}"
    assert not platform_runtime._is_decoder_append_prefill_scheduler(config.scheduler_config.scheduler_cls)


@pytest.mark.parametrize("async_enabled,as_type,dyntra", [(False, False, False), (True, True, True)])
def test_recompute_preserves_baseline_custom_scheduler_override(platform_runtime, async_enabled, as_type, dyntra):
    selected = type("Scheduler", (), {"__module__": "custom"}) if as_type else "custom.Scheduler"
    config, ascend_config = make_platform_config(
        async_enabled=async_enabled, selected=selected, recompute=True, dyntra=dyntra
    )
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    name = "DyntraLBRecomputeScheduler" if dyntra else "RecomputeScheduler"
    if async_enabled:
        name = f"Async{name}"
    assert config.scheduler_config.scheduler_cls == f"vllm_ascend.core.recompute_scheduler.{name}"
    assert not platform_runtime._is_decoder_append_prefill_scheduler(config.scheduler_config.scheduler_cls)


@pytest.mark.parametrize("async_enabled,as_type", [(False, False), (True, True)])
def test_prefill_ignores_recompute_and_preserves_custom_scheduler(platform_runtime, async_enabled, as_type):
    selected = type("Scheduler", (), {"__module__": "custom"}) if as_type else "custom.Scheduler"
    config, ascend_config = make_platform_config(
        async_enabled=async_enabled, role="kv_producer", selected=selected, recompute=True
    )
    platform_runtime._check_ascend_config(config, ascend_config)
    platform_runtime._setup_worker_and_scheduler(config, ascend_config)
    assert config.scheduler_config.scheduler_cls is selected
    assert config.additional_config["scheduler_config"]["recompute_scheduler_enable"] is False


@pytest.mark.parametrize(
    "async_enabled,recompute,selection",
    [
        (False, False, "default"),
        (True, False, "default"),
        (False, True, "default"),
        (True, True, "default"),
        (False, False, "path"),
        (True, True, "class"),
    ],
)
def test_append_prefill_config_selects_scheduler_like_dyntra_lb(platform_runtime, async_enabled, recompute, selection):
    selected: str | type | None = None
    if selection == "path":
        selected = "custom.Scheduler"
    elif selection == "class":
        selected = type("Scheduler", (), {"__module__": "custom"})
    for feature in ("append_prefill", "dyntra"):
        config, ascend_config = make_platform_config(
            async_enabled=async_enabled, selected=selected, recompute=recompute, **{feature: True}
        )
        platform_runtime._check_ascend_config(config, ascend_config)
        platform_runtime._setup_worker_and_scheduler(config, ascend_config)
        if feature == "append_prefill":
            module = "vllm_ascend.core.decoder_append_prefill_scheduler"
            name = "DecoderAppendPrefillRecomputeScheduler" if recompute else "DecoderAppendPrefillScheduler"
        elif recompute:
            module = "vllm_ascend.core.recompute_scheduler"
            name = "DyntraLBRecomputeScheduler"
        else:
            module = "vllm_ascend.core.dyntra_lb_scheduler"
            name = "DyntraLBScheduler"
        if async_enabled:
            name = f"Async{name}"
        assert config.scheduler_config.scheduler_cls == f"{module}.{name}"


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_both"])
@pytest.mark.parametrize("explicit_scheduler", [False, True], ids=["feature_flag", "scheduler_cls"])
def test_append_prefill_config_rejects_non_decoder_nodes(platform_runtime, role, explicit_scheduler):
    selected = None
    if explicit_scheduler:
        selected = "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillScheduler"
    config, ascend_config = make_platform_config(role=role, selected=selected, append_prefill=not explicit_scheduler)
    with pytest.raises(ValueError, match="Decoder append-prefill is only supported on PD-disaggregated D nodes"):
        platform_runtime._check_ascend_config(config, ascend_config)
    assert config.scheduler_config.scheduler_cls == selected


@pytest.mark.parametrize(
    ("policy", "reason", "explicit_scheduler"),
    [
        ("enable_balance_scheduling", "PD-mixed", False),
        ("dyntra_lb_config", "decode-only", False),
        ("short_request_first_config", "PD-disaggregated Decoders", False),
        ("batch_job_sched_config", "long-input, short-output agentic", False),
        ("dyntra_lb_config", "decode-only", True),
    ],
)
def test_append_prefill_config_rejects_conflicting_policy_before_selection(
    platform_runtime, monkeypatch, policy, reason, explicit_scheduler
):
    selector = Mock(wraps=platform_runtime._get_recompute_scheduler_cls)
    monkeypatch.setattr(platform_runtime, "_get_recompute_scheduler_cls", selector)
    selected = None
    if explicit_scheduler:
        selected = "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillScheduler"
    config, ascend_config = make_platform_config(
        recompute=True, selected=selected, append_prefill=not explicit_scheduler
    )
    policies = ascend_config.scheduler_config
    if policy == "enable_balance_scheduling":
        policies.enable_balance_scheduling = True
    else:
        getattr(policies, policy).enabled = True
    with pytest.raises(ValueError, match=reason):
        platform_runtime._check_ascend_config(config, ascend_config)
    assert config.scheduler_config.scheduler_cls == selected
    selector.assert_not_called()


def test_external_kv_skip_uses_the_main_request_api(runtime, ordinary_scheduler):
    scheduler = ordinary_scheduler
    req = enqueue(runtime, scheduler, marked=False)
    assert not hasattr(req, "skip_reading_prefix_cache")
    req.prefix_cache_hit_limit = 0
    scheduler.connector = Mock(supports_divergent_local_hybrid_hits=False)
    scheduler.connector.get_num_new_matched_tokens.return_value = (16, False)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {req.request_id: 32}
    assert scheduler.kv_cache_manager.allocate_slots.call_args.kwargs["num_external_computed_tokens"] == 0


@pytest.mark.parametrize("marked,replay_tokens,expected_tokens", [(False, 0, 16), (True, 0, 16), (True, 8, 24)])
def test_auxiliary_cache_hit_bound_reaches_local_lookup(
    runtime, ordinary_scheduler, marked, replay_tokens, expected_tokens
):
    scheduler = ordinary_scheduler
    scheduler.prefix_replay_tokens = replay_tokens
    req = enqueue(runtime, scheduler, marked=marked, hits=16)
    scheduler.aux_output_connector = Mock(max_cache_hit=Mock(return_value=16))
    output = scheduler.schedule()
    scheduler.kv_cache_manager.get_computed_blocks.assert_called_once_with(req, 16)
    assert output.num_scheduled_tokens == {req.request_id: expected_tokens}


def test_async_kv_load_waits_for_its_fence(runtime, ordinary_scheduler):
    scheduler = ordinary_scheduler
    req = enqueue(runtime, scheduler, marked=False)
    scheduler.connector = Mock(supports_divergent_local_hybrid_hits=False)
    scheduler.connector.get_num_new_matched_tokens.return_value = (16, True)
    scheduler.waiting.remove_request(req)
    scheduler.async_kv_waiting.add_request(req)
    scheduler.defer_async_loads = True
    scheduler.sched_step_seq = 1
    scheduler.processed_step_seq = 0
    output = scheduler.schedule()
    assert not output.num_scheduled_tokens
    assert req.status is runtime.RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.connector.update_state_after_alloc.assert_not_called()
    assert scheduler.deferred_loads[req.request_id] == (1, 16, 32, 16)
    scheduler._drain_deferred_loads()
    scheduler.connector.update_state_after_alloc.assert_not_called()
    scheduler.processed_step_seq = 1
    scheduler._drain_deferred_loads()
    scheduler.connector.update_state_after_alloc.assert_called_once_with(
        req,
        scheduler.kv_cache_manager.get_blocks.return_value,
        16,
    )
    assert not scheduler.deferred_loads


def test_priority_self_preemption_continues_with_higher_priority_request(runtime, scheduler):
    first = enqueue(runtime, scheduler, "first", marked=False)
    second = enqueue(runtime, scheduler, "second", marked=False)
    scheduler.waiting = runtime.FCFSRequestQueue()
    scheduler.running = [first, second]
    scheduler.policy = runtime.SchedulingPolicy.PRIORITY
    for index, req in enumerate(scheduler.running):
        req.status = runtime.RequestStatus.RUNNING
        req.num_computed_tokens = 31
        req.num_tokens_with_spec = 32
        req.is_prefill_chunk = False
        req.priority = 10 if index == 0 else 0
        req.arrival_time = 0
    scheduler.kv_cache_manager.allocate_slots.side_effect = [None, scheduler.kv_cache_manager.empty_kv_cache_blocks]

    def preempt(req, *args, **kwargs):
        req.status = runtime.RequestStatus.PREEMPTED
        return True

    if isinstance(scheduler, runtime.RecomputeScheduler):
        scheduler._preempt_or_recompute = Mock(side_effect=preempt)
    else:
        scheduler._preempt_request = Mock(side_effect=preempt)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"second": 1}
    assert first not in scheduler.running
    assert second in scheduler.running


@pytest.mark.parametrize(
    "class_name",
    [
        "RecomputeScheduler",
        "AsyncRecomputeScheduler",
        "DyntraLBRecomputeScheduler",
        "AsyncDyntraLBRecomputeScheduler",
    ],
)
def test_existing_recompute_variants_keep_their_admission_policy(runtime, monkeypatch, class_name):
    scheduler = make_scheduler(runtime, class_name)
    req = enqueue(runtime, scheduler, marked=False, hits=16)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {req.request_id: 16}
    scheduler = make_scheduler(runtime, class_name)
    req = enqueue(runtime, scheduler, marked=False, hits=16)
    admission = Mock(return_value=False)
    monkeypatch.setattr(scheduler, "_can_admit_waiting_request", admission)
    output = scheduler.schedule()
    admission.assert_called_once_with(req)
    assert not output.num_scheduled_tokens
    scheduler.kv_cache_manager.allocate_slots.assert_not_called()


def test_output_fields_follow_the_installed_worker_contract(runtime, scheduler):
    req = enqueue(runtime, scheduler, marked=False, hits=16)
    output = scheduler.schedule()
    assert isinstance(output, runtime.SchedulerOutput)
    assert scheduler._pending_decoder_cache_rejections == scheduler._decoder_cache_rejection_batches == {}
    if isinstance(scheduler, runtime.AsyncScheduler):
        assert scheduler.decode_stagger == 1
    assert output.num_scheduled_tokens == {req.request_id: 16}
    assert output.encoder_input_updates == {}
    # The Recompute variants retain the original scheduler's prefix block lookup.
    if isinstance(scheduler, runtime.DecoderAppendPrefillScheduler):
        scheduler.kv_cache_manager.get_num_common_prefix_blocks.assert_not_called()


def test_ordinary_scheduler_preserves_spec_decode_lora_and_iteration_details(runtime, ordinary_scheduler):
    scheduler = ordinary_scheduler
    scheduler.log_stats = True
    scheduler.observability_config.enable_logging_iteration_details = True
    scheduler.lora_config = SimpleNamespace(max_loras=1)
    scheduler.num_spec_tokens = 2
    scheduler.defer_block_free = True

    miss = enqueue(runtime, scheduler, "miss", marked=True, hits=0)
    decode = enqueue(runtime, scheduler, "decode", marked=False, hits=16)
    decode.num_tokens = decode.num_prompt_tokens = 17
    decode.lora_request = SimpleNamespace(lora_int_id=1)
    decode.prefill_stats = Mock()
    decode.record_event = Mock()

    blocked_lora = enqueue(runtime, scheduler, "blocked_lora", marked=False, hits=16)
    blocked_lora.lora_request = SimpleNamespace(lora_int_id=2)

    scheduler.kv_cache_manager.get_computed_blocks.side_effect = [
        (scheduler.kv_cache_manager.empty_kv_cache_blocks, 0, 0),
        (scheduler.kv_cache_manager.empty_kv_cache_blocks, 16, 0),
    ]
    cow_block = SimpleNamespace(block_id=7)
    scheduler.kv_cache_manager.take_kv_cache_block_copies.return_value = ([(1, 2)], [cow_block])

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"decode": 3}
    assert output.scheduled_spec_decode_tokens == {"decode": [-1, -1]}
    assert output.iteration_details is not None
    assert (output.iteration_details.num_prefill_requests, output.iteration_details.num_prefill_tokens) == (1, 3)
    decode.prefill_stats.set.assert_called_once_with(
        num_prompt_tokens=17, num_local_cached_tokens=16, num_external_cached_tokens=0
    )
    decode.record_event.assert_called_once()
    assert scheduler.sched_step_seq == 1
    assert list(scheduler.waiting) == [miss, blocked_lora]
    assert set(scheduler._pending_decoder_cache_rejections) == {"miss"}


def test_ordinary_scheduler_preserves_sub_block_connector_and_replay_contracts(runtime, ordinary_scheduler):
    scheduler = ordinary_scheduler
    scheduler.connector = Mock(
        supports_divergent_local_hybrid_hits=True,
        has_pending_block_frees=Mock(return_value=False),
        get_external_cache_hit_sources=Mock(return_value={"remote": 16}),
        get_loaded_kv_cache_group_ids=Mock(return_value=()),
        build_connector_meta=Mock(return_value="kv_meta"),
    )
    scheduler.connector_prefix_cache_stats = Mock()
    scheduler.aux_output_connector = Mock(
        max_cache_hit=Mock(return_value=None),
        cap_external_hit=Mock(side_effect=lambda req, local, ext: 0 if req.request_id == "diverged" else ext),
        request_loading=Mock(),
        build_connector_meta=Mock(return_value="aux_meta"),
    )

    miss = enqueue(runtime, scheduler, "miss", marked=True, hits=0)
    pending = enqueue(runtime, scheduler, "pending", marked=False)
    supersede = enqueue(runtime, scheduler, "supersede", marked=False)
    enqueue(runtime, scheduler, "keep_tail", marked=False)
    enqueue(runtime, scheduler, "diverged", marked=False)

    empty = scheduler.kv_cache_manager.empty_kv_cache_blocks
    scheduler.kv_cache_manager.get_computed_blocks.side_effect = [
        (empty, 0, 0),
        (empty, 8, 8),
    ]
    scheduler.kv_cache_manager.get_computed_blocks_for_connector.side_effect = [
        (empty, 0, 0, False),
        (empty, 20, 16, False),
        (empty, 20, 16, False),
        (empty, 24, 8, True),
    ]
    scheduler.kv_cache_manager.truncate_computed_blocks.return_value = empty
    scheduler.connector.get_num_new_matched_tokens.side_effect = [
        (None, False),
        (16, True),
        (4, True),
        (8, False),
    ]

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"keep_tail": 12, "diverged": 24}
    assert supersede.status == runtime.RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(scheduler.kv_holding_waiting) == [supersede]
    assert list(scheduler.waiting) == [miss, pending]
    scheduler.kv_cache_manager.truncate_computed_blocks.assert_called_once_with(empty, 16)
    assert scheduler.connector_prefix_cache_stats.record.call_count == 3
    assert output.kv_connector_metadata == "kv_meta"
    assert output.aux_output_connector_metadata == "aux_meta"
    assert set(scheduler._pending_decoder_cache_rejections) == {"miss"}


def test_ordinary_scheduler_preserves_encoder_and_running_preemption_contracts(runtime, ordinary_scheduler):
    scheduler = ordinary_scheduler
    scheduler.policy = runtime.SchedulingPolicy.PRIORITY
    scheduler.max_num_encoder_input_tokens = 16
    scheduler.ec_connector = Mock(
        ensure_cache_available=Mock(side_effect=lambda req, _: req.request_id != "stalled_mm"),
        has_cache_item=Mock(return_value=True),
        build_connector_meta=Mock(return_value="ec_meta"),
    )
    scheduler._try_schedule_encoder_inputs = Mock(
        side_effect=[
            ([0], 1, 12, [], []),
            ([], 0, 16, [], []),
            ([0], 16, 8, [1], []),
        ]
    )
    scheduler._allocate_encoder_inputs = Mock()
    scheduler._preempt_request = Mock(return_value=True)

    stalled = enqueue(runtime, scheduler, "stalled_mm", marked=False)
    victim = enqueue(runtime, scheduler, "victim_mm", marked=False)
    winner = enqueue(runtime, scheduler, "winner", marked=False)
    waiting_skip = enqueue(runtime, scheduler, "waiting_skip_mm", marked=False, hits=16)
    waiting_ok = enqueue(runtime, scheduler, "waiting_ok_mm", marked=False, hits=16)
    miss = enqueue(runtime, scheduler, "miss", marked=True, hits=0)

    for req, prio in ((stalled, 1), (victim, 10), (winner, 0)):
        scheduler.waiting.remove_request(req)
        req.status = runtime.RequestStatus.RUNNING
        req.num_computed_tokens = 31
        req.num_tokens_with_spec = 32
        req.is_prefill_chunk = False
        req.priority = prio
        req.arrival_time = 0
    stalled.mm_features = ["mm"]
    victim.has_encoder_inputs = True
    victim.get_num_encoder_embeds = lambda idx: 4
    waiting_skip.has_encoder_inputs = True
    waiting_ok.has_encoder_inputs = True
    scheduler.running = [stalled, victim, winner]

    empty = scheduler.kv_cache_manager.empty_kv_cache_blocks
    scheduler.kv_cache_manager.allocate_slots.side_effect = [empty, None, empty, empty]
    scheduler.kv_cache_manager.get_computed_blocks.side_effect = [
        (empty, 16, 0),
        (empty, 16, 0),
        (empty, 0, 0),
    ]

    first_output = scheduler.schedule()
    assert first_output.num_scheduled_tokens == {"winner": 1}
    assert first_output.scheduled_encoder_inputs == {}
    scheduler._preempt_request.assert_called_once()

    scheduler.running = []
    second_output = scheduler.schedule()

    assert second_output.num_scheduled_tokens == {"waiting_ok_mm": 16}
    assert second_output.scheduled_encoder_inputs == {"waiting_ok_mm": [0]}
    assert second_output.ec_connector_metadata == "ec_meta"
    assert list(scheduler.waiting) == [waiting_skip, miss]
    assert set(scheduler._pending_decoder_cache_rejections) == {"miss"}
