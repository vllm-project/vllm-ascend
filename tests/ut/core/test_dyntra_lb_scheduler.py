import time
from types import SimpleNamespace
from typing import Any, TypeVar
from unittest.mock import patch

import pytest
import torch
import vllm.v1.worker.gpu.buffer_utils as buffer_utils
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus, StreamingUpdate
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.states import RequestState

import vllm_ascend.core.dyntra_lb_scheduler as dyntra_lb_scheduler_module
from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    _fake_opt_model_info,
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.core.dyntra_lb_scheduler import (
    AsyncDyntraLBScheduler,
    DyntraLBPolicyMixin,
    DyntraLBScheduler,
    diagnostics_enabled,
    get_dyntra_lb_block_size,
    get_dyntra_lb_request_block_num,
    print_scheduler_summary,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    DyntraLBRecomputeScheduler,
)

SchedulerT = TypeVar("SchedulerT", bound=Scheduler)


def make_dyntra_test_config(
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 1024,
    block_size: int = 128,
) -> VllmConfig:
    """Create a scheduler config without importing a real model class."""
    # ModelConfig normally inspects OPTForCausalLM in a subprocess. These
    # scheduler tests only need its static model capabilities.
    model_info = SimpleNamespace(
        architecture="OPTForCausalLM",
        is_text_generation_model=True,
        is_pooling_model=False,
        attn_type="decoder",
        default_seq_pooling_type=None,
        default_tok_pooling_type=None,
        score_type=None,
        supports_multimodal=False,
        supports_multimodal_raw_input_only=False,
        requires_raw_input_tokens=False,
        supports_multimodal_encoder_tp_data=False,
        supports_pp=True,
        has_inner_state=False,
        is_attention_free=False,
        is_hybrid=False,
        has_noops=False,
        supports_mamba_prefix_caching=False,
        supports_replayssm=False,
        supports_transcription=False,
        supports_transcription_only=False,
        supported_video_pruning_methods=(),
    )
    with patch.object(
        ModelRegistry,
        "inspect_model_cls",
        return_value=(model_info, model_info.architecture),
    ):
        return create_vllm_config(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=block_size,
        )


def create_dyntra_lb_scheduler(
    vllm_config: VllmConfig,
    scheduler_cls: type[SchedulerT],
    num_blocks: int = 10000,
    *,
    extra_cache_groups: tuple[KVCacheGroupSpec, ...] = (),
) -> SchedulerT:
    """Create a scheduler subclass for DyntraLB unit tests."""
    block_size = vllm_config.cache_config.block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            *extra_cache_groups,
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks

    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        collect_stats=True,
        block_size=block_size,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    return scheduler


def test_dyntra_lb_scheduler_uses_policy_mixin():
    assert issubclass(DyntraLBScheduler, DyntraLBPolicyMixin)
    assert issubclass(AsyncDyntraLBScheduler, DyntraLBScheduler)
    assert issubclass(AsyncDyntraLBScheduler, AsyncScheduler)


def _create_scheduler_with_diagnostics(enable_diagnostics: bool):
    vllm_config = make_dyntra_test_config()
    vllm_config.additional_config = {
        "scheduler_config": {
            "dyntra_lb_config": {
                "enabled": True,
                "enable_diagnostics": enable_diagnostics,
            }
        }
    }
    return create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )


def test_dyntra_lb_scheduler_diagnostics_are_disabled_by_default(monkeypatch):
    scheduler = _create_scheduler_with_diagnostics(False)
    summaries = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module,
        "print_scheduler_summary",
        lambda *args: summaries.append(args),
    )

    scheduler.schedule()

    assert summaries == []


def test_dyntra_lb_scheduler_diagnostics_can_be_enabled(monkeypatch):
    scheduler = _create_scheduler_with_diagnostics(True)
    summaries = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module,
        "print_scheduler_summary",
        lambda *args: summaries.append(args),
    )

    scheduler.schedule()

    assert len(summaries) == 1


def test_dyntra_lb_keeps_async_kv_load_in_kv_holding_waiting():
    vllm_config = make_dyntra_test_config(max_num_seqs=2)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )

    remote_request = create_request(
        request_id=1,
        do_remote_prefill=True,
        block_size=vllm_config.cache_config.block_size,
    )
    ready_request = create_request(
        request_id=2,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(remote_request)
    scheduler.add_request(ready_request)

    scheduler_output = scheduler.schedule()

    assert remote_request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert remote_request in scheduler.kv_holding_waiting
    assert remote_request not in scheduler.waiting
    assert ready_request in scheduler.running
    assert ready_request.request_id in scheduler_output.num_scheduled_tokens


def test_dyntra_lb_blocked_statuses_are_enqueued_in_kv_holding_waiting():
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )

    request = create_request(request_id=1)
    request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    scheduler._enqueue_waiting_request(request)

    assert request in scheduler.waiting
    assert request in scheduler.deferred_waiting
    assert request not in scheduler.kv_holding_waiting


def test_dyntra_lb_invalid_async_load_scans_kv_holding_waiting(monkeypatch):
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.kv_holding_waiting.add_request(request)
    scanned_requests = []

    def _capture_requests(requests, *args, **kwargs):
        scanned_requests.append(list(requests))
        return set(), 0, []

    monkeypatch.setattr(
        scheduler,
        "_update_requests_with_invalid_blocks",
        _capture_requests,
    )

    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.35.0"):
        assert scheduler._handle_invalid_blocks({1}, {}) == set()
    else:
        assert scheduler._handle_invalid_blocks({1}) == set()
    assert scanned_requests[0] == [request]


def test_dyntra_lb_prepare_moves_prefetched_request_to_kv_holding_waiting():
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(
        request_id=1,
        do_remote_prefill=True,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)
    scheduler._lb_kv_prefetch_enabled = True

    candidates = scheduler.prepare_dyntra_lb_step()

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.waiting
    assert request not in candidates
    assert scheduler._parked_reservations[request] == scheduler._request_remaining_blocks(request)
    assert request not in scheduler._inflight_prefills


def test_dyntra_lb_prefetch_rejects_full_sequence_exceeding_parked_reservations(monkeypatch):
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.35.0"):
        pytest.skip("Async full-sequence admission gate is vLLM main only")

    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
        num_blocks=6,
    )
    first = create_request(request_id=1, num_tokens=3 * block_size, block_size=block_size)
    second = create_request(request_id=2, num_tokens=3 * block_size, block_size=block_size)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler._lb_kv_prefetch_enabled = True
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda request, num_local_tokens: (block_size, True),
    )
    monkeypatch.setattr(
        scheduler.connector,
        "update_state_after_alloc",
        lambda *args, **kwargs: None,
    )
    allocate_kwargs = []
    real_allocate = scheduler.kv_cache_manager.allocate_slots

    def record_allocate(request, num_new_tokens, **kwargs):
        allocate_kwargs.append(kwargs)
        return real_allocate(request, num_new_tokens, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", record_allocate)

    not_ready_req_ids = scheduler._run_lb_kv_prefetch()

    assert first.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert first in scheduler.kv_holding_waiting
    assert scheduler._parked_reservations[first] == scheduler._request_remaining_blocks(first)
    assert scheduler._parked_reservations[first] > 0
    assert second.status == RequestStatus.WAITING
    assert second in scheduler.waiting
    assert second not in scheduler.kv_holding_waiting
    assert second not in scheduler._parked_reservations
    assert second.request_id in not_ready_req_ids
    assert allocate_kwargs[0]["full_sequence_must_fit"] is True
    assert allocate_kwargs[0]["reserved_blocks"] == 0
    assert allocate_kwargs[0]["num_decode_step_tokens"] == 0
    assert allocate_kwargs[1]["full_sequence_must_fit"] is True
    assert allocate_kwargs[1]["reserved_blocks"] == scheduler._parked_reservations[first]
    assert allocate_kwargs[1]["num_decode_step_tokens"] == 0


def test_dyntra_lb_priority_drains_kv_holders_before_waiting():
    vllm_config = make_dyntra_test_config()
    vllm_config.scheduler_config.policy = "priority"
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    highest_priority = create_request(request_id=1)
    middle_priority = create_request(request_id=2)
    lowest_priority = create_request(request_id=3)
    highest_priority.priority = 0
    middle_priority.priority = 1
    lowest_priority.priority = 2
    highest_priority.arrival_time = 3.0
    middle_priority.arrival_time = 2.0
    lowest_priority.arrival_time = 1.0
    scheduler.waiting.add_request(highest_priority)
    scheduler.waiting.add_request(lowest_priority)
    scheduler.kv_holding_waiting.add_request(middle_priority)

    ordered = scheduler._waiting_requests_in_schedule_order()

    assert ordered == [middle_priority, highest_priority, lowest_priority]


def test_dyntra_lb_priority_preempts_lowest_priority_request():
    block_size = 16
    vllm_config = make_dyntra_test_config(
        max_num_seqs=3,
        max_num_batched_tokens=200,
        block_size=block_size,
    )
    vllm_config.kv_transfer_config = None
    vllm_config.scheduler_config.policy = "priority"
    vllm_config.scheduler_config.watermark = 0.0
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
        num_blocks=6,
    )
    low_priority = create_request(
        request_id=1,
        num_tokens=2 * block_size,
        block_size=block_size,
    )
    low_priority.priority = 5
    low_priority.arrival_time = 1.0
    scheduler.add_request(low_priority)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([low_priority]),
    )

    high_priority = create_request(
        request_id=2,
        num_tokens=2 * block_size,
        block_size=block_size,
    )
    high_priority.priority = 0
    high_priority.arrival_time = 2.0
    scheduler.add_request(high_priority)
    second_output = scheduler.schedule()
    scheduler.update_from_output(
        second_output,
        create_model_runner_output([low_priority, high_priority]),
    )

    scheduler.schedule()

    assert low_priority.status == RequestStatus.PREEMPTED
    assert low_priority in scheduler.waiting
    assert high_priority in scheduler.running


def test_dyntra_lb_preemption_drops_stale_output_when_kv_delivery_requires_it(
    monkeypatch,
):
    vllm_config = make_dyntra_test_config()
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    scheduler.add_request(request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )

    # Emulate the stale-output fields provided by the pinned vLLM main.
    request.num_stale_output_tokens = 0
    request.drop_stale_output = False
    scheduler.requires_kv_delivery = True
    preempt_calls = []

    def preempt_request(request, timestamp, *, drop_stale_output=False):
        preempt_calls.append((request, timestamp, drop_stale_output))
        request.status = RequestStatus.PREEMPTED
        scheduler.waiting.prepend_request(request)

    monkeypatch.setattr(scheduler, "_preempt_request", preempt_request)
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "allocate_slots",
        lambda *args, **kwargs: None,
    )

    scheduler.schedule()

    assert len(preempt_calls) == 1
    assert preempt_calls[0][0] is request
    assert preempt_calls[0][2] is True


def test_dyntra_lb_does_not_resume_deliverable_stale_output():
    vllm_config = make_dyntra_test_config()
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    scheduler.add_request(request)
    request.num_stale_output_tokens = 1
    request.drop_stale_output = False

    blocked_output = scheduler.schedule()

    assert request in scheduler.waiting
    assert request in scheduler.deferred_waiting
    assert request not in scheduler.kv_holding_waiting
    assert request not in scheduler.running
    assert request.request_id not in blocked_output.num_scheduled_tokens

    request.num_stale_output_tokens = 0
    resumed_output = scheduler.schedule()

    assert request in scheduler.running
    assert request.request_id in resumed_output.num_scheduled_tokens


def test_dyntra_lb_v026_waits_for_paused_in_flight_output():
    scheduler = SimpleNamespace(_lb_paused_req_ids={"paused"})
    paused_request = SimpleNamespace(
        request_id="paused",
        num_in_flight_tokens=1,
    )
    normally_preempted_request = SimpleNamespace(
        request_id="other",
        num_in_flight_tokens=1,
    )

    assert DyntraLBPolicyMixin._has_pending_deliverable_output(
        scheduler,
        paused_request,
    )
    assert not DyntraLBPolicyMixin._has_pending_deliverable_output(
        scheduler,
        normally_preempted_request,
    )


def test_dyntra_lb_reconciles_connector_hit_with_local_partial_tail(monkeypatch):
    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(
        request_id=1,
        num_tokens=block_size,
        block_size=block_size,
    )
    scheduler.add_request(request)
    empty_blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks
    connector_local_token_counts = []
    truncate_calls = []

    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "get_computed_blocks_for_connector",
        lambda request, max_cache_hit_length=None: (empty_blocks, 5, 0, False),
        raising=False,
    )

    def truncate_computed_blocks(blocks, num_tokens):
        truncate_calls.append((blocks, num_tokens))
        return empty_blocks

    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "truncate_computed_blocks",
        truncate_computed_blocks,
        raising=False,
    )

    def get_num_new_matched_tokens(request, num_local_tokens):
        connector_local_token_counts.append(num_local_tokens)
        return 8, True

    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        get_num_new_matched_tokens,
    )

    scheduler.schedule()

    assert connector_local_token_counts == [0]
    assert truncate_calls == [(empty_blocks, 0)]
    assert request.num_computed_tokens == 8
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize(
    "external_tokens, load_kv_async, expected",
    [
        # A synchronous external load must be flagged: the KV cache has to be
        # restored before the forward pass reads it.
        (16, False, True),
        # No external hit at all: nothing is loaded, nothing is flagged.
        (0, False, False),
        # An asynchronous external load is restored later, not during this
        # forward pass, so it must not be flagged as a synchronous load.
        (16, True, False),
    ],
)
def test_dyntra_lb_reports_sync_kv_loads(monkeypatch, external_tokens, load_kv_async, expected):
    """A request served by an external KV cache must flag the synchronous load.

    Regression guard for #20725: the copied ``schedule()`` dropped upstream's
    ``has_sync_kv_loads`` bookkeeping. The worker derives
    ``start_after_forward = not scheduler_output.has_sync_kv_loads`` from the
    flag, so with it left at its ``False`` default the external KV load was
    deferred until after the forward pass and the model read KV cache that had
    never been restored.

    The flag tracks synchronous loads only: an asynchronous load
    (``load_kv_async=True``) leaves the request in ``WAITING_FOR_REMOTE_KVS``
    instead of admitting it, so it must not raise the flag.
    """
    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(
        request_id=1,
        num_tokens=2 * block_size,
        block_size=block_size,
    )
    scheduler.add_request(request)

    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda request, num_local_tokens: (external_tokens, load_kv_async),
    )

    scheduler_output = scheduler.schedule()

    if load_kv_async:
        # The async load is still in flight: the request is not admitted in
        # this step, so this forward pass does not read its KV cache.
        assert scheduler_output.total_num_scheduled_tokens == 0
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    else:
        assert scheduler_output.total_num_scheduled_tokens > 0
    assert scheduler_output.has_sync_kv_loads is expected


def test_dyntra_lb_reports_sync_kv_loads_for_mixed_batch(monkeypatch):
    """A batch mixing a sync and an async external load must flag the sync one.

    The flag is per-step, not per-request: a single synchronous load in the
    batch is enough to require the KV cache to be restored before the forward
    pass, even when the same batch also carries an asynchronous load.
    """
    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    sync_request = create_request(
        request_id=1,
        num_tokens=2 * block_size,
        block_size=block_size,
    )
    async_request = create_request(
        request_id=2,
        num_tokens=2 * block_size,
        block_size=block_size,
    )
    scheduler.add_request(sync_request)
    scheduler.add_request(async_request)

    def get_num_new_matched_tokens(request, num_local_tokens):
        if request.request_id == sync_request.request_id:
            return 16, False
        return 16, True

    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        get_num_new_matched_tokens,
    )

    scheduler_output = scheduler.schedule()

    assert scheduler_output.total_num_scheduled_tokens > 0
    assert scheduler_output.has_sync_kv_loads is True


def test_dyntra_lb_v026_uses_release_connector_lookup(monkeypatch):
    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(
        request_id=1,
        num_tokens=block_size,
        block_size=block_size,
    )
    scheduler.add_request(request)
    empty_blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks
    connector_local_token_counts = []

    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "get_computed_blocks_for_connector",
        None,
        raising=False,
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "truncate_computed_blocks",
        None,
        raising=False,
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "record_prefix_cache_stats",
        None,
        raising=False,
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "get_computed_blocks",
        lambda request, max_cache_hit_length=None: (empty_blocks, 5, 0),
    )

    def get_num_new_matched_tokens(request, num_local_tokens):
        connector_local_token_counts.append(num_local_tokens)
        return 8, True

    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        get_num_new_matched_tokens,
    )

    scheduler.schedule()

    assert connector_local_token_counts == [5]
    assert request.num_computed_tokens == 13
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_dyntra_lb_forwards_block_state_and_encoder_cache_metadata(monkeypatch):
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    boundary_state_offloads: dict[str, list[tuple[int, int, int]]] = {}
    encoder_cache_metadata = object()
    block_states: list[Any] = []
    connector_metadata = object()
    output_fields = dyntra_lb_scheduler_module.SchedulerOutput.__dataclass_fields__

    class RecordingSchedulerOutput(SimpleNamespace):
        __dataclass_fields__ = output_fields

        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    monkeypatch.setattr(
        dyntra_lb_scheduler_module,
        "SchedulerOutput",
        RecordingSchedulerOutput,
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "take_boundary_state_offloads",
        lambda: boundary_state_offloads,
    )
    monkeypatch.setattr(
        scheduler.encoder_cache_manager,
        "get_manager_metadata",
        lambda: encoder_cache_metadata,
        raising=False,
    )

    def build_metadata(connector, output):
        assert connector is scheduler.connector
        block_states.append(output.kv_connector_block_state)
        return connector_metadata

    monkeypatch.setattr(scheduler, "_build_kv_connector_meta", build_metadata)

    scheduler_output = scheduler.schedule()

    # Main removed encoder metadata from its wire payload. Observe the
    # manager's real extension payload separately for the original checks.
    scheduler_output.ec_manager_metadata = scheduler.encoder_cache_manager.get_manager_metadata()

    assert len(block_states) == 1
    assert block_states[0].boundary_state_offloads is boundary_state_offloads
    assert block_states[0].req_ids == set()
    assert scheduler_output.kv_connector_block_state is None
    assert scheduler_output.kv_connector_metadata is connector_metadata
    assert scheduler_output.ec_manager_metadata is encoder_cache_metadata


def test_dyntra_lb_omits_unsupported_encoder_cache_metadata(monkeypatch):
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )

    class V026SchedulerOutput(SimpleNamespace):
        __dataclass_fields__ = {}

        def __init__(self, **kwargs):
            assert "partial_tail_offloads" not in kwargs
            assert "ec_manager_metadata" not in kwargs
            super().__init__(**kwargs)

    def unexpected_call():
        raise AssertionError("unsupported v0.26 extension was called")

    monkeypatch.setattr(
        dyntra_lb_scheduler_module,
        "SchedulerOutput",
        V026SchedulerOutput,
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "take_partial_tail_offloads",
        unexpected_call,
        raising=False,
    )
    monkeypatch.setattr(
        scheduler.encoder_cache_manager,
        "get_manager_metadata",
        unexpected_call,
        raising=False,
    )
    monkeypatch.setattr(
        scheduler,
        "_build_kv_connector_meta",
        lambda connector, scheduler_output: None,
    )

    scheduler_output = scheduler.schedule()

    assert not hasattr(scheduler_output, "partial_tail_offloads")
    assert not hasattr(scheduler_output, "ec_manager_metadata")


def test_dyntra_lb_refreshes_blocked_waiting_requests(monkeypatch):
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    blocked_request = create_request(request_id=1)
    blocked_request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.kv_holding_waiting.add_request(blocked_request)
    promoted = []
    monkeypatch.setattr(
        scheduler,
        "_handle_blocked_waiting_request",
        lambda request: promoted.append(request),
    )

    scheduler._refresh_blocked_waiting_requests()

    assert promoted == [blocked_request]


def test_dyntra_lb_prefetch_tracks_connector_and_capacity_failures(monkeypatch):
    vllm_config = make_dyntra_test_config(max_num_seqs=1)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    requests = [create_request(request_id=request_id) for request_id in range(1, 5)]
    for request in requests:
        scheduler.add_request(request)
    scheduler._lb_kv_prefetch_enabled = True
    connector_results = iter(((None, False), (0, False)))
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda *args: next(connector_results),
    )

    not_ready_req_ids = scheduler._run_lb_kv_prefetch()

    assert not_ready_req_ids == {
        requests[0].request_id,
        requests[2].request_id,
        requests[3].request_id,
    }


def test_dyntra_lb_prefetch_tracks_allocation_failure(monkeypatch):
    vllm_config = make_dyntra_test_config()
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler._lb_kv_prefetch_enabled = True
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda *args: (8, True),
    )
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "allocate_slots",
        lambda *args, **kwargs: None,
    )

    not_ready_req_ids = scheduler._run_lb_kv_prefetch()

    assert not_ready_req_ids == {request.request_id}
    assert request in scheduler.waiting


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, DyntraLBRecomputeScheduler])
def test_dyntra_lb_failed_kv_load_recomputes_locally(monkeypatch, scheduler_cls):
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.35.0"):
        pytest.skip("Failed-load external KV skip is vLLM main only")

    block_size = 16
    vllm_config = make_dyntra_test_config(block_size=block_size)
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=scheduler_cls,
        num_blocks=10,
    )
    request = create_request(
        request_id=1,
        num_tokens=6 * block_size,
        block_size=block_size,
    )
    scheduler.add_request(request)
    scheduler._lb_kv_prefetch_enabled = True
    remote_hit_tokens = 5 * block_size
    connector_lookups = []
    update_state_calls = []

    def get_num_new_matched_tokens(req, num_local_tokens):
        connector_lookups.append(req.request_id)
        return remote_hit_tokens, True

    def update_state_after_alloc(req, blocks, external_tokens):
        update_state_calls.append((req.request_id, external_tokens))

    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        get_num_new_matched_tokens,
    )
    monkeypatch.setattr(
        scheduler.connector,
        "update_state_after_alloc",
        update_state_after_alloc,
    )

    candidates = scheduler.prepare_dyntra_lb_step()

    assert candidates == []
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request in scheduler.kv_holding_waiting
    assert scheduler._parked_reservations[request] == scheduler._request_remaining_blocks(request)
    assert update_state_calls == [(request.request_id, remote_hit_tokens)]

    # Simulate the async load failing without any valid prefix.
    request.has_failed_kv_load = True
    request.num_computed_tokens = 0
    scheduler.failed_recving_kv_req_ids.add(request.request_id)
    scheduler.finished_recving_kv_req_ids.add(request.request_id)
    assert scheduler._handle_blocked_waiting_request(request)
    scheduler._reserve_parked(request)
    assert request.status == RequestStatus.WAITING
    assert scheduler._parked_reservations[request] == 6
    assert scheduler._inflight_prefill_reserved_blocks() == 6

    update_state_calls.clear()
    candidates = scheduler.prepare_dyntra_lb_step()

    assert candidates == [request]
    assert request.status == RequestStatus.WAITING
    assert update_state_calls == []
    assert connector_lookups[-1] == request.request_id

    scheduler_output = scheduler.schedule()

    assert request.request_id in scheduler_output.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert request not in scheduler._parked_reservations
    assert update_state_calls == [(request.request_id, 0)]


def test_dyntra_lb_in_blk_builds_admission_mask():
    vllm_config = make_dyntra_test_config(
        max_num_seqs=2,
        block_size=8,
    )
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    short_request = create_request(request_id=1, num_tokens=9, block_size=8)
    long_request = create_request(request_id=2, num_tokens=17, block_size=8)
    scheduler.add_request(short_request)
    scheduler.add_request(long_request)
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {
        "out_blk": [],
        "in_blk": [3],
        "freeze": False,
    }

    scheduler_output = scheduler.schedule()

    assert long_request in scheduler.running
    assert long_request.request_id in scheduler_output.num_scheduled_tokens
    assert short_request in scheduler.waiting
    assert short_request in scheduler.deferred_waiting
    assert short_request.request_id not in scheduler_output.num_scheduled_tokens


def test_dyntra_lb_empty_in_blk_blocks_all_admission():
    vllm_config = make_dyntra_test_config()
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {
        "out_blk": [],
        "in_blk": [],
        "freeze": False,
    }

    scheduler_output = scheduler.schedule()

    assert not scheduler.running
    assert request in scheduler.waiting
    assert request in scheduler.deferred_waiting
    assert request.request_id not in scheduler_output.num_scheduled_tokens


def test_dyntra_lb_same_block_count_uses_candidate_order():
    vllm_config = make_dyntra_test_config(max_num_seqs=2)
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    first_request = create_request(request_id=1)
    second_request = create_request(request_id=2)
    scheduler.add_request(first_request)
    scheduler.add_request(second_request)
    candidates = scheduler.prepare_dyntra_lb_step()
    block_num = (len(first_request.all_token_ids) + scheduler.block_size - 1) // scheduler.block_size
    scheduler.modifications = {
        "out_blk": [],
        "in_blk": [block_num],
        "freeze": False,
    }

    scheduler.schedule()

    assert candidates == [first_request, second_request]
    assert first_request in scheduler.running
    assert second_request in scheduler.waiting
    assert second_request in scheduler.deferred_waiting


def test_dyntra_lb_out_request_is_not_readmitted_in_same_step():
    vllm_config = make_dyntra_test_config()
    vllm_config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
    )
    request = create_request(request_id=1)
    scheduler.add_request(request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )
    scheduler.prepare_dyntra_lb_step()
    block_num = (len(request.all_token_ids) + scheduler.block_size - 1) // scheduler.block_size
    scheduler.modifications = {
        "out_blk": [block_num],
        "in_blk": [block_num],
        "freeze": False,
    }

    scheduler.schedule()

    assert request.status == RequestStatus.PREEMPTED
    assert request.request_id in scheduler._lb_paused_req_ids
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.running


def _create_dyntra_lb_scheduler(async_scheduling: bool):
    vllm_config = make_dyntra_test_config(max_num_seqs=2)
    vllm_config.kv_transfer_config = None
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=AsyncDyntraLBScheduler if async_scheduling else DyntraLBScheduler,
    )
    return vllm_config, scheduler


def test_dyntra_lb_async_finished_lb_paused_request_is_removed_from_kv_holding_waiting():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=True)
    request = create_request(
        request_id=1,
        max_tokens=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)

    # Schedule one token but deliberately delay its output.
    first_output = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    assert request.num_output_placeholders == 1

    # Pause the running request through the DyntraLB out_blk path.
    scheduler.prepare_dyntra_lb_step()
    block_num = (len(request.all_token_ids) + scheduler.block_size - 1) // scheduler.block_size
    scheduler.modifications = {
        "out_blk": [block_num],
        "in_blk": [],
        "freeze": False,
    }

    scheduler.schedule()

    assert request.status == RequestStatus.PREEMPTED
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.waiting

    # The delayed token reaches max_tokens=1 and finishes the paused request.
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request not in scheduler.waiting
    assert request not in scheduler.kv_holding_waiting

    # Dynamic LB may become inactive on the following step. A stale finished
    # request must not be picked up again.
    scheduler.modifications = None
    scheduler.schedule()


def test_dyntra_lb_async_schedules_running_request_in_consecutive_steps():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=True)
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)

    first_output = scheduler.schedule()

    assert request.request_id in first_output.num_scheduled_tokens
    assert request.num_output_placeholders == 1

    second_output = scheduler.schedule()

    assert request.request_id in second_output.num_scheduled_tokens
    assert request.num_output_placeholders == 2

    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )
    assert request.num_output_placeholders == 1

    scheduler.update_from_output(
        second_output,
        create_model_runner_output([request]),
    )
    assert request.num_output_placeholders == 0
    assert request.num_output_tokens == 2


def test_dyntra_lb_async_v2_sets_pp_decode_cadence():
    vllm_config = make_dyntra_test_config(max_num_seqs=2)
    vllm_config.scheduler_config.async_scheduling = True
    vllm_config.parallel_config.pipeline_parallel_size = 2
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=AsyncDyntraLBScheduler,
    )
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()

    assert request.request_id in scheduler_output.num_scheduled_tokens
    assert scheduler.parallel_config.pipeline_parallel_size == 2
    assert (
        request.next_decode_eligible_step == scheduler.current_step + scheduler.parallel_config.pipeline_parallel_size
    )


def test_dyntra_lb_sync_skips_until_previous_output_arrives():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=False)
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)

    first_output = scheduler.schedule()
    second_output = scheduler.schedule()

    assert request.request_id in first_output.num_scheduled_tokens
    assert request.request_id not in second_output.num_scheduled_tokens
    assert request.num_output_placeholders == 0


def test_dyntra_lb_async_reclaims_placeholder_for_lb_paused_request():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=True)
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    num_preemptions = request.num_preemptions

    scheduler.running.remove(request)
    scheduler._lb_pause_request(request, 0.0)
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([request]),
    )

    assert request.status == RequestStatus.PREEMPTED
    assert request.request_id in scheduler._lb_paused_req_ids
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.waiting
    assert request.num_preemptions == num_preemptions
    assert request.num_output_placeholders == 0
    assert request.num_output_tokens == 1


def test_dyntra_lb_paused_request_resumes_into_scheduled_new_reqs():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=False)
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )
    scheduler.running.remove(request)
    num_computed_tokens = request.num_computed_tokens
    num_preemptions = request.num_preemptions
    block_ids = scheduler.kv_cache_manager.get_blocks(request.request_id).get_block_ids()

    scheduler._lb_pause_request(request, 0.0)

    assert request.status == RequestStatus.PREEMPTED
    assert request.request_id in scheduler._lb_paused_req_ids
    assert request.num_computed_tokens == num_computed_tokens
    assert request.num_preemptions == num_preemptions
    assert scheduler.kv_cache_manager.get_blocks(request.request_id).get_block_ids() == block_ids
    assert request.request_id not in scheduler.reset_preempted_req_ids

    resumed_output = scheduler.schedule()

    # Model Runner V2 transports readmitted requests as new payloads, including
    # the full token list and block table, and evicts the prior worker slot.
    assert [data.req_id for data in resumed_output.scheduled_new_reqs] == [request.request_id]
    assert resumed_output.scheduled_new_reqs[0].block_ids == block_ids
    assert resumed_output.scheduled_cached_reqs.req_ids == []
    assert request.request_id in resumed_output.preempted_req_ids

    assert request.status == RequestStatus.RUNNING
    assert request.request_id not in scheduler._lb_paused_req_ids


def test_dyntra_lb_paused_request_resumes_with_replay_start():
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=False)
    request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([request]),
    )
    scheduler.running.remove(request)

    replay_start = 64
    request.replay_start = replay_start
    scheduler._lb_pause_request(request, 0.0)

    resumed_output = scheduler.schedule()
    new_req = next(data for data in resumed_output.scheduled_new_reqs if data.req_id == request.request_id)
    assert new_req.replay_start == replay_start


def test_dyntra_lb_paused_request_keeps_watermark_enabled(monkeypatch):
    vllm_config, scheduler = _create_dyntra_lb_scheduler(async_scheduling=False)
    running_request = create_request(
        request_id=1,
        block_size=vllm_config.cache_config.block_size,
    )
    paused_request = create_request(
        request_id=2,
        block_size=vllm_config.cache_config.block_size,
    )
    scheduler.add_request(running_request)
    scheduler.add_request(paused_request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        create_model_runner_output([running_request, paused_request]),
    )
    scheduler.running.remove(paused_request)
    scheduler._lb_pause_request(paused_request, 0.0)

    original_allocate_slots = scheduler.kv_cache_manager.allocate_slots
    has_scheduled_reqs_values = []

    def allocate_slots(request, *args, **kwargs):
        if request is paused_request:
            has_scheduled_reqs_values.append(kwargs["has_scheduled_reqs"])
        return original_allocate_slots(request, *args, **kwargs)

    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "allocate_slots",
        allocate_slots,
    )

    scheduler.schedule()

    assert has_scheduled_reqs_values == [True]


def test_dyntra_lb_pause_emits_diagnostics(monkeypatch):
    messages = []
    scheduler = _create_scheduler_with_diagnostics(True)
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler.schedule()
    scheduler.running.remove(request)

    monkeypatch.setattr(
        dyntra_lb_scheduler_module.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    scheduler._lb_pause_request(request, 0.0)

    assert f"DYNTRA_LB_PAUSE request_id={request.request_id}" in messages
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.waiting


def _diagnostic_request(
    request_id: str,
    status: RequestStatus,
    num_tokens: int,
):
    return SimpleNamespace(
        request_id=request_id,
        status=status,
        all_token_ids=list(range(num_tokens)),
        num_prompt_tokens=num_tokens - 1,
        num_computed_tokens=num_tokens - 2,
    )


def test_print_scheduler_summary_includes_waiting_queues(monkeypatch):
    messages = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    scheduler = SimpleNamespace(
        running=[
            _diagnostic_request(
                "running",
                RequestStatus.RUNNING,
                17,
            )
        ],
        waiting=[
            _diagnostic_request(
                "waiting",
                RequestStatus.WAITING,
                9,
            )
        ],
        kv_holding_waiting=[
            _diagnostic_request(
                "remote",
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                5,
            )
        ],
        block_size=8,
        cache_config=SimpleNamespace(block_size=8),
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={
            "request-1": 1,
            "request-2": 1,
        }
    )

    print_scheduler_summary(scheduler, scheduler_output)

    output = "\n".join(messages)
    assert "schedule() | scheduler req num: [1, 2, 1, 1, 0, 0]" in output
    assert "blk num [3, 3, 2]" in output
    assert "block size [scheduler=8, dyntra_lb=8]" in output
    assert "running request |" not in output
    assert "waiting request |" not in output


def test_print_scheduler_summary_distinguishes_lb_pause_from_preemption(monkeypatch):
    messages = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    scheduler = SimpleNamespace(
        running=[],
        waiting=[
            _diagnostic_request(
                "waiting",
                RequestStatus.WAITING,
                9,
            ),
            _diagnostic_request(
                "lb-paused",
                RequestStatus.PREEMPTED,
                17,
            ),
            _diagnostic_request(
                "preempted",
                RequestStatus.PREEMPTED,
                25,
            ),
        ],
        kv_holding_waiting=[],
        block_size=8,
        cache_config=SimpleNamespace(block_size=8),
        _lb_paused_req_ids={"lb-paused"},
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={})

    print_scheduler_summary(scheduler, scheduler_output)

    output = "\n".join(messages)
    assert "schedule() | scheduler req num: [0, 3, 2, 0, 0, 1]" in output
    assert "blk num [0, 9, 5]" in output


def test_print_scheduler_summary_uses_effective_attention_block_size(monkeypatch):
    messages = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    scheduler = SimpleNamespace(
        running=[
            _diagnostic_request(
                "running",
                RequestStatus.RUNNING,
                90438,
            )
        ],
        waiting=[],
        kv_holding_waiting=[],
        block_size=14080000,
        cache_config=SimpleNamespace(block_size=2048),
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={
            "running": 2,
        }
    )

    print_scheduler_summary(scheduler, scheduler_output)

    output = "\n".join(messages)
    assert "blk num [45, 0, 0]" in output
    assert "block size [scheduler=14080000, dyntra_lb=2048]" in output


def test_diagnostics_enabled_reads_nested_dyntra_lb_config():
    vllm_config = SimpleNamespace(
        additional_config={
            "scheduler_config": {
                "dyntra_lb_config": {
                    "enabled": False,
                    "enable_diagnostics": True,
                }
            }
        }
    )

    assert diagnostics_enabled(vllm_config) is True


def test_diagnostics_enabled_is_false_for_missing_or_invalid_config():
    assert diagnostics_enabled(SimpleNamespace(additional_config=None)) is False
    assert diagnostics_enabled(SimpleNamespace(additional_config={})) is False
    assert diagnostics_enabled(SimpleNamespace(additional_config={"scheduler_config": "bad"})) is False
    assert (
        diagnostics_enabled(SimpleNamespace(additional_config={"scheduler_config": {"dyntra_lb_config": []}})) is False
    )
    assert (
        diagnostics_enabled(
            SimpleNamespace(
                additional_config={
                    "scheduler_config": {
                        "dyntra_lb_config": {
                            "enable_diagnostics": "true",
                        }
                    }
                }
            )
        )
        is False
    )


def test_get_dyntra_lb_block_helpers_reject_invalid_and_round_up():
    valid = SimpleNamespace(cache_config=SimpleNamespace(block_size=8))
    assert get_dyntra_lb_block_size(valid) == 8
    assert get_dyntra_lb_request_block_num(valid, SimpleNamespace(all_token_ids=list(range(9)))) == 2
    for block_size in (0, -1, None, "16"):
        with pytest.raises(RuntimeError, match="Invalid DyntraLB block size"):
            get_dyntra_lb_block_size(SimpleNamespace(cache_config=SimpleNamespace(block_size=block_size)))


def test_print_scheduler_summary_counts_structured_output_waiting(monkeypatch):
    grammar_status = getattr(RequestStatus, "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR", None)
    if grammar_status is None:
        pytest.skip("WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR is not available")
    messages = []
    monkeypatch.setattr(
        dyntra_lb_scheduler_module.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    print_scheduler_summary(
        SimpleNamespace(
            running=[],
            waiting=[],
            kv_holding_waiting=[_diagnostic_request("fsm", grammar_status, 9)],
            block_size=8,
            cache_config=SimpleNamespace(block_size=8),
        ),
        SimpleNamespace(num_scheduled_tokens={}),
    )
    assert "schedule() | scheduler req num: [0, 1, 0, 0, 1, 0]" in "\n".join(messages)


def _sync_scheduler(**config_kwargs):
    vllm_config = make_dyntra_test_config(**config_kwargs)
    vllm_config.kv_transfer_config = None
    return create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)


def test_dyntra_lb_waiting_order_fcfs_and_priority_remainder():
    scheduler = _sync_scheduler()
    skipped = create_request(request_id=1)
    waiting = create_request(request_id=2)
    scheduler.kv_holding_waiting.add_request(skipped)
    scheduler.waiting.add_request(waiting)
    assert scheduler._waiting_requests_in_schedule_order() == [skipped, waiting]

    vllm_config = make_dyntra_test_config()
    vllm_config.scheduler_config.policy = "priority"
    priority_scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)
    highest = create_request(request_id=1)
    middle = create_request(request_id=2)
    lowest = create_request(request_id=3)
    highest.priority, middle.priority, lowest.priority = 0, 1, 2
    highest.arrival_time, middle.arrival_time, lowest.arrival_time = 3.0, 2.0, 1.0
    priority_scheduler.waiting.add_request(highest)
    priority_scheduler.kv_holding_waiting.add_request(middle)
    priority_scheduler.kv_holding_waiting.add_request(lowest)
    # vLLM #58947 drains KV holders before fresh requests, even with priority.
    assert priority_scheduler._waiting_requests_in_schedule_order() == [middle, lowest, highest]


def test_dyntra_lb_prefetch_skips_ineligible_requests(monkeypatch):
    scheduler = create_dyntra_lb_scheduler(make_dyntra_test_config(), scheduler_cls=DyntraLBScheduler)
    scheduler._lb_kv_prefetch_enabled = True
    scheduler.connector = None
    assert scheduler._run_lb_kv_prefetch() == set()

    scheduler = create_dyntra_lb_scheduler(make_dyntra_test_config(), scheduler_cls=DyntraLBScheduler)
    scheduler._lb_kv_prefetch_enabled = True
    blocked = create_request(request_id=1)
    blocked.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    computed = create_request(request_id=2)
    computed.status = RequestStatus.PREEMPTED
    computed.num_computed_tokens = 4
    idle = create_request(request_id=3)
    scheduler.kv_holding_waiting.add_request(blocked)
    scheduler.waiting.add_request(computed)
    scheduler.add_request(idle)
    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", lambda *args: (0, False))
    assert scheduler._run_lb_kv_prefetch() == set()
    assert idle.status == RequestStatus.WAITING
    assert idle in scheduler.waiting


def test_dyntra_lb_freeze_and_newly_added_out_blk():
    scheduler = _sync_scheduler(max_num_seqs=2)
    first = create_request(request_id=1)
    second = create_request(request_id=2)
    scheduler.add_request(first)
    scheduler.add_request(second)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output([first, second]))
    second.lb_newly_added = True
    block_num = (len(second.all_token_ids) + scheduler.block_size - 1) // scheduler.block_size
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [block_num], "in_blk": [block_num], "freeze": True}
    scheduler.schedule()
    assert second.status == RequestStatus.PREEMPTED
    assert second.request_id in scheduler._lb_paused_req_ids
    assert first in scheduler.running
    assert scheduler.lb_freeze is True
    assert scheduler._lb_admit_req_ids == set()

    scheduler.lb_freeze = True
    scheduler.modifications = None
    scheduler._apply_load_balance_modifications()
    assert scheduler.lb_freeze is False
    assert scheduler._lb_admit_req_ids is None
    assert scheduler._can_admit_waiting_request(first) is True


def test_dyntra_lb_lifecycle_hooks_clear_paused_state(monkeypatch):
    scheduler = _sync_scheduler()
    stale = SimpleNamespace(request_id="stale", num_stale_output_tokens=1)
    legacy = SimpleNamespace(request_id="legacy")
    scheduler._lb_paused_req_ids = {"stale", "legacy", "paused", "free"}
    scheduler._pending_lb_paused_req_ids = {"stale", "legacy", "paused", "free"}
    preempt_calls = []
    monkeypatch.setattr(
        Scheduler,
        "_preempt_request",
        lambda self, request, timestamp, *args, **kwargs: preempt_calls.append((request.request_id, args, kwargs)),
    )
    scheduler._preempt_request(stale, 1.0, drop_stale_output=True)
    scheduler._preempt_request(legacy, 2.0)
    assert preempt_calls == [("stale", (), {"drop_stale_output": True}), ("legacy", (), {})]
    assert scheduler._lb_paused_req_ids == {"paused", "free"}
    assert scheduler._pending_lb_paused_req_ids == {"paused", "free"}

    free_req = create_request(request_id=3)
    scheduler._lb_paused_req_ids.add(free_req.request_id)
    scheduler._pending_lb_paused_req_ids.add(free_req.request_id)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"ok": delay_free_blocks},
    )
    assert scheduler._free_request(free_req, delay_free_blocks=True) == {"ok": True}
    assert free_req.request_id not in scheduler._lb_paused_req_ids
    assert free_req.request_id not in scheduler._pending_lb_paused_req_ids


# Deferred block freeing (vllm-project/vllm#49675): with async scheduling and a
# KV-consumer connector, a preempted request's blocks return to the pool only
# after its in-flight step is processed. Preempting such a request cannot help
# the current allocation, so the retry loop must stop instead of cascading.
DEFER_FREE_BLOCK_SIZE = 16
DEFER_FREE_PROMPT_TOKENS = 33  # 3 blocks with block_size=16


def _create_deferring_dyntra_lb_scheduler(policy: str = "fcfs", num_blocks: int = 10000) -> AsyncDyntraLBScheduler:
    vllm_config = make_dyntra_test_config(block_size=DEFER_FREE_BLOCK_SIZE)
    vllm_config.scheduler_config.async_scheduling = True
    vllm_config.scheduler_config.policy = policy
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=AsyncDyntraLBScheduler,
        num_blocks=num_blocks,
    )
    # The production gate also requires a KV-consumer connector; the
    # mechanism itself is independent of it.
    scheduler.defer_block_free = True
    return scheduler


def _make_output_for(scheduler, scheduler_output):
    return create_model_runner_output([scheduler.requests[req_id] for req_id in scheduler_output.num_scheduled_tokens])


def _fail_one_allocation(scheduler, call_number: int):
    real_allocate = scheduler.kv_cache_manager.allocate_slots
    calls = 0

    def allocate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == call_number:
            return None
        return real_allocate(*args, **kwargs)

    return patch.object(scheduler.kv_cache_manager, "allocate_slots", side_effect=allocate)


@pytest.mark.parametrize(
    ("policy", "failed_call"),
    [
        ("fcfs", 1),
        ("priority", 2),
    ],
)
def test_dyntra_lb_allocation_retry_waits_for_fence_then_succeeds(policy, failed_call):
    scheduler = _create_deferring_dyntra_lb_scheduler(policy)
    requests = [
        create_request(
            request_id=i,
            num_tokens=DEFER_FREE_PROMPT_TOKENS,
            max_tokens=10,
            block_size=DEFER_FREE_BLOCK_SIZE,
        )
        for i in range(1, 4)
    ]
    for request in requests:
        scheduler.add_request(request)
    out0 = scheduler.schedule()
    out1 = scheduler.schedule()

    worst, trigger, tail = requests
    worst.priority, trigger.priority, tail.priority = 9, 0, 1

    # Every victim is still in flight: preempting it frees nothing this step.
    with _fail_one_allocation(scheduler, failed_call) as allocate:
        blocked = scheduler.schedule()
    assert allocate.call_count == failed_call
    assert not blocked.preempted_req_ids
    retry_trigger = requests[failed_call - 1]
    assert retry_trigger.request_id not in blocked.num_scheduled_tokens

    for output in (out0, out1, blocked):
        if output.total_num_scheduled_tokens:
            scheduler.update_from_output(output, _make_output_for(scheduler, output))

    # Once the fence has advanced, preempting the victim makes progress.
    expected_victim = worst if policy == "priority" else tail
    with _fail_one_allocation(scheduler, failed_call) as allocate:
        resumed = scheduler.schedule()

    assert allocate.call_count > failed_call
    assert expected_victim.request_id in resumed.preempted_req_ids
    assert retry_trigger.request_id in resumed.num_scheduled_tokens
    if policy == "priority":
        assert tail.request_id in resumed.num_scheduled_tokens


def test_dyntra_lb_full_pool_does_not_cascade_preempt_on_deferred_free():
    num_reqs, prompt_blocks = 4, 2
    # One extra block for the null block reserved by the block pool.
    scheduler = _create_deferring_dyntra_lb_scheduler(num_blocks=num_reqs * prompt_blocks + 1)
    pool = scheduler.kv_cache_manager.block_pool
    requests = [
        create_request(
            request_id=i,
            num_tokens=prompt_blocks * DEFER_FREE_BLOCK_SIZE,
            max_tokens=8,
            block_size=DEFER_FREE_BLOCK_SIZE,
        )
        for i in range(1, num_reqs + 1)
    ]
    for request in requests:
        scheduler.add_request(request)

    out0 = scheduler.schedule()
    assert len(out0.num_scheduled_tokens) == num_reqs
    assert pool.get_num_free_blocks() == 0

    # The prefill step is still in flight and every request needs a new block
    # for its first decode token. Without the guard the retry loop preempted
    # the whole running queue while the free-block count stayed 0.
    out1 = scheduler.schedule()
    assert not out1.preempted_req_ids
    assert len(scheduler.running) == num_reqs
    assert not scheduler.deferred_frees

    # Once the prefill output is processed, victims free their blocks at once:
    # id-4's blocks serve id-1 and id-2, and id-3 then preempts itself, the
    # same outcome as upstream's AsyncScheduler.
    scheduler.update_from_output(out0, _make_output_for(scheduler, out0))
    out2 = scheduler.schedule()
    assert out2.preempted_req_ids == {"id-3", "id-4"}
    assert set(out2.num_scheduled_tokens) == {"id-1", "id-2"}
    assert not scheduler.deferred_frees


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, AsyncDyntraLBScheduler])
@pytest.mark.parametrize("stop_state", ["running", "lb_paused", "preempted"])
def test_dyntra_final_output_releases_request(scheduler_cls, stop_state):
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls)
    request = create_request(1, num_tokens=4, max_tokens=1)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {request.request_id: 4}
    assert request.status == RequestStatus.RUNNING

    if stop_state != "running":
        scheduler.running.remove(request)
        if stop_state == "lb_paused":
            scheduler._lb_pause_request(request, time.monotonic())
            assert request in scheduler.kv_holding_waiting
        else:
            scheduler._preempt_request(request, time.monotonic())
            assert request in scheduler.waiting

    output = scheduler.update_from_output(scheduled, create_model_runner_output([request]))

    assert output[0].outputs[0].finish_reason is not None
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert not scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.deferred_waiting
    assert not scheduler._lb_paused_req_ids
    assert scheduler.num_waiting_for_streaming_input == 0
    assert not any(scheduler.kv_cache_manager.get_block_ids(request.request_id))


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, AsyncDyntraLBScheduler])
@pytest.mark.parametrize("buffered_input", [False, True])
def test_dyntra_resumable_output_preserves_session(scheduler_cls, buffered_input):
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls)
    request = create_request(1, num_tokens=4, max_tokens=1)
    request.resumable = True
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {request.request_id: 4}
    assert request.status == RequestStatus.RUNNING
    next_input = create_request(1, num_tokens=3, max_tokens=2)
    next_input.resumable = True
    if buffered_input:
        scheduler.add_request(next_input)
        assert isinstance(request.streaming_queue[0], StreamingUpdate)

    # Real check_stop marks the request finished before the parent's streaming
    # handler requeues it. Dyntra must not remove that newly retained session.
    output = scheduler.update_from_output(scheduled, create_model_runner_output([request]))
    assert output[0].outputs[0].finish_reason is not None
    assert scheduler.requests[request.request_id] is request
    assert [*scheduler.running, *scheduler.waiting, *scheduler.kv_holding_waiting] == [request]
    assert request in scheduler.kv_holding_waiting
    assert any(scheduler.kv_cache_manager.get_block_ids(request.request_id))
    assert scheduler.num_waiting_for_streaming_input == int(not buffered_input)
    assert (request in scheduler.deferred_waiting) is (not buffered_input)
    if not buffered_input:
        assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert not scheduler.schedule().num_scheduled_tokens
        scheduler.add_request(next_input)

    continuation = scheduler.schedule()
    assert request.request_id in continuation.num_scheduled_tokens
    assert [*scheduler.running, *scheduler.waiting, *scheduler.kv_holding_waiting] == [request]
    assert request.status == RequestStatus.RUNNING
    assert scheduler.num_waiting_for_streaming_input == 0
    assert request not in scheduler.deferred_waiting
    continued_output = scheduler.update_from_output(continuation, create_model_runner_output([request]))
    assert continued_output[0].outputs[0].new_token_ids == [0]

    # A non-resumable input terminates the stream after the next output token.
    scheduler.add_request(create_request(1, num_tokens=1, max_tokens=1))
    final_step = scheduler.schedule()
    scheduler.update_from_output(final_step, create_model_runner_output([request]))
    assert not scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.deferred_waiting
    assert not scheduler._lb_paused_req_ids
    assert scheduler.num_waiting_for_streaming_input == 0
    assert not any(scheduler.kv_cache_manager.get_block_ids(request.request_id))


class _CpuUvaBuffer:
    """CPU-only stand-in for patch_uva.UvaBufferWrapper when NPU hooks are absent."""

    def __init__(self, size: int | tuple[int, ...], dtype: torch.dtype):
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np = self.cpu.numpy()

    def uva(self, n: int | None = None) -> torch.Tensor:
        return self.cpu if n is None else self.cpu[:n]


def _replay_worker_request_state(req_states: RequestState, scheduler_output: Any) -> None:
    """Replay SchedulerOutput through real RequestState mirroring GPUModelRunner."""
    evicted = set(scheduler_output.finished_req_ids) | set(scheduler_output.preempted_req_ids or ())
    for req_id in sorted(evicted):
        req_states.remove_request(req_id)
    for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
        assert req_id in req_states.req_id_to_index
    for new_req in scheduler_output.scheduled_new_reqs:
        req_states.remove_request(new_req.req_id)
        req_states.add_request(
            req_id=new_req.req_id,
            prompt_len=new_req.prompt_len,
            all_token_ids=new_req.prefill_token_ids,
            num_computed_tokens=new_req.num_computed_tokens,
            max_tokens=new_req.sampling_params.max_tokens if new_req.sampling_params else 1,
        )


@pytest.mark.parametrize(
    "scheduler_cls",
    [
        DyntraLBScheduler,
        AsyncDyntraLBScheduler,
        DyntraLBRecomputeScheduler,
        AsyncDyntraLBRecomputeScheduler,
    ],
)
def test_dyntra_lb_pause_evicts_worker_request_slot_and_resumes_losslessly(scheduler_cls, monkeypatch):
    """Pausing a running request must free its MRV2 RequestState slot without freeing KV."""
    monkeypatch.setattr(buffer_utils, "UvaBuffer", _CpuUvaBuffer)
    monkeypatch.setattr(buffer_utils, "NonUvaBuffer", _CpuUvaBuffer)
    vllm_config = make_dyntra_test_config(max_num_seqs=2, max_num_batched_tokens=128, block_size=16)
    vllm_config.kv_transfer_config = None
    vllm_config.scheduler_config.async_scheduling = issubclass(scheduler_cls, AsyncScheduler)
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=scheduler_cls)
    req_states = RequestState(
        max_num_reqs=2,
        max_model_len=128,
        max_num_batched_tokens=128,
        num_speculative_steps=0,
        vocab_size=64,
        device=torch.device("cpu"),
        use_dense_all_token_ids=True,
    )

    long_req = create_request(request_id=1, num_tokens=24, max_tokens=4, block_size=16)
    scheduler.add_request(long_req)
    step1 = scheduler.schedule()
    _replay_worker_request_state(req_states, step1)
    scheduler.update_from_output(step1, create_model_runner_output([long_req]))
    assert set(req_states.req_id_to_index) == {long_req.request_id}

    preserved_blocks = scheduler.kv_cache_manager.get_blocks(long_req.request_id).get_block_ids()
    saved_computed = long_req.num_computed_tokens
    saved_tokens = list(long_req._all_token_ids)

    short_1 = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=16)
    short_2 = create_request(request_id=3, num_tokens=8, max_tokens=4, block_size=16)
    scheduler.add_request(short_1)
    scheduler.add_request(short_2)

    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [2], "in_blk": [1, 1], "freeze": False}
    step2 = scheduler.schedule()

    # Physical KV blocks stay retained while the paused request evicts its worker slot.
    assert long_req.status == RequestStatus.PREEMPTED
    assert long_req in scheduler.kv_holding_waiting
    assert scheduler.kv_cache_manager.get_blocks(long_req.request_id).get_block_ids() == preserved_blocks
    assert [r.req_id for r in step2.scheduled_new_reqs] == [short_1.request_id, short_2.request_id]
    _replay_worker_request_state(req_states, step2)
    assert long_req.request_id in step2.preempted_req_ids
    assert set(req_states.req_id_to_index) == {short_1.request_id, short_2.request_id}
    assert req_states.free_indices == []

    # Subsequent step while still paused must not re-emit eviction.
    scheduler.update_from_output(step2, create_model_runner_output([short_1, short_2]))
    assert short_1.request_id in scheduler.finished_req_ids
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
    step3 = scheduler.schedule()
    assert long_req.request_id not in step3.preempted_req_ids
    _replay_worker_request_state(req_states, step3)
    scheduler.update_from_output(step3, create_model_runner_output([short_2]))

    # Resume long_req into the slot freed by short_1 with preserved blocks and tokens.
    scheduler.modifications = None
    step4 = scheduler.schedule()
    resumed = next(r for r in step4.scheduled_new_reqs if r.req_id == long_req.request_id)
    assert resumed.block_ids == preserved_blocks
    assert resumed.num_computed_tokens == saved_computed
    assert resumed.prefill_token_ids == saved_tokens
    _replay_worker_request_state(req_states, step4)
    idx = req_states.req_id_to_index[long_req.request_id]
    assert req_states.num_computed_tokens_np[idx] == saved_computed
    assert req_states.prefill_len.np[idx] == len(saved_tokens)


def test_dyntra_lb_pause_hides_lb_paused_req_from_connectors(monkeypatch):
    """KV/EC connectors must not see LB-paused requests as KV-freeing preemptions."""
    vllm_config = make_dyntra_test_config(max_num_seqs=2, max_num_batched_tokens=128, block_size=16)
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)
    assert scheduler.connector is not None

    kv_meta_refs: list[set[str]] = []
    ec_meta_refs: list[set[str]] = []

    orig_build_kv_meta = scheduler.connector.build_connector_meta

    def _recording_build_kv_meta(scheduler_output):
        # Retain the direct reference just like AscendConnectorMetadata does.
        kv_meta_refs.append(scheduler_output.preempted_req_ids)
        return orig_build_kv_meta(scheduler_output)

    class _FakeECConnector:
        def on_new_request(self, _request) -> None:
            pass

        def build_connector_meta(self, scheduler_output):
            ec_meta_refs.append(scheduler_output.preempted_req_ids)
            return SimpleNamespace(preempted_req_ids=scheduler_output.preempted_req_ids)

        def take_unavailable_requests(self):
            return ()

        def take_events(self):
            return ()

        def update_connector_output(self, connector_output):
            del connector_output

        def get_ec_connector_stats(self):
            return None

    monkeypatch.setattr(scheduler.connector, "build_connector_meta", _recording_build_kv_meta)
    scheduler.ec_connector = _FakeECConnector()  # type: ignore[assignment]

    long_req = create_request(request_id=1, num_tokens=24, max_tokens=4, block_size=16)
    scheduler.add_request(long_req)
    step1 = scheduler.schedule()
    scheduler.update_from_output(step1, create_model_runner_output([long_req]))

    short_req = create_request(request_id=2, num_tokens=8, max_tokens=4, block_size=16)
    scheduler.add_request(short_req)
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [2], "in_blk": [1], "freeze": False}
    step2 = scheduler.schedule()

    assert long_req.request_id in step2.preempted_req_ids
    # Both snapshots and retained references inside connector metadata stay clean.
    assert kv_meta_refs[-1] is not step2.preempted_req_ids
    assert long_req.request_id not in kv_meta_refs[-1]
    assert long_req.request_id not in ec_meta_refs[-1]
    assert long_req.request_id not in step2.ec_connector_metadata.preempted_req_ids


def _make_spec_dyntra_test_config(
    *,
    speculative_method: str,
    num_speculative_tokens: int = 3,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 32,
    block_size: int = 16,
    async_scheduling: bool = False,
    policy: str = "fcfs",
    enable_chunked_prefill: bool = True,
    with_kv_transfer: bool = False,
    watermark: float | None = None,
) -> VllmConfig:
    """Create a VllmConfig with a real SpeculativeConfig for DyntraLB budget tests."""
    model_info = _fake_opt_model_info()

    def finalize_config(**kwargs):
        model_config = kwargs["model_config"]
        parallel_config = kwargs["parallel_config"]
        scheduler_config = kwargs["scheduler_config"]
        scheduler_config.async_scheduling = async_scheduling
        scheduler_config.policy = policy
        scheduler_config.enable_chunked_prefill = enable_chunked_prefill
        if not enable_chunked_prefill:
            # The longest prompt and its drafting slot must fit in a single step.
            model_config.max_model_len = max_num_batched_tokens
        if watermark is not None:
            scheduler_config.watermark = watermark
        if not with_kv_transfer:
            kwargs["kv_transfer_config"] = None
        if kwargs["speculative_config"] is None:
            with patch.object(
                ModelRegistry,
                "inspect_model_cls",
                return_value=(model_info, model_info.architecture),
            ):
                kwargs["speculative_config"] = SpeculativeConfig(
                    method=speculative_method,
                    model=model_config.model,
                    num_speculative_tokens=num_speculative_tokens,
                    target_model_config=model_config,
                    target_parallel_config=parallel_config,
                )
        return VllmConfig(**kwargs)

    with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=finalize_config):
        return create_vllm_config(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=block_size,
            speculative_method="mtp" if speculative_method == "mtp" else None,
            num_speculative_tokens=num_speculative_tokens,
        )


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, AsyncDyntraLBScheduler])
@pytest.mark.parametrize(
    ("speculative_method", "expected_draft_slots", "expected_widths"),
    [
        # draft_model adds 1 drafting slot per scheduled request:
        # 6 * (4 + 1) + (1 + 1) = 32 <= 32, leaving the 8th request unscheduled.
        ("draft_model", 1, [4, 4, 4, 4, 4, 4, 1]),
        # MTP adds 0 drafting slots: all 8 requests keep full width (32 tokens).
        ("mtp", 0, [4] * 8),
    ],
)
def test_dyntra_lb_running_input_budget_accounts_for_draft_slots(
    scheduler_cls,
    speculative_method,
    expected_draft_slots,
    expected_widths,
):
    """RUNNING scheduling must reserve max_num_new_slots_for_drafting per request."""
    vllm_config = _make_spec_dyntra_test_config(
        speculative_method=speculative_method,
        num_speculative_tokens=3,
        max_num_seqs=16,
        max_num_batched_tokens=32,
        block_size=16,
        async_scheduling=issubclass(scheduler_cls, AsyncScheduler),
    )
    assert vllm_config.speculative_config is not None
    assert vllm_config.speculative_config.max_num_new_slots_for_drafting == expected_draft_slots
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=scheduler_cls)

    reqs = [create_request(request_id=i, num_tokens=2, max_tokens=16, block_size=16) for i in range(1, 9)]
    for req in reqs:
        scheduler.add_request(req)

    # Prefill all 8 requests in one step (8 * (2 + draft_slots) <= 24 <= 32).
    prefill_output = scheduler.schedule()
    assert len(prefill_output.num_scheduled_tokens) == 8
    if not issubclass(scheduler_cls, AsyncScheduler):
        scheduler.update_from_output(prefill_output, create_model_runner_output(reqs))
        scheduler.update_draft_token_ids(DraftTokenIds([req.request_id for req in reqs], [[1, 2, 3] for _ in reqs]))

    decode_output = scheduler.schedule()

    assert decode_output.num_scheduled_tokens == {f"id-{i}": width for i, width in enumerate(expected_widths, start=1)}
    assert decode_output.total_num_scheduled_tokens == sum(expected_widths)
    expanded_rows = (
        decode_output.total_num_scheduled_tokens + len(decode_output.num_scheduled_tokens) * expected_draft_slots
    )
    assert expanded_rows <= vllm_config.scheduler_config.max_num_batched_tokens
    if expected_draft_slots > 0:
        assert reqs[-1].request_id not in decode_output.num_scheduled_tokens


def test_dyntra_lb_waiting_padded_pd_respects_input_budget(monkeypatch):
    """WAITING PD pad_spec_decode must check request_token_budget against input_budget."""
    block_size = 16
    vllm_config = _make_spec_dyntra_test_config(
        speculative_method="draft_model",
        num_speculative_tokens=3,
        max_num_seqs=16,
        max_num_batched_tokens=32,
        block_size=block_size,
        with_kv_transfer=True,
    )
    assert vllm_config.speculative_config is not None
    assert vllm_config.speculative_config.max_num_new_slots_for_drafting == 1
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)
    assert scheduler.connector is not None
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda request, num_local_tokens: (block_size, False),
    )

    for req_id in range(1, 9):
        scheduler.add_request(
            create_request(request_id=req_id, num_tokens=block_size + 1, max_tokens=16, block_size=block_size)
        )

    output = scheduler.schedule()

    # Each padded PD request consumes 4 target tokens + 1 draft slot = 5 input rows:
    # 6 requests take 30 rows; the 7th needs 4 > (32 - 30 - 1) = 1 and breaks cleanly.
    assert output.num_scheduled_tokens == {f"id-{i}": 4 for i in range(1, 7)}
    assert output.total_num_scheduled_tokens == 24
    assert all(output.scheduled_spec_decode_tokens[f"id-{i}"] == [-1, -1, -1] for i in range(1, 7))
    assert output.total_num_scheduled_tokens + len(output.num_scheduled_tokens) == 30
    assert len(scheduler.waiting) == 2


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, AsyncDyntraLBScheduler])
@pytest.mark.parametrize(("budget", "expected_width"), [(4, 1), (5, 4)])
def test_dyntra_lb_decode_progress_after_async_kv_load(scheduler_cls, budget, expected_width):
    """After a remote hit, only pad if the full decode and its draft slot can fit."""
    config = _make_spec_dyntra_test_config(
        speculative_method="draft_model",
        max_num_seqs=4,
        max_num_batched_tokens=budget,
        async_scheduling=issubclass(scheduler_cls, AsyncScheduler),
        with_kv_transfer=True,
    )
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls)
    request = create_request(request_id=1, num_tokens=17, do_remote_prefill=True, num_remote_blocks=2)
    scheduler.add_request(request)
    load = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(load, create_model_runner_output([], finished_recving={request.request_id}))

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: expected_width}
    expected_drafts = {request.request_id: [-1, -1, -1]} if expected_width == 4 else {}
    assert output.scheduled_spec_decode_tokens == expected_drafts


def test_dyntra_lb_async_kv_load_does_not_consume_input_budget():
    """A load-only request leaves all 32 input rows for the local prefill."""
    config = _make_spec_dyntra_test_config(speculative_method="draft_model", with_kv_transfer=True)
    scheduler = create_dyntra_lb_scheduler(config, DyntraLBScheduler)
    remote = create_request(request_id=1, num_tokens=17, do_remote_prefill=True, num_remote_blocks=2)
    local = create_request(request_id=2, num_tokens=31)
    scheduler.add_request(remote)
    scheduler.add_request(local)

    output = scheduler.schedule()

    assert remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert remote in scheduler.kv_holding_waiting
    assert output.num_scheduled_tokens == {local.request_id: 31}


@pytest.mark.parametrize(("budget", "expected_widths"), [(16, [15, 1, 15, 1, 1]), (17, [16, 16, 1])])
def test_dyntra_lb_mamba_prefill_progress_with_draft_slots(budget, expected_widths):
    """A sub-block prefill must advance and still stop at each Mamba cache boundary."""
    config = _make_spec_dyntra_test_config(speculative_method="draft_model", max_num_batched_tokens=budget)
    mamba = LegacyMambaSpec(block_size=16, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align")
    scheduler = create_dyntra_lb_scheduler(
        config, DyntraLBScheduler, extra_cache_groups=(KVCacheGroupSpec(["state"], mamba),)
    )
    request = create_request(request_id=1, num_tokens=33)
    scheduler.add_request(request)

    for width in expected_widths:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: width}
        if request.num_computed_tokens < request.num_prompt_tokens:
            # Intermediate prefill chunks produce no sampled token.
            feedback = create_model_runner_output([request])
            feedback.sampled_token_ids = [[]]
            scheduler.update_from_output(output, feedback)
    assert request.num_computed_tokens == request.num_prompt_tokens


@pytest.mark.parametrize(
    ("enable_chunked_prefill", "expected_scheduled"),
    [
        # Chunked prefill clips the 3rd request to input_budget - draft_slots (9)
        # and breaks before the 4th (29 + 3 = 32 <= 32).
        (True, {"id-1": 10, "id-2": 10, "id-3": 9}),
        # Non-chunked prefill stops before admitting the 3rd request (10 > 9).
        (False, {"id-1": 10, "id-2": 10}),
    ],
)
def test_dyntra_lb_waiting_prefill_respects_input_budget(enable_chunked_prefill, expected_scheduled):
    """WAITING prefill admission and chunking must respect input_budget - draft_slots."""
    vllm_config = _make_spec_dyntra_test_config(
        speculative_method="draft_model",
        num_speculative_tokens=3,
        max_num_seqs=16,
        max_num_batched_tokens=32,
        block_size=16,
        enable_chunked_prefill=enable_chunked_prefill,
    )
    assert vllm_config.speculative_config is not None
    assert vllm_config.speculative_config.max_num_new_slots_for_drafting == 1
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)

    for req_id in range(1, 5):
        scheduler.add_request(create_request(request_id=req_id, num_tokens=10, max_tokens=16, block_size=16))

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == expected_scheduled
    expanded_rows = output.total_num_scheduled_tokens + len(output.num_scheduled_tokens)
    assert expanded_rows <= vllm_config.scheduler_config.max_num_batched_tokens


def test_dyntra_lb_priority_preemption_restores_input_budget():
    """Preempting an already-scheduled RUNNING request must refund restored + draft_slots."""
    block_size = 16
    vllm_config = _make_spec_dyntra_test_config(
        speculative_method="draft_model",
        num_speculative_tokens=5,
        max_num_seqs=4,
        max_num_batched_tokens=14,
        block_size=block_size,
        policy="priority",
        watermark=0.0,
    )
    assert vllm_config.speculative_config is not None
    assert vllm_config.speculative_config.max_num_new_slots_for_drafting == 1
    # 1 null block + 4 usable blocks (one per running request before high_1 grows).
    scheduler = create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBScheduler,
        num_blocks=5,
    )

    low = create_request(request_id=1, num_tokens=2, max_tokens=16, block_size=block_size)
    low.priority = 5
    low.arrival_time = 1.0
    scheduler.add_request(low)
    step1 = scheduler.schedule()
    scheduler.update_from_output(step1, create_model_runner_output([low]))

    high_1 = create_request(request_id=2, num_tokens=6, max_tokens=16, block_size=block_size)
    high_1.priority = 0
    high_1.arrival_time = 2.0
    scheduler.add_request(high_1)
    step2 = scheduler.schedule()
    scheduler.update_from_output(step2, create_model_runner_output([low, high_1]))

    high_2 = create_request(request_id=3, num_tokens=2, max_tokens=16, block_size=block_size)
    high_2.priority = 1
    high_2.arrival_time = 3.0
    high_3 = create_request(request_id=4, num_tokens=2, max_tokens=16, block_size=block_size)
    high_3.priority = 2
    high_3.arrival_time = 4.0
    scheduler.add_request(high_2)
    scheduler.add_request(high_3)
    step3 = scheduler.schedule()
    scheduler.update_from_output(step3, create_model_runner_output([low, high_1, high_2, high_3]))

    assert scheduler.running == [low, high_1, high_2, high_3]
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0

    # Step 4: each request wants 6 target tokens (+ 1 draft slot = 7 input rows).
    # low is scheduled first (input_budget: 14 -> 7), then high_1 needs a 2nd KV
    # block (7 + 6 + 5 = 18 > 16) and preempts low, refunding 6 + 1 = 7 to
    # input_budget so high_2 keeps full width (6 + 1 = 7) while high_3 breaks cleanly.
    scheduler.update_draft_token_ids(
        DraftTokenIds(
            [low.request_id, high_1.request_id, high_2.request_id, high_3.request_id],
            [[1, 2, 3, 4, 5]] * 4,
        )
    )
    step4 = scheduler.schedule()

    assert low.status == RequestStatus.PREEMPTED
    assert low.request_id in step4.preempted_req_ids
    assert step4.num_scheduled_tokens == {
        high_1.request_id: 6,
        high_2.request_id: 6,
    }
    assert high_3.request_id not in step4.num_scheduled_tokens
    assert step4.total_num_scheduled_tokens + len(step4.num_scheduled_tokens) == 14
