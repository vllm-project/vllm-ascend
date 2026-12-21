# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import SamplingParams
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import SchedulerTransferTable
from vllm.distributed.ec_transfer.ec_events import ECStored
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager, EncoderDecoderCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import EOS_TOKEN_ID, create_model_runner_output
from vllm_ascend.core.dyntra_lb_scheduler import AsyncDyntraLBScheduler, DyntraLBScheduler
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeScheduler,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import AscendECMooncakeScheduler
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler
from vllm_ascend.utils import vllm_version_is

PROMPT_TOKENS = 32
MAX_NUM_BATCHED_TOKENS = 64
ENCODER_BUDGET = 16
BLOCK_SIZE = 16

# Every scheduler that keeps a local copy of upstream schedule().
SCHEDULER_CLASSES = [
    DyntraLBScheduler,
    AsyncDyntraLBScheduler,
    RecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    AsyncDyntraLBRecomputeScheduler,
    BalanceScheduler,
]


def _make_scheduler(scheduler_cls: type[Scheduler], *, num_blocks: int = 10000) -> Scheduler:
    config = make_dyntra_test_config(max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, block_size=BLOCK_SIZE)
    config.kv_transfer_config = None
    config.cache_config.enable_prefix_caching = False
    config.scheduler_config.async_scheduling = issubclass(scheduler_cls, AsyncScheduler)
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls, num_blocks=num_blocks)
    # Supply the encoder budget directly: these CPU tests exercise the real
    # scheduler without loading a multimodal model or running its processor.
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=ENCODER_BUDGET)
    scheduler.max_num_encoder_input_tokens = ENCODER_BUDGET
    if isinstance(scheduler, BalanceScheduler):
        # Exercise the local schedule implementation, not its super fallback.
        scheduler._balance_enabled = True
        scheduler.balance_queue = [torch.tensor([0], dtype=torch.int)]
    return scheduler


def _image_request(
    images: list[tuple[str, int]], request_id: str = "image-request", prompt_tokens: int = PROMPT_TOKENS
) -> Request:
    """Build a request whose prompt starts with the given (identifier, length) images."""
    sampling_params = SamplingParams(max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    features = []
    offset = 0
    for identifier, length in images:
        features.append(
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                modality="image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=offset, length=length),
            )
        )
        offset += length
    return Request(
        request_id=request_id,
        prompt_token_ids=[1] * prompt_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=features,
    )


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="vLLM #73393 changed encoder budget refunds on main")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_same_step_preemption_refunds_encoder_compute_budget(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls, num_blocks=9)
    scheduler.scheduler_config.long_prefill_token_threshold = BLOCK_SIZE
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.max_num_encoder_input_tokens = 2

    def image_at(request_id, offset):
        request = _image_request([(request_id, 1)], request_id, prompt_tokens=36)
        request.mm_features[0].mm_position = PlaceholderRange(offset=offset, length=1)
        return request

    victim = image_at("victim", 32)
    victim.priority = 10
    scheduler.add_request(_image_request([], "anchor", prompt_tokens=36))
    scheduler.add_request(victim)
    scheduler.schedule()
    scheduler.add_request(image_at("urgent", 16))
    scheduler.add_request(image_at("later", 16))
    scheduler.schedule()

    if isinstance(scheduler, RecomputeScheduler):
        # Successful offload keeps preemption local on the decode worker.
        scheduler.connector = MagicMock()
        scheduler.connector.has_pending_block_frees.return_value = False
        scheduler.connector.update_state_before_preempt.return_value = True

    # All three images are due. Making KV space for urgent refunds victim's encode.
    output = scheduler.schedule()
    assert victim.status == RequestStatus.PREEMPTED
    assert output.scheduled_encoder_inputs == {"urgent": [0], "later": [0]}


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="vLLM #70242 changed waiting request cleanup on main")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_failed_kv_allocation_preserves_encoder_decoder_capacity(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.is_encoder_decoder = True
    manager = EncoderDecoderCacheManager(cache_size=ENCODER_BUDGET)
    scheduler.encoder_cache_manager = manager
    request = _image_request([("encoder", ENCODER_BUDGET)])
    scheduler.add_request(request)
    with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None) as allocate:
        for _ in range(2):
            output = scheduler.schedule()
            assert request.request_id not in output.num_scheduled_tokens
            assert request in scheduler.waiting
            assert manager.num_free_slots == manager.cache_size
        assert allocate.call_count == 2


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="vLLM #70242 changed waiting request cleanup on main")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize("zero_path", ["lookahead", "unchunked_mm"])
@pytest.mark.parametrize("shared", [False, True])
def test_zero_token_request_releases_only_its_encoder_cache_hits(scheduler_cls, zero_path, shared):
    scheduler = _make_scheduler(scheduler_cls)
    manager = scheduler.encoder_cache_manager
    owner = _image_request([("cached", ENCODER_BUDGET)], "owner")
    manager.allocate(owner, 0)
    if not shared:
        manager.free(owner)

    images = [("cached", ENCODER_BUDGET)]
    if zero_path == "lookahead":
        scheduler.num_prefill_lookahead = 3
        scheduler.max_num_scheduled_tokens = 1
        blocked = _image_request(images, "blocked", prompt_tokens=ENCODER_BUDGET + 2)
    else:
        scheduler.scheduler_config.disable_chunked_mm_input = True
        scheduler.num_prefill_lookahead = 1
        scheduler.max_num_scheduled_tokens = 4
        blocked = _image_request(images + [("uncached", ENCODER_BUDGET)], "blocked")
    blocked.num_computed_tokens = ENCODER_BUDGET - 1
    successor = _image_request([("new", 1)], "successor")
    scheduler.add_request(blocked)
    scheduler.add_request(successor)

    with patch.object(manager, "check_and_update_cache", wraps=manager.check_and_update_cache) as cache_lookup:
        output = scheduler.schedule()
    cache_lookup.assert_any_call(blocked, 0)
    assert blocked in scheduler.kv_holding_waiting
    assert blocked.request_id not in output.num_scheduled_tokens
    assert blocked.request_id not in manager.request_cached_ids
    if shared:
        assert manager.cached["cached"] == {owner.request_id}
        assert successor.request_id not in output.num_scheduled_tokens
    else:
        assert "cached" not in manager.cached
        assert output.scheduled_encoder_inputs[successor.request_id] == [0]
        assert output.num_scheduled_tokens[successor.request_id] > 0


def _mooncake_consumer() -> tuple[AscendECMooncakeConnector, AscendECMooncakeScheduler]:
    """Build the real scheduler-side Mooncake consumer without a control plane."""
    consumer = AscendECMooncakeScheduler.__new__(AscendECMooncakeScheduler)
    consumer._is_producer = False
    consumer._is_consumer = True
    consumer._local_cache = set()
    consumer._failed_saves = set()
    consumer._store_candidates = []
    consumer._cross_encoder_cache = False
    consumer._pushes_to_prepare = {}
    consumer._prepared_push_transfer_ids = set()
    consumer._scheduler_pending_work = False
    consumer._push_wait_timeout = 5.0
    consumer._transfers = SchedulerTransferTable(1 << 20, 300)
    consumer._drain_pending = False
    consumer._event_ready_shards = OrderedDict()
    consumer._pending_cancels = {}
    consumer._control_executor = MagicMock()
    consumer._control_addr = ""
    consumer._drain_push_notifications = lambda: None
    consumer._note_awaiting_push = lambda *args, **kwargs: None
    consumer._store_get_enabled = False
    consumer._store_get_states = {}
    consumer._store_get_sizes = {}
    consumer._store_get_waiters = {}
    consumer._store_get_to_dispatch = {}
    consumer._store_get_to_consume = set()
    consumer._store_get_to_recompute = set()
    consumer._store_get_to_discard = set()
    connector = AscendECMooncakeConnector.__new__(AscendECMooncakeConnector)
    connector._scheduler = consumer
    connector._worker = None
    connector._closed = False
    return connector, consumer


def _offer_from_encoder(consumer: AscendECMooncakeScheduler, request: Request) -> None:
    """Record that the Encoder pushed every image of the request and can serve a load."""
    request.ec_transfer_params = {
        "ec_items": [
            {"mm_hash": feature.identifier, "transfer_id": f"xfer-{feature.identifier}"}
            for feature in request.mm_features
        ]
    }
    for feature in request.mm_features:
        consumer._transfers.observe_ready(
            ECMooncakeLoadSpec(
                mm_hash=feature.identifier,
                nbytes=64,
                shape=(feature.mm_position.length, 4),
                dtype="float16",
                transfer_id=f"xfer-{feature.identifier}",
            ),
            deadline=1e18,
        )


def _finish_prefill_chunk(scheduler: Scheduler, request: Request, scheduler_output) -> None:
    runner_output = create_model_runner_output([request])
    runner_output.sampled_token_ids = [[]]
    scheduler.update_from_output(scheduler_output, runner_output)


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Prefill hold is a vLLM main scheduler option")
@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, RecomputeScheduler, BalanceScheduler])
def test_dp_prefill_hold_defers_waiting_prefill_and_records_the_step(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    running = _image_request([], request_id="running")
    scheduler.add_request(running)
    first = scheduler.schedule()
    scheduler.update_from_output(first, create_model_runner_output([running]))
    assert running in scheduler.running and not running.is_prefill_chunk

    scheduler.prefill_hold = MagicMock(hold=True)
    waiting = _image_request([], request_id="waiting")
    scheduler.add_request(waiting)

    output = scheduler.schedule()

    assert running.request_id in output.num_scheduled_tokens
    assert waiting.request_id not in output.num_scheduled_tokens
    scheduler.prefill_hold.on_scheduled.assert_called_once_with(output, scheduler.requests)


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
@pytest.mark.parametrize("path", ["waiting", "running"])
@pytest.mark.parametrize(
    ("lookahead", "chunk_end", "expected_end", "alignment"),
    [(3, 31, 29, 1), (3, 32, 32, 1), (1, 31, 31, 1)] + ([] if vllm_version_is("0.35.0") else [(1, 31, 24, 8)]),
)
def test_prefill_chunk_reserves_mtp_lookahead(scheduler_cls, path, lookahead, chunk_end, expected_end, alignment):
    scheduler = _make_scheduler(scheduler_cls)
    if not vllm_version_is("0.35.0"):
        scheduler.prefill_chunk_alignment = alignment
    scheduler.num_prefill_lookahead = lookahead
    sampling_params = SamplingParams(max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="prefill-lookahead",
        prompt_token_ids=[1] * PROMPT_TOKENS,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    scheduler.add_request(request)

    if path == "running":
        scheduler.max_num_scheduled_tokens = 16
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {request.request_id: 16}
        _finish_prefill_chunk(scheduler, request, first)
        assert request in scheduler.running
    else:
        assert request.status == RequestStatus.WAITING

    computed_tokens = request.num_computed_tokens
    scheduler.max_num_scheduled_tokens = chunk_end - computed_tokens
    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: expected_end - computed_tokens}
    assert request.num_computed_tokens == expected_end


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Producer publication reuse was added in vLLM #71228")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize("running", [False, True], ids=["waiting", "running"])
def test_encoder_only_cache_publication_uses_scheduled_window(scheduler_cls, running):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.is_mm_encoder_only = True
    scheduler.num_prefill_lookahead = 0
    scheduler.max_num_scheduled_tokens = 8
    request = _image_request([("first", 8), ("second", 4)])
    scheduler.add_request(request)
    if running:
        first = scheduler.schedule()
        assert first.scheduled_encoder_inputs == {request.request_id: [0]}
        _finish_prefill_chunk(scheduler, request, first)
        assert request in scheduler.running

    connector = MagicMock()
    connector.get_cache_publication_rows.side_effect = lambda req, i: req.get_num_encoder_embeds(i)
    scheduler.ec_connector = connector
    start = request.num_computed_tokens
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 8}
    assert not output.scheduled_encoder_inputs
    connector.commit_cache_publication.assert_called_once_with(request, [1 if running else 0], start, start + 8)
    connector.commit_local_encode.assert_not_called()


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize("running", [False, True], ids=["waiting", "running"])
def test_mamba_alignment_limits_the_encoder_window(scheduler_cls, running):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.num_prefill_lookahead = 0
    request = _image_request([("first", 4), ("second", 4), ("third", 4)])
    scheduler.add_request(request)
    if running:
        scheduler.max_num_scheduled_tokens = 4
        first = scheduler.schedule()
        _finish_prefill_chunk(scheduler, request, first)
        assert request in scheduler.running

    scheduler.max_num_scheduled_tokens = 16
    scheduler.need_mamba_block_aligned_split = True
    with patch.object(scheduler, "_mamba_block_aligned_split", return_value=4) as align:
        output = scheduler.schedule()
    align.assert_called_once()
    assert output.num_scheduled_tokens == {request.request_id: 4}
    assert output.scheduled_encoder_inputs == {request.request_id: [1 if running else 0]}


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_encoder_budget_cannot_split_a_full_prefill(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.scheduler_config.enable_chunked_prefill = False
    scheduler.max_num_encoder_input_tokens = 4
    blocked = _image_request([("first", 4), ("second", 8)], "blocked")
    successor = _image_request([], "successor")
    scheduler.add_request(blocked)
    scheduler.add_request(successor)
    output = scheduler.schedule()
    assert blocked.request_id not in output.num_scheduled_tokens
    assert blocked.request_id not in output.scheduled_encoder_inputs
    assert output.num_scheduled_tokens[successor.request_id] == successor.num_prompt_tokens


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize("kv_holder", [False, True])
def test_stalled_encoder_request_preserves_waiting_queue(scheduler_cls, kv_holder):
    scheduler = _make_scheduler(scheduler_cls)
    assert scheduler.scheduler_config.enable_chunked_prefill is True
    scheduler.max_num_encoder_input_tokens = 0
    # Put an uncached image at the first token that still needs computation.
    images = [("prior", BLOCK_SIZE), ("next", 4)] if kv_holder else [("first", 4)]
    blocked = _image_request(images, "blocked")
    blocked.num_computed_tokens = BLOCK_SIZE if kv_holder else 0
    successor = _image_request([], "successor")
    scheduler.add_request(blocked)
    scheduler.add_request(successor)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {successor.request_id: successor.num_prompt_tokens}
    assert not output.scheduled_encoder_inputs
    assert blocked in scheduler.deferred_waiting
    assert list(scheduler.kv_holding_waiting) == ([blocked] if kv_holder else [])
    assert list(scheduler.waiting) == ([] if kv_holder else [blocked])


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_clipped_speculative_padding_schedules_one_token(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.num_spec_tokens = 3
    scheduler.num_lookahead_tokens = 3
    scheduler.need_mamba_block_aligned_split = True
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (BLOCK_SIZE, False)
    connector.update_state_after_alloc.return_value = None
    connector.build_connector_meta.return_value = None
    scheduler.connector = connector
    request = _image_request([], prompt_tokens=BLOCK_SIZE + 1)
    scheduler.add_request(request)
    with patch.object(scheduler, "_mamba_block_aligned_split", return_value=2) as align:
        output = scheduler.schedule()
    assert align.call_args.args[:2] == (request, 4)
    assert output.num_scheduled_tokens == {request.request_id: 1}
    assert request.request_id not in output.scheduled_spec_decode_tokens


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Detached prefill checkpoints are a main feature")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_cache_copies_and_checkpoints_share_one_step_fence(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    request = _image_request([])
    scheduler.add_request(request)
    fence = scheduler.sched_step_seq + 1
    manager = scheduler.kv_cache_manager
    copies = [KVCacheBlockCopy(1, 2)]
    checkpoints = {0: {request.request_id: (3, 4)}}
    copy_blocks = [object(), object()]
    checkpoint_blocks = [object()]
    with (
        patch.object(manager, "take_kv_cache_block_copies", return_value=(copies, copy_blocks)),
        patch.object(manager, "take_mamba_prefill_checkpoints", return_value=(checkpoints, checkpoint_blocks)),
        patch.object(scheduler, "_free_cow_retained_blocks") as free,
    ):
        output = scheduler.schedule()
    assert output.kv_cache_block_copies == copies
    assert output.mamba_prefill_checkpoints == checkpoints
    free.assert_called_once_with(copy_blocks + checkpoint_blocks, fence)


def _capture_encoder_refs_before_update(scheduler, request, captured):
    update = scheduler._update_after_schedule

    def record(output):
        captured.append(set(scheduler.encoder_cache_manager.get_cached_input_ids(request)))
        return update(output)

    return patch.object(scheduler, "_update_after_schedule", side_effect=record)


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_waiting_duplicate_encoder_input_keeps_cache_reference(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    request = _image_request([("shared", 4), ("shared", 4)])
    scheduler.add_request(request)

    refs_before_update: list[set[int]] = []
    with _capture_encoder_refs_before_update(scheduler, request, refs_before_update):
        output = scheduler.schedule()

    assert output.scheduled_encoder_inputs == {request.request_id: [0]}
    manager = scheduler.encoder_cache_manager
    assert refs_before_update == [{0, 1}]
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert manager.get_cached_input_ids(request) == set()


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="vLLM #72409 tracks new running encoder hits on main")
@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize("kv_exhausted", [False, True])
def test_running_zero_tokens_releases_only_new_hits(scheduler_cls, kv_exhausted):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.max_num_scheduled_tokens = 1
    scheduler.num_prefill_lookahead = 0
    manager = scheduler.encoder_cache_manager
    running = _image_request([("prior", 2), ("next", 1)], "running", prompt_tokens=4)
    scheduler.add_request(running)
    assert scheduler.schedule().num_scheduled_tokens == {"running": 1}
    assert manager.get_cached_input_ids(running) == {0}

    scheduler.num_prefill_lookahead = 1 if kv_exhausted else 3
    owner = _image_request([("next", 1)], "owner")
    manager.allocate(owner, 0)
    manager.free(owner)
    with (
        patch.object(manager, "check_and_update_cache", wraps=manager.check_and_update_cache) as lookup,
        patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None) as allocate,
        patch.object(scheduler, "_request_blocks_can_be_freed", return_value=False),
    ):
        output = scheduler.schedule()
    assert allocate.call_count == int(kv_exhausted)
    lookup.assert_any_call(running, 1)
    assert running.status == RequestStatus.RUNNING
    assert not output.num_scheduled_tokens
    assert manager.get_cached_input_ids(running) == {0}
    assert "next" in manager.freeable


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_running_duplicate_encoder_input_keeps_cache_reference(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.max_num_scheduled_tokens = 2
    request = _image_request([("first", 2), ("shared", 2), ("shared", 2)])
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert first.scheduled_encoder_inputs == {request.request_id: [0]}
    _finish_prefill_chunk(scheduler, request, first)
    assert request in scheduler.running

    scheduler.max_num_scheduled_tokens = 4
    refs_before_update: list[set[int]] = []
    with (
        patch.object(scheduler, "_allocate_encoder_inputs", wraps=scheduler._allocate_encoder_inputs) as allocate,
        _capture_encoder_refs_before_update(scheduler, request, refs_before_update),
    ):
        output = scheduler.schedule()

    assert output.scheduled_encoder_inputs == {request.request_id: [1]}
    if vllm_version_is("0.35.0"):
        allocate.assert_called_once_with(request, [1], [2])
    else:
        allocate.assert_called_once_with(request, [1], [], [2], [])
    assert {1, 2} <= refs_before_update[0]


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_consumed_cpu_encoder_input_is_released(scheduler_cls):
    """The worker drops its pixels once the placeholder range is confirmed."""
    scheduler = _make_scheduler(scheduler_cls)
    request = _image_request([("image", 8)])
    payload = request.mm_features[0].data
    scheduler.add_request(request)

    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {request.request_id: PROMPT_TOKENS}
    assert prefill.scheduled_encoder_inputs == {request.request_id: [0]}
    # The placeholder range is still in flight, so the worker keeps its payload.
    assert prefill.encoder_input_updates == {}

    scheduler.update_from_output(prefill, create_model_runner_output([request]))
    decode = scheduler.schedule()
    assert decode.encoder_input_updates == {request.request_id: {0: None}}
    # EngineCore keeps the original payload for replay.
    assert request.mm_features[0].data is payload

    scheduler.update_from_output(decode, create_model_runner_output([request]))
    assert scheduler.schedule().encoder_input_updates == {}


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_preempted_request_reinstalls_cpu_encoder_input(scheduler_cls):
    """A resumed request gets its pixels back and releases them again."""
    scheduler = _make_scheduler(scheduler_cls)
    request = _image_request([("image", 8)])
    payload = request.mm_features[0].data
    scheduler.add_request(request)

    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, create_model_runner_output([request]))
    decode = scheduler.schedule()
    assert decode.encoder_input_updates == {request.request_id: {0: None}}
    scheduler.update_from_output(decode, create_model_runner_output([request]))

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    resumed = scheduler.schedule()
    assert resumed.scheduled_new_reqs[0].mm_features[0].data is payload
    assert resumed.encoder_input_updates == {}

    scheduler.update_from_output(resumed, create_model_runner_output([request]))
    assert scheduler.schedule().encoder_input_updates == {request.request_id: {0: None}}


def _loads(scheduler_output) -> list[str]:
    return [spec.mm_hash for spec in scheduler_output.ec_connector_metadata.loads]


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_running_request_reloads_evicted_encoder_output(scheduler_cls):
    """An output evicted between prefill chunks is loaded before the chunk uses it.

    Mooncake still reports the request's own reservation as available, so
    without the running check the chunk is scheduled as an external load that
    no worker load serves, and the model runner raises "Encoder cache miss".
    """
    scheduler = _make_scheduler(scheduler_cls)
    connector, consumer = _mooncake_consumer()
    scheduler.ec_connector = connector
    images = [("first", 2), ("second", 2)]
    # An earlier request left both outputs in the local encoder cache.
    earlier = _image_request(images, request_id="earlier-request")
    for input_id in range(len(images)):
        scheduler.encoder_cache_manager.allocate(earlier, input_id)
    scheduler.encoder_cache_manager.free(earlier)
    consumer._local_cache.update(identifier for identifier, _ in images)
    request = _image_request(images)
    _offer_from_encoder(consumer, request)
    scheduler.add_request(request)

    scheduler.max_num_scheduled_tokens = 2
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {request.request_id: 2}
    assert _loads(first) == []
    _finish_prefill_chunk(scheduler, request, first)

    # Another allocation evicts "second" before the next chunk reaches it.
    assert scheduler.encoder_cache_manager.can_allocate(
        _image_request([("other", ENCODER_BUDGET - 2)], request_id="other-request"), 0, ENCODER_BUDGET, 0
    )
    connector.build_connector_meta(
        SimpleNamespace(
            free_encoder_mm_hashes=scheduler.encoder_cache_manager.get_freed_mm_hashes(),
            preempted_req_ids=set(),
        )
    )

    scheduler.max_num_scheduled_tokens = 4
    deferred = scheduler.schedule()
    assert request.request_id not in deferred.num_scheduled_tokens
    assert _loads(deferred) == ["second"]

    consumer._transfers.complete_load("second")
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {request.request_id: 4}
    assert request.request_id not in resumed.scheduled_encoder_inputs


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_resumed_waiting_request_loads_encoder_output_first(scheduler_cls):
    """A waiting request with computed tokens, as after a streaming-input chunk."""
    scheduler = _make_scheduler(scheduler_cls)
    connector, consumer = _mooncake_consumer()
    scheduler.ec_connector = connector
    request = _image_request([("first", 2), ("second", 2)])
    _offer_from_encoder(consumer, request)
    scheduler.add_request(request)
    request.num_computed_tokens = 2

    deferred = scheduler.schedule()
    assert request.request_id not in deferred.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING
    assert _loads(deferred) == ["second"]

    consumer._transfers.complete_load("second")
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {request.request_id: PROMPT_TOKENS - 2}
    assert request.request_id not in resumed.scheduled_encoder_inputs


def _priority_mm_step(
    cls: type[Scheduler],
    specs: list[tuple[str, str | None, int, float]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_once: bool,
    connector: MagicMock | None = None,
):
    cfg = make_dyntra_test_config(max_num_seqs=4, max_num_batched_tokens=len(specs) * BLOCK_SIZE, block_size=BLOCK_SIZE)
    cfg.scheduler_config.policy = "priority"
    cfg.kv_transfer_config = None
    if cls is BalanceScheduler:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}
    s = create_dyntra_lb_scheduler(cfg, scheduler_cls=cls, num_blocks=64)
    s.encoder_cache_manager = EncoderCacheManager(cache_size=32, enable_events=True)
    s.max_num_encoder_input_tokens = 32
    if isinstance(s, BalanceScheduler):
        s._balance_enabled = True
        s.balance_queue = [torch.tensor([0], dtype=torch.int)]
    if connector is not None:
        s.connector = connector

    reqs = []
    for rid, img, prio, arr in specs:
        req = _image_request([(img, 8)] if img else [], request_id=rid, prompt_tokens=2 * BLOCK_SIZE)
        if req.mm_features:
            req.mm_features[0].mm_position = PlaceholderRange(offset=BLOCK_SIZE, length=8)
        req.priority, req.arrival_time = prio, arr
        reqs.append(req)
    s.scheduler_config.long_prefill_token_threshold = BLOCK_SIZE
    for req in reqs:
        s.add_request(req)
    out1 = s.schedule()
    ro = create_model_runner_output(reqs)
    ro.sampled_token_ids = [[] for _ in reqs]
    s.update_from_output(out1, ro)
    s.scheduler_config.long_prefill_token_threshold = 0
    s.running = list(reqs)

    orig, failed, trigger = s.kv_cache_manager.allocate_slots, False, reqs[-1]

    def fail_alloc(req, *args, **kwargs):
        nonlocal failed
        if req is trigger and (not fail_once or not failed):
            failed = True
            return None
        return orig(req, *args, **kwargs)

    monkeypatch.setattr(s.kv_cache_manager, "allocate_slots", fail_alloc)
    return s, reqs, s.schedule()


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_priority_preempt_encoder_rollback_shared_and_exclusive(scheduler_cls, monkeypatch):
    # Shared image: abort rollback so concurrent request B never hits Encoder cache miss.
    s, (req_a, req_b, req_c), out = _priority_mm_step(
        scheduler_cls,
        [("req-a", "img-shared", 10, 1.0), ("req-b", "img-shared", 5, 2.0), ("req-c", None, 1, 3.0)],
        monkeypatch,
        fail_once=False,
    )
    assert req_a in s.running and out.scheduled_encoder_inputs == {req_a.request_id: [0]}
    assert req_b.request_id in out.num_scheduled_tokens and req_c.request_id not in out.num_scheduled_tokens
    assert out.encoder_cache_epoch == s._encoder_cache_epoch and out.encoder_cache_events is not None
    assert any(isinstance(ev, ECStored) and "img-shared" in ev.mm_hashes for ev in out.encoder_cache_events)
    assert s.encoder_cache_manager.num_free_slots == s.encoder_cache_manager.cache_size - 8

    # Exclusive image: rollback succeeds, ECStored event discarded, and subsequent lookup misses cache.
    s2, (req_x, req_y), out2 = _priority_mm_step(
        scheduler_cls, [("req-x", "img-excl", 10, 1.0), ("req-y", None, 1, 2.0)], monkeypatch, fail_once=True
    )
    assert req_x not in s2.running and req_x.request_id not in out2.scheduled_encoder_inputs
    assert req_y.request_id in out2.num_scheduled_tokens and "img-excl" not in s2.encoder_cache_manager.cached
    assert out2.encoder_cache_events is None and out2.encoder_cache_epoch == s2._encoder_cache_epoch
    assert s2.encoder_cache_manager.num_free_slots == s2.encoder_cache_manager.cache_size
    assert not s2.encoder_cache_manager.check_and_update_cache(_image_request([("img-excl", 8)], request_id="req-z"), 0)


@pytest.mark.parametrize("mode", ["recompute_return_p", "fine_grained_tp_abort"])
def test_recompute_priority_encoder_rollback_no_double_free(mode, monkeypatch):
    conn = MagicMock()
    conn.get_num_new_matched_tokens.return_value = (0, False)
    conn.update_state_before_preempt.return_value = False
    conn.has_pending_block_frees.return_value = False
    conn.request_finished.return_value = (False, None)
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config",
        lambda: SimpleNamespace(
            finegrained_tp_config=SimpleNamespace(requires_graph=lambda _c: mode == "fine_grained_tp_abort")
        ),
    )
    s, (req_x, _), out = _priority_mm_step(
        RecomputeScheduler,
        [("req-x", "img-recomp", 10, 1.0), ("req-y", None, 1, 2.0)],
        monkeypatch,
        fail_once=True,
        connector=conn,
    )
    assert req_x not in s.running and req_x.request_id not in out.scheduled_encoder_inputs
    assert "img-recomp" not in s.encoder_cache_manager.cached and out.encoder_cache_events is None
    assert s.encoder_cache_manager.num_free_slots == s.encoder_cache_manager.cache_size
    if mode == "recompute_return_p":
        assert [info.request_id for info in (out.recomputed_reqs or ())] == [req_x.request_id]
    else:
        assert req_x.status == RequestStatus.FINISHED_ABORTED and out.recomputed_reqs is None
