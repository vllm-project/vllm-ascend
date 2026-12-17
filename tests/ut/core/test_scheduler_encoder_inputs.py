# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
from collections import OrderedDict
from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import SamplingParams
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import SchedulerTransferState, SchedulerTransferTable
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager, EncoderDecoderCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import Request, RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import EOS_TOKEN_ID, create_model_runner_output
from vllm_ascend.ascend_config import SchedulerConfig as AscendSchedulerConfig
from vllm_ascend.core.dyntra_lb_scheduler import AsyncDyntraLBScheduler, DyntraLBScheduler
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeScheduler,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import scheduler as mooncake_scheduler
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import AscendECMooncakeWorkerMetadata
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_protocol import decode_claims, encode_reply
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_scheduler import LocalClaimClient
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadAckMailbox, LoadAckTransferTable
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


def _make_scheduler(scheduler_cls: type[Scheduler]) -> Scheduler:
    config = make_dyntra_test_config(max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, block_size=BLOCK_SIZE)
    config.kv_transfer_config = None
    config.cache_config.enable_prefix_caching = False
    config.scheduler_config.async_scheduling = issubclass(scheduler_cls, AsyncScheduler)
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls)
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
    images: list[tuple[str, int]],
    request_id: str = "image-request",
    prompt_tokens: int = PROMPT_TOKENS,
    *,
    text_prefix_tokens: int = 0,
) -> Request:
    """Build a prompt with the given images after an optional text prefix."""
    sampling_params = SamplingParams(max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    features = []
    offset = text_prefix_tokens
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
    consumer._text_prefix_window = 0
    consumer._store_get_enabled = False
    consumer._store_get_states = {}
    consumer._store_get_sizes = {}
    consumer._store_get_waiters = {}
    consumer._store_get_to_dispatch = {}
    consumer._store_get_to_consume = set()
    consumer._store_get_to_recompute = set()
    consumer._store_get_to_discard = set()
    consumer._pool_full_transfers = OrderedDict()
    consumer._pool_full_requests = set()
    consumer._load_ack_mailbox = None
    consumer._load_ack_transfers = None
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


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Check the main scheduler full-prefill admission path")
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


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, RecomputeScheduler])
def test_clipped_speculative_padding_schedules_one_token(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    scheduler.num_spec_tokens = 3
    scheduler.need_mamba_block_aligned_split = True
    request = _image_request([], prompt_tokens=1)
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


@pytest.mark.parametrize("confirmed", [0, 1, 2])
def test_ec_claim_keeps_ordered_load_and_only_admits_fully_confirmed_requests(confirmed):
    scheduler = _make_scheduler(DyntraLBScheduler)
    connector, consumer = _mooncake_consumer()
    scheduler.ec_connector = connector
    table = LoadAckTransferTable(1 << 20, 300, 2)
    consumer._transfers = consumer._load_ack_transfers = table
    request = _image_request([("first", 8), ("second", 8)])
    _offer_from_encoder(consumer, request)
    scheduler.add_request(request)

    with ExitStack() as stack:
        mailbox = stack.enter_context(closing(LoadAckMailbox()))
        client = stack.enter_context(closing(LocalClaimClient(mailbox.address, 2, table)))
        consumer._load_ack_mailbox = mailbox
        consumer._claim_client = client
        client._budget = 1.0
        peers = [stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)) for _ in range(2)]
        for rank, peer in enumerate(peers):
            peer.settimeout(1)
            peer.bind(f"{client.address}.{rank}")
        peers[0].sendto(encode_reply(1, [1, 2]), client.address)
        peers[0].sendto(encode_reply(1, [1, 2]), client.address)  # Duplicate rank.
        peers[1].sendto(encode_reply(0, [1, 2]), client.address)  # Stale ticket.
        peers[1].sendto(encode_reply(1, [1, 2][:confirmed]), client.address)
        output = scheduler.schedule()
        for peer in peers:
            assert [spec.generation.number for spec in decode_claims(peer.recv(4096))] == [1, 2]
        assert (request.request_id in output.num_scheduled_tokens) == (confirmed == 2)
        assert sorted(_loads(output)) == ["first", "second"]
        metadata = output.ec_connector_metadata
        assert metadata.claim_address == client.address
        assert metadata.load_ack_address == mailbox.address
        assert {tid: g.number for tid, g in metadata.load_generations.items()} == {"xfer-first": 1, "xfer-second": 2}
        assert not metadata.claim_discards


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


@pytest.mark.parametrize(("enabled", "lookahead", "expected_window"), [(False, 1, 0), (True, 1, 65), (True, 3, 67)])
def test_ec_text_prefix_uses_prefill_lookahead(enabled, lookahead, expected_window):
    config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(ec_connector_extra_config={}),
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=64),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, pipeline_parallel_size=1),
        num_speculative_tokens=3,
        num_prefill_lookahead_tokens=lookahead,
    )
    ascend_config = SimpleNamespace(
        scheduler_config=AscendSchedulerConfig.from_additional_config(
            # Isolate the prefix window from local image reservations.
            {
                "scheduler_config": {
                    "enable_ec_mooncake_text_prefix_overlap": enabled,
                    "enable_ec_mooncake_early_claim": False,
                }
            }
        )
    )

    def init_upstream(consumer, _config):
        consumer._is_producer = False
        consumer._is_consumer = True
        consumer._cross_encoder_cache = False

    with (
        patch.object(mooncake_scheduler.ECMooncakeScheduler, "__init__", init_upstream),
        patch.object(mooncake_scheduler, "init_ascend_config", return_value=ascend_config),
    ):
        consumer = AscendECMooncakeScheduler(config)

    assert consumer._text_prefix_window == expected_window


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
@pytest.mark.parametrize("allow_text_prefix", [False, True], ids=["default", "enabled"])
def test_ec_text_prefix_waits_for_all_workers_before_scheduling_image(scheduler_cls, allow_text_prefix):
    scheduler = _make_scheduler(scheduler_cls)
    chunk_tokens = 8
    window_tokens = chunk_tokens + 1
    scheduler.scheduler_config.long_prefill_token_threshold = chunk_tokens
    scheduler.max_num_scheduled_tokens = chunk_tokens
    connector, consumer = _mooncake_consumer()
    if allow_text_prefix:
        consumer._text_prefix_window = window_tokens
    scheduler.ec_connector = connector
    request = _image_request([("image", 2)], text_prefix_tokens=window_tokens)
    _offer_from_encoder(consumer, request)
    scheduler.add_request(request)

    first = scheduler.schedule()
    assert _loads(first) == ["image"]
    assert consumer._transfers.has_state("image", (SchedulerTransferState.LOADING,))
    if not allow_text_prefix:
        assert not first.num_scheduled_tokens
        assert request.num_computed_tokens == 0
        return

    # The guard's conservative window ends exactly at the image placeholder.
    assert first.num_scheduled_tokens == {request.request_id: chunk_tokens}
    assert not first.scheduled_encoder_inputs
    _finish_prefill_chunk(scheduler, request, first)
    assert request.num_computed_tokens == chunk_tokens

    deferred = scheduler.schedule()
    assert not deferred.num_scheduled_tokens
    assert _loads(deferred) == []

    loaded_rank = AscendECMooncakeWorkerMetadata(loaded={"image"})
    partial = create_model_runner_output([])
    partial.ec_connector_output = ECConnectorOutput(
        ec_connector_worker_meta=loaded_rank.aggregate(AscendECMooncakeWorkerMetadata())
    )
    scheduler.update_from_output(deferred, partial)
    still_deferred = scheduler.schedule()
    assert not still_deferred.num_scheduled_tokens
    assert consumer._transfers.has_state("image", (SchedulerTransferState.LOADING,))

    complete = create_model_runner_output([])
    complete.ec_connector_output = ECConnectorOutput(ec_connector_worker_meta=loaded_rank.aggregate(loaded_rank))
    scheduler.update_from_output(still_deferred, complete)
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {request.request_id: chunk_tokens}
    assert request.request_id not in resumed.scheduled_encoder_inputs


@pytest.mark.parametrize("scheduler_cls", SCHEDULER_CLASSES)
def test_ec_ready_prefix_waits_only_for_the_images_in_its_window(scheduler_cls):
    scheduler = _make_scheduler(scheduler_cls)
    chunk_tokens = 8
    scheduler.scheduler_config.long_prefill_token_threshold = chunk_tokens
    scheduler.max_num_scheduled_tokens = chunk_tokens
    connector, consumer = _mooncake_consumer()
    consumer._text_prefix_window = chunk_tokens + 1
    scheduler.ec_connector = connector
    request = _image_request([("first", 2), ("later", 2)])
    request.mm_features[1].mm_position = PlaceholderRange(offset=chunk_tokens + 1, length=2)
    _offer_from_encoder(consumer, request)
    scheduler.add_request(request)

    pending = scheduler.schedule()
    assert not pending.num_scheduled_tokens
    assert _loads(pending) == ["first", "later"]
    loaded = AscendECMooncakeWorkerMetadata(loaded={"first"})
    partial = create_model_runner_output([])
    partial.ec_connector_output = ECConnectorOutput(
        ec_connector_worker_meta=loaded.aggregate(AscendECMooncakeWorkerMetadata())
    )
    scheduler.update_from_output(pending, partial)
    waiting = scheduler.schedule()
    assert not waiting.num_scheduled_tokens
    assert _loads(waiting) == []

    complete = create_model_runner_output([])
    complete.ec_connector_output = ECConnectorOutput(ec_connector_worker_meta=loaded.aggregate(loaded))
    scheduler.update_from_output(waiting, complete)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {request.request_id: chunk_tokens}
    assert request.request_id not in first.scheduled_encoder_inputs
    assert _loads(first) == []
    assert consumer._transfers.has_state("later", (SchedulerTransferState.LOADING,))
    _finish_prefill_chunk(scheduler, request, first)

    blocked = scheduler.schedule()
    assert not blocked.num_scheduled_tokens
    assert _loads(blocked) == []
    consumer._transfers.complete_load("later")
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {request.request_id: chunk_tokens}
    assert request.request_id not in resumed.scheduled_encoder_inputs


@pytest.mark.parametrize("source", ["local", "ready"])
def test_ec_ready_prefix_checks_lookahead_rewind_and_cache_eviction(source):
    connector, consumer = _mooncake_consumer()
    request = _image_request([("first", 2), ("later", 2)])
    request.mm_features[1].mm_position = PlaceholderRange(offset=9, length=2)
    _offer_from_encoder(consumer, request)
    if source == "local":
        consumer._local_cache.add("first")
    assert not consumer.ensure_cache_available(request, 0)
    consumer._transfers.take_loads_to_dispatch()
    if source == "ready":
        consumer._transfers.complete_load("first")
    # With overlap disabled, the outstanding second image blocks both paths.
    assert not consumer.ensure_cache_available(request, 0)
    consumer._text_prefix_window = 9
    assert consumer.ensure_cache_available(request, 0)
    consumer._text_prefix_window = 10
    assert not consumer.ensure_cache_available(request, 0)

    # A running request can pass a rewound position for output placeholders.
    consumer._text_prefix_window = 9
    request.num_computed_tokens = 1
    assert not consumer.ensure_cache_available(request, 0)
    request.num_computed_tokens = 0
    connector.build_connector_meta(SimpleNamespace(free_encoder_mm_hashes=["first"], preempted_req_ids=set()))
    assert not consumer.ensure_cache_available(request, 0)
    assert [r.mm_hash for r in consumer._transfers.take_loads_to_dispatch()] == ["first"]


@pytest.mark.parametrize("failure_before_request", [False, True])
def test_ec_pool_full_fails_the_waiting_request(failure_before_request):
    scheduler = _make_scheduler(DyntraLBScheduler)
    connector, consumer = _mooncake_consumer()
    del consumer._note_awaiting_push
    consumer._text_prefix_window = 9
    scheduler.ec_connector = connector
    request = _image_request([("image", 2)], text_prefix_tokens=4)
    request.ec_transfer_params = {"ec_items": [{"mm_hash": "image", "transfer_id": "rejected"}]}

    rejection = AscendECMooncakeWorkerMetadata(pool_full_transfers={("rejected", "image")})
    output = ECConnectorOutput(ec_connector_worker_meta=AscendECMooncakeWorkerMetadata().aggregate(rejection))
    if failure_before_request:
        consumer.update_connector_output(output)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert not scheduled.num_scheduled_tokens

    if not failure_before_request:
        runner_output = create_model_runner_output([])
        runner_output.ec_connector_output = output
        scheduler.update_from_output(scheduled, runner_output)
        assert request.status != RequestStatus.FINISHED_ERROR
        # At the next decision even a safe text-only chunk must not start.
        consumer._text_prefix_window = 1
        scheduled = scheduler.schedule()
        assert not scheduled.num_scheduled_tokens

    scheduler.update_from_output(scheduled, create_model_runner_output([]))
    assert request.status == RequestStatus.FINISHED_ERROR
    assert not consumer._pool_full_requests


def test_ec_pool_full_preserves_an_alternate_transfer_and_matches_image():
    _, consumer = _mooncake_consumer()
    del consumer._note_awaiting_push
    request = _image_request([("image", 2)])
    request.ec_transfer_params = {"ec_items": [{"transfer_id": "rejected"}]}
    wrong_image = AscendECMooncakeWorkerMetadata(pool_full_transfers={("rejected", "unrelated-image")})
    consumer.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=wrong_image))
    assert not consumer.ensure_cache_available(request, 0)
    assert consumer._transfers.get("rejected").state is SchedulerTransferState.WAITING_EVENT
    assert not consumer.take_unavailable_requests()

    _offer_from_encoder(consumer, _image_request([("image", 2)], request_id="alternate"))
    rejection = AscendECMooncakeWorkerMetadata(pool_full_transfers={("rejected", "image")})
    consumer.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=rejection))
    assert not consumer.ensure_cache_available(request, 0)
    assert consumer._transfers.get("xfer-image").state is SchedulerTransferState.LOADING
    assert not consumer.take_unavailable_requests()
