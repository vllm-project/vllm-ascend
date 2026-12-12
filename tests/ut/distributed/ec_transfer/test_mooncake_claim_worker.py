# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as upstream_scheduler
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import ConsumerReservationManager
from vllm.v1.outputs import ECConnectorOutput

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import claim_worker, scheduler
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
    AscendECMooncakeConnectorMetadata,
    AscendECMooncakeWorkerMetadata,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_protocol import (
    ClaimSpec,
    decode_reply,
    encode_claims,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_scheduler import LocalClaimClient
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import (
    LoadAckMailbox,
    LoadAckTransferTable,
    LoadGeneration,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import (
    AscendConsumerMemoryPool,
    AscendContiguousAllocator,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import AscendECMooncakeWorker

_SIZE = 256
_SPEC = ClaimSpec(LoadGeneration(1, "transfer", "image"), _SIZE, (_SIZE,), "uint8")


@pytest.fixture
def worker(request):
    worker = object.__new__(AscendECMooncakeWorker)
    worker._consumer_rank_resolved = worker._is_receiving_rank = True
    worker._tp_rank = 0
    worker._buffer_device = "cpu"
    worker._transfer = MagicMock()
    worker._transfer.register_memory.return_value = 0
    capacity = getattr(request, "param", _SIZE)
    pool = AscendConsumerMemoryPool(capacity, worker._transfer, AscendContiguousAllocator(capacity))
    pool.prepare(torch.device("cpu"))
    worker._consumer_memory = pool
    worker._reservations = ConsumerReservationManager(pool, lease_ttl=300, tombstone_limit=64)
    worker._loaded_generations, worker._failed_load_generations = set(), set()
    worker._completed_loads, worker._failed_loads = set(), set()
    try:
        yield worker
    finally:
        if worker._claim_receiver is not None:
            worker._claim_receiver.close()


def _reserve(worker):
    record, write = worker._reservations.reserve("transfer", "image", _SIZE, (_SIZE,), "uint8", torch.uint8)
    assert write and record.allocation is not None
    record.allocation.tensor.fill_(13)
    return record


def _ready(worker):
    record = _reserve(worker)
    assert worker._reservations.complete("transfer", record.reservation_id) == (True, True)
    return record


def _metadata(address):
    return AscendECMooncakeConnectorMetadata(
        claim_address=address,
        loads=[ECMooncakeLoadSpec("image", _SIZE, (_SIZE,), "uint8", "transfer", False)],
        load_generations={"transfer": _SPEC.generation},
    )


@pytest.fixture
def peer(worker):
    with TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as peer:
        address = f"{directory}/claim"
        peer.bind(address)
        peer.settimeout(2)
        worker.start_load_caches(AscendECMooncakeConnectorMetadata(claim_address=address), {})
        yield peer


def _claim(peer, *specs):
    address = peer.getsockname() + ".0"
    peer.sendto(encode_claims(list(specs)), address)
    data, sender = peer.recvfrom(4096)
    assert sender == address
    ticket, numbers = decode_reply(data)
    assert ticket == specs[0].generation.number
    return numbers


def _reclaim(worker):
    return worker._consumer_memory.reclaim_and_allocate(_SIZE, (_SIZE,), torch.uint8)


def _consumer(*, pp=1, tp=1, pcp=1, claim=None, ack=None, kv_role="kv_producer", ec_role="ec_consumer"):
    config = SimpleNamespace(
        ec_transfer_config=ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role=ec_role),
        kv_transfer_config=SimpleNamespace(kv_role=kv_role) if kv_role else None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_index=0,
            data_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        model_config=None,
    )
    overrides = {}
    if claim is not None:
        overrides["enable_ec_mooncake_early_claim"] = claim
    if ack is not None:
        overrides["enable_ec_mooncake_early_load_ack"] = ack
    options = SchedulerConfig.from_additional_config({"scheduler_config": overrides} if overrides else {})
    with (
        patch.object(upstream_scheduler, "ensure_mooncake_available"),
        patch.object(scheduler, "init_ascend_config", return_value=SimpleNamespace(scheduler_config=options)),
    ):
        return scheduler.AscendECMooncakeScheduler(config)


@pytest.mark.parametrize("pp", [1, 2, 3, 4])
def test_local_loads_default_to_claim_and_pipeline_ack(pp):
    with closing(_consumer(pp=pp, tp=2)) as consumer:
        assert consumer._claim_client is not None
        assert (consumer._load_ack_mailbox is not None) == (pp > 1)
        assert consumer._load_ack_transfers is consumer._transfers


@pytest.mark.parametrize("pp", [1, 2])
@pytest.mark.parametrize("claim", [False, True])
@pytest.mark.parametrize("ack", [False, True])
def test_claim_is_independent_of_pipeline_ack(pp, claim, ack):
    with closing(_consumer(pp=pp, tp=2, claim=claim, ack=ack)) as consumer:
        use_ack = ack and pp > 1
        assert (consumer._load_ack_mailbox is not None) == use_ack
        assert (consumer._claim_client is not None) == claim
        assert isinstance(consumer._transfers, LoadAckTransferTable) == (use_ack or claim)
        if claim:
            endpoint = Path(consumer._claim_client.address)
            assert endpoint.is_socket()
    if claim:
        assert not endpoint.exists()


@pytest.mark.parametrize(
    "settings",
    [
        {"pp": 2, "kv_role": "kv_consumer"},
        {"pp": 2, "kv_role": None},
        {"ec_role": "ec_producer"},
        {"ec_role": "ec_both"},
        {"pp": 2, "pcp": 2},
    ],
)
def test_local_loads_require_dedicated_prefill_with_unique_tp_ranks(settings):
    with closing(_consumer(**settings)) as consumer:
        assert consumer._claim_client is None
        assert consumer._load_ack_mailbox is None
        assert consumer._load_ack_transfers is None


@pytest.mark.parametrize("fail_ack", [False, True])
def test_unavailable_local_channel_preserves_the_other_one(fail_ack):
    channel = "LoadAckMailbox" if fail_ack else "LocalClaimClient"
    with patch.object(scheduler, channel, side_effect=OSError), closing(_consumer(pp=2)) as consumer:
        assert (consumer._claim_client is not None) == fail_ack
        assert (consumer._load_ack_mailbox is not None) != fail_ack
        assert consumer._load_ack_transfers is consumer._transfers


def test_pp1_claim_socket_error_keeps_unversioned_path():
    with patch.object(scheduler, "LocalClaimClient", side_effect=OSError), closing(_consumer()) as consumer:
        assert consumer._claim_client is None
        assert consumer._load_ack_transfers is None
        assert not isinstance(consumer._transfers, LoadAckTransferTable)


@pytest.mark.parametrize("mode", ["ready", "cold", "budget_exhausted", "missing_rank"])
def test_pp1_claim_and_ordered_fallback(worker, mode):
    request = SimpleNamespace(
        request_id="request",
        mm_features=[SimpleNamespace(identifier="image", mm_position=SimpleNamespace(offset=0, length=8))],
        ec_transfer_params={"ec_items": [{"transfer_id": "transfer", "mm_hash": "image"}]},
    )
    step = SimpleNamespace(free_encoder_mm_hashes=[], preempted_req_ids=set())
    cache = {}
    tp = 2 if mode == "missing_rank" else 1
    with closing(_consumer(tp=tp)) as consumer, patch.object(consumer._event_inbox, "drain", return_value=[]):
        # A worker learns the local address from the first ordered step.
        if mode != "cold":
            worker.start_load_caches(consumer.build_connector_meta(step), cache)
        consumer._claim_client._budget = 0.0 if mode == "budget_exhausted" else 1.0
        tensor = _ready(worker).allocation.tensor
        spec = _metadata(None).loads[0]
        consumer._transfers.observe_ready(spec, deadline=1e18)
        assert consumer.ensure_cache_available(request, 0) == (mode == "ready")
        assert not cache
        metadata = consumer.build_connector_meta(step)
        assert metadata.loads == [spec]
        assert metadata.load_ack_address is None
        assert metadata.load_generations == {"transfer": _SPEC.generation}
        with patch(f"{AscendECMooncakeWorker.__module__}.send_load_acks") as send:
            worker.start_load_caches(metadata, cache)
            send.assert_not_called()
        assert cache["image"] is tensor and torch.all(tensor == 13)
        assert worker._loaded_generations == {_SPEC.generation}
        # Even a load that never attempted a claim must finish via its own generation.
        result = AscendECMooncakeWorkerMetadata(loaded_generations=worker._loaded_generations)
        if mode == "missing_rank":
            incomplete = result.aggregate(AscendECMooncakeWorkerMetadata())
            consumer.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=incomplete))
            assert not consumer.ensure_cache_available(request, 0)
            result = result.aggregate(result)
        consumer.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=result))
        assert consumer.ensure_cache_available(request, 0)
        assert not consumer.build_connector_meta(step).loads


def test_claim_survives_same_step_release_and_installs_the_original_tensor(worker):
    table = LoadAckTransferTable(_SIZE, 300, 1)
    spec = _metadata(None).loads[0]
    table.observe_ready(spec, deadline=1e18)
    table.begin_load("image", "transfer", "request", deadline=1e18)
    tensor = _ready(worker).allocation.tensor
    with closing(LoadAckMailbox()) as mailbox, closing(LocalClaimClient(mailbox.address, 1, table)) as client:
        worker.start_load_caches(AscendECMooncakeConnectorMetadata(claim_address=client.address), {})
        client._budget = 1.0
        assert client.try_claim("request", {"transfer": "image"})
        table.release_ready("image", now=1)
        assert table.get("transfer").spec.local
        assert not table.take_loads_to_dispatch()
        metadata = AscendECMooncakeConnectorMetadata(freed=["image"])
        client.finish_step(metadata)
        assert metadata.loads == [spec]
        assert metadata.load_generations == {"transfer": _SPEC.generation}
        cache = {}
        worker.start_load_caches(metadata, cache)
        assert cache["image"] is tensor and torch.all(tensor == 13)


@pytest.mark.parametrize("cancel", [True, False])
def test_silent_peer_falls_back_without_reissuing_the_load(cancel):
    table = LoadAckTransferTable(_SIZE, 300, 1)
    spec = _metadata(None).loads[0]
    table.observe_ready(spec, deadline=1e18)
    table.begin_load("image", "transfer", "request", deadline=1e18)
    with closing(LoadAckMailbox()) as mailbox, closing(LocalClaimClient(mailbox.address, 1, table)) as client:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as silent:
            silent.bind(f"{client.address}.0")
            assert not client.try_claim("other", {"transfer": "image"})
            assert not client.try_claim("request", {"transfer": "image"})
            assert client._budget <= 0
        if cancel:
            assert table.cancel("transfer", now=1)
        dispatched = table.take_loads_to_dispatch()
        metadata = AscendECMooncakeConnectorMetadata(loads=[record.spec for record in dispatched])
        client.finish_step(metadata)
        if cancel:
            assert not metadata.loads and not metadata.load_generations
            assert metadata.claim_discards == [_SPEC.generation]
        else:
            assert metadata.loads == [spec]
            assert metadata.load_generations == {"transfer": _SPEC.generation}
            assert not client.try_claim("request", {"transfer": "image"})


def test_partial_claim_still_installs_once_and_sends_ordered_ack(worker, peer):
    tensor = _ready(worker).allocation.tensor
    missing = replace(_SPEC, generation=LoadGeneration(2, "missing", "other"))
    with patch.object(worker._reservations, "take", wraps=worker._reservations.take) as take:
        assert _claim(peer, missing, _SPEC) == [1]
        assert _claim(peer, _SPEC) == []
        worker._consumer_memory.retire_stale({}, freed=["image"])
        assert _reclaim(worker) is None
        cache = {}
        metadata = replace(_metadata(peer.getsockname()), load_ack_address="ack", freed=["image"])
        with patch(f"{AscendECMooncakeWorker.__module__}.send_load_acks") as ack:
            worker.start_load_caches(metadata, cache)
            ack.assert_called_once_with("ack", 0, [_SPEC.generation])
        take.assert_called_once_with("transfer", "image")
    assert cache["image"] is tensor and torch.all(tensor == 13)
    assert worker._loaded_generations == {_SPEC.generation}
    assert not worker._failed_load_generations
    assert _reclaim(worker) is None
    worker._consumer_memory.retire_stale({}, freed=["image"])
    assert _reclaim(worker) is not None
    assert worker._consumer_memory.drain_reclaimed_generations() == {_SPEC.generation}


def test_invalid_sender_shape_dtype_size_or_state_cannot_take_a_push(worker, peer):
    record = _reserve(worker)
    assert _claim(peer, _SPEC) == []
    worker._reservations.complete("transfer", record.reservation_id)
    endpoint = peer.getsockname() + ".0"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as stranger:
        stranger.sendto(encode_claims([_SPEC]), endpoint)
    peer.sendto(b"bad", endpoint)
    assert (
        _claim(
            peer,
            replace(_SPEC, generation=LoadGeneration(1, "transfer", "wrong")),
            replace(_SPEC, shape=(1, _SIZE)),
            replace(_SPEC, nbytes=1),
            replace(_SPEC, dtype="int8"),
        )
        == []
    )
    record.expires_at = 0
    assert _claim(peer, _SPEC) == []
    assert worker._reservations.status("transfer") is record


@pytest.mark.parametrize("discard", [True, False])
def test_discard_or_shutdown_releases_uninstalled_lease(worker, peer, discard):
    _ready(worker)
    assert _claim(peer, _SPEC) == [1]
    if discard:
        metadata = AscendECMooncakeConnectorMetadata(
            claim_address=peer.getsockname(), claim_discards=[_SPEC.generation]
        )
        worker.start_load_caches(metadata, {})
    else:
        worker._claim_receiver.close()
        assert not Path(peer.getsockname() + ".0").exists()
    assert _reclaim(worker) is not None


def test_late_claim_cannot_take_reused_transfer_after_discard(worker, peer):
    worker.start_load_caches(AscendECMooncakeConnectorMetadata(claim_discards=[_SPEC.generation]), {})
    _ready(worker)
    assert _claim(peer, _SPEC) == []
    assert _claim(peer, replace(_SPEC, generation=LoadGeneration(2, "transfer", "image"))) == [2]


@pytest.mark.parametrize("worker", [2 * _SIZE], indirect=True)
def test_two_private_writes_for_one_hash_stay_ordered(worker, peer):
    previous, write = worker._reservations.reserve("older", "image", _SIZE, (_SIZE,), "uint8", torch.uint8)
    assert write and previous.allocation is not None
    tensor = previous.allocation.tensor
    assert worker._reservations.complete("older", previous.reservation_id) == (True, True)
    _ready(worker)
    assert _claim(peer, _SPEC) == []
    cache = {}
    older = ECMooncakeLoadSpec("image", _SIZE, (_SIZE,), "uint8", "older", False)
    worker.start_load_caches(AscendECMooncakeConnectorMetadata(loads=[older]), cache)
    worker.start_load_caches(_metadata(peer.getsockname()), cache)
    assert cache["image"] is tensor
    assert worker._loaded_generations == {_SPEC.generation}


def test_shared_resident_stays_on_ordered_path(worker, peer):
    _ready(worker)
    allocation = worker._reservations.take("transfer", "image")
    record, write = worker._reservations.reserve("transfer", "image", _SIZE, (_SIZE,), "uint8", torch.uint8)
    assert not write and record.lease is not None
    assert _claim(peer, _SPEC) == []
    cache = {}
    worker.start_load_caches(_metadata(peer.getsockname()), cache)
    assert cache["image"] is allocation.tensor


def test_conflicting_generation_cannot_install_a_staged_tensor(worker, peer):
    _ready(worker)
    assert _claim(peer, _SPEC) == [1]
    metadata = _metadata(peer.getsockname())
    metadata.load_generations = {"other": LoadGeneration(1, "other", "image")}
    cache = {}
    with pytest.raises(RuntimeError, match="does not match the ordered load"):
        worker.start_load_caches(metadata, cache)
    assert cache == {}
    assert _reclaim(worker) is not None


def test_backpressure_keeps_push_available_for_regular_load(worker, peer, monkeypatch):
    monkeypatch.setattr(claim_worker, "_MAX_STAGED_CLAIMS", 0)
    tensor = _ready(worker).allocation.tensor
    assert _claim(peer, _SPEC) == []
    cache = {}
    worker.start_load_caches(_metadata(peer.getsockname()), cache)
    assert cache["image"] is tensor


@pytest.mark.parametrize("address", [None, "/no-such-directory/claim"])
def test_disabled_or_unavailable_endpoint_uses_ordered_load(worker, address):
    tensor = _ready(worker).allocation.tensor
    cache = {}
    worker.start_load_caches(_metadata(address), cache)
    assert cache["image"] is tensor
    assert worker._claim_receiver is None


def test_later_pipeline_stage_does_not_bind(worker):
    worker._is_receiving_rank = False
    with patch(f"{AscendECMooncakeWorker.__module__}.LocalClaimReceiver") as receiver:
        worker.start_load_caches(_metadata("unused"), {})
        receiver.assert_not_called()
