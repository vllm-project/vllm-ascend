# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
from struct import Struct
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import ConsumerReservationManager
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import SchedulerTransferState

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
    AscendECMooncakeConnectorMetadata,
    AscendECMooncakeWorkerMetadata,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import (
    LoadAckMailbox,
    LoadAckTransferTable,
    LoadGeneration,
    send_load_acks,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import (
    AscendConsumerMemoryPool,
    AscendContiguousAllocator,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import AscendECMooncakeWorker, ECMooncakeWorker


def _spec(transfer_id: str, mm_hash: str = "image", *, local: bool = False) -> ECMooncakeLoadSpec:
    return ECMooncakeLoadSpec(mm_hash, 4, (1,), "float32", transfer_id, local)


def _dispatch(table: LoadAckTransferTable, transfer_id: str, deadline: float = 20) -> LoadGeneration:
    spec = _spec(transfer_id)
    table.observe_ready(spec, deadline=deadline)
    assert table.begin_load(spec.mm_hash, spec.transfer_id, "request", deadline=deadline) is not None
    (record,) = table.take_loads_to_dispatch()
    return table.register_load(record.spec)


def test_early_ack_requires_all_distinct_receiving_ranks():
    table = LoadAckTransferTable(32, 60, shards=2)
    generation = _dispatch(table, "transfer")
    mailbox = LoadAckMailbox()
    peer = LoadAckMailbox()
    try:
        send_load_acks(mailbox.address, 0, [generation, generation])
        send_load_acks(mailbox.address, 2, [generation])
        send_load_acks(peer.address, 1, [generation])
        assert [table.acknowledge(number, rank, now=1) for number, rank in mailbox.drain()] == [None, None, None]
        assert table.get("transfer").state is SchedulerTransferState.LOADING
        send_load_acks(mailbox.address, 1, [generation])
        assert [table.acknowledge(number, rank, now=2) for number, rank in mailbox.drain()] == [generation]
        assert table.get("transfer").state is SchedulerTransferState.READY
        assert not table.apply_result(generation, failed=False, now=3)
    finally:
        mailbox.close()
        peer.close()
    send_load_acks(mailbox.address, 0, [generation])


def test_batched_acks_cover_both_ranks_in_one_burst():
    mailbox = LoadAckMailbox()
    try:
        for rank in range(2):
            send_load_acks(mailbox.address, rank, (LoadGeneration(i, str(i), str(i)) for i in range(1, 66)))
        assert list(mailbox.drain()) == [(i, rank) for rank in range(2) for i in range(1, 66)]
    finally:
        mailbox.close()


def test_batched_acks_reject_malformed_packets_and_accept_single_records():
    mailbox = LoadAckMailbox()
    record = Struct("!QI").pack(7, 1)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.sendto(record + b"x", mailbox.address)
            sender.sendto(record * 33, mailbox.address)
            sender.sendto(record, mailbox.address)
        assert list(mailbox.drain()) == [(7, 1)]
    finally:
        mailbox.close()


def test_batched_acks_bound_each_poll_without_splitting_a_packet():
    mailbox = LoadAckMailbox.__new__(LoadAckMailbox)
    mailbox._receiver = MagicMock()
    record = Struct("!QI").pack(7, 1)
    mailbox._receiver.recv.side_effect = [record, *([record * 32] * 8), BlockingIOError()]
    assert list(mailbox.drain()) == [(7, 1)] * 225
    assert list(mailbox.drain()) == [(7, 1)] * 32


@pytest.mark.parametrize("expired", [False, True])
def test_late_outcomes_cannot_apply_to_a_retried_hash(expired):
    table = LoadAckTransferTable(32, 60, shards=2)
    old = _dispatch(table, "old")
    table.acknowledge(old.number, 0, now=1)
    if expired:
        assert table.expire(21, 32)[0].transfer_id == "old"
        now = 22
    else:
        assert table.cancel("old", now=2)
        now = 3
    new = _dispatch(table, "new", deadline=40)
    assert table.acknowledge(old.number, 1, now=now) is None
    assert not table.apply_result(old, failed=True, now=now)
    assert not table.apply_result(old, failed=False, now=now)
    assert table.get("new").state is SchedulerTransferState.LOADING
    assert table.apply_result(new, failed=True, now=now)
    assert table.acknowledge(new.number, 1, now=now + 1) is None
    assert table.get("new").state is SchedulerTransferState.FAILED


def test_reclaim_does_not_invalidate_a_new_load_of_the_same_hash():
    table = LoadAckTransferTable(32, 60, shards=1)
    old = _dispatch(table, "old")
    assert table.apply_result(old, failed=False, now=1)
    table.release_ready("image", now=2)
    assert table.get("old").state is SchedulerTransferState.RESIDENT
    new = _dispatch(table, "new")
    assert table.acknowledge(new.number, 0, now=3) == new
    table.reclaim_generation(old, now=4)
    table.reclaim("image", now=4)
    assert table.get("old").state is SchedulerTransferState.EXPIRED
    assert table.get("new").spec is not None
    table.release_ready("image", now=5)
    record = table.begin_load("image", "new", "request", deadline=20)
    assert record.spec.local
    table.take_loads_to_dispatch()
    reload = table.register_load(record.spec)
    assert table.acknowledge(reload.number, 0, now=6) is None
    assert not table.apply_result(new, failed=False, now=6)
    assert table.apply_result(reload, failed=False, now=6)
    table.reclaim_generation(new, now=7)
    assert record.spec is not None


def test_ordered_worker_metadata_aggregates_by_generation():
    first = LoadGeneration(1, "transfer", "image")
    latest = LoadGeneration(2, "transfer", "image")
    left = AscendECMooncakeWorkerMetadata(loaded_generations={first, latest}, reclaimed_generations={first})
    right = AscendECMooncakeWorkerMetadata(loaded_generations={latest}, failed_load_generations={first})
    aggregated = left.aggregate(right)
    assert aggregated.loaded_generations == {latest}
    assert aggregated.failed_load_generations == {first}
    assert aggregated.reclaimed_generations == {first}


def test_ordered_ack_can_win_before_timeout_is_applied():
    table = LoadAckTransferTable(32, 60, shards=1)
    generation = _dispatch(table, "transfer")
    assert table.acknowledge(generation.number, 0, now=21) is None
    assert table.apply_result(generation, failed=False, now=21)


def test_worker_acknowledges_remote_tensor_after_cache_installation():
    loads = [
        _spec("fresh", "fresh"),
        _spec("cached", "cached"),
        _spec("failed", "failed"),
        _spec("local", "local", local=True),
    ]
    generations = {
        spec.transfer_id: LoadGeneration(i, spec.transfer_id, spec.mm_hash) for i, spec in enumerate(loads, 1)
    }
    metadata = AscendECMooncakeConnectorMetadata(loads=loads, load_ack_address="socket", load_generations=generations)
    cache = {"cached": torch.empty(1)}
    worker = object.__new__(AscendECMooncakeWorker)
    worker._is_receiving_rank = True
    worker._tp_rank = 1
    worker._consumer_memory = MagicMock()
    worker._consumer_memory.record_load_generation.return_value = True
    worker._loaded_generations = set()
    worker._failed_load_generations = set()

    def load(_, encoder_cache):
        encoder_cache["fresh"] = torch.ones(1)
        encoder_cache["local"] = torch.ones(1)
        worker._completed_loads = {"fresh", "cached", "local"}
        worker._failed_loads = {"failed"}

    def send(address, rank, installed):
        assert address == "socket" and rank == 1
        assert cache["fresh"].item() == 1
        assert installed == [generations["fresh"]]

    with (
        patch.object(ECMooncakeWorker, "start_load_caches", side_effect=load),
        patch(f"{AscendECMooncakeWorker.__module__}.send_load_acks", side_effect=send) as emitter,
    ):
        worker.start_load_caches(metadata, cache)
    emitter.assert_called_once()
    assert worker._loaded_generations == {generations[key] for key in ("fresh", "cached", "local")}
    assert worker._failed_load_generations == {generations["failed"]}
    assert not worker._completed_loads and not worker._failed_loads


def test_receive_pool_reports_the_generation_of_the_evicted_allocation():
    capacity = 4096
    transfer = MagicMock()
    transfer.register_memory.return_value = 0
    pool = AscendConsumerMemoryPool(capacity, transfer, AscendContiguousAllocator(capacity))
    pool.prepare(torch.device("cpu"))
    first = pool.try_allocate(capacity, (capacity,), torch.uint8)
    assert first is not None
    pool.publish("image", first, pin=False)
    old = LoadGeneration(1, "old", "image")
    pool.record_load_generation(old, first.tensor)
    second = pool.reclaim_and_allocate(capacity, (capacity,), torch.uint8)
    assert second is not None
    pool.publish("image", second)
    pool.record_load_generation(LoadGeneration(2, "new", "image"), second.tensor)
    assert pool.drain_reclaimed() == set()
    assert pool.drain_reclaimed_generations() == {old}
    assert pool.drain_reclaimed_generations() == set()


def test_older_bare_reclaim_does_not_relabel_a_pinned_allocation():
    capacity = 4096
    transfer = MagicMock()
    transfer.register_memory.return_value = 0
    pool = AscendConsumerMemoryPool(capacity, transfer, AscendContiguousAllocator(capacity))
    pool.prepare(torch.device("cpu"))
    first = pool.try_allocate(capacity, (capacity,), torch.uint8)
    pool.publish("image", first, pin=False)
    new = pool.reclaim_and_allocate(capacity, (capacity,), torch.uint8)
    assert new is not None
    pool.publish("image", new)
    generation = LoadGeneration(2, "new", "image")
    pool.record_load_generation(generation, new.tensor)
    assert pool.reclaim_and_allocate(capacity, (capacity,), torch.uint8) is None
    assert pool.drain_reclaimed_generations() == set()
    pool.publish("image", new, pin=False)
    assert pool.reclaim_and_allocate(capacity, (capacity,), torch.uint8) is not None
    assert pool.drain_reclaimed() == {"image"}
    assert pool.drain_reclaimed_generations() == {generation}


@pytest.mark.parametrize("writer_outcome", ["ready", "cancelled", "expired"])
def test_duplicate_writer_does_not_replace_a_pinned_tensor(writer_outcome):
    nbytes = 256
    shape = (nbytes,)
    transfer = MagicMock()
    transfer.register_memory.return_value = 0
    pool = AscendConsumerMemoryPool(2 * nbytes, transfer, AscendContiguousAllocator(2 * nbytes))
    pool.prepare(torch.device("cpu"))
    reservations = ConsumerReservationManager(pool, lease_ttl=300, tombstone_limit=64)

    def reserve(transfer_id):
        record, write = reservations.reserve(transfer_id, "image", nbytes, shape, "uint8", torch.uint8)
        assert record is not None
        return record, write

    first, write = reserve("first")
    assert write and first.allocation is not None
    first.allocation.tensor.fill_(11)
    assert reservations.complete("first", first.reservation_id) == (True, True)
    duplicate, write = reserve("duplicate")
    assert write and duplicate.allocation is not None
    duplicate.allocation.tensor.fill_(11)
    duplicate_offset = duplicate.allocation.offset
    follower, write = reserve("follower")
    assert not write and follower.writer_id == "duplicate"

    pinned = reservations.take("first", "image")
    generation = LoadGeneration(1, "first", "image")
    assert pool.record_load_generation(generation, pinned.tensor)
    if writer_outcome == "cancelled":
        assert reservations.cancel("duplicate", duplicate.reservation_id)
    elif writer_outcome == "expired":
        duplicate.expires_at = 0
        reservations.expire()
    assert pool.try_allocate(nbytes, shape, torch.uint8) is None

    writer_ready = writer_outcome == "ready"
    assert reservations.complete("duplicate", duplicate.reservation_id) == (True, writer_ready)
    assert follower.allocation is pinned and follower.lease is not None
    if writer_ready:
        assert duplicate.allocation is pinned and duplicate.lease is not follower.lease
        assert reservations.cancel("duplicate", duplicate.reservation_id)
    assert reservations.take("follower", "image") is pinned

    unrelated = pool.try_allocate(nbytes, shape, torch.uint8)
    assert unrelated is not None and unrelated.offset == duplicate_offset
    unrelated.tensor.fill_(99)
    assert torch.all(pinned.tensor == 11)
    assert pool.reclaim_and_allocate(nbytes, shape, torch.uint8) is None
    assert pool.drain_reclaimed_generations() == set()

    pool.retire_stale({}, freed=["image"])
    reclaimed = pool.reclaim_and_allocate(nbytes, shape, torch.uint8)
    assert reclaimed is not None and reclaimed.offset == pinned.offset
    assert pool.drain_reclaimed_generations() == {generation}
