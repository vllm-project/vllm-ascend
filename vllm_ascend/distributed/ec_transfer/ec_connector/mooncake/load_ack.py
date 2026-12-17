# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local notifications for encoder-cache loads confirmed by all receiving ranks."""

from __future__ import annotations

import socket
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransfer,
    SchedulerTransferState,
    SchedulerTransferTable,
)

_ACK = Struct("!QI")
_MAX_ACKS_PER_DATAGRAM = 32
_MAX_DATAGRAM_BYTES = _MAX_ACKS_PER_DATAGRAM * _ACK.size
_MAX_ACKS_PER_POLL = 256
_RECLAIMABLE = (SchedulerTransferState.READY, SchedulerTransferState.RESIDENT)


@dataclass(frozen=True)
class LoadGeneration:
    """Identify one dispatched load, including reloads of a resident item."""

    number: int
    transfer_id: str
    mm_hash: str


class LoadAckMailbox:
    """Receive best-effort local ACKs within a single scheduler incarnation."""

    def __init__(self) -> None:
        # The private directory gives each DP scheduler a fresh address and
        # limits access to its own worker processes on the same host.
        with ExitStack() as resources:
            directory = resources.enter_context(TemporaryDirectory(prefix="vllm-ec-ack-"))
            self.address = str(Path(directory) / "ack")
            self._receiver = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            self._receiver.setblocking(False)
            self._receiver.bind(self.address)
            self._resources = resources.pop_all()

    def drain(self) -> Iterator[tuple[int, int]]:
        """Yield a bounded number of valid generation/rank messages."""
        # Leave room for a whole datagram so the budget never splits a batch.
        remaining = _MAX_ACKS_PER_POLL
        while remaining >= _MAX_ACKS_PER_DATAGRAM:
            try:
                # One extra byte detects truncation even at a record boundary.
                data = self._receiver.recv(_MAX_DATAGRAM_BYTES + 1)
            except OSError:
                return
            if not data or len(data) % _ACK.size:
                remaining -= 1
                continue
            remaining -= len(data) // _ACK.size
            yield from _ACK.iter_unpack(data)

    def close(self) -> None:
        self._resources.close()


def send_load_acks(address: str, rank: int, generations: Iterable[LoadGeneration]) -> None:
    """Send readiness without blocking a model worker on the scheduler."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.setblocking(False)
            # A large multimodal step can exhaust the datagram queue before
            # other TP ranks send their ACKs. Batch only within this worker call.
            packet = bytearray()
            for generation in generations:
                packet.extend(_ACK.pack(generation.number, rank))
                if len(packet) == _MAX_DATAGRAM_BYTES:
                    sender.sendto(packet, address)
                    packet = bytearray()
            if packet:
                sender.sendto(packet, address)
    except OSError:
        # The regular result carries the same generation even if a worker is
        # on another host or the local socket has no space.
        pass


@dataclass
class _PendingLoad:
    generation: LoadGeneration
    ranks: set[int] = field(default_factory=set)


class LoadAckTransferTable(SchedulerTransferTable):
    """Apply early and ordered outcomes to the load that produced them."""

    def __init__(self, resident_capacity: int, tombstone_ttl: float, shards: int) -> None:
        super().__init__(resident_capacity, tombstone_ttl)
        self._shards = shards
        self._next_generation = count(1)
        self._generations: dict[str, LoadGeneration] = {}
        self._pending: dict[int, _PendingLoad] = {}

    def queued_remote_load(self, transfer_id: str, mm_hash: str, request_id: str) -> ECMooncakeLoadSpec | None:
        """Exclude prior steps, resident reloads and upstream hash-based substitutions."""
        record = self.get(transfer_id)
        if (
            record is None
            or record.state is not SchedulerTransferState.LOADING
            or transfer_id not in self._loads_to_dispatch
            or record.mm_hash != mm_hash
            or record.request_id != request_id
            or record.spec is None
            or record.spec.local
        ):
            return None
        return record.spec

    def register_load(self, spec: ECMooncakeLoadSpec) -> LoadGeneration:
        generation = LoadGeneration(next(self._next_generation), spec.transfer_id, spec.mm_hash)
        self._generations[spec.transfer_id] = generation
        if not spec.local:
            self._pending[generation.number] = _PendingLoad(generation)
        return generation

    def acknowledge(self, number: int, rank: int, now: float) -> LoadGeneration | None:
        pending = self._pending.get(number)
        if pending is None or not 0 <= rank < self._shards:
            return None
        pending.ranks.add(rank)
        generation = pending.generation
        record = self._record_for(generation)
        if (
            len(pending.ranks) == self._shards
            and record is not None
            and (record.deadline is None or record.deadline > now)
            and self.apply_result(generation, failed=False, now=now)
        ):
            return generation
        return None

    def _record_for(self, generation: LoadGeneration) -> SchedulerTransfer | None:
        if self._generations.get(generation.transfer_id) != generation:
            return None
        return self.get(generation.transfer_id)

    def apply_result(self, generation: LoadGeneration, *, failed: bool, now: float) -> bool:
        record = self._record_for(generation)
        if record is None or record.state is not SchedulerTransferState.LOADING:
            return False
        self._transition(record, SchedulerTransferState.FAILED if failed else SchedulerTransferState.READY, now=now)
        return True

    def _transition(self, record: SchedulerTransfer, state: SchedulerTransferState, now: float | None = None) -> None:
        if record.state is SchedulerTransferState.LOADING and state is not SchedulerTransferState.LOADING:
            generation = self._generations.get(record.transfer_id)
            if generation is not None:
                self._pending.pop(generation.number, None)
        super()._transition(record, state, now)

    def _remove(self, transfer_id: str) -> None:
        generation = self._generations.pop(transfer_id, None)
        if generation is not None:
            self._pending.pop(generation.number, None)
        super()._remove(transfer_id)

    def _reclaim_record(self, record: SchedulerTransfer, now: float) -> None:
        if record.state is SchedulerTransferState.READY:
            record.spec = None
        elif record.state is SchedulerTransferState.RESIDENT:
            self._transition(record, SchedulerTransferState.EXPIRED, now=now)

    def reclaim_generation(self, generation: LoadGeneration, now: float) -> None:
        record = self._record_for(generation)
        if record is not None:
            self._reclaim_record(record, now)

    def reclaim(self, mm_hash: str, now: float) -> None:
        # Legacy reports cannot invalidate a newer versioned load of this hash.
        for record in self.records_for_hash(mm_hash, _RECLAIMABLE):
            if record.transfer_id not in self._generations:
                self._reclaim_record(record, now)
