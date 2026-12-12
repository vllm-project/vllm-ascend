# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lease completed Mooncake pushes until the model thread installs them."""

from __future__ import annotations

import socket
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import ConsumerReservationState
from vllm.logger import logger

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_protocol import (
    MAX_PACKET_BYTES,
    ClaimSpec,
    decode_claims,
    encode_reply,
)

if TYPE_CHECKING:
    import torch
    from vllm.distributed.ec_transfer.ec_connector.mooncake.memory import MemoryAllocation, ResidentLease
    from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import ConsumerReservationManager

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
        AscendECMooncakeConnectorMetadata,
    )
    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadGeneration

_MAX_STAGED_CLAIMS = 256
_SOCKET_TIMEOUT_SECONDS = 0.1


class LocalClaimReceiver:
    """Accept local PP0 claims without touching the model thread's cache."""

    def __init__(self, address: str, rank: int, reservations: ConsumerReservationManager) -> None:
        self._reservations = reservations
        self._memory = reservations._memory
        self._staged: dict[int, tuple[LoadGeneration, ResidentLease[MemoryAllocation]]] = {}
        self._highwater = 0
        self._address = address
        self._stop = threading.Event()
        with ExitStack() as resources:
            self._socket = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            endpoint = f"{address}.{rank}"
            self._socket.bind(endpoint)
            resources.callback(Path(endpoint).unlink, missing_ok=True)
            self._socket.settimeout(_SOCKET_TIMEOUT_SECONDS)
            self._thread = threading.Thread(target=self._listen, daemon=True, name="ec-mooncake-claim")
            self._thread.start()
            self._resources = resources.pop_all()

    def _listen(self) -> None:
        while not self._stop.is_set():
            try:
                data, sender = self._socket.recvfrom(MAX_PACKET_BYTES + 1)
            except TimeoutError:
                continue
            except OSError:
                return
            if sender != self._address:
                continue
            try:
                specs = decode_claims(data)
            except ValueError:
                continue
            try:
                numbers = [spec.generation.number for spec in specs if self._stage(spec)]
                self._socket.sendto(encode_reply(specs[0].generation.number, numbers), self._address)
            except OSError:
                # A lost reply still has matching ordered metadata.
                continue
            except Exception:
                logger.exception("Disabling Mooncake local claims after a staging error")
                return

    def _stage(self, spec: ClaimSpec) -> bool:
        generation = spec.generation
        key = generation.mm_hash
        number = generation.number
        with self._memory.lock:
            if number <= self._highwater or number in self._staged or len(self._staged) >= _MAX_STAGED_CLAIMS:
                return False
            record = self._reservations.status(generation.transfer_id)
            if (
                record is None
                or record.state is not ConsumerReservationState.READY
                or record.mm_hash != key
                or record.allocation is None
                or record.lease is not None
                or record.writer_id
                or record.expires_at <= time.monotonic()
                or record.shape != spec.shape
                or record.dtype != spec.dtype
                or record.allocation.tensor.nbytes != spec.nbytes
                or self._memory._residents.get(key) is not None
                # A previous ordered load could publish another private write
                # for this hash before the claimed tensor is installed.
                or any(
                    other != generation.transfer_id and self._reservations._records[other].mm_hash == key
                    for other in self._reservations._active_ids
                )
            ):
                return False
            # Only a fresh, private write is eligible. Swap take's cache pin
            # for an independent lease before a concurrent free can retire it.
            allocation = self._reservations.take(generation.transfer_id, key)
            lease = self._memory.acquire_cached(key, record.shape, allocation.tensor.dtype)
            if lease is None or lease.value is not allocation:
                raise RuntimeError("Mooncake claim could not lease its own allocation")
            self._memory._residents.retire(key)
            self._staged[number] = (generation, lease)
            return True

    def install(
        self,
        metadata: AscendECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor],
        completed: set[str],
    ) -> AscendECMooncakeConnectorMetadata:
        """Consume matching leases before model execution, including on ACK loss."""
        handled: set[str] = set()
        with self._memory.lock:
            for generation in metadata.load_generations.values():
                self._highwater = max(self._highwater, generation.number)
                held = self._staged.pop(generation.number, None)
                if held is None:
                    continue
                known, lease = held
                key = generation.mm_hash
                allocation = lease.value
                if (
                    known != generation
                    or self._memory._residents.get(key) is not allocation
                    or encoder_cache.get(key, allocation.tensor) is not allocation.tensor
                ):
                    self._memory.release_cached(lease)
                    raise RuntimeError("Mooncake claim does not match the ordered load")
                self._memory.publish(key, allocation, lease)
                encoder_cache[key] = allocation.tensor
                completed.add(key)
                handled.add(generation.transfer_id)

            # Every attempted claim travels in its own ordered step, even
            # when cancelled. Never expire a lease promised to a future step.
            for generation in metadata.claim_discards:
                self._highwater = max(self._highwater, generation.number)
            for number in tuple(self._staged):
                if number <= self._highwater:
                    _, lease = self._staged.pop(number)
                    self._memory.release_cached(lease)

        if not handled:
            return metadata
        remaining = replace(metadata)
        remaining.loads = [spec for spec in metadata.loads if spec.transfer_id not in handled]
        return remaining

    def close(self) -> None:
        """Stop receiving before returning uninstalled leases to the pool."""
        self._stop.set()
        self._thread.join()
        with self._memory.lock:
            for _, lease in self._staged.values():
                self._memory.release_cached(lease)
            self._staged.clear()
        self._resources.close()
