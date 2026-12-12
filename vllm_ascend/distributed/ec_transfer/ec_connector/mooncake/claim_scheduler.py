# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional pre-dispatch claims of cold Mooncake loads on local PP0 ranks."""

import select
import socket
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeLoadSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import SchedulerTransferState

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import AscendECMooncakeConnectorMetadata
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_protocol import (
    MAX_CLAIMS,
    MAX_PACKET_BYTES,
    ClaimSpec,
    decode_reply,
    encode_claims,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadAckTransferTable, LoadGeneration

# Bound host-side waiting across the entire scheduling step, including retries.
_STEP_BUDGET_S = 0.004


class LocalClaimClient:
    """Bind a private claim endpoint, sharing the ACK directory when available."""

    def __init__(self, ack_address: str | None, shards: int, table: LoadAckTransferTable) -> None:
        with ExitStack() as resources:
            if ack_address is None:
                directory = resources.enter_context(TemporaryDirectory(prefix="vllm-ec-claim-"))
                self.address = str(Path(directory) / "claim")
            else:
                self.address = ack_address + ".claim"
            self._sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            self._sock.setblocking(False)
            self._sock.bind(self.address)
            self._resources = resources.pop_all()
        self._peers = {f"{self.address}.{rank}": rank for rank in range(shards)}
        self._table = table
        self._issued: dict[str, tuple[LoadGeneration, ECMooncakeLoadSpec]] = {}
        self._confirmed: set[int] = set()
        self._budget = _STEP_BUDGET_S

    def close(self) -> None:
        self._resources.close()

    def try_claim(self, request_id: str, transfers: dict[str, str]) -> bool:
        """Offer only loads already queued for this request by the normal EC gate."""
        if self._budget <= 0 or len(self._issued) >= MAX_CLAIMS:
            return False
        start = time.monotonic()
        claims = []
        for tid, key in transfers.items():
            if tid in self._issued:
                continue
            spec = self._table.queued_remote_load(tid, key, request_id)
            if spec is None:
                continue
            generation = self._table.register_load(spec)
            self._issued[tid] = generation, spec
            claims.append(ClaimSpec(generation, spec.nbytes, tuple(spec.shape), spec.dtype))
            if len(self._issued) == MAX_CLAIMS:
                break
        if not claims:
            return False
        try:
            return self._exchange(claims, start + self._budget)
        except (OSError, ValueError, OverflowError):
            # Some ranks may have accepted the claim. Always send the same
            # generation in model metadata, even on partial delivery or timeout.
            return False
        finally:
            self._budget -= time.monotonic() - start

    def _exchange(self, claims: list[ClaimSpec], deadline: float) -> bool:
        packet = encode_claims(claims)
        if len(packet) > MAX_PACKET_BYTES:
            return False
        for address in self._peers:
            self._sock.sendto(packet, address)
        ticket = claims[0].generation.number
        offered = {c.generation.number for c in claims}
        pending = self._peers.copy()
        completed = False
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._sock], [], [], remaining)[0]:
                break
            data, source = self._sock.recvfrom(MAX_PACKET_BYTES + 1)
            if source not in pending:
                continue
            reply_ticket, numbers = decode_reply(data)
            if reply_ticket != ticket:
                continue
            rank = pending.pop(source)
            now = time.monotonic()
            for number in offered.intersection(numbers):
                if self._table.acknowledge(number, rank, now) is not None:
                    self._confirmed.add(number)
                    completed = True
        return completed

    def finish_step(self, metadata: AscendECMooncakeConnectorMetadata) -> None:
        """Preserve ordered installation for every generation offered this step."""
        metadata.claim_address = self.address
        for transfer_id, (generation, spec) in self._issued.items():
            record = self._table.get(transfer_id)
            if generation.number in self._confirmed:
                # Upstream dispatches only LOADING entries. A same-step free
                # can even replace the READY spec with a resident reload.
                # Install the original lease promised to the model step.
                metadata.loads.append(spec)
                metadata.load_generations[transfer_id] = generation
            elif record is not None and record.spec is spec and record.state is SchedulerTransferState.LOADING:
                metadata.load_generations[transfer_id] = generation
            else:
                metadata.claim_discards.append(generation)
        self._issued.clear()
        self._confirmed.clear()
        self._budget = _STEP_BUDGET_S
