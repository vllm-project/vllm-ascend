# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Metadata types for the heterogeneous PD connector."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)


@dataclass
class LayerMeta:
    """Per-layer local cache descriptors, in this layer's cache order."""

    kv_caches_base_addr: list[int] = field(default_factory=list)
    block_len: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class SendReq:
    """One Prefill request whose computed KV must reach Decode."""

    transfer_id: str
    local_block_ids: tuple[int, ...]


class MooncakeHeterogeneousConnectorMetadata(MooncakeConnectorMetadata):
    """Scheduler-to-worker metadata; subclasses the shared type so the facade
    keeps accepting it in ``start_load_kv``."""

    def __init__(self) -> None:
        super().__init__()
        self.send_requests: dict[str, SendReq] = {}

    def add_send_request(self, request_id: str, transfer_id: str, block_ids: list[int]) -> None:
        self.send_requests[request_id] = SendReq(transfer_id=transfer_id, local_block_ids=tuple(block_ids))
