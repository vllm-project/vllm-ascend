# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)


@dataclass(frozen=True)
class LookupTemplates(KVConnectorHandshakeMetadata):
    groups: dict[int, tuple[tuple[str, str], ...]]


@dataclass(frozen=True, slots=True)
class RequestPlan:
    request_id: str
    # Original cache group ID -> (content hash, local block ID) pairs.
    loads: dict[int, tuple[tuple[bytes, int], ...]]
    stores: dict[int, tuple[tuple[bytes, int], ...]]
    store_event_id: int | None = None
    store_source_ready: bool = False
    invalidate_on_load: tuple[int, ...] | None = None
    store_tails: dict[int, tuple[bytes, int, int]] | None = None


@dataclass(frozen=True, slots=True)
class StepPlan(KVConnectorMetadata):
    requests: tuple[RequestPlan, ...]


@dataclass(frozen=True, slots=True)
class WorkerReport(KVConnectorWorkerMetadata):
    """Count workers that have stopped reading each Store event's source blocks."""

    completed_store_events: dict[int, int]
    failed_store_events: set[int] = field(default_factory=set)

    def aggregate(self, other: "WorkerReport") -> "WorkerReport":
        completed = self.completed_store_events.copy()
        for event_id, count in other.completed_store_events.items():
            completed[event_id] = completed.get(event_id, 0) + count
        return WorkerReport(completed, self.failed_store_events | other.failed_store_events)
