from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata, KVConnectorWorkerMetadata

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.state import ReqMeta


class TailKeyBoundary(NamedTuple):
    """Hash key of a group's final restored page, independent of hit length.

    Group arbitration can shorten a hit inside a page whose stored key names
    a later hash boundary. This selects that value; it does not extend the hit.
    """

    group_id: int
    num_tokens: int


@dataclass
class StoreLookupResult:
    hit_length: int
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()


class BoundaryPut(NamedTuple):
    """Core-owned state snapshot or attention proof for an exact prefix key."""

    group_id: int
    block_id: int
    num_tokens: int


# Parameters related to the connector metadata
@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    vllm_cached_tokens: int
    # Number of tokens that are cached in kvpool
    kvpool_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    can_load: bool
    # Raw KVPool hit length used to avoid storing an already pooled prefix.
    kvpool_store_skip_tokens: int | None = None

    token_len: int = 0

    # Distinguish the preceding step of this request from external prefix hits.
    layerwise_previous_step: bool = False
    # Append protocol extensions to preserve legacy positional construction.
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()

    @property
    def pool_hit_tokens(self) -> int:
        """External pool coverage in tokens.

        Prefers the raw store-skip hit when the store reported one, else the
        cached hit length. Load-range planning and save-range clamping share
        this resolution; policies that must ignore the raw hit (eagle drafts,
        hybrid groups that are not all cacheable) keep guards at call sites.
        """
        return self.kvpool_store_skip_tokens if self.kvpool_store_skip_tokens is not None else self.kvpool_cached_tokens

    def clamp_save_start(self, start_block: int, block_size: int) -> int:
        """Clamp ``start_block`` up past blocks the pool hit already covers.

        No-op unless the hit is loadable (``can_load``): an unloadable hit
        never trims the save range.
        """
        if not self.can_load:
            return start_block
        return max(start_block, self.pool_hit_tokens // block_size)


class AscendConnectorMetadata(KVConnectorMetadata):
    def __init__(
        self,
        preempted_req_ids,
        loading_req_ids: set[str] | None = None,
        *,
        cancelled_load_req_ids: set[str] | None = None,
    ):
        self.requests: list[ReqMeta] = []
        self.preempted_req_ids = preempted_req_ids
        self.loading_req_ids = loading_req_ids or set()
        self.cancelled_load_req_ids = cancelled_load_req_ids if cancelled_load_req_ids is not None else set()
        self.snapshot_batch_id: str | None = None

    def add_request(self, req_meta: ReqMeta) -> None:
        """Add a request to the metadata."""
        self.requests.append(req_meta)


@dataclass
class AscendStoreKVConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    completed_events: dict[int, int] = field(default_factory=dict)
    """key: event_id, value: completed worker count"""

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, AscendStoreKVConnectorWorkerMetadata), (
            "aggregate worker metadata must be type of AscendStoreKVConnectorWorkerMetadata"
        )

        merged: dict[int, int] = dict(self.completed_events)
        for event_id in other.completed_events:
            if event_id not in merged:
                merged[event_id] = other.completed_events[event_id]
            else:
                merged[event_id] = merged[event_id] + other.completed_events[event_id]
        return AscendStoreKVConnectorWorkerMetadata(merged)
