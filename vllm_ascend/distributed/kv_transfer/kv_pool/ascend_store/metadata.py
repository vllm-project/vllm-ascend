from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata, KVConnectorWorkerMetadata
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    TPMismatchInfo as TPMismatchInfo,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    get_group_block_size as get_group_block_size,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    get_group_cache_family as get_group_cache_family,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    get_sharded_mamba_group_ids as get_sharded_mamba_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_cache_family_from_ratio as infer_cache_family_from_ratio,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_cache_transfer_granularity as infer_cache_transfer_granularity,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_cacheable_group_ids as infer_cacheable_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_dcp_mismatch_info as infer_dcp_mismatch_info,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_group_block_sizes as infer_group_block_sizes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_group_cache_families as infer_group_cache_families,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_tp_mismatch_info as infer_tp_mismatch_info,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    is_kv_save_role as is_kv_save_role,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    uses_hybrid_kv_cache as uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    KeyMetadata as KeyMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    PoolKey as PoolKey,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    block_hash_to_bytes as block_hash_to_bytes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    block_hash_to_str as block_hash_to_str,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    get_block_hashes as get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import (
    RequestTracker as RequestTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import (
    normalize_block_ids_by_group as normalize_block_ids_by_group,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import (
    ChunkedTokenDatabase as ChunkedTokenDatabase,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import RequestTransferState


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


def get_engine_transfer_config(vllm_config, kv_cache_config):
    # MultiConnector replaces the child's transfer config, not the engine's.
    # The planner retains it; worker RPCs use Core's current-config context.
    resolved = getattr(kv_cache_config, "kv_transfer_config", None)
    if resolved is not None:
        return resolved
    current = get_current_vllm_config_or_none()
    return (current if current is not None else vllm_config).kv_transfer_config


# Parameters related to the connector metadata
@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    vllm_cached_tokens: int
    # Number of tokens that are cached in kvpool
    kvpool_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    can_load: bool
    # A bounded hybrid lookup proves no contiguous save coverage (zero).
    # Unspecified legacy plans use their cached length as the save extent.
    kvpool_store_skip_tokens: int | None = None

    token_len: int = 0

    # Distinguish the preceding step of this request from external prefix hits.
    layerwise_previous_step: bool = False
    # Append protocol extensions to preserve legacy positional construction.
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()
    # First block stored under request-scoped keys, including unhashed full blocks.
    layerwise_snapshot_start_block: int | None = None
    # The identity of this external load attempt, assigned by the v1 scheduler
    # at admission (the hole-repair policy's transfer-identity contract) and
    # captured once here when the request metadata is built. None marks an
    # attempt scheduled without the identity contract (every policy other
    # than "repair"): the worker's evidence path stays disabled and the flat
    # failure channels own the outcome, exactly as before.
    transfer_generation: int | None = None

    @property
    def pool_hit_tokens(self) -> int:
        """Physical extent of a legacy full-page hit or the verified load endpoint."""
        return self.kvpool_store_skip_tokens or self.kvpool_cached_tokens

    @property
    def store_skip_tokens(self) -> int:
        """Prefix eligible for range-based save skipping; zero leaves all candidates for the sender."""
        return self.kvpool_cached_tokens if self.kvpool_store_skip_tokens is None else self.kvpool_store_skip_tokens

    def clamp_save_start(self, start_block: int, block_size: int) -> int:
        """Clamp ``start_block`` up past blocks the pool hit already covers.

        No-op unless the hit is loadable (``can_load``): an unloadable hit
        never trims the save range.
        """
        if not self.can_load:
            return start_block
        return max(start_block, self.store_skip_tokens // block_size)


def affinity_session_id_of(request: Any) -> str:
    """Return the placement identity of ``request``.

    Prefers the ``affinity_session_id`` property of :class:`ReqMeta`, then the
    raw ``session_id``, and finally the request id. Lightweight request fakes
    without these attributes fall back to ``req_id``.
    """
    affinity = getattr(request, "affinity_session_id", None)
    if isinstance(affinity, str) and affinity:
        return affinity
    session_id = getattr(request, "session_id", None)
    if isinstance(session_id, str) and session_id:
        return session_id
    return request.req_id


@dataclass(init=False)
class ReqMeta:
    # Request id
    req_id: str
    # Conversation/session identity used for MemCache placement affinity.
    session_id: str | None
    token_len_chunk: int
    # End token for full-block KV save.
    save_end_token: int
    # Token length after this scheduled step finishes.
    target_token_len: int
    block_ids_by_group: list[list[int]]

    block_hashes: list[BlockHash]

    draft_key_suffixes: list[int | str]

    # First token that has not been saved before this metadata was built.
    save_start_token: int = 0
    # Exact producer-computed boundary for an admitted shared PD handoff.
    published_prompt_end: int = 0
    # Producer topology for PD continuation writes only. Ordinary reads use lookup's layout.
    store_tp: int | None = None
    # Prefix found during admission, carried to later save-only steps as a hint.
    shared_pool_prefix_end: int = 0

    # Tokens computed before this step of an uninterrupted running request.
    computed_prefix_tokens: int = 0
    prefix_cache_checkpoint_tokens: int = 0

    can_save: bool | None = None
    # load_spec
    load_spec: LoadSpec | None = None

    is_last_chunk: bool | None = None

    current_event: torch.npu.Event | None = None
    kv_cache_group_ids: list[int] | None = None
    num_prompt_tokens: int | None = None

    # The following parameters are only used for kv event generation
    # TODO: add lora_request which used for gen lora_id/lora_name in kv event
    token_ids: list[int] | None = None
    original_block_size: list[int] | int | None = None

    event_id: int | None = None
    # Monotonic identity of one queued store operation. Unlike req_id, this
    # value is never reused while the engine is alive, so an old asynchronous
    # operation cannot update the save progress of a new request generation
    # that happens to reuse the same req_id.
    store_job_id: int | None = None
    boundary_puts: list[BoundaryPut] | None = None
    completed_token_len: int | None = None
    publish_partial_tail: bool = False
    transfer: RequestTransferState = field(default_factory=RequestTransferState)

    def __init__(
        self,
        req_id: str,
        token_len_chunk: int | None = None,
        block_ids_by_group: list[list[int]] | None = None,
        block_hashes: list[BlockHash] | None = None,
        can_save: bool | None = None,
        load_spec: LoadSpec | None = None,
        is_last_chunk: bool | None = None,
        current_event: torch.npu.Event | None = None,
        kv_cache_group_ids: list[int] | None = None,
        num_prompt_tokens: int | None = None,
        token_ids: list[int] | None = None,
        original_block_size: list[int] | int | None = None,
        block_ids: list[int] | list[list[int]] | None = None,
        event_id: int | None = None,
        store_job_id: int | None = None,
        save_end_token: int | None = None,
        target_token_len: int | None = None,
        save_start_token: int = 0,
        last_block_gva: int | None = None,
        partial_block_index: int | None = None,
        boundary_puts: list[BoundaryPut] | None = None,
        completed_token_len: int | None = None,
        publish_partial_tail: bool = False,
        computed_prefix_tokens: int = 0,
        session_id: str | None = None,
        transfer: RequestTransferState | None = None,
        *,
        prefix_cache_checkpoint_tokens: int = 0,
        draft_key_suffixes: list[int | str] | None = None,
        published_prompt_end: int = 0,
        store_tp: int | None = None,
        shared_pool_prefix_end: int = 0,
        **transfer_fields: Any,
    ) -> None:
        if transfer is not None and transfer_fields:
            raise TypeError("Use transfer or legacy transfer fields, not both")
        self.transfer = transfer if transfer is not None else RequestTransferState.from_legacy_fields(**transfer_fields)
        if token_len_chunk is None:
            token_len_chunk = 0 if save_end_token is None else save_end_token
        self.req_id = req_id
        self.session_id = session_id
        self.token_len_chunk = token_len_chunk
        self.save_end_token = token_len_chunk if save_end_token is None else save_end_token
        self.target_token_len = token_len_chunk if target_token_len is None else target_token_len
        self.save_start_token = save_start_token
        self.published_prompt_end = published_prompt_end
        self.store_tp = store_tp
        self.draft_key_suffixes = draft_key_suffixes or []
        self.shared_pool_prefix_end = shared_pool_prefix_end
        self.computed_prefix_tokens = computed_prefix_tokens
        self.prefix_cache_checkpoint_tokens = prefix_cache_checkpoint_tokens
        if block_ids_by_group is None:
            block_ids_by_group = normalize_block_ids_by_group(block_ids or [])
        self.block_ids_by_group = block_ids_by_group
        self.block_hashes = [] if block_hashes is None else block_hashes
        self.can_save = can_save
        self.load_spec = load_spec
        self.is_last_chunk = is_last_chunk
        self.current_event = current_event
        self.kv_cache_group_ids = kv_cache_group_ids
        self.num_prompt_tokens = num_prompt_tokens
        self.token_ids = token_ids
        self.original_block_size = original_block_size
        self.event_id = event_id
        self.store_job_id = store_job_id
        self.boundary_puts = boundary_puts
        self.completed_token_len = completed_token_len
        self.publish_partial_tail = publish_partial_tail
        self.last_block_gva = last_block_gva
        self.partial_block_index = partial_block_index

    def __copy__(self) -> ReqMeta:
        # Group views rebind prepared fields independently, while retaining the
        # same shallow ownership of underlying arrays/lists as the old payload.
        view = object.__new__(type(self))
        view.__dict__ = self.__dict__.copy()
        view.transfer = copy(self.transfer)
        return view

    @property
    def block_ids(self) -> list[int]:
        return self.block_ids_by_group[0] if self.block_ids_by_group else []

    @block_ids.setter
    def block_ids(self, block_ids: list[int] | list[list[int]]) -> None:
        self.block_ids_by_group = normalize_block_ids_by_group(block_ids)

    @property
    def affinity_session_id(self) -> str:
        """Identity used to co-locate one conversation's KV in MemCache."""
        session_id = getattr(self, "session_id", None)
        if isinstance(session_id, str) and session_id:
            return session_id
        return self.req_id

    def get_event_token_ids(self, start: int, end: int) -> list[int] | None:
        """Return token ids for an absolute request range.

        Metadata carries only the newly savable suffix to avoid repeatedly
        serializing the full request history during long decode sequences.
        An empty list means this metadata does not cover the requested range.
        """
        if self.token_ids is None:
            return None
        token_ids_end = self.save_start_token + len(self.token_ids)
        if start < self.save_start_token or end > token_ids_end:
            return []
        return self.token_ids[start - self.save_start_token : end - self.save_start_token]

    def get_block_ids_array(self, group_id: int) -> np.ndarray | None:
        return self.transfer.get_block_ids_array(group_id)

    def get_transfer_arrays(self, group_id: int, is_save: bool = True) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.transfer.get_transfer_arrays(group_id, is_save)

    last_block_gva: int | None = None
    partial_block_index: int | None = None

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        cache_transfer_granularity: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        is_last_chunk: bool | None = None,
        discard_partial_chunks: bool = True,
        original_block_size: list[int] | int | None = None,
        save_partial_block: bool = False,
        hash_block_size: int | None = None,
        enable_partial_hash_hits: bool = False,
        allow_save_with_load: bool = False,
    ) -> ReqMeta | None:
        """Apply this step's save decision and snapshot the connector payload."""
        block_hashes = [] if block_hashes is None else block_hashes
        decision = tracker.plan_save(
            cache_transfer_granularity,
            len(block_hashes),
            can_load=load_spec is not None and load_spec.can_load,
            skip_save=skip_save,
            discard_partial_chunks=discard_partial_chunks,
            save_partial_block=save_partial_block,
            hash_block_size=hash_block_size,
            enable_partial_hash_hits=enable_partial_hash_hits,
            allow_save_with_load=allow_save_with_load,
        )
        if decision.skip_save and load_spec is None:
            return None
        tracker.apply_save_decision(decision)
        token_ids = None
        if tracker.token_ids and not decision.skip_save:
            # The async worker owns a bounded, stable snapshot of the newly
            # savable suffix; copy so later scheduler growth cannot alias it.
            token_ids_end = decision.target_token_len if decision.should_save_partial_block else decision.save_end_token
            token_ids = tracker.token_ids[decision.previous_saved_tokens : token_ids_end].copy()
        if load_spec is not None and load_spec.can_load:
            logger.debug("Scheduled to load %d tokens for request %s", load_spec.kvpool_cached_tokens, tracker.req_id)
        else:
            load_spec = None
        logger.debug(
            "request:%s, meta save spec:%s, meta load spec:%s", tracker.req_id, not decision.skip_save, load_spec
        )
        return ReqMeta(
            req_id=tracker.req_id,
            session_id=tracker.session_id,
            token_len_chunk=decision.save_end_token,
            save_end_token=decision.save_end_token,
            target_token_len=decision.target_token_len,
            save_start_token=decision.previous_saved_tokens,
            shared_pool_prefix_end=tracker.shared_pool_prefix_end,
            block_ids_by_group=tracker.allocated_block_ids_by_group,
            can_save=not decision.skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            is_last_chunk=is_last_chunk,
            token_ids=token_ids,
            # A resumed MRV2 request re-prefills prompt and generated tokens.
            num_prompt_tokens=tracker.prefill_end_tokens or tracker.num_prompt_tokens or decision.target_token_len,
            original_block_size=original_block_size,
            last_block_gva=tracker.last_block_gva,
            partial_block_index=decision.partial_block_index,
            transfer=RequestTransferState.from_tracker(tracker),
            kv_cache_group_ids=list(range(len(tracker.allocated_block_ids_by_group))),
            publish_partial_tail=decision.publish_partial_tail,
            completed_token_len=decision.target_token_len,
        )


@dataclass(frozen=True)
class SchedulerGvaReadLease:
    event_id: int
    # Public key -> leased base GVA.
    key_gva_map: dict[str, int]
    # Estimated wall-clock lease expiry for diagnostics.
    copy_deadline: float


class AscendConnectorMetadata(KVConnectorMetadata):
    def __init__(
        self,
        preempted_req_ids,
        loading_req_ids: set[str] | None = None,
        *,
        cancelled_load_req_ids: set[str] | None = None,
        cancelled_load_generations: dict[str, int] | None = None,
    ):
        self.requests: list[ReqMeta] = []
        self.preempted_req_ids = preempted_req_ids
        self.loading_req_ids = loading_req_ids or set()
        self.cancelled_load_req_ids = cancelled_load_req_ids if cancelled_load_req_ids is not None else set()
        # The transfer-attempt identity of each cancelled load the worker must
        # acknowledge (the scheduler role consumed the attempt's identity when
        # it admitted the load). Additive: empty on cores without the
        # terminal-identity contract.
        self.cancelled_load_generations = cancelled_load_generations if cancelled_load_generations is not None else {}
        self.scheduler_gva_read_lease: SchedulerGvaReadLease | None = None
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
