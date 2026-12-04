# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GVA plane: the pool stores data behind worker-allocated virtual addresses."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    get_partial_block_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.base import (
    LayerwiseDataPlane,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
        LayerwiseKVPoolWorker,
    )

# Read lease TTL (ms) for the layerwise load path. batch_add_lease acquires a
# read lease before batch_copy(G2L); the lease must cover the asynchronous
# multi-layer load time.
LAYERWISE_READ_LEASE_TTL_MS = 5 * 60 * 1000
MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1

# A partial snapshot can be visible to readers before the rank responsible for
# saving it has published its final layer.
MEMCACHE_UNMATCHED_STATE = -3101
PARTIAL_LEASE_RETRY_COUNT = 10
PARTIAL_LEASE_RETRY_INTERVAL_S = 0.001


@dataclass(slots=True)
class _SaveCandidate:
    """One request's candidate to write a Memcache KV page.

    Full block-hash keys can share a writer across requests. Snapshot keys
    belong to their request, including snapshots that use a regular block slot.
    """

    key: str
    alloc_size: int
    group_id: int
    block_index: int | None  # None selects the separately allocated partial tail.
    shareable: bool
    gva: int = 0


_SaveCandidatesByKey = dict[str, deque[_SaveCandidate]]


@dataclass(slots=True)
class _SavePlan:
    request: ReqMeta
    partial_tail_gvas_by_group: list[int]
    snapshots: dict[int, dict[int, str]] | None
    block_ids_by_group: list[np.ndarray] = field(default_factory=list)
    block_gvas_by_group: list[np.ndarray] = field(default_factory=list)
    candidates: list[_SaveCandidate] = field(default_factory=list)


@dataclass
class _LoadGroup:
    gvas: np.ndarray
    block_indices: list[int]
    keys: list[str]
    has_partial: bool
    snapshot_fallbacks: dict[int, str]


_LoadPlan = tuple[ReqMeta, list[_LoadGroup], dict[str, None]]


class GvaDataPlane(LayerwiseDataPlane):
    """GVA-addressed pooling: allocate write targets and lease readable GVAs.

    The save path allocates per-group GVAs plus the request-scoped trailing
    partial block; the load path resolves resident GVAs, rewarm-queries
    SSD-only keys, and acquires read leases before ``batch_copy(G2L)``.
    Shared machinery (store handle, key construction, the save-disable
    circuit breaker, failure recording) stays on the worker and is reached
    through ``self._worker``.
    """

    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker

    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """GVA opens no pool sessions; resolve the transfer targets instead.

        Protect the previous partial before allocating the next snapshot:
        load preparation queries the pool-registered GVA of the previous
        step's snapshot, so it must complete before save allocation
        repoints the partial key at a fresh one.
        """
        self._prepare_load_gvas(requests)
        self._alloc_gvas_for_save(requests)
        return {}

    def finish_sessions(self) -> None:
        """GVA loads read through worker-held addresses, not pool sessions."""

    # --- save path -----------------------------------------------------------

    def _alloc_gvas_for_save(self, requests: list[ReqMeta]) -> None:
        worker = self._worker
        if not worker.use_layerwise_transfer:
            return
        if worker.kv_role == "kv_consumer" and not worker.save_decode_cache:
            return
        if not worker._save_disabled.is_set():
            hash_strings: dict[BlockHash | str, str] = {}
            plans = [self._plan_save_gvas(request, hash_strings) for request in requests if request.can_save]
            if not self._allocate_save_gvas(plans):
                worker._save_disabled.set()
            if not worker._save_disabled.is_set():
                for plan in plans:
                    self._apply_save_plan(plan)
                return
        # Allocations may be shared with another writer. Keep them in the pool.
        for request in requests:
            if worker.layerwise_offload and request.can_save:
                worker._record_failed_request(request)
                worker._snapshot_keys.pop(request.req_id, None)
            request.can_save = False
            request.save_keys = []

    def _plan_save_gvas(self, request: ReqMeta, hash_strings: dict[BlockHash | str, str]) -> _SavePlan:
        worker = self._worker
        snapshots = None
        if worker.layerwise_offload:
            previous = worker._snapshot_keys.get(request.req_id, {})
            snapshots = (
                {group_id: pages.copy() for group_id, pages in previous.items()}
                if request.load_spec is not None and request.load_spec.layerwise_previous_step
                else {}
            )
        plan = _SavePlan(request, [0] * worker.num_kv_cache_groups, snapshots)
        if not worker.can_put:
            return plan

        for group_id in range(worker.num_kv_cache_groups):
            block_ids = (
                request.block_ids_by_group_np[group_id]
                if request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np)
                else request.block_ids_np
            )
            if block_ids is None:
                raise RuntimeError(f"Block IDs are not initialized for request {request.req_id}")
            plan.block_ids_by_group.append(np.asarray(block_ids, dtype=np.int64))
            plan.block_gvas_by_group.append(np.zeros(len(block_ids), dtype=np.int64))
            save_owner = worker._is_layerwise_save_owner(group_id)
            if group_id not in worker.cacheable_group_ids or (not save_owner and not worker.layerwise_offload):
                continue

            assert worker.layerwise_keys is not None
            block_size = worker.grouped_block_size[group_id]
            if (
                worker.layerwise_offload
                and request.target_token_len > 0
                and worker.group_uses_align_state[group_id]
                and group_id in worker._reused_layers_by_group
            ):
                endpoint_block = (request.target_token_len - 1) // block_size
                if endpoint_block >= len(block_ids) or block_ids[endpoint_block] == 0:
                    raise ValueError("Recurrent cache endpoint has no allocated state page")

            alloc_size = worker._global_group_alloc_size(group_id)
            group_hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
            num_hashes = len(group_hashes)
            save_start = request.save_start_token // block_size
            partial_index = get_partial_block_index(
                request.target_token_len, block_size, num_hashes, worker.layerwise_offload
            )
            save_end = min(worker._layerwise_save_full_end(request, block_size, partial_index), len(block_ids))
            if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                save_start = request.load_spec.clamp_save_start(save_start, block_size)
            if not worker.layerwise_offload or worker.group_uses_align_state[group_id]:
                save_end = min(save_end, num_hashes)
            group_mask = (
                request.store_masks[group_id]
                if request.store_masks is not None and group_id < len(request.store_masks)
                else None
            )
            # Non-writers need the snapshot directory for the next step too.
            pages = snapshots.setdefault(group_id, {}) if snapshots is not None else None
            rank = worker.metadata[group_id].head_or_tp_rank
            for block_idx in range(save_start, save_end):
                if group_mask is not None and block_idx < len(group_mask) and not group_mask[block_idx]:
                    continue
                shareable = block_idx < num_hashes
                if shareable:
                    block_hash = group_hashes[block_idx]
                    hash_str = hash_strings.get(block_hash)
                    if hash_str is None:
                        hash_str = block_hash_to_str(block_hash)
                        hash_strings[block_hash] = hash_str
                    key = worker.layerwise_keys.make_full_key(
                        group_id, hash_str, rank, worker.pp_rank, worker.pcp_rank, worker.dcp_rank
                    )
                    if pages is not None:
                        pages.pop(block_idx, None)
                else:
                    key = worker._make_layerwise_partial_key(request, group_id, block_idx, request.target_token_len)
                    if pages is not None:
                        pages[block_idx] = key
                # A block without a full hash may still use the regular block slot.
                if save_owner:
                    plan.candidates.append(_SaveCandidate(key, alloc_size, group_id, block_idx, shareable))

            if worker.layerwise_offload and partial_index is not None and partial_index < len(block_ids):
                partial_key = worker._make_layerwise_partial_key(
                    request, group_id, partial_index, request.target_token_len
                )
                assert pages is not None
                pages[partial_index] = partial_key
                if save_owner:
                    plan.candidates.append(_SaveCandidate(partial_key, alloc_size, group_id, None, False))
        return plan

    def _allocate_save_gvas(self, plans: list[_SavePlan]) -> bool:
        regular_block_candidates: _SaveCandidatesByKey = {}
        partial_tail_candidates: _SaveCandidatesByKey = {}
        for plan in plans:
            for candidate in plan.candidates:
                candidates_by_key = (
                    partial_tail_candidates if candidate.block_index is None else regular_block_candidates
                )
                writers = candidates_by_key.get(candidate.key)
                if writers is None:
                    candidates_by_key[candidate.key] = deque([candidate])
                elif candidate.shareable and writers[0].shareable and writers[0].alloc_size == candidate.alloc_size:
                    writers.append(candidate)
                else:
                    logger.error("Conflicting Memcache save candidates for key %s", candidate.key)
                    return False
        if regular_block_candidates.keys() & partial_tail_candidates.keys():
            logger.error("Memcache save key occurs in both the regular and partial batches")
            return False

        return self._allocate_save_candidates(
            regular_block_candidates, check_exists=True
        ) and self._allocate_save_candidates(partial_tail_candidates, check_exists=False)

    def _allocate_save_candidates(self, pending_candidates: _SaveCandidatesByKey, *, check_exists: bool) -> bool:
        worker = self._worker
        while pending_candidates:
            if worker._save_disabled.is_set():
                return False
            candidate_keys = list(pending_candidates)
            if check_exists:
                missing_keys = worker._pool_keys_missing(candidate_keys)
                candidate_keys = [key for key in candidate_keys if key in missing_keys]
            retry_candidates: _SaveCandidatesByKey = {}
            for batch_keys in worker._layerwise_key_batches(candidate_keys):
                if worker._save_disabled.is_set():
                    return False
                batch_candidates = [pending_candidates[key][0] for key in batch_keys]
                allocated_gvas = worker.m_store.batch_alloc(
                    batch_keys, [candidate.alloc_size for candidate in batch_candidates], LAYERWISE_READ_LEASE_TTL_MS
                )
                if allocated_gvas is None or len(allocated_gvas) != len(batch_candidates):
                    logger.error("Invalid Memcache batch_alloc result for %d save keys", len(batch_candidates))
                    return False
                failed = sum(gva <= 0 for gva in allocated_gvas)
                if failed:
                    logger.error("Memcache batch_alloc failed for %d of %d save keys", failed, len(batch_candidates))
                    if worker.layerwise_offload:
                        return False
                for candidate, gva in zip(batch_candidates, allocated_gvas, strict=True):
                    if 0 < gva < MEMCACHE_SSD_HIT_GVA:
                        candidate.gva = gva
                    elif gva <= 0:
                        remaining_writers = pending_candidates[candidate.key]
                        remaining_writers.popleft()
                        if remaining_writers:
                            retry_candidates[candidate.key] = remaining_writers
                    # An SSD hit already represents a readable object.
            pending_candidates = retry_candidates
        return True

    def _apply_save_plan(self, plan: _SavePlan) -> None:
        worker = self._worker
        request = plan.request
        if plan.snapshots is not None:
            if plan.snapshots:
                worker._snapshot_keys[request.req_id] = plan.snapshots
            else:
                worker._snapshot_keys.pop(request.req_id, None)
        if not plan.block_gvas_by_group:
            return

        save_keys = []
        for candidate in plan.candidates:
            if candidate.gva <= 0:
                continue
            if candidate.block_index is None:
                plan.partial_tail_gvas_by_group[candidate.group_id] = candidate.gva
            else:
                plan.block_gvas_by_group[candidate.group_id][candidate.block_index] = candidate.gva
            save_keys.append(candidate.key)

        request.save_keys = save_keys
        request.block_gvas_by_group_np = plan.block_gvas_by_group
        request.block_ids_by_group_np = plan.block_ids_by_group
        request.block_gvas_np = plan.block_gvas_by_group[0]
        request.partial_save_gva_per_group = plan.partial_tail_gvas_by_group
        request.gva_block_offset = 0

    # --- load path -----------------------------------------------------------

    def _prepare_load_gvas(self, requests: list[ReqMeta]) -> None:
        if not self._worker.use_layerwise_transfer:
            return

        plans: list[_LoadPlan] = []
        for request in requests:
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            plan = self._plan_load_gvas_for_request(request)
            if plan is None:
                self._fail_load_preparation(request)
                continue
            plans.append((request, *plan))

        for (request, groups, _), addresses in zip(plans, self._lease_step_load_gvas(plans), strict=True):
            if addresses is None:
                self._fail_load_preparation(request)
                continue
            partial_gvas = []
            for group, values in zip(groups, addresses, strict=True):
                if group.has_partial:
                    group.gvas[group.block_indices[:-1]] = values[:-1]
                    partial_gvas.append(values[-1])
                else:
                    group.gvas[group.block_indices] = values
                    partial_gvas.append(0)
            if groups:
                request.load_keys = [key for group in groups for key in group.keys]
                request.load_block_gvas_by_group_np = [group.gvas for group in groups]
                request.load_block_gvas_np = groups[0].gvas
                request.partial_load_gva_per_group = partial_gvas
                request.load_gva_block_offset = 0

    def _fail_load_preparation(self, request: ReqMeta) -> None:
        logger.error("Memcache load preparation failed for %s", request.req_id)
        self._worker._record_failed_request(request)
        assert request.load_spec is not None
        request.load_spec.can_load = False

    def _lease_step_load_gvas(self, plans: list[_LoadPlan]) -> Iterable[list[list[int]] | None]:
        public_keys: dict[str, None] = {}
        for _, _, request_keys in plans:
            public_keys.update(request_keys)

        public_gvas: dict[str, int] = {}
        missing_keys: set[str] = set()
        for keys in self._worker._layerwise_key_batches(list(public_keys)):
            addresses = self._lease_load_gvas(keys, missing_keys=missing_keys)
            if addresses is not None:
                public_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)

        for _, groups, request_public_keys in plans:
            private_keys: dict[str, None] = {}
            unavailable = False
            for group in groups:
                for index, key in enumerate(group.keys):
                    if key not in request_public_keys:
                        private_keys[key] = None
                    elif key not in public_gvas:
                        fallback = group.snapshot_fallbacks.get(index) if key in missing_keys else None
                        if fallback is None:
                            unavailable = True
                            break
                        group.keys[index] = fallback
                        private_keys[fallback] = None
                if unavailable:
                    break
            if unavailable:
                yield None
                continue

            private_gvas: dict[str, int] = {}
            for keys in self._worker._layerwise_key_batches(list(private_keys)):
                addresses = self._lease_load_gvas(keys, retry_private=True)
                if addresses is not None:
                    private_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)
            if len(private_gvas) != len(private_keys):
                yield None
                continue
            yield [
                [public_gvas[key] if key in public_gvas else private_gvas[key] for key in group.keys]
                for group in groups
            ]

    def _lease_load_gvas(
        self, keys: list[str], *, retry_private: bool = False, missing_keys: set[str] | None = None
    ) -> list[int] | None:
        worker = self._worker
        infos = worker.m_store.batch_get_key_info(keys, for_load=True)
        if infos is None or len(infos) != len(keys):
            return None
        readable_indices = []
        for index, (key, info) in enumerate(zip(keys, infos, strict=True)):
            size = info.size() if info is not None else 0
            if size and size > 0 and any(address > 0 for address in info.gva_list()):
                readable_indices.append(index)
            else:
                # A missing or empty public entry can still have a saved page
                # under this request's private key.
                if missing_keys is not None and size == 0:
                    missing_keys.add(key)
                logger.warning("load_gvas: key=%s has no readable GVA", key)

        gvas = [0] * len(keys)
        readable_keys = [keys[index] for index in readable_indices]
        new_keys = [key for key in readable_keys if key not in worker._step_load_keys]
        results = worker.m_store.batch_add_lease(new_keys, LAYERWISE_READ_LEASE_TTL_MS) if new_keys else []
        if results is None or len(results) != len(new_keys):
            return None
        result_by_key = dict(zip(new_keys, results, strict=True))
        worker._step_load_keys.update(key for key, status in result_by_key.items() if status == 0)

        leased_indices = []
        for index, key in zip(readable_indices, readable_keys, strict=True):
            if key in worker._step_load_keys:
                leased_indices.append(index)
                continue
            status = result_by_key[key]
            if retry_private and status == MEMCACHE_UNMATCHED_STATE:
                for _ in range(PARTIAL_LEASE_RETRY_COUNT):
                    time.sleep(PARTIAL_LEASE_RETRY_INTERVAL_S)
                    retry = worker.m_store.batch_add_lease([key], LAYERWISE_READ_LEASE_TTL_MS)
                    if retry is None or len(retry) != 1:
                        return None
                    status = retry[0]
                    if status != MEMCACHE_UNMATCHED_STATE:
                        break
                if status == 0:
                    worker._step_load_keys.add(key)
                    leased_indices.append(index)
                    continue
            logger.warning("load_gvas: key=%s lease failed result=%d", key, status)

        # Refresh only after each lease pins the current allocation.
        if leased_indices:
            infos = worker.m_store.batch_get_key_info([keys[index] for index in leased_indices])
            if infos is None or len(infos) != len(leased_indices):
                return None
            for index, info in zip(leased_indices, infos, strict=True):
                if info is not None:
                    gvas[index] = next((address for address in info.gva_list() if address > 0), 0)
        return gvas

    def _plan_load_gvas_for_request(self, request: ReqMeta) -> tuple[list[_LoadGroup], dict[str, None]] | None:
        worker = self._worker
        assert request.load_spec is not None
        cached_tokens = request.load_spec.kvpool_cached_tokens
        if not getattr(worker, "use_eagle", False):
            cached_tokens = request.load_spec.pool_hit_tokens
        if (
            getattr(worker, "use_eagle", False)
            and request.load_spec.kvpool_cached_tokens == request.target_token_len - 1
        ):
            # Full-hit path: the trailing block is recomputed and will be
            # re-stored by the normal save path, so never skip it here.
            logger.debug(
                "Reqid: %s full-hit tail recompute path, tail block will be re-stored",
                request.req_id,
            )
        block_hashes = request.block_hashes
        request.load_masks = worker._compute_reachable_load_masks(request, cached_tokens)

        groups: list[_LoadGroup] = []
        public_keys: dict[str, None] = {}
        restore_previous_step = worker.layerwise_offload and request.load_spec.layerwise_previous_step
        for group_id in range(worker.num_kv_cache_groups):
            if group_id not in worker.cacheable_group_ids:
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            group_block_size = worker.grouped_block_size[group_id]
            effective_block_size = group_block_size

            group_block_hashes = get_block_hashes(block_hashes, effective_block_size, worker.hash_block_size)
            load_start_block = (
                0 if worker.layerwise_offload else request.load_spec.vllm_cached_tokens // effective_block_size
            )
            cached_full_blocks = cached_tokens // effective_block_size
            full_blocks = min(cached_full_blocks, len(group_block_hashes))
            get_saved_key = None
            partial_block_index = None
            if restore_previous_step:
                snapshot = worker._get_layerwise_load_snapshot(request, group_id, cached_tokens, group_block_hashes)
                if snapshot is None:
                    groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                    continue
                full_blocks, get_saved_key = snapshot
                partial_block_index = worker._resolve_layerwise_load_partial(cached_tokens, effective_block_size)

            block_ids_by_group = (
                request.block_ids_by_group_np[group_id]
                if (request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np))
                else request.block_ids_np
            )
            if (
                worker.layerwise_offload
                and cached_tokens > 0
                and worker.group_uses_align_state[group_id]
                and group_id in worker._reused_layers_by_group
            ):
                endpoint_block = (cached_tokens - 1) // effective_block_size
                if (
                    block_ids_by_group is None
                    or endpoint_block >= len(block_ids_by_group)
                    or block_ids_by_group[endpoint_block] == 0
                ):
                    raise ValueError("Recurrent cache endpoint has no allocated state page")
            if block_ids_by_group is None:
                if get_saved_key is not None:
                    return None
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            full_len = len(block_ids_by_group)

            if partial_block_index is not None and (
                partial_block_index < load_start_block or partial_block_index >= full_len
            ):
                return None

            if load_start_block >= full_blocks and partial_block_index is None:
                groups.append(_LoadGroup(np.zeros(full_len, dtype=np.int64), [], [], False, {}))
                continue

            group_load_mask = (
                request.load_masks[group_id]
                if request.load_masks is not None and group_id < len(request.load_masks)
                else None
            )
            block_indices = [
                block_idx
                for block_idx in range(load_start_block, full_blocks)
                if block_idx != partial_block_index
                and (group_load_mask is None or block_idx >= len(group_load_mask) or group_load_mask[block_idx])
            ]
            if any(block_idx >= full_len for block_idx in block_indices):
                logger.error(
                    "Memcache load range exceeds allocated blocks: req=%s group=%d "
                    "load_blocks=[%d,%d) allocated_blocks=%d",
                    request.req_id,
                    group_id,
                    load_start_block,
                    full_blocks,
                    full_len,
                )
                return None

            keys: list[str] = []
            snapshot_fallbacks: dict[int, str] = {}
            private_snapshot = (
                worker._snapshot_keys.get(request.req_id, {}).get(group_id, {}) if restore_previous_step else {}
            )
            if partial_block_index is not None:
                block_indices.append(partial_block_index)
            for block_idx in block_indices:
                if get_saved_key is not None:
                    saved_key = get_saved_key(block_idx)
                    if saved_key is None:
                        return None
                    key, is_public = saved_key
                else:
                    block_hash = block_hash_to_str(group_block_hashes[block_idx])
                    key = worker._make_layerwise_full_key(group_id, block_hash)
                    is_public = True
                if is_public:
                    public_keys[key] = None
                    if block_idx in private_snapshot:
                        snapshot_fallbacks[len(keys)] = private_snapshot[block_idx]
                keys.append(key)
            groups.append(
                _LoadGroup(
                    np.zeros(full_len, dtype=np.int64),
                    block_indices,
                    keys,
                    partial_block_index is not None,
                    snapshot_fallbacks,
                )
            )
        return groups, public_keys
