# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GVA plane: the pool stores data behind worker-allocated virtual addresses."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    memcache_meta_prefetch_configured,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LAYERWISE_READ_LEASE_TTL_MS,
    MEMCACHE_SSD_HIT_GVA,
    NDS_ALIGN_BYTES,
    get_partial_block_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.base import (
    LayerwiseDataPlane,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
        LayerwiseKVPoolWorker,
    )

MEMCACHE_UNMATCHED_STATE = -3101
MEMCACHE_UNMATCHED_KEY = -3102


@dataclass
class _LoadGroup:
    gvas: np.ndarray
    block_indices: list[int]
    keys: list[str]
    has_partial: bool
    snapshot_fallbacks: dict[int, str]
    # NDS direct load: position in ``keys`` -> object bytes of SSD-only keys.
    ssd_only: dict[int, int] = field(default_factory=dict)


_LoadPlan = tuple[ReqMeta, list[_LoadGroup], dict[str, None]]


@dataclass
class _LeaseLookup:
    gvas: list[int]
    # key -> object bytes for keys that only live on SSD (NDS direct load).
    ssd_only: dict[str, int]


def _select_block_indices(start: int, end: int, mask: Sequence[bool] | None) -> range | list[int]:
    """Select visible blocks, allowing the region beyond a short mask."""
    if mask is None or start >= min(end, len(mask)):
        return range(start, end)
    mask_end = min(end, len(mask))
    if isinstance(mask, np.ndarray):
        selected = (np.flatnonzero(mask[start:mask_end]) + start).tolist()
    else:
        selected = [index for index in range(start, mask_end) if mask[index]]
    selected.extend(range(mask_end, end))
    return selected


_SSD_WAIT_SECONDS = 30.0
# memcache MediaType::MEDIA_SSD (mmc_types.h): blob type of the SSD copy in KeyInfo.type_list().
_MEDIA_SSD = 2
_SSD_RETRY_SECONDS = 0.02


@dataclass
class _ProbeState:
    prefix: tuple[int, tuple[BlockHash, ...]] | None
    spec: LoadSpec
    result: tuple[int | None, bool]
    deadline: float
    probe_keys: list[str]
    retry_at: float = 0.0


class MemCacheLayerwiseKVPoolScheduler(LayerwiseKVPoolScheduler):
    """Defer layerwise requests while Meta is populating their SSD-backed keys."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        self._wait_for_ssd_prefetch = self.use_scheduler_lookup and memcache_meta_prefetch_configured()
        self._ssd_pending: dict[str, _ProbeState] = {}
        if self._wait_for_ssd_prefetch:
            self.store_scheduler.resident_only = True

    def _ssd_prefetch_pending(self, state: _ProbeState, keys: list[str]) -> bool:
        infos = self.store_scheduler.batch_get_key_info(keys)
        if infos is None or len(infos) != len(keys):
            return False
        ssd_media_type = 2
        ssd_keys = []
        ssd_only = set()
        for key, info in zip(keys, infos, strict=True):
            if info is None or info.size() <= 0:
                # A missing public key invalidates the cached prefix, even if all other keys are ready.
                state.prefix = None
                return True
            media = info.type_list()
            if ssd_media_type in media:
                ssd_keys.append(key)
                if len(media) == 1:
                    ssd_only.add(key)
        if not ssd_keys:
            return False

        results = self.store_scheduler.batch_add_lease(ssd_keys, LAYERWISE_READ_LEASE_TTL_MS)
        if results is None or len(results) != len(ssd_keys):
            return False
        acquired = []
        has_error = need_refetch = False
        for key, status in zip(ssd_keys, results, strict=True):
            if status == 0:
                acquired.append(key)
            elif status != MEMCACHE_UNMATCHED_STATE:
                has_error = True
            elif state.retry_at > 0 and key in ssd_only:
                need_refetch = True

        if acquired:
            self._release_scheduler_read_keys(acquired)
        if len(acquired) == len(ssd_keys) or has_error:
            return False
        if need_refetch:
            # Recompute the prefix and restart prefetch next round without resetting the deadline.
            state.prefix = None
        return True

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        if not self._wait_for_ssd_prefetch or not self.enable_lookup:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        request_id = request.request_id
        block_hashes = tuple(request.block_hashes)
        now = time.monotonic()
        state = self._ssd_pending.get(request_id)
        prefix = (num_computed_tokens, block_hashes)
        if state is None or state.prefix != prefix:
            self._ssd_pending.pop(request_id, None)
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            spec = self.load_specs.get(request_id)
            if spec is None or not (result[0] or spec.can_load):
                return result
            deadline = state.deadline if state else time.monotonic() + _SSD_WAIT_SECONDS
            # Allocation sets can_load later. Only the probe may plan reads now.
            metadata = AscendConnectorMetadata(set())
            metadata.add_request(
                ReqMeta(request_id, block_hashes=request.block_hashes, load_spec=replace(spec, can_load=True))
            )
            state = _ProbeState(prefix, spec, result, deadline, sorted(self._scheduler_read_keys(metadata)))
        elif now < min(state.retry_at, state.deadline):
            return None, False

        if time.monotonic() < state.deadline:
            keys = state.probe_keys
            try:
                wait_for_prefetch = bool(keys) and self._ssd_prefetch_pending(state, keys)
            except Exception:
                logger.warning("MemCache prefetch readiness probe failed; using worker lookup", exc_info=True)
                wait_for_prefetch = False
            now = time.monotonic()
            if wait_for_prefetch and (state.prefix is None or now < state.deadline):
                state.retry_at = now + _SSD_RETRY_SECONDS
                self._ssd_pending[request_id] = state
                self.load_specs.pop(request_id, None)
                return None, False

        if time.monotonic() >= state.deadline:
            # Keep the admission decision if allocation is retried before dispatch.
            self._ssd_pending[request_id] = state
        else:
            self._ssd_pending.pop(request_id, None)
        self.load_specs[request_id] = state.spec
        return state.result

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        self._ssd_pending.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._ssd_pending.pop(request.request_id, None)
        return super().request_finished_all_groups(request, block_ids)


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

    def group_object_layout(self, group_id: int) -> tuple[int, int]:
        worker = self._worker
        gbl = worker.group_block_len.get(group_id) or []
        if not gbl:
            return worker.page_size_bytes, 0

        shard_bytes = sum(gbl)
        if worker.put_step > 1 and worker.dcp_size > 1:
            object_size, offset = shard_bytes * worker.dcp_size, shard_bytes * worker.dcp_rank
        else:
            object_size, offset = shard_bytes, 0
        if getattr(worker, "nds_direct_load", False) and object_size % NDS_ALIGN_BYTES:
            # UBSIO only drives the NDS DMA engine for 512-byte aligned object lengths and
            # silently falls back to a plain read otherwise (measured on 128: 497280 B -> 0 NDS
            # IOs, 498688 B -> NDS). Pad the object so SSD reads really go NVMe -> HBM. Every
            # rank computes the same padded size; the shard offsets/lengths stay unchanged.
            object_size = -(-object_size // NDS_ALIGN_BYTES) * NDS_ALIGN_BYTES
        return object_size, offset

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
        hash_strings: dict[BlockHash | str, str] = {}
        # A request can allocate a public key before the key is published.
        public_allocated: set[str] = set()
        for request in requests:
            if worker._save_disabled.is_set():
                break
            if not request.can_save:
                continue
            if worker.layerwise_offload and (
                request.load_spec is None or not request.load_spec.layerwise_previous_step
            ):
                worker._snapshot_keys.pop(request.req_id, None)
            if self._alloc_gvas_for_save_for_request([request], hash_strings, public_allocated) is False:
                logger.error("Memcache save preparation failed for %s", request.req_id)
                worker._save_disabled.set()
        if worker._save_disabled.is_set():
            # batch_alloc may return a shared allocation. Stop this step's
            # saves without deleting keys that another writer may have published.
            for request in requests:
                if worker.layerwise_offload and request.can_save:
                    worker._record_failed_request(request)
                    worker._snapshot_keys.pop(request.req_id, None)
                request.can_save = False
                request.transfer.save_keys = []

    def _alloc_gvas_for_save_for_request(
        self, requests: list[ReqMeta], hash_strings: dict[BlockHash | str, str], public_allocated: set[str]
    ) -> bool | None:
        """Allocate per-group GVA on the worker side right before batch_copy.

        For multi-group models, iterates all KV cache groups and allocates
        per-group GVAs. Key format: model@group_id@hash@head_or_tp_rank
        (multi-group) or model@hash@head_or_tp_rank (single-group, backward
        compat with PR #11585).

        Public keys are allocated at most once per step. Allocations are not
        cached across steps. Blocks already committed in the pool are filtered
        out with a medium-agnostic exists check to avoid re-transferring them.
        """
        worker = self._worker
        if not worker.use_layerwise_transfer:
            return None
        if not worker.can_put:
            return None
        for request in requests:
            if request.can_save is None or not request.can_save:
                continue
            block_hashes = request.block_hashes

            all_group_gvas: list[np.ndarray] = []
            all_group_block_ids: list[np.ndarray] = []
            all_group_save_keys: list[str] = []
            request.transfer.partial_save_gva_per_group = [0] * worker.num_kv_cache_groups
            for group_id in range(worker.num_kv_cache_groups):
                block_ids_by_group = request.get_block_ids_array(group_id)
                if block_ids_by_group is None:
                    raise RuntimeError(f"Block IDs are not initialized for request {request.req_id}")
                save_owner = worker._is_layerwise_save_owner(group_id)
                if group_id not in worker.cacheable_group_ids or (not save_owner and not worker.layerwise_offload):
                    all_group_gvas.append(np.zeros(len(block_ids_by_group), dtype=np.int64))
                    all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))
                    continue
                effective_block_size = worker.grouped_block_size[group_id]
                if (
                    worker.layerwise_offload
                    and request.target_token_len > 0
                    and worker.group_uses_align_state[group_id]
                    and group_id in worker._reused_layers_by_group
                ):
                    endpoint_block = (request.target_token_len - 1) // effective_block_size
                    if endpoint_block >= len(block_ids_by_group) or block_ids_by_group[endpoint_block] == NULL_BLOCK_ID:
                        raise ValueError("Recurrent cache endpoint has no allocated state page")
                alloc_size, _ = self.group_object_layout(group_id)
                group_block_hashes = get_block_hashes(block_hashes, effective_block_size, worker.hash_block_size)

                save_start_block = request.save_start_token // effective_block_size
                partial_block_index = get_partial_block_index(
                    request.target_token_len, effective_block_size, len(group_block_hashes), worker.layerwise_offload
                )
                save_end_block = worker._layerwise_save_full_end(request, effective_block_size, partial_block_index)
                if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                    save_start_block = request.load_spec.clamp_save_start(save_start_block, effective_block_size)
                group_store_mask = (
                    request.transfer.store_masks[group_id]
                    if request.transfer.store_masks is not None and group_id < len(request.transfer.store_masks)
                    else None
                )
                end_limit = min(save_end_block, len(block_ids_by_group))
                if not worker.layerwise_offload or worker.group_uses_align_state[group_id]:
                    end_limit = min(end_limit, len(group_block_hashes))
                candidate_blocks = [
                    block_idx
                    for block_idx in _select_block_indices(save_start_block, end_limit, group_store_mask)
                    if block_ids_by_group[block_idx] != NULL_BLOCK_ID
                ]
                assert worker.layerwise_keys is not None
                make_full_key = worker.layerwise_keys.make_full_key
                rank = worker.metadata[group_id].head_or_tp_rank
                num_hashes = len(group_block_hashes)
                candidate_keys = []
                for block_idx in candidate_blocks:
                    if block_idx >= num_hashes:
                        key = worker._make_layerwise_partial_key(request, group_id, block_idx, request.target_token_len)
                    else:
                        block_hash = group_block_hashes[block_idx]
                        hash_str = hash_strings.get(block_hash)
                        if hash_str is None:
                            hash_str = block_hash_to_str(block_hash)
                            hash_strings[block_hash] = hash_str
                        key = make_full_key(group_id, hash_str, rank, worker.pp_rank, worker.pcp_rank, worker.dcp_rank)
                    candidate_keys.append(key)
                partial_key = None
                if (
                    worker.layerwise_offload
                    and partial_block_index is not None
                    and partial_block_index < len(block_ids_by_group)
                ):
                    partial_key = worker._make_layerwise_partial_key(
                        request, group_id, partial_block_index, request.target_token_len
                    )
                if worker.layerwise_offload:
                    pages = worker._snapshot_keys.setdefault(request.req_id, {}).setdefault(group_id, {})
                    for block_idx, key in zip(candidate_blocks, candidate_keys):
                        if block_idx < len(group_block_hashes):
                            pages.pop(block_idx, None)
                        else:
                            pages[block_idx] = key
                    if partial_key is not None:
                        assert partial_block_index is not None
                        pages[partial_block_index] = partial_key
                if not save_owner:
                    all_group_gvas.append(np.zeros(len(block_ids_by_group), dtype=np.int64))
                    all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))
                    continue
                save_mask = worker._layerwise_save_mask(
                    chain(candidate_keys, (partial_key,) if partial_key is not None else ()), group_id
                )
                if save_mask is not None:
                    if partial_key is not None and not save_mask[-1]:
                        partial_key = None
                    candidate_blocks = [block for index, block in enumerate(candidate_blocks) if save_mask[index]]
                    candidate_keys = [key for index, key in enumerate(candidate_keys) if save_mask[index]]
                # Skip blocks already committed in the pool. The exists check
                # is medium-agnostic on purpose: a committed block (DRAM or
                # SSD) does not need re-saving, and the load path rewarms
                # SSD blocks on read.
                probe_started = time.perf_counter()
                missing_keys = worker._pool_keys_missing(candidate_keys)
                missing_keys.difference_update(public_allocated)
                probe_secs = time.perf_counter() - probe_started
                transfer_blocks = [
                    block_idx for block_idx, key in zip(candidate_blocks, candidate_keys) if key in missing_keys
                ]

                # batch_alloc is idempotent: allocating an existing key
                # returns its current, client-registered GVA. Every write
                # target is therefore allocated fresh within this step; no
                # cross-step GVA cache is kept.
                block_gvas: list[int] = []
                if transfer_blocks:
                    transfer_keys = [key for key in candidate_keys if key in missing_keys]
                    # Session-affinity placement: batch_alloc honors per-key
                    # session ids, so this request's blocks land on one node.
                    alloc_started = time.perf_counter()
                    transfer_gvas = worker.m_store.batch_alloc(
                        transfer_keys,
                        [alloc_size] * len(transfer_keys),
                        LAYERWISE_READ_LEASE_TTL_MS,
                        [request.affinity_session_id] * len(transfer_keys),
                    )
                    alloc_secs = time.perf_counter() - alloc_started
                    if alloc_secs >= 2.0 or probe_secs >= 2.0:
                        logger.warning(
                            "[KVPOOL] save prepare slow: req=%s group=%d exists_probe=%.1fs alloc=%.1fs keys=%d",
                            request.req_id,
                            group_id,
                            probe_secs,
                            alloc_secs,
                            len(transfer_keys),
                        )
                    if transfer_gvas is None or len(transfer_gvas) != len(transfer_keys):
                        return False
                    if any(gva <= 0 for gva in transfer_gvas):
                        logger.error(
                            "alloc_gvas FAIL: req=%s group=%d alloc_size=%d alloc_keys=%d gvas_sample=%s fail_count=%d",
                            request.req_id,
                            group_id,
                            alloc_size,
                            len(transfer_keys),
                            transfer_gvas[:5],
                            sum(1 for g in transfer_gvas if g <= 0),
                        )
                    # 0 means allocation failed; UINT64_MAX means a readable
                    # SSD hit. Filter both before converting GVAs to np.int64.
                    block_gvas = [gva if 0 < gva < MEMCACHE_SSD_HIT_GVA else 0 for gva in transfer_gvas]
                    for block_idx, key, gva in zip(transfer_blocks, transfer_keys, block_gvas, strict=True):
                        if gva > 0:
                            all_group_save_keys.append(key)
                            if block_idx < len(group_block_hashes):
                                public_allocated.add(key)
                    if worker.layerwise_offload and any(gva <= 0 for gva in transfer_gvas):
                        return False

                if partial_key is not None:
                    # Partial keys are request-scoped: allocate fresh each step.
                    allocated = worker.m_store.batch_alloc(
                        [partial_key],
                        [alloc_size],
                        LAYERWISE_READ_LEASE_TTL_MS,
                        [request.affinity_session_id],
                    )
                    if not allocated or len(allocated) != 1:
                        return False
                    partial_gva = allocated[0]
                    if 0 < partial_gva < MEMCACHE_SSD_HIT_GVA:
                        all_group_save_keys.append(partial_key)
                    elif partial_gva <= 0:
                        logger.error(
                            "alloc_gvas: partial allocation failed req=%s group=%d block=%d gva=%d",
                            request.req_id,
                            group_id,
                            partial_block_index,
                            partial_gva,
                        )
                    if worker.layerwise_offload and partial_gva <= 0:
                        return False
                    request.transfer.partial_save_gva_per_group[group_id] = (
                        partial_gva if 0 < partial_gva < MEMCACHE_SSD_HIT_GVA else 0
                    )

                logger.debug(
                    "alloc_gvas: req=%s group=%d eff_bs=%d save_blocks=[%d,%d) "
                    "transfer_keys=%d committed=%d masked=%s alloc_size=%d",
                    request.req_id,
                    group_id,
                    effective_block_size,
                    save_start_block,
                    save_end_block,
                    len(transfer_blocks),
                    len(candidate_blocks) - len(transfer_blocks),
                    group_store_mask is not None,
                    alloc_size,
                )

                # Pad block_gvas to match block_ids length (fill 0 for non-transferred blocks)
                full_gvas = [0] * len(block_ids_by_group)
                for blk_idx, gva in zip(transfer_blocks, block_gvas):
                    if blk_idx < len(full_gvas):
                        full_gvas[blk_idx] = gva

                all_group_gvas.append(np.asarray(full_gvas, dtype=np.int64))
                all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))

            if all_group_gvas:
                request.transfer.save_keys = all_group_save_keys
                request.transfer.block_gvas_by_group_np = all_group_gvas
                request.transfer.block_ids_by_group_np = all_group_block_ids
                request.transfer.block_gvas_np = all_group_gvas[0]
                request.transfer.gva_block_offset = 0
        return None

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
                request.transfer.load_keys = [key for group in groups for key in group.keys]
                request.transfer.load_block_gvas_by_group_np = [group.gvas for group in groups]
                request.transfer.load_block_gvas_np = groups[0].gvas
                request.transfer.partial_load_gva_per_group = partial_gvas
                request.transfer.load_gva_block_offset = 0
                ssd_plan = {
                    group_id: {
                        group.block_indices[index]: (group.keys[index], size) for index, size in group.ssd_only.items()
                    }
                    for group_id, group in enumerate(groups)
                    if group.ssd_only
                }
                # Only non-empty when the worker enabled NDS direct load and the key
                # has no DRAM/HBM copy; otherwise None keeps the legacy contract.
                request.transfer.load_ssd_keys_by_group = (
                    [ssd_plan.get(group_id, {}) for group_id in range(len(groups))] if ssd_plan else None
                )

    def _fail_load_preparation(self, request: ReqMeta) -> None:
        logger.error("Memcache load preparation failed for %s", request.req_id)
        self._worker._record_failed_request(request)
        assert request.load_spec is not None
        request.load_spec.can_load = False

    def _lease_step_load_gvas(self, plans: list[_LoadPlan]) -> Iterable[list[list[int]] | None]:
        public_keys: dict[str, None] = {}
        for _, _, request_keys in plans:
            public_keys.update(request_keys)

        scheduler_lease = self._worker._scheduler_gva_read_lease
        public_gvas: dict[str, int] = {}
        if scheduler_lease is not None:
            now = time.time()
            if now >= scheduler_lease.copy_deadline:
                logger.warning(
                    "Scheduler KV read lease reached its estimated expiry %.3f s ago. Continuing the read.",
                    now - scheduler_lease.copy_deadline,
                )
            for key in public_keys:
                gva = scheduler_lease.key_gva_map.get(key)
                if gva is not None:
                    public_gvas[key] = gva
        missing_keys: set[str] = set()
        worker_lookup_keys = [key for key in public_keys if key not in public_gvas]
        # NDS direct load: SSD-only keys bypass the DRAM rewarm; the receiver reads
        # them into the HBM staging buffer in size-bounded waves, so no byte budget
        # is needed here. getattr: tests may build a worker without running __init__.
        ssd_only: dict[str, int] = {}
        if worker_lookup_keys:
            lookup = self._lease_lookup_gvas(worker_lookup_keys, missing_keys=missing_keys)
            if lookup is not None:
                public_gvas.update((key, gva) for key, gva in zip(worker_lookup_keys, lookup.gvas, strict=True) if gva)
                ssd_only.update(lookup.ssd_only)

        for _, groups, request_public_keys in plans:
            private_keys: dict[str, None] = {}
            unavailable = False
            for group in groups:
                for index, key in enumerate(group.keys):
                    if key not in request_public_keys:
                        private_keys[key] = None
                    elif key not in public_gvas:
                        if ssd_only.get(key) is not None:
                            group.ssd_only[index] = ssd_only[key]
                            continue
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
            if private_keys:
                keys = list(private_keys)
                # Private (snapshot) keys have no NDS route: they still need a GVA.
                addresses = self._lease_load_gvas(keys)
                if addresses is not None:
                    private_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)
            if len(private_gvas) != len(private_keys):
                yield None
                continue
            if (
                not self._worker._uses_scheduler_lease
                and scheduler_lease is not None
                and not scheduler_lease.key_gva_map.keys().isdisjoint(request_public_keys)
            ):
                self._worker._uses_scheduler_lease = True
            yield [
                # SSD-only blocks (NDS direct load) keep GVA 0 here on purpose: the
                # receiver serves them from HBM staging instead of batch_copy.
                [public_gvas.get(key, private_gvas.get(key, 0)) for key in group.keys]
                for group in groups
            ]

    def _lease_load_gvas(self, keys: list[str], *, missing_keys: set[str] | None = None) -> list[int] | None:
        """Leased GVAs per key (legacy contract; 0 = no DRAM copy)."""
        lookup = self._lease_lookup_gvas(keys, missing_keys=missing_keys)
        return None if lookup is None else lookup.gvas

    def _lease_lookup_gvas(self, keys: list[str], *, missing_keys: set[str] | None = None) -> _LeaseLookup | None:
        if not keys:
            return _LeaseLookup([], {})
        worker = self._worker
        store = worker.m_store
        step_load_keys = worker._step_load_keys
        nds_direct = getattr(worker, "nds_direct_load", False)
        ssd_only: dict[str, int] = {}

        def note_ssd_only(key: str, size: int) -> None:
            # Any positive object size is accepted: the memcache LocalFS NDS route
            # reads the exact payload length (the on-disk object carries a 384-byte
            # header, so nothing in that path is 512-byte aligned anyway). Objects
            # land in 512-byte aligned staging slots and are scattered by bytes.
            if nds_direct and int(size) > 0:
                ssd_only[key] = int(size)

        # NDS-first: every key that has an SSD object is read through NDS, even when
        # a DRAM copy exists (rewarmed key). The layer-wise query below would
        # otherwise rewarm the object into DRAM and hand the load a GVA, and the
        # G2L batch_copy then costs ~7 ms per row (measured on 128: 1443 rows ->
        # 8-15 s per layer), while NDS reads the same objects in well under a second.
        # Keys without an SSD object (DRAM-only, e.g. written moments ago) keep the
        # legacy lease + layer-wise query contract.
        lookup_indices = list(range(len(keys)))
        if nds_direct:
            for key, size in self._query_storage_sizes(keys, include_rewarmed=True).items():
                note_ssd_only(key, size)
                if key in ssd_only and missing_keys is not None:
                    missing_keys.discard(key)
            lookup_indices = [index for index, key in enumerate(keys) if key not in ssd_only]
        lookup_keys = [keys[index] for index in lookup_indices]

        new_keys = [key for key in lookup_keys if key not in step_load_keys]
        not_ready: set[str] = set()
        if new_keys:
            results = store.batch_add_lease(new_keys, LAYERWISE_READ_LEASE_TTL_MS)
            if results is None or len(results) != len(new_keys):
                return None

            for key, status in zip(new_keys, results, strict=True):
                if status == 0:
                    step_load_keys.add(key)
                elif status in (MEMCACHE_UNMATCHED_STATE, MEMCACHE_UNMATCHED_KEY):
                    not_ready.add(key)
                else:
                    logger.warning("load_gvas: key=%s lease failed result=%d", key, status)

        gvas = [0] * len(keys)
        pending: list[tuple[int, str]] = []
        if lookup_keys:
            # The SDK's default Layerwise query also synchronously rewarms SSD hits.
            infos = store.batch_get_key_info(lookup_keys)
            if infos is None or len(infos) != len(lookup_keys):
                logger.error("Memcache key-info response length mismatch")
                if missing_keys is not None:
                    missing_keys.update(lookup_keys)
                return None

            for index, key, info in zip(lookup_indices, lookup_keys, infos, strict=True):
                size = info.size() if info is not None else 0
                if info is None or size <= 0:
                    if size == 0 and missing_keys is not None:
                        missing_keys.add(key)
                    continue

                gva = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
                if key in step_load_keys:
                    gvas[index] = gva
                    if not gva:
                        note_ssd_only(key, size)
                elif gva and key in not_ready:
                    pending.append((index, key))
                elif not gva:
                    # SSD-only key: no DRAM copy to lease. With NDS direct load the
                    # receiver reads the object straight into HBM instead of waiting
                    # for a rewarm that may never fit the DRAM pool.
                    note_ssd_only(key, size)

        if not pending:
            return _LeaseLookup(gvas, ssd_only)

        # A newly readable key needs a lease and a fresh address under that lease.
        results = store.batch_add_lease([key for _, key in pending], LAYERWISE_READ_LEASE_TTL_MS)
        if results is None or len(results) != len(pending):
            return _LeaseLookup(gvas, ssd_only)

        acquired: list[tuple[int, str]] = []
        for (index, key), status in zip(pending, results, strict=True):
            if status == 0:
                step_load_keys.add(key)
                acquired.append((index, key))
            else:
                logger.warning("load_gvas: key=%s lease failed after query result=%d", key, status)

        if acquired:
            infos = store.batch_get_key_info([key for _, key in acquired])
            if infos is not None and len(infos) == len(acquired):
                for (index, key), info in zip(acquired, infos, strict=True):
                    if info is not None and info.size() > 0:
                        gvas[index] = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
                        if not gvas[index]:
                            note_ssd_only(key, info.size())
        return _LeaseLookup(gvas, ssd_only)

    def _query_storage_sizes(self, keys: list[str], *, include_rewarmed: bool = False) -> dict[str, int]:
        """Object sizes of keys that have an SSD object, via a plain (non layer-wise) key-info query.

        Returns key -> bytes. Without ``include_rewarmed`` only keys without any
        readable DRAM/HBM copy (storage-only descriptor) are reported; with it a key
        that also has a DRAM copy is reported when its descriptor lists an SSD blob
        (memcache ``MediaType::MEDIA_SSD``, the rewarm source). Any SDK failure just
        yields an empty result, which keeps the legacy "missing key" behaviour.
        """
        if not keys:
            return {}
        query = getattr(self._worker.m_store, "batch_get_key_info_storage", None)
        if query is None:
            return {}
        try:
            infos = query(keys)
        except Exception:
            logger.warning("Storage key-info query failed for %d keys", len(keys), exc_info=True)
            return {}
        if infos is None or len(infos) != len(keys):
            logger.warning("Storage key-info response length mismatch for %d keys", len(keys))
            return {}
        sizes: dict[str, int] = {}
        for key, info in zip(keys, infos, strict=True):
            size = info.size() if info is not None else 0
            if size <= 0:
                continue
            gva = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0) if info else 0
            if gva:
                # A DRAM copy exists: only an NDS object when the descriptor also
                # lists its SSD source blob.
                if not include_rewarmed:
                    continue
                types = getattr(info, "type_list", None)
                if types is None or _MEDIA_SSD not in list(types()):
                    continue
            sizes[key] = int(size)
        return sizes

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
        request.transfer.load_masks = worker._compute_reachable_load_masks(request, cached_tokens)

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

            block_ids_by_group = request.get_block_ids_array(group_id)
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
                    or block_ids_by_group[endpoint_block] == NULL_BLOCK_ID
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
                request.transfer.load_masks[group_id]
                if request.transfer.load_masks is not None and group_id < len(request.transfer.load_masks)
                else None
            )
            candidates = _select_block_indices(load_start_block, full_blocks, group_load_mask)
            if any(block_idx >= full_len for block_idx in candidates):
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

            block_indices = [
                block_idx
                for block_idx in candidates
                if block_idx != partial_block_index and block_ids_by_group[block_idx] != NULL_BLOCK_ID
            ]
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
