# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GVA plane: the pool stores data behind worker-allocated virtual addresses."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    memcache_meta_prefetch_configured,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LAYERWISE_READ_LEASE_TTL_MS,
    LAYERWISE_SOFT_PIN_TTL_MS,
    MEMCACHE_SSD_HIT_GVA,
    LayerTransferTask,
    SharedBlockData,
    SoftPinBatch,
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


_LoadPlan = tuple[ReqMeta, list[_LoadGroup], dict[str, None]]


@dataclass
class _RequestPins:
    # Public history stays useful until the request finishes or is preempted.
    request_keys: set[str] = field(default_factory=set)
    # Private snapshots and window pages expire as the next load moves past them.
    chunk_keys: set[str] = field(default_factory=set)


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
        self._temporary_save_keys: list[str] = []
        self._request_pins: dict[str, _RequestPins] = {}
        self._pin_candidates: dict[tuple[str, str], bool] | None = None
        self._pins_after_write: SoftPinBatch | None = None

    def _record_pins(self, batch: SoftPinBatch) -> None:
        if batch.results is None:
            return
        released = []
        for req_id, key, chunk, status in zip(
            batch.req_ids, batch.keys, batch.chunk_pin_mask, batch.results, strict=True
        ):
            if status != 0:
                continue
            pins = self._request_pins.get(req_id)
            if pins is None:
                # The request finished while its last asynchronous save was in flight.
                released.append(key)
            else:
                (pins.chunk_keys if chunk else pins.request_keys).add(key)
        if released:
            self._worker.m_store.soft_pin_dec(released)

    def finish_pins(self, finished: set[str] | None = None) -> None:
        """After the save fence, release preempted requests or all requests on shutdown."""
        if self._pins_after_write is not None:
            self._record_pins(self._pins_after_write)
            self._pins_after_write = None
        self.release_pins(finished if finished is not None else set(self._request_pins))

    def release_pins(self, req_ids: set[str]) -> None:
        keys: list[str] = []
        for req_id in req_ids:
            pins = self._request_pins.pop(req_id, None)
            if pins is not None:
                keys.extend(pins.request_keys)
                keys.extend(pins.chunk_keys)
        if keys:
            self._worker.m_store.soft_pin_dec(keys)

    def bind_pins(self, last_task: LayerTransferTask | None) -> None:
        """Pin hits now. Only the task that publishes this step can pin new writes."""
        if not self._pin_candidates or self._worker._save_disabled.is_set():
            return
        publishing = set(last_task.write_finish_keys) if last_task is not None else set()
        ready, after_write = SoftPinBatch(), SoftPinBatch()
        for (req_id, key), chunk in self._pin_candidates.items():
            batch = after_write if key in publishing else ready
            batch.keys.append(key)
            batch.req_ids.append(req_id)
            batch.chunk_pin_mask.append(chunk)
        self._pin_candidates.clear()
        if ready.keys:
            ready.results = self._worker.m_store.soft_pin_add(ready.keys, LAYERWISE_SOFT_PIN_TTL_MS)
            self._record_pins(ready)
        if last_task is not None and after_write.keys:
            last_task.pins_after_write = self._pins_after_write = after_write

    def _collect_load_pins(self, request: ReqMeta, groups: list[_LoadGroup], private_keys: dict[str, None]) -> None:
        assert self._pin_candidates is not None and request.load_spec is not None
        worker = self._worker
        pins = self._request_pins.setdefault(request.req_id, _RequestPins())
        expired = pins.chunk_keys.difference(private_keys)
        windows = {g for g, *_ in worker._get_continuation_window_pages(request, request.target_token_len)}
        for gid, group in enumerate(groups):
            if gid not in worker._reused_layers_by_group or not worker._is_layerwise_save_owner(gid):
                continue
            window = gid in windows or worker.group_uses_align_state[gid]
            if window:
                expired.difference_update(group.keys)
            # A continuation reloads the whole prefix. Only a snapshot switching
            # to a public key can add history that was not in the preceding save.
            keys = group.keys
            if request.load_spec.layerwise_previous_step and not window:
                keys = [keys[i] for i in group.snapshot_fallbacks]
            keys = [k for k in keys if k not in pins.request_keys and k not in pins.chunk_keys]
            if not keys:
                continue
            # PCP replicas read the same keys. Use the existing writer assignment
            # only for new candidates, without hashing the entire history again.
            mask = worker._layerwise_save_mask(keys, gid)
            for i, key in enumerate(keys):
                if mask is None or mask[i]:
                    self._pin_candidates[request.req_id, key] = window or key in private_keys
        if expired:
            pins.chunk_keys.difference_update(expired)
            worker.m_store.soft_pin_dec(list(expired))

    def group_object_layout(self, group_id: int) -> tuple[int, int]:
        worker = self._worker
        gbl = worker.group_block_len.get(group_id) or []
        if not gbl:
            return worker.page_size_bytes, 0

        shard_bytes = sum(gbl)
        # Only standalone DCP packs shards into a shared object. Replicated
        # groups need one payload and stacked PCP+DCP uses a key per shard.
        if (
            worker.pcp_size == 1
            and worker.put_step > 1
            and worker.dcp_size > 1
            and group_id not in worker.dcp_replicated_group_ids
        ):
            return shard_bytes * worker.dcp_size, shard_bytes * worker.dcp_rank
        return shard_bytes, 0

    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """GVA opens no pool sessions; resolve the transfer targets instead.

        Protect the previous partial before allocating the next snapshot:
        load preparation queries the pool-registered GVA of the previous
        step's snapshot, so it must complete before save allocation
        repoints the partial key at a fresh one.
        """
        self._pin_candidates = {} if self._worker.layerwise_offload else None
        self._prepare_load_gvas(requests)
        self._alloc_gvas_for_save(requests)
        return {}

    @property
    def has_temporary_saves(self) -> bool:
        return bool(self._temporary_save_keys)

    def finish_sessions(self, *, writes_complete: bool = False) -> None:
        """Release temporary writes after the step's transfers end."""
        worker = self._worker
        keys, self._temporary_save_keys = self._temporary_save_keys, []
        if not keys:
            return
        status = 0 if writes_complete else -1
        for batch in worker._layerwise_key_batches(keys):
            try:
                results = worker.m_store.batch_write_finish(batch, [status] * len(batch))
                if results is None or len(results) != len(batch) or any(result != 0 for result in results):
                    logger.warning("Memcache could not finish all temporary KV writes")
                if writes_complete:
                    store = worker.m_store.store
                    assert store is not None
                    results = store.remove_batch(batch)
                    if results is None or len(results) != len(batch) or any(result != 0 for result in results):
                        logger.warning("Memcache could not remove all temporary KV keys")
            except Exception:
                logger.exception("Memcache temporary KV cleanup failed")

    # --- save path -----------------------------------------------------------

    def allocate_temporary_saves(
        self, requests: list[ReqMeta], group_id: int, local_saves: SharedBlockData | None = None
    ) -> SharedBlockData | None:
        """Allocate private write targets for KV that a later layer reads on this rank."""
        worker = self._worker
        block_size = worker.grouped_block_size[group_id]
        blocks_to_save = []
        for request in requests:
            if not request.can_save:
                continue
            start_token = request.save_start_token
            if request.load_spec is not None and request.load_spec.can_load:
                start_token = max(start_token, request.load_spec.pool_hit_tokens)
            if start_token >= request.target_token_len:
                continue
            ids: np.ndarray | list[int] | None = request.get_block_ids_array(group_id)
            if ids is None:
                ids = request.block_ids_by_group[group_id]
            start = start_token // block_size
            stop = (request.target_token_len + block_size - 1) // block_size
            blocks_to_save.append(np.asarray(ids[start:stop], dtype=np.int64))

        if not blocks_to_save:
            return None
        block_ids = np.unique(np.concatenate(blocks_to_save))
        block_ids = block_ids[block_ids != 0]
        if local_saves is not None:
            # PCP may have assigned only a subset of the public writes to this rank.
            block_ids = np.setdiff1d(block_ids, local_saves.block_ids_arr)
        if not block_ids.size:
            return None

        # Only entries read by later layers need space on this rank.
        alloc_size = worker._temporary_page_sizes[group_id]
        key_prefix = f"layerwise-step/{uuid4().hex}/"
        keys = [key_prefix + str(block_id) for block_id in block_ids]
        gvas = []
        for batch in worker._layerwise_key_batches(keys):
            addresses = worker.m_store.batch_alloc(batch, [alloc_size] * len(batch), LAYERWISE_READ_LEASE_TTL_MS)
            valid = []
            if addresses is not None:
                for key, address in zip(batch, addresses):
                    if 0 < address < MEMCACHE_SSD_HIT_GVA:
                        self._temporary_save_keys.append(key)
                        valid.append(address)
            if addresses is None or len(addresses) != len(batch) or len(valid) != len(batch):
                raise RuntimeError(f"Memcache could not allocate temporary KV pages for group {group_id}")
            gvas.extend(valid)
        return SharedBlockData(block_ids, np.asarray(gvas, dtype=np.int64), [], [])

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

            collect_pins = self._pin_candidates is not None and not request.is_last_chunk
            if collect_pins:
                windows = {
                    g: span
                    for g, _, _, span in worker._get_continuation_window_pages(request, request.target_token_len)
                }
                pins = self._request_pins.setdefault(request.req_id, _RequestPins())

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
                # The save mask already selected the replica responsible for each key.
                # Include dedup hits, but skip checkpoint pages outside the live window.
                if collect_pins and group_id in worker._reused_layers_by_group:
                    assert self._pin_candidates is not None
                    window = windows.get(group_id)
                    for block, key in zip(candidate_blocks, candidate_keys):
                        if window is not None and not window.start <= block < window.stop:
                            continue
                        if key not in pins.request_keys and key not in pins.chunk_keys:
                            self._pin_candidates[request.req_id, key] = (
                                window is not None or worker.group_uses_align_state[group_id] or block >= num_hashes
                            )
                    if partial_key is not None and partial_key not in pins.chunk_keys:
                        self._pin_candidates[request.req_id, partial_key] = True
                # Skip blocks already committed in the pool. The exists check
                # is medium-agnostic on purpose: a committed block (DRAM or
                # SSD) does not need re-saving, and the load path rewarms
                # SSD blocks on read.
                missing_keys = worker._pool_keys_missing(candidate_keys)
                missing_keys.difference_update(public_allocated)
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
                    transfer_gvas = worker.m_store.batch_alloc(
                        transfer_keys,
                        [alloc_size] * len(transfer_keys),
                        LAYERWISE_READ_LEASE_TTL_MS,
                        [request.affinity_session_id] * len(transfer_keys),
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

    def build_cross_layer_load_data(
        self,
        requests: list[ReqMeta],
        group_id: int,
        source_load_task: LayerTransferTask | None,
        step_save_data: SharedBlockData | None,
        temporary_save_data: SharedBlockData | None = None,
    ) -> tuple[SharedBlockData, SharedBlockData]:
        """Build the reader's ordinary loads and reverse copies from the source layer's addresses."""
        worker = self._worker
        block_size = worker.grouped_block_size[group_id]
        blocks_by_request = {}
        for request in requests:
            ids: np.ndarray | list[int] | None = request.get_block_ids_array(group_id)
            if ids is None:
                ids = request.block_ids_by_group[group_id]
            count = (request.target_token_len + block_size - 1) // block_size
            if len(ids) < count:
                raise ValueError(f"Missing block table for cross-layer KV read in request {request.req_id}")
            blocks_by_request[id(request)] = ids[:count]

        pages = np.unique(np.concatenate(list(blocks_by_request.values())))
        pages = pages[pages != 0]
        leased_gvas = np.zeros(pages.size, dtype=np.int64)
        written_gvas = np.zeros_like(leased_gvas)
        source_load_data = source_load_task.shared_block_data if source_load_task is not None else None
        for data, addresses in (
            (source_load_data, leased_gvas),
            (step_save_data, written_gvas),
            (temporary_save_data, written_gvas),
        ):
            if data is None:
                continue
            assert data.block_gvas_arr is not None
            positions = np.asarray(np.searchsorted(pages, data.block_ids_arr))
            indices = np.flatnonzero((positions < pages.size) & (data.block_gvas_arr > 0))
            indices = indices[pages[positions[indices]] == data.block_ids_arr[indices]]
            addresses[positions[indices]] = data.block_gvas_arr[indices]

        if source_load_task is not None:
            # The source layer may load its old tail before appending this step's tokens.
            partial_blocks = []
            for block_range in source_load_task.block_ranges:
                idx = block_range.partial_block_index
                ids = blocks_by_request[id(block_range.request)]
                if idx is not None and idx < len(ids):
                    partial_blocks.append(ids[idx])
            if partial_blocks:
                leased_gvas[np.isin(pages, partial_blocks)] = 0

        missing = (leased_gvas == 0) & (written_gvas == 0)
        if missing.any():
            # Save deduplication can skip a committed key or a key saved by another request.
            relevant = {pages[pos]: pos for pos in np.flatnonzero(missing | (written_gvas > 0))}
            keys_by_pos = {}
            for request in requests:
                hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
                full_hashes = min(request.target_token_len // block_size, len(hashes))
                for block_idx, block in enumerate(blocks_by_request[id(request)]):
                    pos = relevant.get(block)
                    if pos is None:
                        continue
                    if block_idx < full_hashes:
                        keys_by_pos[pos] = worker._make_layerwise_full_key(
                            group_id, block_hash_to_str(hashes[block_idx])
                        )
                        continue
                    if not missing[pos]:
                        continue
                    snapshot = worker._snapshot_keys.get(request.req_id, {}).get(group_id, {})
                    key = snapshot.get(block_idx)
                    # A retained snapshot for an earlier chunk may omit this step's tokens.
                    if key is not None and key == worker._make_layerwise_partial_key(
                        request, group_id, block_idx, request.target_token_len
                    ):
                        keys_by_pos[pos] = key
            written_by_key = {key: written_gvas[pos] for pos, key in keys_by_pos.items() if written_gvas[pos]}
            committed = defaultdict(list)
            for pos in np.flatnonzero(missing):
                key = keys_by_pos.get(pos)
                if key in written_by_key:
                    written_gvas[pos] = written_by_key[key]
                elif key is not None:
                    committed[key].append(pos)
            for keys in worker._layerwise_key_batches(list(committed)):
                addresses = self._lease_load_gvas(keys)
                if addresses is not None:
                    for key, gva in zip(keys, addresses, strict=True):
                        leased_gvas[committed[key]] = gva
            if np.any((leased_gvas == 0) & (written_gvas == 0)):
                raise RuntimeError("Cross-layer KV is missing from both the pool and this step's saves")

        written = written_gvas > 0
        current = SharedBlockData(pages[written], written_gvas[written], [], [])
        if temporary_save_data is not None and step_save_data is not None:
            # PCP can mix public and temporary saves. Match the final GVAs because
            # deduplication can map several block IDs to the same saved page.
            current.temporary_block_mask = np.isin(current.block_gvas_arr, temporary_save_data.block_gvas_arr)
        return SharedBlockData(pages[~written], leased_gvas[~written], [], []), current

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
        if worker_lookup_keys:
            worker_gvas = self._lease_load_gvas(worker_lookup_keys, missing_keys=missing_keys)
            if worker_gvas is not None:
                public_gvas.update((key, gva) for key, gva in zip(worker_lookup_keys, worker_gvas, strict=True) if gva)

        for request, groups, request_public_keys in plans:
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
            if private_keys:
                keys = list(private_keys)
                addresses = self._lease_load_gvas(keys)
                if addresses is not None:
                    private_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)
            if len(private_gvas) != len(private_keys):
                yield None
                continue
            if self._pin_candidates is not None and not request.is_last_chunk:
                self._collect_load_pins(request, groups, private_keys)
            if (
                not self._worker._uses_scheduler_lease
                and scheduler_lease is not None
                and not scheduler_lease.key_gva_map.keys().isdisjoint(request_public_keys)
            ):
                self._worker._uses_scheduler_lease = True
            yield [
                [public_gvas[key] if key in public_gvas else private_gvas[key] for key in group.keys]
                for group in groups
            ]

    def _lease_load_gvas(self, keys: list[str], *, missing_keys: set[str] | None = None) -> list[int] | None:
        if not keys:
            return []
        worker = self._worker
        store = worker.m_store
        step_load_keys = worker._step_load_keys

        new_keys = [key for key in keys if key not in step_load_keys]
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

        # The SDK's default Layerwise query also synchronously rewarms SSD hits.
        infos = store.batch_get_key_info(keys)
        if infos is None or len(infos) != len(keys):
            logger.error("Memcache key-info response length mismatch")
            if missing_keys is not None:
                missing_keys.update(keys)
            return None

        gvas = [0] * len(keys)
        pending: list[tuple[int, str]] = []
        for index, (key, info) in enumerate(zip(keys, infos, strict=True)):
            size = info.size() if info is not None else 0
            if info is None or size <= 0:
                if size == 0 and missing_keys is not None:
                    missing_keys.add(key)
                continue

            gva = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
            if key in step_load_keys:
                gvas[index] = gva
            elif gva and key in not_ready:
                pending.append((index, key))

        if not pending:
            return gvas

        # A newly readable key needs a lease and a fresh address under that lease.
        results = store.batch_add_lease([key for _, key in pending], LAYERWISE_READ_LEASE_TTL_MS)
        if results is None or len(results) != len(pending):
            return gvas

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
                for (index, _), info in zip(acquired, infos, strict=True):
                    if info is not None and info.size() > 0:
                        gvas[index] = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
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
