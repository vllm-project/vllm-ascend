# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Block-key plane: the pool stores one addressable object per block.

Two session protocols live here, both ending in the same worker store I/O:

* Single group (``block_key_hybrid`` unset): one group, one hash-addressed
  object per block plus a request-scoped trailing partial-block key. The
  requests themselves carry the session slots.
* Hybrid (multi-group): per-group request views isolate each group's key
  slots while preserving real request ownership; only complete blocks are
  published, and reachability masks gate both load and save entries.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING

from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, RSWAManager, SlidingWindowManager

from vllm_ascend.core.kv_cache_interface import supports_bounded_replay
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import BatchResultShapeError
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


def selected(mask, index: int) -> bool:
    return mask is None or (0 <= index < len(mask) and bool(mask[index]))


class BlockKeyDataPlane(LayerwiseDataPlane):
    """Session bookkeeping for backends addressing one object per block."""

    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker
        # Publish the chunk boundary only after all layer loads finish.
        self._completed_ends: dict[str, int] = {}
        self._pending_ends: dict[str, int] = {}
        self._retain_running_prefix = self._can_retain_running_prefix(worker)
        if self._retain_running_prefix:
            logger.info("Mooncake layerwise keeps the full-attention prefix resident across prefill chunks")

    @staticmethod
    def _can_retain_running_prefix(worker: LayerwiseKVPoolWorker) -> bool:
        if not (worker.kv_role == "kv_producer" and worker.backend_name == "mooncake" and worker.cacheable_group_ids):
            return False
        if not worker.block_key_hybrid:
            return (
                worker.num_kv_cache_groups == 1
                and worker.kv_cache_config.kv_cache_groups[0].manager_cls is FullAttentionManager
            )
        if not supports_bounded_replay(worker.vllm_config.model_config):
            return False
        for group_id in worker.cacheable_group_ids:
            manager_cls = worker.kv_cache_config.kv_cache_groups[group_id].manager_cls
            if not (issubclass(manager_cls, FullAttentionManager) and not issubclass(manager_cls, RSWAManager)):
                return False
        return True

    def group_object_layout(self, group_id: int) -> tuple[int, int]:
        return sum(self._worker.group_block_len[group_id]), 0

    # --- step entry points -----------------------------------------------------

    def prepare_sessions(
        self, requests: list[ReqMeta], *, on_get_sessions_ready: Callable[[int], None] | None = None
    ) -> dict[int, list[ReqMeta]]:
        worker = self._worker
        if worker.layerwise_offload:
            from .block_key_offload import prepare_offload_sessions

            return prepare_offload_sessions(worker, requests, worker._snapshot_batch_id)
        if worker.block_key_hybrid:
            return self._prepare_hybrid_sessions(requests)
        self._prepare_single_group_sessions(requests, on_get_sessions_ready)
        return {}

    def finish_sessions(self) -> None:
        worker = self._worker
        aborted = worker._layer_load_aborted.is_set()
        if self._pending_ends:
            with worker._invalid_block_ids_lock:
                failed = bool(worker._invalid_block_ids or worker._failed_requests)
            receiver = worker.kv_recv_thread
            if not aborted and not failed and receiver is not None and not receiver.load_disabled.is_set():
                self._completed_ends = self._pending_ends
            self._pending_ends = {}
        if aborted or worker.layerwise_offload:
            self._completed_ends.clear()
            req_ids = worker._current_layerwise_request_ids.copy()
            worker._release_layerwise_requests_for_retry(req_ids)
        else:
            req_ids = worker._current_layerwise_last_chunk_req_ids.copy()
            worker._release_layerwise_requests_terminal(req_ids)
        worker._current_layerwise_request_ids.difference_update(req_ids)
        worker._current_layerwise_last_chunk_req_ids.difference_update(req_ids)

    # --- single-group protocol ---------------------------------------------------

    def _prepare_single_group_sessions(
        self, requests: list[ReqMeta], on_get_sessions_ready: Callable[[int], None] | None = None
    ) -> None:
        worker = self._worker
        worker._layer_load_aborted.clear()
        worker._current_layerwise_request_ids = {request.req_id for request in requests}
        worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
        self._pending_ends.clear()
        get_key_slots: list[tuple[ReqMeta, str, int, int | None]] = []
        for request in requests:
            get_key_slots.extend(
                (request, key, block_id, slot) for key, block_id, slot in self._prepare_single_get_session(request)
            )
        self._completed_ends.clear()
        worker._open_layerwise_get_sessions(get_key_slots)
        if on_get_sessions_ready is not None:
            on_get_sessions_ready(len(get_key_slots))
        for request in requests:
            self._prepare_single_put_session(request)

    def _prepare_single_put_session(self, request: ReqMeta) -> None:
        worker = self._worker
        request.transfer.save_block_keys = []
        request.transfer.save_last_block_key = None
        if not worker._is_layerwise_save_owner() or not request.can_save:
            return

        start_block = request.save_start_token // worker.block_size
        end_block = request.save_end_token // worker.block_size
        if request.load_spec is not None:
            start_block = request.load_spec.clamp_save_start(start_block, worker.block_size)
        group_block_hashes = get_block_hashes(request.block_hashes, worker.block_size, worker.hash_block_size)
        request.transfer.save_key_block_offset = start_block
        request.transfer.save_block_keys = [None] * max(0, end_block - start_block)
        key_slots: list[tuple[str, int | None, int]] = []
        for block_index in range(start_block, min(end_block, len(group_block_hashes), len(request.block_ids))):
            if request.block_ids[block_index] == NULL_BLOCK_ID:
                continue
            key = worker._make_layerwise_full_key(0, block_hash_to_str(group_block_hashes[block_index]))
            key_slots.append((key, block_index - start_block, block_index))

        if request.partial_block_index is not None:
            key_slots.append(
                (worker._make_layerwise_full_key(0, f"{request.req_id}_lastblock"), None, request.partial_block_index)
            )

        save_mask = worker._layerwise_save_mask(key for key, _, _ in key_slots)
        if save_mask is not None:
            key_slots = [entry for entry, owned in zip(key_slots, save_mask, strict=True) if owned]
        requested_keys = list(dict.fromkeys(key for key, _, _ in key_slots))
        if not requested_keys:
            return
        with worker._put_started_keys_lock:
            previously_started = set(requested_keys) & worker._put_started_keys
            new_keys = [key for key in requested_keys if key not in worker._put_started_keys]

        if worker.kv_role == "kv_consumer" and worker.save_decode_cache:
            # Fill only Prefill ancestors missing from the pool when Decode
            # first saves a completed block.
            missing_keys = worker._pool_keys_missing(new_keys)
            new_keys = [key for key in new_keys if key in missing_keys]

        started = set(previously_started)
        if new_keys:
            try:
                results = worker._start_layerwise_put_keys(new_keys, worker._layerwise_object_size_bytes())
            except Exception as exc:
                logger.error("Layerwise batch_put_start failed keys=%s error=%s", new_keys, exc)
                with worker._put_started_keys_lock:
                    worker._put_started_keys.update(new_keys)
                worker._queue_layerwise_revoke_keys(new_keys)
            else:
                newly_started = {key for key, result in zip(new_keys, results, strict=True) if result == 0}
                with worker._put_started_keys_lock:
                    worker._put_started_keys.update(newly_started)
                started.update(newly_started)

        for key, slot, _ in key_slots:
            if key not in started:
                continue
            if slot is None:
                request.transfer.save_last_block_key = key
            else:
                request.transfer.save_block_keys[slot] = key
        worker._layerwise_session_tracker.register_put_keys(
            request.req_id,
            ((key, block_index) for key, _, block_index in key_slots if key in started),
        )

    def _prepare_single_get_session(self, request: ReqMeta) -> list[tuple[str, int, int | None]]:
        worker = self._worker
        request.transfer.load_block_keys = []
        request.transfer.load_last_block_key = None
        request.transfer.load_keys = []
        load_spec = request.load_spec
        if self._retain_running_prefix and not worker.use_kvpp:
            if not request.is_last_chunk:
                self._pending_ends[request.req_id] = request.target_token_len
            # Running full-attention requests append pages. New and resumed
            # requests have no computed prefix, even when the request ID repeats.
            if (
                load_spec is None
                and request.computed_prefix_tokens > 0
                and self._completed_ends.get(request.req_id) == request.computed_prefix_tokens
            ):
                return []

        current_entries: list[tuple[str, int]] = []
        if load_spec is not None and load_spec.can_load:
            cached_tokens = load_spec.kvpool_cached_tokens
            if not worker.use_eagle:
                cached_tokens = load_spec.pool_hit_tokens
            start_block = load_spec.vllm_cached_tokens // worker.block_size
            cached_full_blocks = cached_tokens // worker.block_size
            group_block_hashes = get_block_hashes(request.block_hashes, worker.block_size, worker.hash_block_size)
            end_block = min(cached_full_blocks, len(group_block_hashes))
            for block_index in range(start_block, end_block):
                current_entries.append(
                    (
                        worker._make_layerwise_full_key(0, block_hash_to_str(group_block_hashes[block_index])),
                        block_index,
                    )
                )
            needs_last_block = cached_tokens % worker.block_size != 0 or (
                cached_tokens > 0 and end_block < cached_full_blocks
            )
            partial_block_index = cached_full_blocks if cached_tokens % worker.block_size else cached_full_blocks - 1
            if needs_last_block and 0 <= partial_block_index < len(request.block_ids):
                current_entries.append(
                    (
                        worker._make_layerwise_full_key(0, f"{request.req_id}_lastblock"),
                        partial_block_index,
                    )
                )

        load_entries = worker._layerwise_session_tracker.prepare_load_entries(request.req_id, current_entries)
        valid_entries = [
            (key, block_index)
            for key, block_index in load_entries
            if 0 <= block_index < len(request.block_ids) and request.block_ids[block_index] != NULL_BLOCK_ID
        ]
        if not valid_entries:
            return []
        request.transfer.load_key_block_offset = 0
        request.transfer.load_block_keys = [None] * (max(block_index for _, block_index in valid_entries) + 1)
        key_slots: list[tuple[str, int, int | None]] = []
        for key, block_index in valid_entries:
            request.transfer.load_block_keys[block_index] = key
            key_slots.append((key, request.block_ids[block_index], block_index))
        return key_slots

    # --- hybrid (multi-group) protocol ---------------------------------------------

    def _prepare_hybrid_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        worker = self._worker
        worker._layer_load_aborted.clear()
        with worker._put_started_keys_lock:
            previously_started = worker._put_started_keys.copy()
        try:
            return self._prepare_group_sessions(requests)
        except Exception:
            # Preparation has not submitted payload transfers yet. Roll back other
            # groups too if a later group's session allocation fails.
            worker._layer_load_aborted.set()
            with worker._put_started_keys_lock:
                keys = list(worker._put_started_keys - previously_started)
            worker._queue_layerwise_revoke_keys(keys)
            self.finish_sessions()
            raise

    def _prepare_group_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """Views isolate per-group key slots while preserving real request ownership.

        Hybrid pooling publishes only complete blocks. Partial compressor/SWA state
        is not a portable snapshot: the shared coordinator supplies aligned extents
        and masks for the reachable state at each boundary.
        """
        worker = self._worker
        result: dict[int, list[ReqMeta]] = {group: [] for group in range(worker.num_kv_cache_groups)}
        get_slots: list[tuple[ReqMeta, str, int, int | None]] = []
        tracker = worker._layerwise_session_tracker
        resident_prefill = worker.kv_role == "kv_producer" and not worker.layerwise_offload
        check_window_loads = False
        worker._current_layerwise_request_ids = {request.req_id for request in requests}
        worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
        for request in requests:
            cached_tokens = request.save_start_token
            if request.load_spec is not None and request.load_spec.can_load:
                cached_tokens = request.load_spec.kvpool_cached_tokens
                if not worker.use_eagle and len(worker.cacheable_group_ids) == worker.num_kv_cache_groups:
                    cached_tokens = request.load_spec.pool_hit_tokens
            # Reallocated requests have no computed prefix and must replay tracked keys.
            running = request.load_spec is None and 0 < cached_tokens <= request.computed_prefix_tokens
            load_masks = None
            masks_ready = False
            for group in worker.cacheable_group_ids:
                if group not in worker.group_num_layers:
                    raise RuntimeError(f"Mooncake layerwise: missing group_num_layers entry for cache group {group}")
                if worker.group_num_layers[group] == 0:
                    # PP projects global groups onto this stage; empty groups
                    # have no local cache object to save or load.
                    continue
                # Skip private rings before deriving token hashes: their physical
                # capacity need not even be divisible by the hash block size.
                block_size = worker.grouped_block_size[group]
                view = copy(request)
                # Keep the complete group block table: LayerBatchBuilder indexes it
                # using task.group_id. Only key/session metadata is group-local.
                view.transfer.save_block_keys = []
                view.transfer.load_block_keys = []
                view.transfer.load_keys = []
                view.transfer.save_last_block_key = view.transfer.load_last_block_key = None
                view.partial_block_index = None
                result[group].append(view)
                view.transfer.load_key_block_offset = 0
                ids = request.block_ids_by_group[group]
                hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
                store_mask = request.transfer.store_masks[group] if request.transfer.store_masks is not None else None

                def key(index, group=group, hashes=hashes):
                    if index >= len(hashes):
                        raise RuntimeError(
                            f"Missing prefill window hash: req={request.req_id} group={group} block={index}"
                        )
                    return worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))

                manager = worker.kv_cache_config.kv_cache_groups[group].manager_cls
                is_window = issubclass(manager, SlidingWindowManager)
                keep_local = resident_prefill and not worker.has_shared_kv and (
                    is_window or manager is FullAttentionManager
                )
                if not (running and (self._retain_running_prefix or keep_local)):
                    if not masks_ready:
                        load_masks = worker._compute_reachable_load_masks(request, cached_tokens)
                        masks_ready = True
                    load_mask = load_masks[group] if load_masks is not None else None
                    start = request.load_spec.vllm_cached_tokens // block_size if request.load_spec is not None else 0
                    # Only an explicit reachability mask distinguishes live pages from evicted holes.
                    window = resident_prefill and is_window and load_mask is not None
                    load_end = cached_tokens // block_size
                    if not window:
                        load_end = min(load_end, len(ids))
                    entries = (
                        [
                            (key(index), index)
                            for index in range(start, load_end if window else min(load_end, len(hashes)))
                            if selected(load_mask, index)
                        ]
                        if request.load_spec is not None and request.load_spec.can_load
                        else []
                    )
                    entries = tracker.prepare_load_entries(request.req_id, entries, group_id=group)
                    entries = [
                        (name, index)
                        for name, index in entries
                        if start <= index < load_end
                        and selected(load_mask, index)
                        and (window or ids[index] != NULL_BLOCK_ID)
                    ]
                    if window:
                        check_window_loads |= bool(entries)
                        for _, index in entries:
                            if index >= len(ids) or not 0 < ids[index] < worker.num_blocks:
                                raise RuntimeError(
                                    f"Missing prefill window destination: req={request.req_id} "
                                    f"group={group} block={index}"
                                )
                    view.transfer.load_block_keys = [None] * (max((index for _, index in entries), default=-1) + 1)
                    for name, index in entries:
                        view.transfer.load_block_keys[index] = name
                        get_slots.append((view, name, ids[index], index))

                start = request.save_start_token // block_size
                end = min(request.save_end_token // block_size, len(hashes), len(ids))
                if request.load_spec is not None:
                    start = request.load_spec.clamp_save_start(start, block_size)
                view.save_end_token = end * block_size
                view.transfer.save_key_block_offset = start
                view.transfer.save_block_keys = [None] * max(0, end - start)
                if not request.can_save or not worker._is_layerwise_save_owner(group):
                    continue
                # The store mask selects logical blocks that may still map to null blocks.
                key_indices = [
                    (key(index), index)
                    for index in range(start, end)
                    if selected(store_mask, index) and ids[index] != NULL_BLOCK_ID
                ]
                save_mask = worker._layerwise_save_mask((name for name, _ in key_indices), group)
                if save_mask is not None:
                    key_indices = [entry for entry, owned in zip(key_indices, save_mask, strict=True) if owned]
                names = [name for name, _ in key_indices]
                with worker._put_started_keys_lock:
                    started = set(names) & worker._put_started_keys
                new = [name for name in names if name not in started]
                # A block that is already readable in the pool must never be re-put.
                # Mooncake refuses to write into a committed object
                # (MMC_UNMATCHED_KEY) and the aborted session leaves that object
                # unusable for every reader. `_put_started_keys` only covers writers
                # still in flight, and it is cleared once a session commits, so
                # every later request sharing the prefix — and every concurrent
                # prefill rank, whose keys carry no DP component — would otherwise
                # re-open a session over the same committed blocks forever.
                # The non-layerwise path filters through
                # Backend.requires_exists_before_put; the hybrid path must too.
                if new:
                    missing = worker._filter_pool_existing_keys(new)
                    if len(missing) != len(new):
                        logger.debug(
                            "Mooncake hybrid: req=%s group=%d skipping %d/%d blocks already pooled",
                            request.req_id,
                            group,
                            len(new) - len(missing),
                            len(new),
                        )
                    new = missing
                if new:
                    try:
                        codes = worker._start_layerwise_put_keys(new, sum(worker.group_block_len[group]))
                    except BatchResultShapeError as exc:
                        worker._queue_layerwise_revoke_keys(new)
                        logger.error("Invalid batch_put_start results for group %d: %s", group, exc)
                        codes = [-1] * len(new)
                    except Exception:
                        worker._queue_layerwise_revoke_keys(new)
                        raise
                    started_now = {name for name, code in zip(new, codes, strict=True) if code == 0}
                    rejected = [name for name, code in zip(new, codes, strict=True) if code != 0]
                    if rejected:
                        # Non-zero means the session was never opened, so this rank
                        # owns nothing to revoke — and revoking a key another rank
                        # committed would discard its object. Report instead of
                        # acting: this used to be dropped in silence, which is how a
                        # permanently unhittable pool went unnoticed.
                        logger.warning(
                            "Mooncake hybrid put_start rejected %d/%d keys for group %d (codes=%s); "
                            "those blocks stay unsaved this step.",
                            len(rejected),
                            len(new),
                            group,
                            [code for code in codes if code != 0][:4],
                        )
                    started.update(started_now)
                    if started_now:
                        with worker._put_started_keys_lock:
                            worker._put_started_keys.update(started_now)
                for name, index in key_indices:
                    if name in started:
                        view.transfer.save_block_keys[index - start] = name
                tracker.register_put_keys(
                    request.req_id, ((name, index) for name, index in key_indices if name in started), group_id=group
                )
        worker._open_layerwise_get_sessions(get_slots)
        if check_window_loads:
            # Fail while preparation can still revoke this step's PUTs.
            worker._check_hybrid_load_errors()
        return result
