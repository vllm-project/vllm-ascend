# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-local Mooncake sessions for prefill scratch-buffer reuse.

Full blocks retain the ordinary pool wire format. Private snapshots use immutable
keys scoped to a scheduling batch so the next chunk cannot overwrite an active
read. The worker tracks them by the existing request ID.
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    BatchResultShapeError,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    get_partial_block_index,
    sliding_window_pages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key import selected
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


_OBJECT_ALREADY_EXISTS = -705


class BlockKeySnapshot(NamedTuple):
    key: str
    endpoint: int


def _make_snapshot(
    worker: LayerwiseKVPoolWorker, group: int, index: int, endpoint: int, snapshot_scope: str
) -> BlockKeySnapshot:
    key = worker._make_layerwise_full_key(group, f"offload_v1:{snapshot_scope}:{endpoint}:{index}")
    return BlockKeySnapshot(key, endpoint)


def _num_retained_tokens(worker, group: int) -> int | None:
    config = getattr(worker, "kv_cache_config", None)
    if config is None or group not in worker._reused_layers_by_group:
        return None
    cache_group = config.kv_cache_groups[group]
    spec = get_group_layout(cache_group)
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[cache_group.layer_names[0]]
    return getattr(spec, "num_retained_tokens", None)


def _continuation_window(worker, group, endpoint, page_tokens, request) -> slice | None:
    retained_tokens = _num_retained_tokens(worker, group)
    if retained_tokens is None:
        return None
    prompt_end = getattr(request, "num_prompt_tokens", None)
    in_prefill = prompt_end is not None and request.target_token_len <= prompt_end
    # Target prefill retains the same window with or without speculation.
    if not in_prefill and getattr(getattr(worker, "vllm_config", None), "speculative_config", None) is not None:
        return None
    return sliding_window_pages(endpoint, retained_tokens, page_tokens)


def _load_entries(worker, request, group, hashes, mask):
    spec = request.load_spec
    if spec is None or not spec.can_load:
        return []
    running = spec.layerwise_previous_step
    if running and group not in worker._reused_layers_by_group:
        return []
    tokens = spec.kvpool_cached_tokens
    size = worker.grouped_block_size[group]
    end = (tokens + size - 1) // size
    ids = request.block_ids_by_group[group]
    if end > len(ids):
        raise ValueError("Mooncake offload restore exceeds the allocated block table")
    snapshots = worker._block_key_snapshots.get(request.req_id, {}).get(group, {}) if running else {}
    if running and worker.group_uses_align_state[group] and end:
        index = end - 1
        snapshot = snapshots.get(index)
        if ids[index] == NULL_BLOCK_ID or snapshot is None or snapshot.endpoint != tokens:
            raise ValueError("Mooncake recurrent restore requires its exact saved snapshot endpoint")
        return [(snapshot.key, index)]

    live_window = running and _num_retained_tokens(worker, group) is not None
    window = _continuation_window(worker, group, tokens, size, request) if live_window else None
    entries = []
    for index in range(window.start if window is not None else 0, end):
        if live_window:
            if mask is not None and index < len(mask) and not mask[index] and index not in snapshots:
                continue
        elif index not in snapshots and not selected(mask, index):
            continue
        if ids[index] == NULL_BLOCK_ID:
            if live_window:
                continue
            raise ValueError("Mooncake offload restore selected a null block")
        snapshot = snapshots.get(index)
        if snapshot is None:
            if index >= min(tokens // size, len(hashes)):
                raise ValueError("Mooncake offload restore has no exact snapshot identity")
            key = worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))
        else:
            key = snapshot.key
        entries.append((key, index))
    return entries


def _save_entries(worker, request, view, group, hashes, snapshots, snapshot_scope):
    if not request.can_save:
        return []
    size = worker.grouped_block_size[group]
    recurrent = worker.group_uses_align_state[group]
    reuses_buffer = group in worker._reused_layers_by_group
    reused_state = recurrent and reuses_buffer
    if (
        reused_state
        and worker.vllm_config.speculative_config is not None
        and request.num_prompt_tokens is not None
        and request.target_token_len > request.num_prompt_tokens
    ):
        raise NotImplementedError("Shared recurrent state supports speculative prefill, not decode commits")
    tokens = request.target_token_len
    partial = get_partial_block_index(tokens, size, len(hashes), reuses_buffer and not recurrent)
    if reused_state and tokens > 0:
        partial = (tokens - 1) // size
    end = tokens // size
    if recurrent or not reuses_buffer:
        end = min(end, len(hashes))
    if not recurrent and partial is not None:
        end = min(end, partial)
    start = request.save_start_token // size
    load_spec = request.load_spec
    if load_spec is not None and not load_spec.layerwise_previous_step:
        start = load_spec.clamp_save_start(start, size)
    start = min(start, end)
    view.transfer.save_key_block_offset = start
    view.transfer.save_block_keys = [None] * (end - start)
    view.partial_block_index = partial

    ids = request.block_ids_by_group[group]
    if end > len(ids) or (partial is not None and (partial >= len(ids) or ids[partial] == NULL_BLOCK_ID)):
        raise ValueError("Mooncake offload save has no allocated checkpoint or block")
    mask = request.transfer.store_masks[group] if request.transfer.store_masks is not None else None
    snapshot_start = None
    transfer_size = getattr(worker, "cache_transfer_granularity", size)
    if not recurrent and size < transfer_size:
        # A transfer unit can contain several complete pages of this group.
        public_tokens = min(tokens, len(hashes) * size) // transfer_size * transfer_size
        snapshot_start = public_tokens // size
    window = _continuation_window(worker, group, tokens, size, request) if reuses_buffer and not recurrent else None

    entries = []
    for index in range(start, end):
        if ids[index] == NULL_BLOCK_ID:
            continue
        private = index >= len(hashes) or (snapshot_start is not None and index >= snapshot_start)
        masked = mask is not None and index < len(mask) and not mask[index]
        if window is not None:
            # Private suffix pages also have to be live at the save endpoint.
            if (private or masked) and index < window.start:
                continue
        elif masked and not private:
            continue
        private = private or masked
        if not private:
            key = worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))
            snapshots.pop(index, None)
        else:
            snapshot = snapshots[index] = _make_snapshot(worker, group, index, tokens, snapshot_scope)
            key = snapshot.key
        entries.append((key, index - start))
    if partial is not None:
        snapshot = snapshots[partial] = _make_snapshot(worker, group, partial, tokens, snapshot_scope)
        entries.append((snapshot.key, None))
    if not worker._is_layerwise_save_owner(group):
        return []
    save_mask = worker._layerwise_save_mask((key for key, _ in entries), group)
    if save_mask is not None:
        return [entry for entry, owned in zip(entries, save_mask, strict=True) if owned]
    return entries


def _open_puts(worker, slots, *, required_keys: set[str] | frozenset[str] = frozenset()):
    # One metadata RPC per batch across requests and groups, with each group's
    # own object size. Deduplication also prevents duplicate concurrent writers.
    sizes: dict[str, int] = {}
    for _, key, _, size in slots:
        if key in sizes and sizes[key] != size:
            raise ValueError("Mooncake offload key has inconsistent object sizes")
        sizes[key] = size
    key_list = list(sizes)
    if required_keys.intersection(sizes):
        missing = worker._filter_pool_existing_keys(key_list, raise_on_error=True)
    else:
        missing = worker._filter_pool_existing_keys(key_list)
    if not missing:
        return
    started = set()
    try:
        codes = require_aligned_batch_results(
            "batch_put_start", missing, worker.m_store.batch_put_start(missing, [sizes[key] for key in missing])
        )
        started = {key for key, code in zip(missing, codes, strict=True) if code == 0}
        with worker._put_started_keys_lock:
            worker._put_started_keys.update(started)
        # Like the layerwise path, leave an existing PUT to its owner.
        # The competing writer may still be in flight during an existence probe.
        rejected = [key for key, code in zip(missing, codes, strict=True) if code not in (0, _OBJECT_ALREADY_EXISTS)]
        if rejected:
            if required_keys.intersection(rejected):
                failed = worker._filter_pool_existing_keys(rejected, raise_on_error=True)
            else:
                failed = worker._filter_pool_existing_keys(rejected)
            if failed:
                logger.error("Mooncake offload could not open a required PUT session, failed=%d", len(failed))
                if required_keys.intersection(failed):
                    raise RuntimeError(
                        f"Mooncake offload could not open required snapshot PUT session (failed={len(failed)})"
                    )
    except BatchResultShapeError as exc:
        worker._queue_layerwise_revoke_keys(list(started))
        logger.error("Invalid offload PUT results: %s", exc)
        if required_keys.intersection(missing):
            raise
        return
    except Exception:
        worker._queue_layerwise_revoke_keys(list(started))
        raise
    for view, key, slot, _ in slots:
        if key in started:
            # Use one request's source pages for a deduplicated public write.
            started.remove(key)
            if slot is None:
                view.transfer.save_last_block_key = key
            else:
                view.transfer.save_block_keys[slot] = key


def _local_cache_groups(worker: LayerwiseKVPoolWorker):
    """Cache groups that have at least one locally owned layer."""
    for group in worker.cacheable_group_ids:
        if group not in worker.group_num_layers:
            raise RuntimeError(f"Mooncake layerwise: missing group_num_layers entry for cache group {group}")
        if worker.group_num_layers[group]:
            yield group


def prepare_offload_sessions(
    worker: LayerwiseKVPoolWorker, requests: list[ReqMeta], snapshot_batch_id: str | None
) -> dict[int, list[ReqMeta]]:
    """Prepare every group once; layers only select their address offsets."""
    worker._layer_load_aborted.clear()
    worker._current_layerwise_request_ids = {request.req_id for request in requests}
    worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
    groups: dict[int, list[ReqMeta]] = {group: [] for group in _local_cache_groups(worker)}
    get_slots = []
    put_slots: list[tuple[ReqMeta, str, int | None, int]] = []
    required_put_keys: set[str] = set()
    next_snapshots: dict[str, dict[int, dict[int, BlockKeySnapshot]]] = {}
    for request_index, request in enumerate(requests):
        assert snapshot_batch_id is not None
        snapshot_scope = f"{snapshot_batch_id}:{request_index}"
        load_spec = request.load_spec
        running = load_spec is not None and load_spec.layerwise_previous_step
        previous = worker._block_key_snapshots.get(request.req_id, {}) if running else {}
        snapshots = next_snapshots.setdefault(request.req_id, {})
        cached = load_spec.kvpool_cached_tokens if load_spec is not None and load_spec.can_load else 0
        # A running chunk can end inside a block. Use the aligned reachability
        # window for its full pages and let private snapshots cover the tail.
        aligned = cached // worker.cache_transfer_granularity * worker.cache_transfer_granularity
        masks = worker._compute_reachable_load_masks(request, aligned)
        for group in groups:
            view = copy(request)
            view.transfer.load_block_keys = []
            view.transfer.load_keys = []
            view.transfer.save_block_keys = []
            view.partial_block_index = None
            view.transfer.save_last_block_key = view.transfer.load_last_block_key = None
            view.transfer.load_key_block_offset = 0
            hashes = get_block_hashes(request.block_hashes, worker.grouped_block_size[group], worker.hash_block_size)
            mask = masks[group] if masks is not None else None
            has_live_window = _num_retained_tokens(worker, group) is not None
            if cached != aligned and running and not has_live_window:
                mask = None
            entries = _load_entries(worker, request, group, hashes, mask)
            view.transfer.load_block_keys = [None] * (max((index for _, index in entries), default=-1) + 1)
            for key, index in entries:
                view.transfer.load_block_keys[index] = key
                get_slots.append((view, key, request.block_ids_by_group[group][index], index))
            group_snapshots = snapshots.setdefault(group, previous.get(group, {}).copy())
            saves = _save_entries(worker, request, view, group, hashes, group_snapshots, snapshot_scope)
            snapshot_keys = {snapshot.key for snapshot in group_snapshots.values()}
            required_put_keys.update(key for key, _ in saves if key in snapshot_keys)
            put_slots.extend((view, key, slot, sum(worker.group_block_len[group])) for key, slot in saves)
            groups[group].append(view)
    try:
        worker._open_layerwise_get_sessions(get_slots)
        worker._check_hybrid_load_errors()
        _open_puts(worker, put_slots, required_keys=required_put_keys)
        for views in groups.values():
            for view in views:
                if not any(view.transfer.save_block_keys):
                    view.transfer.save_block_keys = []
    except Exception:
        worker._layer_load_aborted.set()
        worker._data_plane.finish_sessions()
        raise
    worker._block_key_snapshots.update(next_snapshots)
    return groups
