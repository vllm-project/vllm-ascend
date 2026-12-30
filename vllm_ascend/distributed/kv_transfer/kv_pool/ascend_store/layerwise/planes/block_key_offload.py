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

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    BatchResultShapeError,
    start_layerwise_session,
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


def _num_retained_tokens(worker: LayerwiseKVPoolWorker, group: int) -> int | None:
    if group not in worker._reused_layers_by_group:
        return None
    reach = worker.kv_cache_config.kv_cache_groups[group].sliding_window_reach
    return reach if reach > 0 else None


class _GroupPlan(NamedTuple):
    group: int
    block_size: int
    object_size: int
    retained_tokens: int | None
    recurrent: bool
    reuses_buffer: bool


def _group_plans(worker) -> tuple[_GroupPlan, ...]:
    # Cache only layout properties. Masks, endpoint snapshots and ownership
    # of each physical block are recomputed from the new schedule every step.
    plans = getattr(worker, "_offload_group_plans", None)
    if plans is None:
        plans = tuple(
            _GroupPlan(
                group,
                worker.grouped_block_size[group],
                sum(worker.group_block_len[group]),
                _num_retained_tokens(worker, group),
                worker.group_uses_align_state[group],
                group in worker._reused_layers_by_group,
            )
            for group in _local_cache_groups(worker)
        )
        worker._offload_group_plans = plans
    return plans


def _continuation_window(worker, group, endpoint, page_tokens, request, plan: _GroupPlan | None = None) -> slice | None:
    retained_tokens = plan.retained_tokens if plan is not None else _num_retained_tokens(worker, group)
    if retained_tokens is None:
        return None
    prompt_end = getattr(request, "num_prompt_tokens", None)
    in_prefill = prompt_end is not None and request.target_token_len <= prompt_end
    # Target prefill retains the same window with or without speculation.
    if not in_prefill and getattr(getattr(worker, "vllm_config", None), "speculative_config", None) is not None:
        return None
    return sliding_window_pages(endpoint, retained_tokens, page_tokens)


def _load_entries(worker, request, group, hashes, mask, *, plan: _GroupPlan | None = None, view=None, get_slots=None):
    """Collect entries, or fill a step's sparse slots directly when a view is supplied."""
    spec = request.load_spec
    if spec is None or not spec.can_load:
        return []
    running = spec.layerwise_previous_step
    reused = plan.reuses_buffer if plan is not None else group in worker._reused_layers_by_group
    if running and not reused:
        return []
    tokens = spec.kvpool_cached_tokens
    size = plan.block_size if plan is not None else worker.grouped_block_size[group]
    end = (tokens + size - 1) // size
    ids = request.block_ids_by_group[group]
    if end > len(ids):
        raise ValueError("Mooncake offload restore exceeds the allocated block table")
    snapshots = worker._block_key_snapshots.get(request.req_id, {}).get(group, {}) if running else {}
    recurrent = plan.recurrent if plan is not None else worker.group_uses_align_state[group]
    if running and recurrent and end:
        index = end - 1
        snapshot = snapshots.get(index)
        if ids[index] == NULL_BLOCK_ID or snapshot is None or snapshot.endpoint != tokens:
            raise ValueError("Mooncake recurrent restore requires its exact saved snapshot endpoint")
        if view is None:
            return [(snapshot.key, index)]
        view.transfer.load_block_keys = [None] * end
        view.transfer.load_block_keys[index] = snapshot.key
        get_slots.append((view, snapshot.key, ids[index], index))
        return []

    retained = plan.retained_tokens if plan is not None else _num_retained_tokens(worker, group)
    live_window = running and retained is not None
    window = _continuation_window(worker, group, tokens, size, request, plan) if live_window else None
    entries = []
    keys: list[str | None] = [None] * end if view is not None else []
    used = 0
    full_blocks = min(tokens // size, len(hashes))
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
            if index >= full_blocks:
                raise ValueError("Mooncake offload restore has no exact snapshot identity")
            key = worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))
        else:
            key = snapshot.key
        if view is None:
            entries.append((key, index))
        else:
            keys[index] = key
            get_slots.append((view, key, ids[index], index))
            used = index + 1
    if view is not None:
        # Preserve holes before the last selected block, including sliding windows.
        if used < end:
            del keys[used:]
        view.transfer.load_block_keys = keys
    return entries


def _save_entries(worker, request, view, group, hashes, snapshots, snapshot_scope, *, plan: _GroupPlan | None = None):
    if not request.can_save:
        return []
    size = plan.block_size if plan is not None else worker.grouped_block_size[group]
    recurrent = plan.recurrent if plan is not None else worker.group_uses_align_state[group]
    reuses_buffer = plan.reuses_buffer if plan is not None else group in worker._reused_layers_by_group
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
    window = (
        _continuation_window(worker, group, tokens, size, request, plan) if reuses_buffer and not recurrent else None
    )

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


def _open_puts(worker, slots):
    # One metadata RPC per batch across requests and groups, with each group's
    # own object size. Deduplication also prevents duplicate concurrent writers.
    sizes: dict[str, int] = {}
    for _, key, _, size in slots:
        if key in sizes and sizes[key] != size:
            raise ValueError("Mooncake offload key has inconsistent object sizes")
        sizes[key] = size
    missing = worker._filter_pool_existing_keys(list(sizes))
    if not missing:
        return
    started = set()
    try:
        codes = start_layerwise_session(worker.m_store, "batch_put_start", missing, [sizes[key] for key in missing])
        started = {key for key, code in zip(missing, codes, strict=True) if code == 0}
        with worker._put_started_keys_lock:
            worker._put_started_keys.update(started)
        # Like the layerwise path, leave an existing PUT to its owner.
        # The competing writer may still be in flight during an existence probe.
        rejected = [key for key, code in zip(missing, codes, strict=True) if code not in (0, _OBJECT_ALREADY_EXISTS)]
        if rejected and (failed := worker._filter_pool_existing_keys(rejected)):
            logger.error("Mooncake offload could not open a required PUT session, failed=%d", len(failed))
    except BatchResultShapeError as exc:
        worker._queue_layerwise_revoke_keys(list(started))
        logger.error("Invalid offload PUT results: %s", exc)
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
    plans = _group_plans(worker)
    groups: dict[int, list[ReqMeta]] = {plan.group: [] for plan in plans}
    get_slots = []
    put_slots: list[tuple[ReqMeta, str, int | None, int]] = []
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
        for plan in plans:
            group = plan.group
            view = copy(request)
            view.transfer.load_block_keys = []
            view.transfer.load_keys = []
            view.transfer.save_block_keys = []
            view.partial_block_index = None
            view.transfer.save_last_block_key = view.transfer.load_last_block_key = None
            view.transfer.load_key_block_offset = 0
            hashes = get_block_hashes(request.block_hashes, plan.block_size, worker.hash_block_size)
            mask = masks[group] if masks is not None else None
            if cached != aligned and running and plan.retained_tokens is None:
                mask = None
            _load_entries(worker, request, group, hashes, mask, plan=plan, view=view, get_slots=get_slots)
            group_snapshots = snapshots.setdefault(group, previous.get(group, {}).copy())
            saves = _save_entries(worker, request, view, group, hashes, group_snapshots, snapshot_scope, plan=plan)
            put_slots.extend((view, key, slot, plan.object_size) for key, slot in saves)
            groups[group].append(view)
    try:
        worker._open_layerwise_get_sessions(get_slots)
        worker._check_hybrid_load_errors()
        _open_puts(worker, put_slots)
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
