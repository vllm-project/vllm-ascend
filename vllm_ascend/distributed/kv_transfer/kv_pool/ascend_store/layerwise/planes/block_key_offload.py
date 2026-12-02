# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-local Mooncake sessions for prefill scratch-buffer reuse.

Full blocks retain the ordinary pool wire format. Private snapshots use immutable
keys scoped to a scheduling batch so the next chunk cannot overwrite an active
read. The worker tracks them by the existing request ID.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING, NamedTuple

from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results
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
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import BlockHash

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker

_REPLICA_NOT_READY = -703
_OBJECT_NOT_FOUND = -704
_OBJECT_ALREADY_EXISTS = -705
_SNAPSHOT_PREFIX = "offload_v1:"
_PRIVATE_FULL_SUFFIX = "@prefill_private_full:"


class BlockKeySnapshot(NamedTuple):
    key: str
    endpoint: int


def uses_prefill_mtp_keys(config: VllmConfig) -> bool:
    spec = getattr(config, "speculative_config", None)
    return (
        spec is not None
        and spec.method == "mtp"
        and spec.num_speculative_tokens == 1
        and not getattr(config, "num_hash_lookahead_tokens", 0)
    )


def prefill_block_hash(hashes: Sequence[BlockHash | str], index: int, *, mtp: bool) -> str | None:
    if index + int(mtp) >= len(hashes):
        return None
    if mtp:
        # The MTP draft KV at the last row consumed the next prompt token.
        return f"prefill_mtp1:{index}:{block_hash_to_str(hashes[index + 1])}"
    return block_hash_to_str(hashes[index])


def _make_snapshot(
    worker: LayerwiseKVPoolWorker, group: int, index: int, endpoint: int, snapshot_scope: str
) -> BlockKeySnapshot:
    key = worker._make_layerwise_full_key(group, f"{_SNAPSHOT_PREFIX}{snapshot_scope}:{endpoint}:{index}")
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
        if ids[index] == 0 or snapshot is None or snapshot.endpoint != tokens:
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
        if ids[index] == 0:
            if live_window:
                continue
            raise ValueError("Mooncake offload restore selected a null block")
        snapshot = snapshots.get(index)
        if snapshot is None:
            identity = prefill_block_hash(hashes, index, mtp=worker._prefill_mtp_keys)
            if index >= tokens // size or identity is None:
                raise ValueError("Mooncake offload restore has no exact snapshot identity")
            key = worker._make_layerwise_full_key(group, identity)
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
    if end > len(ids) or (partial is not None and (partial >= len(ids) or ids[partial] == 0)):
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
    writers = worker._prefill_put_writers
    default_owner = worker._is_layerwise_save_owner(group) if writers == 1 else False
    for index in range(start, end):
        if ids[index] == 0:
            continue
        identity = prefill_block_hash(hashes, index, mtp=worker._prefill_mtp_keys)
        private = identity is None or (snapshot_start is not None and index >= snapshot_start)
        masked = mask is not None and index < len(mask) and not mask[index]
        if window is not None:
            # Private suffix pages also have to be live at the save endpoint.
            if (private or masked) and index < window.start:
                continue
        elif masked and not private:
            continue
        if identity is not None and not private and not masked:
            key = worker._make_layerwise_full_key(group, identity)
            snapshots.pop(index, None)
        else:
            # An aligned block can still lack a public MTP key until a
            # successor block is known.
            snapshot = snapshots[index] = _make_snapshot(worker, group, index, tokens, snapshot_scope)
            key = snapshot.key
        if default_owner or (writers > 1 and worker.tp_rank == index % writers):
            entries.append((key, index - start))
    if partial is not None:
        snapshot = snapshots[partial] = _make_snapshot(worker, group, partial, tokens, snapshot_scope)
        if default_owner or (writers > 1 and worker.tp_rank == partial % writers):
            entries.append((snapshot.key, None))
    save_mask = worker._layerwise_save_mask((key for key, _ in entries), group)
    if save_mask is not None:
        return [entry for entry, owned in zip(entries, save_mask, strict=True) if owned]
    return entries


def _private_full_key(key: str, scope: str) -> str:
    return f"{key}{_PRIVATE_FULL_SUFFIX}{scope}"


def _put_rejection_details(rejected: dict[str, int]) -> str:
    codes = Counter(rejected.values())
    kinds = Counter(
        "snapshot" if f"@{_SNAPSHOT_PREFIX}" in key else "private" if _PRIVATE_FULL_SUFFIX in key else "public"
        for key in rejected
    )
    return f"rejected={len(rejected)}, codes={dict(sorted(codes.items()))}, kinds={dict(sorted(kinds.items()))}"


def _open_puts(
    worker: LayerwiseKVPoolWorker,
    slots: list[tuple[ReqMeta, str, int | None, int]],
    scopes: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    # One metadata RPC per batch across requests and groups, with each group's
    # own object size. Deduplication also prevents duplicate concurrent writers.
    sizes: dict[str, int] = {}
    for _, key, _, size in slots:
        if key in sizes and sizes[key] != size:
            raise ValueError("Mooncake offload key has inconsistent object sizes")
        sizes[key] = size
    started: set[str] = set()

    def start_puts(object_sizes: dict[str, int]) -> dict[str, int]:
        missing = worker._filter_pool_existing_keys(list(object_sizes))
        if not missing:
            return {}
        codes = require_aligned_batch_results(
            "batch_put_start", missing, worker.m_store.batch_put_start(missing, [object_sizes[key] for key in missing])
        )
        opened = {key for key, code in zip(missing, codes, strict=True) if code == 0}
        started.update(opened)
        with worker._put_started_keys_lock:
            worker._put_started_keys.update(opened)
        # Ordinary offload leaves existing sessions with the competing writer.
        rejected = {
            key: code
            for key, code in zip(missing, codes, strict=True)
            if code != 0 and (scopes or code != _OBJECT_ALREADY_EXISTS)
        }
        if rejected:
            return {key: rejected[key] for key in worker._filter_pool_existing_keys(list(rejected))}
        return {}

    try:
        rejected = start_puts(sizes)
        if rejected:
            # A pending public PUT has no readable data yet. Stage a complete
            # private copy so the next chunk can resume if it stays unreadable.
            if any(code != _OBJECT_ALREADY_EXISTS for code in rejected.values()) or any(
                f"@{_SNAPSHOT_PREFIX}" in key for key in rejected
            ):
                raise RuntimeError(
                    "Mooncake offload could not open a required PUT session: " + _put_rejection_details(rejected)
                )
            assert scopes
            fallbacks = []
            for view, key, slot, size in slots:
                if key not in rejected:
                    continue
                scope = scopes.get(view.req_id)
                if scope is None:
                    raise RuntimeError("Mooncake offload could not open a required PUT session")
                fallbacks.append((view, _private_full_key(key, scope), slot, size))
            if private_rejected := start_puts({key: size for _, key, _, size in fallbacks}):
                raise RuntimeError(
                    "Mooncake offload could not open a private Prefill PUT session: "
                    + _put_rejection_details(private_rejected)
                )
            slots = [*slots, *fallbacks]
    except Exception:
        worker._queue_layerwise_revoke_keys(list(started))
        raise
    owned_snapshots: dict[str, set[str]] = {}
    for view, key, slot, _ in slots:
        if key in started:
            # Use one request's source pages for a deduplicated public write.
            started.remove(key)
            if scopes and view.req_id in scopes and (f"@{_SNAPSHOT_PREFIX}" in key or _PRIVATE_FULL_SUFFIX in key):
                owned_snapshots.setdefault(view.req_id, set()).add(key)
            if slot is None:
                view.transfer.save_last_block_key = key
            else:
                view.transfer.save_block_keys[slot] = key
    return owned_snapshots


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
    next_snapshots: dict[str, dict[int, dict[int, BlockKeySnapshot]]] = {}
    scopes: dict[str, str] = {}
    for request_index, request in enumerate(requests):
        assert snapshot_batch_id is not None
        snapshot_scope = f"{snapshot_batch_id}:{request_index}"
        load_spec = request.load_spec
        running = load_spec is not None and load_spec.layerwise_previous_step
        if worker._prefill_reuse:
            scope = worker._prefill_request_scopes.get(request.req_id) if running else None
            scopes[request.req_id] = scope or snapshot_scope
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
            size = worker.grouped_block_size[group]
            hashes = get_block_hashes(request.block_hashes, size, worker.hash_block_size)
            if worker._prefill_mtp_keys and request.num_prompt_tokens is not None:
                # Generated tokens cannot prove which input produced the terminal draft KV.
                hashes = hashes[: request.num_prompt_tokens // size]
            mask = masks[group] if masks is not None else None
            if cached != aligned and running and _num_retained_tokens(worker, group) is None:
                mask = None
            entries = _load_entries(worker, request, group, hashes, mask)
            if worker._prefill_token_ranges:
                view.transfer.range_tokens = {}
                for key, index in entries:
                    previous_snapshot = previous.get(group, {}).get(index)
                    if previous_snapshot is None:
                        continue
                    tokens = min(cached - index * size, size)
                    if previous_snapshot.endpoint < index * size + tokens:
                        raise ValueError("Mooncake snapshot does not cover the required Prefill tokens")
                    if tokens < size:
                        view.transfer.range_tokens[key] = tokens
            view.transfer.load_block_keys = [None] * (max((index for _, index in entries), default=-1) + 1)
            for key, index in entries:
                view.transfer.load_block_keys[index] = key
                get_slots.append((view, key, request.block_ids_by_group[group][index], index))
            group_snapshots = snapshots.setdefault(group, previous.get(group, {}).copy())
            saves = _save_entries(worker, request, view, group, hashes, group_snapshots, snapshot_scope)
            put_slots.extend((view, key, slot, sum(worker.group_block_len[group])) for key, slot in saves)
            if (
                worker._prefill_token_ranges
                and view.transfer.range_tokens is not None
                and view.partial_block_index is not None
            ):
                tail = view.partial_block_index
                tokens = request.target_token_len - tail * size
                if tokens < size:
                    view.transfer.range_tokens[group_snapshots[tail].key] = tokens
            groups[group].append(view)

    def fallback_key(view: ReqMeta, key: str, code: int) -> str | None:
        if (
            code in (_REPLICA_NOT_READY, _OBJECT_NOT_FOUND)
            and view.load_spec is not None
            and view.load_spec.layerwise_previous_step
            and f"@{_SNAPSHOT_PREFIX}" not in key
        ):
            return _private_full_key(key, scopes[view.req_id])
        return None

    if scopes:
        worker._open_layerwise_get_sessions(get_slots, fallback_key=fallback_key)
    else:
        worker._open_layerwise_get_sessions(get_slots)
    worker._check_hybrid_load_errors()
    owned_snapshots = _open_puts(worker, put_slots, scopes)
    for views in groups.values():
        for view in views:
            if not any(view.transfer.save_block_keys):
                view.transfer.save_block_keys = []
    for req_id in scopes:
        owned = worker._owned_prefill_snapshot_keys.setdefault(req_id, set())
        previous_scope = worker._prefill_request_scopes.get(req_id)
        if previous_scope is not None and previous_scope != scopes[req_id]:
            retired = owned.copy()
        else:
            previous_keys = {
                snapshot.key
                for group in worker._block_key_snapshots.get(req_id, {}).values()
                for snapshot in group.values()
            }
            current_keys = {snapshot.key for group in next_snapshots[req_id].values() for snapshot in group.values()}
            retired = (previous_keys - current_keys) & owned
        owned.difference_update(retired)
        worker._retired_prefill_snapshot_keys.update(retired)
        owned.update(owned_snapshots.get(req_id, ()))
    worker._block_key_snapshots.update(next_snapshots)
    if scopes:
        worker._prefill_request_scopes.update(scopes)
    return groups
