# SPDX-License-Identifier: Apache-2.0
"""Route AscendStore layerwise GET failures through scheduler block recovery.

Remove when https://github.com/vllm-project/vllm/issues/76149 lands.
"""

import time
from functools import wraps

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager
from vllm.v1.request import RequestStatus

_original_update = Scheduler.update_from_output
_original_handle_invalid_blocks = Scheduler._handle_invalid_blocks


def _grouped_failures(meta) -> tuple[set[int], ...]:
    # Worker ranks have already been aggregated. MultiConnector keeps one
    # report per child, so merge their IDs without flattening the groups.
    groups = getattr(meta, "invalid_block_ids_by_group", ())
    if not isinstance(groups, tuple):
        return ()
    children = getattr(meta, "metadata", None)
    if isinstance(children, tuple):
        for child in children:
            other = _grouped_failures(child)
            if other:
                groups = tuple(a | b for a, b in zip(groups, other, strict=True)) if groups else other
    return groups


class _GroupedBlockIds(set[int]):
    """Pass groups through the scheduler's set-only invalid-block hook.

    The hook is gated on truthiness. Keep flat membership unchanged for
    other readers (e.g. KV checksums), without inventing a sentinel ID.
    """

    def __init__(self, flat: set[int], groups: tuple[set[int], ...], step: SchedulerOutput):
        super().__init__(flat)
        self.invalid_block_ids_by_group = groups
        self.step = step

    def __bool__(self) -> bool:
        return bool(self.invalid_block_ids_by_group) or len(self) > 0


def _suffix(managers, tables, invalid):
    # Same token boundary as KVCacheManager.get_block_ids_from_first_of,
    # for 99330f3 and for old tables no longer owned by the live request.
    first = None
    for manager, ids, bad in zip(managers, tables, invalid, strict=True):
        if not bad:
            continue
        for index, block in enumerate(ids):
            if block != NULL_BLOCK_ID and block in bad:
                token = 0 if isinstance(manager, CrossAttentionManager) else index * manager.block_size
                first = token if first is None else min(first, token)
                break
    if first is None:
        return None
    result = []
    for manager, ids in zip(managers, tables, strict=True):
        start = 0 if isinstance(manager, CrossAttentionManager) else first // manager.block_size
        result.append([block for block in ids[start:] if block != NULL_BLOCK_ID])
    return tuple(result)


def _step_requests(meta):
    children = getattr(meta, "metadata", None)
    if isinstance(children, tuple):
        for child in children:
            yield from _step_requests(child)
    elif isinstance(getattr(meta, "requests", None), list):
        for request in meta.requests:
            if hasattr(request, "block_ids_by_group"):
                yield request


def _restart(self: Scheduler, running: set[str]) -> None:
    if hasattr(self, "_restart_after_failed_sync_load"):
        self._restart_after_failed_sync_load(running)
        return
    # 99330f3 has the equivalent FIFO preemption inline in _handle_invalid_blocks.
    restart = [req for req in self.running if req.request_id in running]
    self.running = [req for req in self.running if req.request_id not in running]
    timestamp = time.monotonic()
    for request in reversed(restart):
        request.has_failed_kv_load = True
        self._preempt_request(request, timestamp, drop_stale_output=True)


@wraps(_original_handle_invalid_blocks)
def _handle_invalid_blocks(self: Scheduler, invalid_block_ids: set[int]) -> set[str]:
    if not isinstance(invalid_block_ids, _GroupedBlockIds):
        return _original_handle_invalid_blocks(self, invalid_block_ids)

    invalid = invalid_block_ids.invalid_block_ids_by_group
    step = invalid_block_ids.step
    cache = self.kv_cache_manager
    managers = cache.coordinator.single_type_managers
    evict = [ids.copy() for ids in invalid]
    running: set[str] = set()
    waiting: set[str] = set()
    consumed: set[str] = set()

    # Check every live owner, including requests not scheduled in this step.
    lookup = getattr(cache, "get_block_ids_from_first_of", None)
    for rid, request in self.requests.items():
        if request.status not in (RequestStatus.RUNNING, RequestStatus.WAITING_FOR_REMOTE_KVS):
            continue
        suffix = lookup(rid, invalid) if lookup else _suffix(managers, cache.get_block_ids(rid), invalid)
        if suffix is None:
            continue
        for dest, ids in zip(evict, suffix, strict=True):
            dest.update(ids)
        if request.status == RequestStatus.RUNNING:
            running.add(rid)
        else:
            waiting.add(rid)

    # A preempted, retired or sliding-window owner can lose the failed
    # page before this output arrives. Recover its original suffix from
    # the step metadata, without rewinding a re-admitted request.
    for meta in _step_requests(step.kv_connector_metadata):
        rid = meta.req_id
        if rid in running or rid not in step.num_scheduled_tokens:
            continue
        suffix = _suffix(managers, meta.block_ids_by_group, invalid)
        if suffix is None:
            continue
        for dest, ids in zip(evict, suffix, strict=True):
            dest.update(ids)
        consumed.add(rid)
        request = self.requests.get(rid)
        if request is not None and request.status == RequestStatus.RUNNING and not request.num_stale_output_tokens:
            running.add(rid)

    # Interior Mamba checkpoints are exported outside the live block table.
    for group, checkpoints in (step.mamba_prefill_checkpoints or {}).items():
        for rid, (_, block) in checkpoints.items():
            if rid in running or rid in consumed:
                evict[group].add(block)

    if hasattr(cache, "evict_blocks_by_group"):
        cache.evict_blocks_by_group(evict)
    else:
        for manager, ids in zip(managers, evict, strict=True):
            manager.block_pool.evict_blocks(ids)

    affected = running | consumed.intersection(self.requests)
    failed_waiting = self._handle_failed_recving(waiting)
    if not self.recompute_kv_load_failures:
        return affected | failed_waiting

    for rid in affected - running:
        self.requests[rid].drop_stale_output = True
        self.requests[rid].has_failed_kv_load = True
    _restart(self, running)
    return affected


@wraps(_original_update)
def _update_from_output(self: Scheduler, scheduler_output, model_runner_output):
    output = model_runner_output.kv_connector_output
    if output is None or output.kv_connector_worker_meta is None:
        return _original_update(self, scheduler_output, model_runner_output)
    groups = _grouped_failures(output.kv_connector_worker_meta)
    if not groups:
        return _original_update(self, scheduler_output, model_runner_output)

    flat = output.invalid_block_ids
    # Single-group IDs are unambiguous. Preserve the native lookup and policy.
    output.invalid_block_ids = (
        flat | groups[0] if len(groups) == 1 else _GroupedBlockIds(flat, groups, scheduler_output)
    )
    try:
        return _original_update(self, scheduler_output, model_runner_output)
    finally:
        output.invalid_block_ids = flat


Scheduler._handle_invalid_blocks = _handle_invalid_blocks
Scheduler.update_from_output = _update_from_output
