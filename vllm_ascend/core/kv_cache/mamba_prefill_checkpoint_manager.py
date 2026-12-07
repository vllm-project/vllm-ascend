# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import Request


@dataclass(frozen=True)
class MambaPrefillCheckpointPlan:
    request_id: str
    query_start: int
    query_end: int
    checkpoint_position: int
    groups: tuple[MambaManager, ...]

    @property
    def num_pages(self) -> int:
        return len(self.groups)


def discard_checkpoint(group: MambaManager, block: KVCacheBlock) -> None:
    if block.block_hash is not None:
        group.block_pool._maybe_evict_cached_block(block)
    group.block_pool.free_blocks([block])


def prepare_prefill_checkpoint(plan: MambaPrefillCheckpointPlan, request: Request) -> None:
    """Register one detached page per group after release allocate_slots admits the request."""
    offset = plan.checkpoint_position - plan.query_start
    for group in plan.groups:
        pending = getattr(group, "_pending_prefill_checkpoints", None)
        if pending is None:
            pending = {}
            group._pending_prefill_checkpoints = pending
        if request.request_id in pending:
            raise RuntimeError("Duplicate pending Mamba prefill checkpoint")
        block = group.block_pool.get_new_blocks(1)[0]
        # Track before publication so schedule-level rollback includes a failing group.
        pending[request.request_id] = (offset, block)
        key = group.block_pool.cache_partial_block(
            request, block, plan.checkpoint_position, group.kv_cache_group_id, group.block_size
        )
        if key is not None:
            group.cached_blocks_this_step.add(key)


def take_mamba_prefill_checkpoints(
    manager: KVCacheManager, scheduled: dict[str, int]
) -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]:
    checkpoints: dict[int, dict[str, tuple[int, int]]] = {}
    retained = []
    for group in manager.coordinator.single_type_managers:
        pending = getattr(group, "_pending_prefill_checkpoints", None)
        if not pending:
            continue
        for req_id, (offset, block) in pending.items():
            if req_id in scheduled:
                checkpoints.setdefault(group.kv_cache_group_id, {})[req_id] = (offset, block.block_id)
                retained.append(block)
            else:
                discard_checkpoint(group, block)
        pending.clear()
    return checkpoints, retained
