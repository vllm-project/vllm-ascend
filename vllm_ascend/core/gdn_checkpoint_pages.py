# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar
from dataclasses import dataclass

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request


@dataclass(frozen=True)
class GDNCheckpointTarget:
    request_id: str
    group_id: int
    position: int
    block_id: int


@dataclass
class _PendingPage:
    target: GDNCheckpointTarget
    block: KVCacheBlock
    block_size: int


class GDNCheckpointPages:
    """Hold scheduler-owned pages independently of the running block table."""

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self._pending: dict[GDNCheckpointTarget, _PendingPage] = {}

    def reserve(
        self, request_id: str, groups: dict[int, int], position: int
    ) -> tuple[GDNCheckpointTarget, ...]:
        if position <= 0 or position % self.pool.hash_block_size:
            raise ValueError("Checkpoint position must be hash aligned")
        if any(size <= 0 or size % self.pool.hash_block_size for size in groups.values()):
            raise ValueError("Checkpoint group sizes must be hash aligned")
        if len(groups) > self.pool.get_num_free_blocks():
            return ()
        blocks = self.pool.get_new_blocks(len(groups))
        targets = []
        for (group_id, block_size), block in zip(groups.items(), blocks, strict=True):
            target = GDNCheckpointTarget(request_id, group_id, position, block.block_id)
            self._pending[target] = _PendingPage(target, block, block_size)
            targets.append(target)
        return tuple(targets)

    def complete(self, target: GDNCheckpointTarget, request: Request | None) -> None:
        """Consume a confirmed completion or cancellation after writes have drained."""
        if request is not None and request.request_id != target.request_id:
            raise ValueError("Checkpoint completion belongs to another request")
        page = self._pending.pop(target)
        try:
            if request is not None:
                self.pool.cache_partial_block(
                    request, page.block, target.position, target.group_id, page.block_size
                )
        finally:
            self.pool.free_blocks((page.block,))


def attach_checkpoint_targets(
    output: SchedulerOutput, targets: tuple[GDNCheckpointTarget, ...]
) -> None:
    if any(target.request_id not in output.num_scheduled_tokens for target in targets):
        raise ValueError("Checkpoint targets must belong to this scheduling step")
    output.ascend_gdn_checkpoint_targets = targets


def checkpoint_targets(output: SchedulerOutput) -> tuple[GDNCheckpointTarget, ...]:
    return getattr(output, "ascend_gdn_checkpoint_targets", ())


worker_checkpoint_targets = ContextVar("ascend_worker_checkpoint_targets", default=())
