import uuid
from collections import Counter
from collections.abc import Iterable
from typing import TypeAlias

from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.utils import vllm_version_is


# TODO(#28316): v0.36.0 lacks ID operations. Remove when all supported versions include vllm-project/vllm#74533.
class _LegacyBlockOps:
    def __init__(self, manager: KVCacheManager) -> None:
        self._manager = manager

    @property
    def kv_cache_config(self) -> KVCacheConfig:
        return self._manager.kv_cache_config

    def touch_block_ids(self, block_ids: Iterable[int]) -> None:
        pool = self._manager.block_pool
        pool.touch([pool.blocks[block_id] for block_id in block_ids])

    def free_block_ids(self, block_ids: Iterable[int]) -> None:
        pool = self._manager.block_pool
        pool.free_blocks([pool.blocks[block_id] for block_id in block_ids])

    def get_num_free_blocks(self) -> int:
        return self._manager.block_pool.get_num_free_blocks()


BlockOps: TypeAlias = KVCacheManager | _LegacyBlockOps


def get_block_ops(manager: KVCacheManager) -> BlockOps:
    """Choose the block API once when binding the scheduler."""
    if vllm_version_is("0.36.0"):
        return _LegacyBlockOps(manager)
    return manager


def _device_block_ids(sources: list[tuple[int, int]]) -> list[int]:
    """Return unique IDs in first-seen order for validated pool-0 sources."""
    return list(dict.fromkeys(block_id for _, block_id in sources))


class InFlightSaveBlockTracker:
    """Keep bulk-save source blocks alive until every worker reports completion."""

    def __init__(self, expected_worker_count: int, swa_group_ids: set[int] | None = None) -> None:
        self.swa_group_ids = swa_group_ids or set()
        self.expected_worker_count = expected_worker_count
        self.sending_blocks: dict[int, list[tuple[int, int]]] = {}
        self.sending_events: dict[int, int] = {}

    def retain(
        self,
        req_meta: ReqMeta,
        block_ops: BlockOps | None,
    ) -> None:
        if not req_meta.can_save:
            return
        if req_meta.event_id is not None:
            # Finish-time handoffs are pinned before request teardown and then
            # emitted on the next scheduler step. Never take a second pin.
            assert req_meta.event_id in self.sending_events
            return

        sources = [(put.group_id, put.block_id) for put in req_meta.boundary_puts or []]
        assert all(block_id > 0 for _, block_id in sources), "Null block cannot back a boundary save"
        # A boundary-only job reads its explicit sources, not the ordinary table.
        if req_meta.token_len_chunk > 0:
            for group_id in self.swa_group_ids:
                if 0 <= group_id < len(req_meta.block_ids_by_group):
                    sources.extend(
                        (group_id, block_id)
                        for block_id in req_meta.block_ids_by_group[group_id]
                        if block_id != NULL_BLOCK_ID
                    )
        if not sources:
            return

        assert block_ops is not None
        pool_ids = block_ops.kv_cache_config.block_pool_ids

        # Manager ID operations target pool 0. Validate the whole event before
        # pinning anything, even if another pool has the same numeric ID.
        sources = list(dict.fromkeys(sources))
        for group_id, _ in sources:
            if not 0 <= group_id < len(pool_ids):
                raise ValueError(f"Invalid KV cache group {group_id}")
            if pool_ids[group_id] != 0:
                raise NotImplementedError(f"Cannot pin group {group_id} in pool {pool_ids[group_id]}")

        block_ids = _device_block_ids(sources)
        event_id = uuid.uuid4().int
        while event_id in self.sending_events:
            event_id = uuid.uuid4().int
        logger.debug("event: %s touch blocks: %s", event_id, block_ids)
        block_ops.touch_block_ids(block_ids)
        self.sending_blocks[event_id] = sources
        self.sending_events[event_id] = 0
        req_meta.event_id = event_id

    def complete(self, completed_events: dict[int, int], block_ops: BlockOps) -> None:
        for event_id, count in completed_events.items():
            logger.debug("event %s update with %s", event_id, count)
            total = self.sending_events.get(event_id)
            if total is None:
                logger.warning("worker reports an invalid event: %s, count %s", event_id, count)
                continue
            total += count
            if total < self.expected_worker_count:
                self.sending_events[event_id] = total
                continue

            sources = self.sending_blocks.get(event_id)
            if sources:
                block_ids = _device_block_ids(sources)
                logger.debug("event %s free blocks: %s", event_id, block_ids)
                # Release the tail first so a shared prefix reaches the eviction queue last.
                block_ops.free_block_ids(reversed(block_ids))
            self.sending_blocks.pop(event_id, None)
            del self.sending_events[event_id]

    def has_pending_work(self) -> bool:
        return bool(self.sending_events)

    def has_pending_block_frees(self, kv_cache_manager: KVCacheManager) -> bool:
        """Can completing the pending saves return any block to the free queue?"""
        if not self.sending_blocks:
            return False

        # Each save pins a block at most once. A shared block becomes free
        # only when the pending saves own all of its remaining references.
        pins: Counter[int] = Counter()
        for sources in self.sending_blocks.values():
            pins.update(_device_block_ids(sources))
        # TODO(#28316): Switch to a public last-reference query when vLLM
        # exposes one. Pending work alone does not imply that a block will free.
        block_pool = kv_cache_manager.block_pool
        return any(block_pool.blocks[block_id].ref_cnt == count for block_id, count in pins.items())

    def has_tracked_blocks(self) -> bool:
        return bool(self.sending_events or self.sending_blocks)
