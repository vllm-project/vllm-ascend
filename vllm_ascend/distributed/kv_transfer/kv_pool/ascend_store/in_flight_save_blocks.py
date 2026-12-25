import uuid
from collections import Counter

from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


class InFlightSaveBlockTracker:
    """Keep bulk-save source blocks alive until every worker reports completion."""

    def __init__(self, expected_worker_count: int, swa_group_ids: set[int] | None = None) -> None:
        self.swa_group_ids = swa_group_ids or set()
        self.expected_worker_count = expected_worker_count
        self.sending_blocks: dict[int, list[KVCacheBlock]] = {}
        self.sending_events: dict[int, int] = {}

    def retain(
        self,
        req_meta: ReqMeta,
        block_pool: BlockPool | None,
        host_group_id: int | None = None,
        host_pool: BlockPool | None = None,
    ) -> None:
        if not req_meta.can_save:
            return
        if req_meta.event_id is not None:
            # Finish-time handoffs are pinned before request teardown and then
            # emitted on the next scheduler step. Never take a second pin.
            assert req_meta.event_id in self.sending_events
            return

        # Equal block IDs in the Host and device pools refer to different blocks.
        block_ids: list[int] = []
        host_ids: list[int] = []
        for put in req_meta.boundary_puts or ():
            assert put.block_id > 0, "Null block cannot back a boundary save"
            ids = host_ids if put.group_id == host_group_id else block_ids
            ids.append(put.block_id)
        # A boundary-only job reads its explicit sources, not the ordinary table.
        if req_meta.token_len_chunk > 0:
            for group_id in self.swa_group_ids:
                if group_id < len(req_meta.block_ids_by_group):
                    block_ids.extend(block for block in req_meta.block_ids_by_group[group_id] if block != NULL_BLOCK_ID)

        blocks = []
        for pool, ids in ((block_pool, block_ids), (host_pool, host_ids)):
            if ids:
                assert pool is not None
                batch = [pool.blocks[i] for i in dict.fromkeys(ids)]
                pool.touch(batch)
                blocks.extend(batch)
        if not blocks:
            return

        event_id = uuid.uuid4().int
        while event_id in self.sending_events:
            event_id = uuid.uuid4().int
        req_meta.event_id = event_id
        self.sending_blocks[event_id] = blocks
        self.sending_events[event_id] = 0

    def complete(self, completed_events: dict[int, int], block_pool: BlockPool) -> None:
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

            del self.sending_events[event_id]
            # Core routes each block to its owning pool. Release the tail before the shared prefix.
            block_pool.free_blocks(self.sending_blocks.pop(event_id)[::-1])

    def has_pending_work(self) -> bool:
        return bool(self.sending_events)

    def has_pending_block_frees(self, block_pool: BlockPool) -> bool:
        """Can completing the pending saves return any block to the free queue?"""
        if not self.sending_blocks:
            return False

        # Each save pins a block at most once. A shared block becomes free
        # only when the pending saves own all of its remaining references.
        pins: Counter[int] = Counter()
        for block_ids in self.sending_blocks.values():
            pins.update(block_ids)
        return any(block_pool.blocks[block_id].ref_cnt == count for block_id, count in pins.items())

    def has_tracked_blocks(self) -> bool:
        return bool(self.sending_events or self.sending_blocks)
