import uuid

from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


class InFlightSaveBlockTracker:
    """Keep bulk-save source blocks alive until every worker reports completion."""

    def __init__(self, expected_worker_count: int, swa_group_ids: set[int] | None = None) -> None:
        self.swa_group_ids = swa_group_ids or set()
        self.expected_worker_count = expected_worker_count
        self.sending_blocks: dict[int, list[int]] = {}
        self.sending_events: dict[int, int] = {}

    def retain(
        self,
        req_meta: ReqMeta,
        block_pool: BlockPool | None,
        full_page_sizes: tuple[int, ...] = (),
    ) -> None:
        if not req_meta.can_save:
            return
        if req_meta.event_id is not None:
            # Finish-time handoffs are pinned before request teardown and then
            # emitted on the next scheduler step. Never take a second pin.
            assert req_meta.event_id in self.sending_events
            return

        block_ids = [put.block_id for put in req_meta.boundary_puts or []]
        assert all(block_id > 0 for block_id in block_ids), "Null block cannot back a boundary save"
        if full_page_sizes and not req_meta.boundary_puts and not self.swa_group_ids:
            block_ids = self._full_prompt_sources(req_meta, full_page_sizes)
        can_overlap = bool(block_ids and not req_meta.boundary_puts)
        # A boundary-only job reads its explicit sources, not the ordinary table.
        if req_meta.token_len_chunk > 0:
            for group_id in self.swa_group_ids:
                if group_id < len(req_meta.block_ids_by_group):
                    block_ids.extend(block for block in req_meta.block_ids_by_group[group_id] if block != NULL_BLOCK_ID)
        block_ids = list(dict.fromkeys(block_ids))
        if not block_ids:
            return

        assert block_pool is not None
        event_id = uuid.uuid4().int
        while event_id in self.sending_events:
            event_id = uuid.uuid4().int
        req_meta.event_id = event_id
        logger.debug("event: %s touch blocks: %s", event_id, block_ids)
        block_pool.touch([block_pool.blocks[block_id] for block_id in block_ids])
        self.sending_blocks[event_id] = block_ids
        self.sending_events[event_id] = 0
        req_meta.can_overlap_save = can_overlap

    @staticmethod
    def _full_prompt_sources(req: ReqMeta, page_sizes: tuple[int, ...]) -> list[int]:
        end = req.token_len_chunk
        if (
            not 0 < end <= (req.num_prompt_tokens or 0)
            or req.publish_partial_tail
            or req.partial_block_index is not None
            or len(req.block_ids_by_group) != len(page_sizes)
        ):
            return []
        sources: list[int] = []
        for table, size in zip(req.block_ids_by_group, page_sizes, strict=True):
            pages, tail = divmod(end, size)
            if tail or pages > len(table):
                return []
            # Failed PUTs can leave a worker behind save_start_token. Include
            # the retry prefix, but never pin a future, still writable page.
            sources.extend(block for block in table[:pages] if block > 0)
        return sources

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

            block_ids = self.sending_blocks.pop(event_id, [])
            del self.sending_events[event_id]
            if block_ids:
                logger.debug("event %s free blocks: %s", event_id, block_ids)
                # Release the tail first so a shared prefix reaches the eviction queue last.
                block_pool.free_blocks([block_pool.blocks[block_id] for block_id in reversed(block_ids)])

    def has_pending_work(self) -> bool:
        return bool(self.sending_events)

    def has_tracked_blocks(self) -> bool:
        return bool(self.sending_events or self.sending_blocks)
