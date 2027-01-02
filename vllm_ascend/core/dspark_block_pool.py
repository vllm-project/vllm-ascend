# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSpark's local sliding window has its own block IDs and cache index."""

from collections.abc import Sequence
from functools import wraps
from inspect import signature

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import RequestStatus


class DSparkWindowManager(DFlashSlidingWindowManager):
    """Own the one draft group in a plan with disjoint target and draft storage."""

    def __init__(self, kv_cache_group: KVCacheGroup, *, block_pool: BlockPool, **kwargs) -> None:
        self._target_capacity = block_pool.num_gpu_blocks
        self._headroom: int | None = 0
        # Target and draft capacities may differ. IDs can
        # overlap numerically, but neither the tensors nor the queues alias.
        draft = BlockPool(
            num_gpu_blocks=kv_cache_group.draft_blocks(block_pool.num_gpu_blocks),
            enable_caching=block_pool.enable_caching,
            hash_block_size=block_pool.hash_block_size,
            num_hash_lookahead_tokens=block_pool.num_hash_lookahead_tokens,
        )
        super().__init__(kv_cache_group, block_pool=draft, **kwargs)
        logger.info_once(
            "Independent DSpark BlockPool: %d blocks including null, %d bytes per draft block, %d tokens.",
            draft.num_gpu_blocks,
            kv_cache_group.page_size_bytes,
            kv_cache_group.block_size,
        )

    def num_recyclable_hit_blocks(self, new_computed_blocks: Sequence[KVCacheBlock]) -> int:
        # Core adds this to target reservations. Private hits are charged
        # against their owner's outstanding tail in _reserved_draft_blocks.
        return 0

    def _reserved_draft_blocks(self, scheduler, request, hits, step_tokens: int) -> int:
        """Outstanding private pages for parked Pulls and chunked prefills."""
        shared = set()
        if hits is not None:
            shared = {b.block_id for b in hits.blocks[self.kv_cache_group_id] if not b.is_null}
        cap = self.max_admission_blocks_per_request
        assert cap is not None
        reserved = 0
        for other in scheduler._inflight_prefills | scheduler._parked_reservations.keys():
            if other is request:
                continue
            length = min(other.num_tokens + step_tokens, scheduler.max_model_len)
            needed = min(cdiv(length, self.block_size), cap)
            blocks = self.req_to_blocks.get(other.request_id, ())
            # The long null prefix cannot be recycled. A hit on an exclusive
            # block makes it shared as soon as this admission commits.
            start = self._num_null_prefix_blocks.get(other.request_id, 0)
            recyclable = sum(not b.is_null and b.ref_cnt == 1 and b.block_id not in shared for b in blocks[start:])
            reserved += max(0, needed - recyclable)
        return reserved

    def bind_admission(self, scheduler) -> None:
        """Expose scheduler-only state to this instance's two allocation checks."""
        allocate = scheduler.kv_cache_manager.allocate_slots
        watermark = int(scheduler.scheduler_config.watermark * self.block_pool.num_gpu_blocks)
        legacy_step = 0
        if hasattr(scheduler, "_decode_step_tokens"):
            step_tokens = scheduler._decode_step_tokens
        else:
            # v0.36 charges the speculative step separately for every device
            # group. Move the draft part out of its target-only total once.
            step_tokens = (
                1 + scheduler.num_spec_tokens + scheduler.num_lookahead_tokens if scheduler.num_spec_tokens else 0
            )
            legacy_step = cdiv(step_tokens, self.block_size)
            scheduler._spec_decode_step_blocks -= legacy_step

        # Remaining-block queries outside allocate_slots feed target-only
        # counters. Never inject a private shortfall into those counters.
        self._headroom = None

        @wraps(allocate)
        def allocate_slots(request, num_new_tokens, *args, **kwargs):
            options = kwargs
            if args:
                options = signature(allocate).bind(request, num_new_tokens, *args, **kwargs).arguments
            headroom = 0
            if options.get("has_scheduled_reqs", True) and request.status in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
            ):
                headroom = watermark
            if options.get("delay_cache_blocks", False):
                headroom += legacy_step + self._reserved_draft_blocks(
                    scheduler, request, options.get("new_computed_blocks"), step_tokens
                )
            self._headroom = headroom
            try:
                return allocate(request, num_new_tokens, *args, **kwargs)
            finally:
                self._headroom = None

        scheduler.kv_cache_manager.allocate_slots = allocate_slots

        # Report the limiting pool to telemetry and routing. Keep each
        # allocator's own free count and usage in its local units.
        make_stats = scheduler.make_stats

        def usage():
            return max(scheduler.kv_cache_manager.usage, self.block_pool.get_usage())

        @wraps(make_stats)
        def make_pool_stats(*args, **kwargs):
            stats = make_stats(*args, **kwargs)
            if stats is not None:
                stats.kv_cache_usage = max(stats.kv_cache_usage, self.block_pool.get_usage())
            return stats

        scheduler.get_kv_cache_usage = usage
        scheduler.make_stats = make_pool_stats

    def _target_charge(self, required: int) -> int:
        # Core sums the managers' answers against the target pool. Like
        # HiSparseHostManager, signal a private-pool miss with an impossible
        # target charge, before either manager commits the allocation.
        if self._headroom is not None and required + self._headroom > self.block_pool.get_num_free_blocks():
            return self.block_pool.num_gpu_blocks + 1
        return 0

    def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
        # v0.36 calls this hook directly for full-sequence admission.
        return self._target_charge(super().get_num_blocks_to_reserve(request_id, num_tokens))

    def get_num_blocks_to_allocate(self, *args, **kwargs) -> int:
        # Let the native manager handle hit adoption, skipped positions,
        # speculative lookahead and the in-flight rejection margin.
        return self._target_charge(super().get_num_blocks_to_allocate(*args, **kwargs))

    def new_step_starts(self) -> None:
        # The coordinator advances only its primary pool. Core already
        # routes frees and prefix-cache resets to the block's owning pool.
        self.block_pool.new_step_starts()
        super().new_step_starts()

    def take_new_block_ids(self) -> list[int]:
        # Only the flat zeroing list uses a contiguous, non-negative space.
        # Block tables and Mooncake transfers keep their pool-local IDs.
        return [self._target_capacity + block_id for block_id in super().take_new_block_ids()]

    def take_pending_cow_copies(self) -> list[tuple[KVCacheBlock, KVCacheBlock]]:
        # DFlashSlidingWindowManager only accepts whole draft blocks on a
        # prefix hit. Only target managers can therefore emit CoW. Reject
        # unexpected draft copies before core strips their pool identity.
        copies = super().take_pending_cow_copies()
        if copies:
            raise RuntimeError("Independent DSpark draft blocks cannot issue untagged copy-on-write requests.")
        return copies
