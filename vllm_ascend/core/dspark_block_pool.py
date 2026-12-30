# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSpark's local sliding window has its own block IDs and cache index."""

from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup


class DSparkWindowManager(DFlashSlidingWindowManager):
    """Own the one draft group in a plan with disjoint target and draft storage."""

    def __init__(self, kv_cache_group: KVCacheGroup, *, block_pool: BlockPool, **kwargs) -> None:
        self._target_capacity = block_pool.num_gpu_blocks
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

    def _target_charge(self, required: int) -> int:
        # Core sums the managers' answers against the target pool. Like
        # HiSparseHostManager, signal a private-pool miss with an impossible
        # target charge, before either manager commits the allocation.
        if required > self.block_pool.get_num_free_blocks():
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
