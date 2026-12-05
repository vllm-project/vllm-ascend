# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent device allocators sharing an unambiguous block-ID namespace.

Connectors and deferred frees still receive global IDs. The small draft cache
leaves its leading target-ID rows unused so existing transfer kernels can use
these IDs directly. Target pages are never reserved for draft allocations.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor


@dataclass(slots=True)
class IndependentKVCacheTensor(KVCacheTensor):
    """Ascend-owned capacity metadata without changing the upstream descriptor."""

    num_blocks: int | None = None


@dataclass
class IndependentKVCacheConfig(KVCacheConfig):
    """Preserve allocator ranges through deepcopy, replacement and worker IPC."""

    independent_pool_ranges: dict[int, tuple[int, int]] = field(default_factory=dict)

    def num_blocks_of(self, tensor: KVCacheTensor) -> int:
        capacity = getattr(tensor, "num_blocks", None)
        return capacity if capacity is not None else super().num_blocks_of(tensor)


class OffsetBlockPool(BlockPool):
    """Own ``[start, end)`` and a null block at ID zero.

    The free queue holds only live draft blocks. Leading lookup entries point
    to the null block and consume no device pages or allocator capacity.
    """

    def __init__(self, start: int, end: int, **kwargs):
        if not 0 < start < end:
            raise ValueError(f"Invalid independent block range: {start}, {end}")
        super().__init__(num_gpu_blocks=end - start + 1, **kwargs)
        live_blocks = self.blocks[1:]
        for block_id, block in enumerate(live_blocks, start):
            block.block_id = block_id
        # BlockHashToBlockMap retains this list, so preserve its identity.
        self.blocks[:] = [self.null_block] * start + live_blocks
        self.start = start
        self.end = end


class IndependentDeviceBlockPools:
    """Keep legacy connector lookup while managers allocate from their pools.

    Admission and reserved-block accounting use the primary pool. The
    coordinator separately checks every independent pool before allocation.
    ``get_usage`` reports the most occupied allocator; physical bytes and
    individual capacities are available on the KV-cache configuration.
    """

    def __init__(self, primary: BlockPool, group_pools: dict[int, BlockPool]):
        self.primary = primary
        self.group_pools = group_pools
        self.pools = tuple(dict.fromkeys([primary, *group_pools.values()]))
        self.blocks = list(primary.blocks)
        for pool in self.pools[1:]:
            assert isinstance(pool, OffsetBlockPool)
            assert len(self.blocks) == pool.start
            self.blocks.extend(pool.blocks[pool.start : pool.end])

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        by_pool = defaultdict(list)
        for block in blocks:
            if not block.is_null:
                pool = block.pool() if block.pool is not None else self.primary
                if pool is None:
                    raise RuntimeError("A live KV block lost its allocator")
                by_pool[pool].append(block)
        for pool, owned in by_pool.items():
            pool.touch(owned)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False) -> None:
        # Core already routes mixed-pool deferred frees using block.pool.
        self.primary.free_blocks(ordered_blocks, evict_first=evict_first)

    def evict_blocks(self, block_ids: set[int]) -> None:
        by_pool = defaultdict(set)
        for block_id in block_ids:
            if not 0 <= block_id < len(self.blocks):
                raise IndexError(f"KV block ID out of range: {block_id}")
            block = self.blocks[block_id]
            pool = block.pool() if block.pool is not None else self.primary
            if pool is None:
                raise RuntimeError("A KV block lost its allocator")
            by_pool[pool].add(block_id)
        for pool, owned in by_pool.items():
            pool.evict_blocks(owned)

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        result = []
        for group_id in kv_cache_group_ids:
            pool = self.group_pools.get(group_id, self.primary)
            blocks = pool.get_cached_block(block_hash, [group_id])
            if blocks is None:
                return None
            result.extend(blocks)
        return result

    def take_events(self):
        return [event for pool in self.pools for event in pool.take_events()]

    def get_usage(self) -> float:
        return max(pool.get_usage() for pool in self.pools)

    def reset_prefix_cache(self) -> bool:
        if any(pool.get_usage() for pool in self.pools):
            return False
        return all([pool.reset_prefix_cache() for pool in self.pools])
