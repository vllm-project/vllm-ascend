# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Local HiSparse pages backed by the shared device BlockPool.

TODO: Switch to Core once per-group blocks_per_slab covers admission,
prefix reuse, eviction and zeroing (vllm-project/vllm#71224). Keep the Ascend
views in binding.py and verify them against Core's block ID mapping.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SingleTypeKVCacheManager
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashList
    from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig


class _PackedPagePool(SharedEventQueueBlockPool):
    """Logical page IDs in a device block start at block_id * blocks_per_slab.

    Core tracks logical references, hashes and reset eligibility here.
    Only the device pool reports available physical capacity for admission.
    """

    def __init__(self, device: BlockPool, blocks_per_slab: int):
        super().__init__(
            device.num_gpu_blocks * blocks_per_slab,
            device.enable_caching,
            device.hash_block_size,
            enable_kv_cache_events=device.enable_kv_cache_events,
            num_hash_lookahead_tokens=device.num_hash_lookahead_tokens,
            event_owner=device,
        )
        self.device = device
        self.blocks_per_slab = blocks_per_slab
        # Never overwrite a previously issued page while its slab is live.
        # This also protects cached branches and avoids zeroing a sibling.
        self._issued: dict[int, int] = {}

    def _pages(self, slab_id: int) -> list[KVCacheBlock]:
        first = slab_id * self.blocks_per_slab
        return self.blocks[first : first + self.blocks_per_slab]

    def _invalidate(self, block: KVCacheBlock) -> None:
        # Called by Core before repurposing the slab or resetting the cache.
        self._issued.pop(block.block_id, None)
        self.evict_blocks({page.block_id for page in self._pages(block.block_id) if page.block_hash is not None})

    def reset_prefix_cache(self) -> bool:
        # A write-back can keep device blocks busy after all logical pages
        # are free. Preserve their hashes until the device pool can reset.
        return self.device.get_usage() == 0 and super().reset_prefix_cache()

    if not vllm_version_is("0.36.0"):

        def can_reset_prefix_cache(self, deferred_blocks: Sequence[KVCacheBlock] = ()) -> bool:
            # vLLM main probes reset eligibility through this hook before clearing.
            # A write-back can keep device blocks busy after all logical pages are
            # free, so keep the device check while nothing is deferred. Core pops
            # blocks from every manager, so deferred blocks can be pages of this
            # pool and must still allow the reset.
            if not deferred_blocks and self.device.get_usage() != 0:
                return False
            return super().can_reset_prefix_cache(deferred_blocks)

    def deferred_device_blocks(self, deferred_blocks: Sequence[KVCacheBlock]) -> list[KVCacheBlock]:
        """Return device slabs pinned only by this pool's deferred pages."""
        deferred = Counter(
            block.block_id
            for block in deferred_blocks
            if not block.is_null and (block.pool() if callable(block.pool) else block.pool) is self
        )
        slabs = []
        seen = set()
        for block_id in deferred:
            slab_id = block_id // self.blocks_per_slab
            if slab_id in seen:
                continue
            seen.add(slab_id)
            slab = self.device.blocks[slab_id]
            # A null slab or one whose ref count is not exactly one has no
            # exclusive deferred pin (it is free or has another live owner).
            if slab.is_null or slab.ref_cnt != 1:
                continue
            # Null or free siblings hold no reference. For a live sibling, its
            # ref count must equal the number of times the page is deferred so
            # no non-deferred owner keeps the slab pinned after the drain.
            if all(
                page.is_null or page.ref_cnt == 0 or page.ref_cnt == deferred.get(page.block_id, 0)
                for page in self._pages(slab_id)
            ):
                slabs.append(slab)
        return slabs

    def _idle_slabs(self, blocks: Sequence[KVCacheBlock]) -> list[KVCacheBlock]:
        slab_ids = dict.fromkeys(p.block_id // self.blocks_per_slab for p in blocks if not p.is_null)
        return [self.device.blocks[i] for i in slab_ids if not self.device.blocks[i].ref_cnt]

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        if idle_slabs := self._idle_slabs(blocks):
            # Re-pinning an idle cached slab makes it live again, so drop its
            # pending reuse callback instead of letting a later reset or reuse
            # invalidate a slab that is no longer idle.
            for slab in idle_slabs:
                self.device._reuse_watchers.pop(slab.block_id, None)
            self.device.touch(idle_slabs)
        super().touch(blocks)

    def tail_space(self, last: KVCacheBlock | None) -> int:
        if last is None or last.is_null:
            return 0
        slab_id, offset = divmod(last.block_id, self.blocks_per_slab)
        if self._issued[slab_id] != offset + 1:
            return 0
        return self.blocks_per_slab - offset - 1

    def slabs_needed(self, new_pages: int, last: KVCacheBlock | None, hits: Sequence[KVCacheBlock]) -> int:
        if new_pages <= 0 and not hits:
            return 0
        # Touching several idle hits in one slab consumes just one device block.
        idle = len(self._idle_slabs(hits)) if hits else 0
        return idle + cdiv(max(0, new_pages - self.tail_space(last)), self.blocks_per_slab)

    def get_new_blocks(
        self, num_blocks: int, last: KVCacheBlock | None = None, zero_ids: list[int] | None = None
    ) -> list[KVCacheBlock]:
        tail_pages = min(self.tail_space(last), num_blocks)
        new_slabs = self.device.get_new_blocks(cdiv(num_blocks - tail_pages, self.blocks_per_slab))
        # Zero newly acquired physical blocks once. Never clear a sibling of a live page.
        if zero_ids is not None:
            zero_ids.extend(slab.block_id for slab in new_slabs)
        pages = []
        if last is not None and tail_pages:
            start = last.block_id + 1
            pages.extend(self.blocks[start : start + tail_pages])
            self._issued[last.block_id // self.blocks_per_slab] += tail_pages
        for slab in new_slabs:
            count = min(self.blocks_per_slab, num_blocks - len(pages))
            self._issued[slab.block_id] = count
            start = slab.block_id * self.blocks_per_slab
            pages.extend(self.blocks[start : start + count])
        super().touch(pages)
        return pages

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock], **kwargs) -> None:
        blocks = list(ordered_blocks)
        super().free_blocks(blocks, **kwargs)
        # Core can return several pages of the same slab in a single batch.
        cached, uncached = [], []
        slab_ids = dict.fromkeys(b.block_id // self.blocks_per_slab for b in blocks if not b.is_null)
        for slab_id in slab_ids:
            pages = self._pages(slab_id)
            if any(page.ref_cnt for page in pages):
                continue
            slab = self.device.blocks[slab_id]
            if any(page.block_hash is not None for page in pages):
                cached.append(slab)
            else:
                # A reset may already have invalidated this slab while its
                # deferred pages were still draining.
                self._issued.pop(slab_id, None)
                uncached.append(slab)
        if cached:
            self.device.unpin_blocks(cached, self._invalidate)
        if uncached:
            # Core prepends uncached blocks. Preserve the previous per-slab order.
            self.device.free_blocks(reversed(uncached))


class IndexerManager(SingleTypeKVCacheManager):
    """Reuse full-attention hashes, but recheck capacity when another group shortens a hit.

    Core trims FullAttentionManager hits without another lookup. A packed
    prefix may need an extra slab after trimming, so it must participate
    in the hybrid coordinator's repeated lookups.
    """

    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        blocks_per_slab: int
        # Per-request device blocks budgeted for all other device groups.
        other_blocks: int

    block_pool: _PackedPagePool

    def __init__(self, kv_cache_group: KVCacheGroup, block_pool: BlockPool, **kwargs):
        params = kv_cache_group.manager_config.params
        assert isinstance(params, self.Params)
        page_pool = _PackedPagePool(block_pool, params.blocks_per_slab)
        super().__init__(kv_cache_group, block_pool=page_pool, **kwargs)

    @classmethod
    def max_allocated_blocks_per_request(
        cls, config: ManagerConfig, block_size: int, dcp_sharded: bool, vllm_config: VllmConfig
    ) -> int:
        pages = super().max_allocated_blocks_per_request(config, block_size, dcp_sharded, vllm_config)
        return cdiv(pages, config.params.blocks_per_slab)

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: _PackedPagePool,
        block_size: int,
        manager_config: ManagerConfig,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        hits, length = FullAttentionManager.find_longest_cache_hit(
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            block_size,
            manager_config,
            alignment_tokens,
            dcp_world_size,
            num_request_tokens,
        )
        # A fragmented prefix can cost more than recomputing it. As in
        # vLLM #71224, check whether this request fits on its own, leaving
        # the other device groups their full planned budget.
        # Exclude the null block. Even a fully fragmented hit uses at most one slab per page.
        slab_budget = block_pool.device.num_gpu_blocks - 1 - manager_config.params.other_blocks
        total_pages = cdiv(num_request_tokens or max_length + 1, block_size)
        if not length or total_pages <= slab_budget:
            return hits, length
        # A longer hit can cost less when it reuses another page in a
        # slab already counted. Keep the longest aligned hit that fits.
        (pages,) = hits
        hit_slab_ids = set()
        blocks_per_slab = block_pool.blocks_per_slab
        last_fit = 0
        for count, page in enumerate(pages, start=1):
            hit_slab_ids.add(page.block_id // blocks_per_slab)
            if count * block_size % alignment_tokens:
                continue
            remaining_pages = max(0, total_pages - count - block_pool.tail_space(page))
            if len(hit_slab_ids) + cdiv(remaining_pages, blocks_per_slab) <= slab_budget:
                last_fit = count
        del pages[last_fit:]
        return hits, last_fit * block_size

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        blocks = new_computed_blocks or self.req_to_blocks.get(request_id, ())
        new_pages = cdiv(num_tokens, self.block_size) - len(blocks)
        return self.block_pool.slabs_needed(new_pages, blocks[-1] if blocks else None, new_computed_blocks)

    def allocate_new_blocks(self, request_id: str, num_tokens: int, num_tokens_main_model: int) -> list[KVCacheBlock]:
        blocks = self.req_to_blocks[request_id]
        count = cdiv(num_tokens, self.block_size) - len(blocks)
        if count <= 0:
            return []
        zero_ids = self.new_block_ids if self.records_new_block_ids else None
        pages = self.block_pool.get_new_blocks(count, blocks[-1] if blocks else None, zero_ids)
        blocks.extend(pages)
        return pages
