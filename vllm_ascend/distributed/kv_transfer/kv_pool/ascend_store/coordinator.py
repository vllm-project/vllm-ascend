from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache, partial
from typing import cast
from weakref import proxy

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList, KVCacheBlock, is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, prefix_lookup_groups

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_cacheable_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    block_hash_to_bytes,
    get_block_hashes,
)

_REACHABLE_MASK_CACHE_SIZE = 32

# Per-group pool query used by the shared reachable hit lookup: returns the
# subset of ``group_block_hashes`` present in the pool (all replicas valid).
# A None ``lookup_mask`` means the group has no reachability limits.
GroupHitQuery = Callable[[int, Sequence[BlockHash | str], Sequence[bool] | None], Iterable[BlockHash | str]]


class _HBMBlockHash(bytes):
    """A hash whose complete hash block is already computed locally."""


class _HBMPrefixBlockHashes(Sequence[BlockHash]):
    """Mark local hashes on access, without expanding per-group hit sets.

    Managers select each group's terminal hash without copying it. That hash
    is local exactly when the complete group block ends within the HBM prefix;
    an interior hash cannot make a larger, partially local block hit.
    """

    def __init__(self, block_hashes: Sequence[BlockHash], num_hbm_hashes: int) -> None:
        self._block_hashes = block_hashes
        self._num_hbm_hashes = num_hbm_hashes

    def __len__(self) -> int:
        return len(self._block_hashes)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        block_hash = self._block_hashes[index]
        if index < self._num_hbm_hashes:
            return cast(BlockHash, _HBMBlockHash(block_hash_to_bytes(block_hash)))
        return block_hash


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by external AscendStore key existence."""

    def __init__(
        self,
        hash_block_size: int,
        exists: set[tuple[int, bytes]] | None = None,
        *,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        # exists=None is used for load/store masks where hit length has already
        # been decided and each manager only needs to apply its own reachability.
        self._exists = exists
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        if self._exists is None or isinstance(block_hash, _HBMBlockHash):
            return [self._present_block] * len(group_ids)
        h = block_hash_to_bytes(block_hash)
        if all((group_id, h) in self._exists for group_id in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def contains(self, group_id: int, block_hash: BlockHash) -> bool:
        """Check the exact hash key, not merely its containing physical page."""
        return self._exists is not None and (group_id, block_hash_to_bytes(block_hash)) in self._exists


class AscendStoreCoordinator:
    """Hybrid cache-hit/mask coordinator for AscendStore external KV Pool.

    This mirrors vLLM's external KV coordinator but uses AscendStore's external
    key granularity. Compressed specs already expose raw-token block sizes,
    while transfer addresses remain in cache-domain blocks.
    """

    def __init__(
        self,
        kv_cache_groups: Sequence[KVCacheGroup],
        scheduler_block_size: int,
        hash_block_size: int,
        group_block_sizes: list[int],
        group_cache_families: list[str],
        use_eagle: bool = False,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        assert len(kv_cache_groups) == len(group_block_sizes)
        assert len(kv_cache_groups) == len(group_cache_families)
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of hash_block_size ({hash_block_size})"
        )

        self.kv_cache_groups = list(kv_cache_groups)
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        self.use_eagle = False
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.retention_interval = retention_interval
        # Internal capability resolved from Core's cache plan, never an extra
        # connector option. IO still addresses physical pages.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        self.mamba_group_ids = {group_id for group_id, group in enumerate(kv_cache_groups) if is_mamba_group(group)}
        self.group_block_sizes = group_block_sizes
        self.group_cache_families = group_cache_families
        self.group_effective_block_sizes = list(group_block_sizes)
        self.cacheable_group_ids = infer_cacheable_group_ids(kv_cache_groups)
        for group_id in self.cacheable_group_ids:
            effective_block_size = self.group_effective_block_sizes[group_id]
            assert effective_block_size % hash_block_size == 0, "block_size must be divisible by hash_block_size"
            assert scheduler_block_size % effective_block_size == 0, (
                "scheduler_block_size must be a multiple of each group's effective block_size"
            )

        self._verify_and_split_kv_cache_groups()
        # Do not keep the coordinator alive through its cache while GC is frozen.
        self._cached_reachable_masks = lru_cache(maxsize=_REACHABLE_MASK_CACHE_SIZE)(
            partial(type(self)._reachable_masks, proxy(self))
        )

    def align_lookup_length(self, length: int) -> int:
        alignment = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        return length // alignment * alignment

    def _verify_and_split_kv_cache_groups(self) -> None:
        # Reuse upstream prefix_lookup_groups(), then rebind each group's
        # block_size to AscendStore's pre-resolved effective block size (DCP
        # already folded in).
        lookups = []
        for lookup in prefix_lookup_groups(self.kv_cache_groups):
            effective_block_sizes = {self.group_effective_block_sizes[gid] for gid in lookup.group_ids}
            assert len(effective_block_sizes) == 1, (
                f"Expected uniform effective block size for merged lookup groups {lookup.group_ids}, "
                f"got {sorted(effective_block_sizes)}"
            )
            lookups.append(lookup._replace(block_size=next(iter(effective_block_sizes))))

        self.attention_groups = sorted(
            lookups,
            key=lambda group: not issubclass(group.manager_cls, FullAttentionManager),
        )
        # Only advertise shared_prefix_boundary when every prefix-cacheable
        # lookup group is FullAttention (retains all prefix pages) or Mamba
        # (whose junction checkpoint is materialized and published). Topologies
        # with additional sparse/windowed groups (e.g., FullAttn + SWA + Mamba)
        # do not retain intermediate junction windows under sparse retention.
        has_cacheable_mamba = any(
            all(group_id in self.mamba_group_ids for group_id in group.group_ids) for group in self.attention_groups
        )
        has_full_attn = any(issubclass(group.manager_cls, FullAttentionManager) for group in self.attention_groups)
        self.supports_shared_prefix_boundary = (
            has_cacheable_mamba
            and has_full_attn
            and all(
                issubclass(group.manager_cls, FullAttentionManager)
                or all(group_id in self.mamba_group_ids for group_id in group.group_ids)
                for group in self.attention_groups
            )
        )
        self.eagle_proof_margin_by_group: dict[int, int] = {}

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[bool], ...], int]:
        blocks_per_group, hit_length = self._find_hit_blocks(
            block_hashes,
            max_length,
            cached_block_pool,
            apply_eagle=apply_eagle,
        )
        masks = tuple([block is not cached_block_pool.null_block for block in blocks] for blocks in blocks_per_group)
        return masks, hit_length

    def find_partial_hit_with_boundary(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        hbm_hit_tokens: int,
        apply_eagle: bool = True,
    ) -> tuple[int, int]:
        """Find a partial hit and any deeper full-attention prefix boundary."""
        core_hashes = _HBMPrefixBlockHashes(block_hashes, hbm_hit_tokens // self.hash_block_size)
        lookahead_tokens = self.num_hash_lookahead_tokens
        lookup_length = max(0, token_len - lookahead_tokens) if lookahead_tokens else token_len
        _, hit, full_attn_hit = self._find_hit_blocks_with_boundary(
            core_hashes,
            self.align_lookup_length(lookup_length),
            cached_block_pool,
            apply_eagle=apply_eagle,
        )
        if not lookahead_tokens and hit >= token_len:
            # Leave the last token for recomputation at a recoverable boundary.
            _, hit, full_attn_hit = self._find_hit_blocks_with_boundary(
                core_hashes,
                self.align_lookup_length(max(0, token_len - 1)),
                cached_block_pool,
                apply_eagle=apply_eagle,
            )
        if not lookahead_tokens and full_attn_hit >= token_len:
            full_attn_hit = self.align_lookup_length(max(0, token_len - 1))
            if full_attn_hit <= hit:
                full_attn_hit = 0
        return hit, full_attn_hit

    def find_partial_hit_tokens(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        hbm_hit_tokens: int,
        apply_eagle: bool = True,
    ) -> int:
        """Find a partial hit given the original prompt length."""
        hit, _ = self.find_partial_hit_with_boundary(
            block_hashes,
            token_len,
            cached_block_pool,
            hbm_hit_tokens=hbm_hit_tokens,
            apply_eagle=apply_eagle,
        )
        return hit

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(self.hash_block_size, num_hash_lookahead_tokens=self.num_hash_lookahead_tokens),
            apply_eagle=False,
        )
        return masks

    def _reachable_masks(
        self,
        aligned_token_len: int,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
    ) -> list[tuple[int, list[bool] | None]]:
        alignment = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        assert aligned_token_len % alignment == 0, (
            f"aligned_token_len ({aligned_token_len}) must be a multiple of alignment ({alignment})"
        )
        # Stores retain the request's replay checkpoint. Lookups must probe
        # every possible checkpoint: a shorter request may have published a
        # boundary that is not the current request's replay/segment boundary.
        reachable_boundaries: Sequence[int]
        if num_prompt_tokens is None:
            reachable_boundaries = range(self.lcm_block_size, aligned_token_len + 1, self.lcm_block_size)
        else:
            reachable_boundaries = replay_boundaries(num_prompt_tokens, self.num_hash_lookahead_tokens)
        masks: list[tuple[int, list[bool] | None]] = []
        for group_id, group in enumerate(self.kv_cache_groups):
            if group_id not in self.cacheable_group_ids:
                masks.append((0, []))
                continue
            effective_block_size = self.group_effective_block_sizes[group_id]
            num_chunks = aligned_token_len // effective_block_size
            if not _uses_reachable_mask(self.group_cache_families[group_id]):
                masks.append((num_chunks, None))
                continue
            mask = group.manager_cls.reachable_block_mask(
                start_block=0,
                end_block=num_chunks,
                alignment_tokens=self.lcm_block_size,
                block_size=effective_block_size,
                manager_config=group.manager_config,
                retention_interval=retention_interval,
                reachable_boundaries=reachable_boundaries,
                # Worker initialization has already resolved DCP in this block size.
                dcp_world_size=1,
            )
            masks.append((num_chunks, mask))
        return masks

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...]:
        masks = self._cached_reachable_masks(aligned_token_len, self.retention_interval, num_prompt_tokens)
        result = []
        for group_id, (num_chunks, mask) in enumerate(masks):
            if self.enable_partial_hash_hits and group_id in self.mamba_group_ids:
                # Align-mode recurrent tables are not append-only. Only Core's
                # pinned boundary-state handoff can identify a hash-boundary
                # snapshot. Keep the original block/layerwise save policy when
                # fine-grained recovery is disabled.
                result.append([False] * num_chunks)
            else:
                result.append([True] * num_chunks if mask is None else mask.copy())
        return tuple(result)

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        # Probe candidate replay boundaries as well as segment boundaries;
        # find_longest_cache_hit still requires all necessary states to exist.
        masks = self._cached_reachable_masks(aligned_token_len, self.retention_interval, None)
        for num_chunks, mask in masks:
            if mask is not None:
                assert len(mask) == num_chunks
        return tuple(None if mask is None or all(mask) else mask.copy() for _, mask in masks)

    def _collect_reachable_hits(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
        query_group_hits: GroupHitQuery,
        *,
        log_context: str,
        hbm_hit_tokens: int,
    ) -> tuple[Sequence[BlockHash], ExternalCachedBlockPool] | None:
        aligned_len = cdiv(token_len, self.lcm_block_size) * self.lcm_block_size
        lookup_masks = self.lookup_mask(aligned_len)
        exists: set[tuple[int, bytes]] = set()
        block_hashes_to_check = block_hashes[: token_len // self.hash_block_size]

        for group_id in self.cacheable_group_ids:
            group_block_size = self.group_effective_block_sizes[group_id]
            group_block_hashes = get_block_hashes(block_hashes_to_check, group_block_size, self.hash_block_size)
            hits = query_group_hits(group_id, group_block_hashes, lookup_masks[group_id])
            exists.update((group_id, block_hash_to_bytes(hit)) for hit in hits)

        if not exists and hbm_hit_tokens <= 0:
            logger.debug("%s: token_len=%d no pooled blocks found", log_context, token_len)
            return None
        hit_hashes: Sequence[BlockHash] = block_hashes
        if hbm_hit_tokens > 0:
            num_hbm_hashes = min(hbm_hit_tokens // self.hash_block_size, token_len // self.hash_block_size)
            hit_hashes = _HBMPrefixBlockHashes(block_hashes, num_hbm_hashes)
        pool = ExternalCachedBlockPool(
            self.hash_block_size, exists, num_hash_lookahead_tokens=self.num_hash_lookahead_tokens
        )
        return hit_hashes, pool

    def find_reachable_hit_tokens(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
        query_group_hits: GroupHitQuery,
        *,
        log_context: str = "reachable_lookup",
        hbm_hit_tokens: int = 0,
    ) -> int:
        """Reachability-aware external hit lookup shared by both transfer paths.

        Queries, per group, only the blocks the group's lookup mask allows —
        the subset the save paths persist for reachability-limited groups —
        and derives the hit length via find_longest_cache_hit so sparsely
        stored pools still yield correct prefix hits. Both the scheduler-side
        layerwise lookup and the worker-side non-layerwise lookup delegate
        here so the hit semantics cannot drift between them.

        ``query_group_hits(group_id, group_block_hashes, lookup_mask)`` must
        return the subset of ``group_block_hashes`` present in the pool for
        that group, using whichever key layout and query backend the caller
        owns. When ``hbm_hit_tokens`` is provided, the callback only returns
        external hits; locally computed complete blocks are marked lazily for
        the existing managers, including each group's terminal-hash selection.
        """
        collected = self._collect_reachable_hits(
            block_hashes,
            token_len,
            query_group_hits,
            log_context=log_context,
            hbm_hit_tokens=hbm_hit_tokens,
        )
        if collected is None:
            return 0
        hit_hashes, pool = collected
        _, hit_length = self.find_longest_cache_hit(
            hit_hashes,
            token_len,
            pool,
            apply_eagle=False,
        )
        logger.debug("%s: token_len=%d hit_tokens=%d", log_context, token_len, hit_length)
        return hit_length

    def find_reachable_hit_with_boundary(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
        query_group_hits: GroupHitQuery,
        *,
        log_context: str = "reachable_lookup",
        hbm_hit_tokens: int = 0,
    ) -> tuple[int, int]:
        """Reachability-aware hit lookup also returning any deeper full-attention hit."""
        collected = self._collect_reachable_hits(
            block_hashes,
            token_len,
            query_group_hits,
            log_context=log_context,
            hbm_hit_tokens=hbm_hit_tokens,
        )
        if collected is None:
            return 0, 0
        hit_hashes, pool = collected
        _, hit_length, full_attn_hit = self._find_hit_blocks_with_boundary(
            hit_hashes,
            token_len,
            pool,
            apply_eagle=False,
        )
        logger.debug(
            "%s: token_len=%d hit_tokens=%d shared_prefix_boundary=%d",
            log_context,
            token_len,
            hit_length,
            full_attn_hit,
        )
        return hit_length, full_attn_hit

    def _find_hit_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        blocks_by_group, hit_length, _ = self._find_hit_blocks_with_boundary(
            block_hashes,
            max_length,
            cached_block_pool,
            apply_eagle=apply_eagle,
        )
        return blocks_by_group, hit_length

    def _find_hit_blocks_with_boundary(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        alignment_tokens = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        hashes = cast(BlockHashList, block_hashes)
        if len(self.attention_groups) == 1:
            manager_config, block_size, group_ids = self.attention_groups[0]
            manager_cls = manager_config.manager_cls
            hit_blocks, hit_length = manager_cls.find_longest_cache_hit(
                block_hashes=hashes,
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=alignment_tokens,
            )
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(len(self.kv_cache_groups))]
            for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[group_id] = blocks
            return tuple(blocks_by_group), hit_length, 0

        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * len(self.kv_cache_groups)
        hit_length_by_group: list[int] = [0] * len(self.kv_cache_groups)
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached = hit_blocks_by_group[first_group_id]
                if issubclass(manager_cls, FullAttentionManager) and cached is not None:
                    curr_hit_length = min(curr_hit_length, hit_length_by_group[first_group_id])
                    continue

                # Probe each FullAttention group against the original lookup
                # limit so a shorter earlier group cannot prevent a coarser
                # group from finding a covering full page in partial-hash mode.
                group_max_length = max_length if issubclass(manager_cls, FullAttentionManager) else curr_hit_length
                hit_blocks, new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=hashes,
                    max_length=group_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool),
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=alignment_tokens,
                )
                curr_hit_length = min(curr_hit_length, new_hit_length)
                for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[group_id] = blocks
                    hit_length_by_group[group_id] = new_hit_length

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        full_attn_hits = [
            hit_length_by_group[group.group_ids[0]]
            for group in self.attention_groups
            if issubclass(group.manager_cls, FullAttentionManager)
        ]
        full_attn_hit_length = min(full_attn_hits) if self.supports_shared_prefix_boundary and full_attn_hits else 0
        shared_prefix_boundary = full_attn_hit_length if full_attn_hit_length > hit_length else 0

        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            num_blocks = cdiv(hit_length, group.block_size)
            for group_id in group.group_ids:
                full_blocks = hit_blocks_by_group[group_id]
                assert full_blocks is not None
                del full_blocks[num_blocks:]

        return (
            tuple(blocks if blocks is not None else [] for blocks in hit_blocks_by_group),
            hit_length,
            shared_prefix_boundary,
        )


def _uses_reachable_mask(cache_family: str | None) -> bool:
    return cache_family in (None, "default", "c1")
