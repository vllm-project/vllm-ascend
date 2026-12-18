from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.config_data import (
    _block_hash_to_bytes,
    get_block_hashes,
    get_store_cache_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    _find_longest_cache_hit,
    _get_manager_class,
    _reachable_block_mask,
)


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by external AscendStore key existence."""

    def __init__(self, hash_block_size: int, exists: set[tuple[int, bytes]] | None = None) -> None:
        # exists=None is used for load/store masks where hit length has already
        # been decided and each manager only needs to apply its own reachability.
        self._exists = exists
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        if self._exists is None:
            return [self._present_block] * len(group_ids)
        h = _block_hash_to_bytes(block_hash)
        if all((group_id, h) in self._exists for group_id in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def with_hash_block_size(self, hash_block_size: int) -> ExternalCachedBlockPool:
        # block_hashes_for_spec has already grouped external object hashes.
        # Native managers must not group those a second time. Preserve null
        # identity because callers derive transfer masks from it.
        if hash_block_size == self.hash_block_size:
            return self
        view = ExternalCachedBlockPool(hash_block_size, self._exists)
        view.null_block = self.null_block
        view._present_block = self._present_block
        return view


class AscendStoreCoordinator:
    """Hybrid cache-hit/mask coordinator for AscendStore external KV Pool.

    This mirrors vLLM MooncakeStoreCoordinator but uses AscendStore's external
    key granularity. For DSV4 compressed groups, keys are generated over the
    raw-token span ``group_block_size * compress_ratio`` while transfer
    addresses remain in cache-domain blocks.
    """

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroup],
        scheduler_block_size: int,
        hash_block_size: int,
        group_block_sizes: list[int],
        group_cache_families: list[str],
        transfer_chunk_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> None:
        assert len(kv_cache_groups) == len(group_block_sizes)
        assert len(kv_cache_groups) == len(group_cache_families)
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of hash_block_size ({hash_block_size})"
        )

        self.kv_cache_groups = kv_cache_groups
        self.prefix_cacheable_group_ids = get_store_cache_group_ids(kv_cache_groups)
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        self.retention_interval = retention_interval
        self.group_block_sizes = group_block_sizes
        self.group_cache_families = group_cache_families
        # Store keys use logical raw-token block sizes.
        self.group_effective_block_sizes = list(group_block_sizes)
        self.group_transfer_chunk_sizes = (
            [transfer_chunk_tokens] * len(group_block_sizes)
            if transfer_chunk_tokens is not None
            else self.group_effective_block_sizes.copy()
        )
        for group_id, (effective_block_size, transfer_size, family) in enumerate(
            zip(
                self.group_effective_block_sizes,
                self.group_transfer_chunk_sizes,
                group_cache_families,
                strict=True,
            )
        ):
            if group_id not in self.prefix_cacheable_group_ids:
                continue
            assert effective_block_size % hash_block_size == 0, "block_size must be divisible by hash_block_size"
            assert transfer_size % hash_block_size == 0, "transfer chunk size must be divisible by hash_block_size"
            assert scheduler_block_size % transfer_size == 0, (
                "scheduler_block_size must be a multiple of each group's transfer chunk size"
            )
            if _uses_reachable_mask(family):
                assert scheduler_block_size % effective_block_size == 0, (
                    "scheduler_block_size must be a multiple of each reachable group's effective block size"
                )

        self._verify_and_split_kv_cache_groups()

    def _verify_and_split_kv_cache_groups(self) -> None:
        attention_groups: list[tuple[KVCacheSpec, list[int], type[SingleTypeKVCacheManager]]] = []
        self.group_effective_specs: list[KVCacheSpec] = []

        for group_id, group in enumerate(self.kv_cache_groups):
            spec = _unwrap_spec(get_group_layout(group))
            transfer_spec = _copy_spec_with_block_size(spec, self.group_transfer_chunk_sizes[group_id])
            effective_spec = _copy_spec_with_block_size(spec, self.group_effective_block_sizes[group_id])
            if (
                not _uses_reachable_mask(self.group_cache_families[group_id])
                and getattr(transfer_spec, "tokens_per_state", getattr(transfer_spec, "compress_ratio", 1)) > 1
            ):
                # The cache family already folds the compression ratio into
                # the external key granularity. Avoid applying it again inside
                # CompressAttentionManager.find_longest_cache_hit().
                transfer_spec = replace(
                    transfer_spec,
                    **(
                        {"tokens_per_state": 1} if hasattr(transfer_spec, "tokens_per_state") else {"compress_ratio": 1}
                    ),
                )
            self.group_effective_specs.append(effective_spec)
            if group_id not in self.prefix_cacheable_group_ids:
                continue
            manager_cls = group.manager_cls if hasattr(group, "manager_cls") else _get_manager_class(spec)

            for existing_spec, group_ids, existing_cls in attention_groups:
                same_policy = group.manager_config == self.kv_cache_groups[group_ids[0]].manager_config
                if existing_spec == transfer_spec and same_policy:
                    assert manager_cls is existing_cls, "Expected same manager class for identical KV cache specs."
                    group_ids.append(group_id)
                    break
            else:
                attention_groups.append((transfer_spec, [group_id], manager_cls))

        self.attention_groups = sorted(
            attention_groups,
            key=lambda item: not issubclass(item[2], FullAttentionManager),
        )

        # A layout shared by target and draft layers must use the same reachability mask.
        self.eagle_reachable_group_ids = {
            group_id
            for _, group_ids, _ in self.attention_groups
            if any(getattr(self.kv_cache_groups[i], "is_eagle_group", False) for i in group_ids)
            for group_id in group_ids
        }

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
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

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(self.hash_block_size),
            apply_eagle=False,
        )
        return tuple(
            [False] * _num_chunks(token_len, self.group_transfer_chunk_sizes[group_id])
            if group_id not in self.prefix_cacheable_group_ids
            else [True] * _num_chunks(token_len, self.group_transfer_chunk_sizes[group_id])
            if not _uses_reachable_mask(self.group_cache_families[group_id])
            else mask
            for group_id, mask in enumerate(masks)
        )

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...]:
        assert aligned_token_len % self.lcm_block_size == 0, (
            f"aligned_token_len ({aligned_token_len}) must be a multiple of lcm_block_size ({self.lcm_block_size})"
        )
        masks: list[list[bool]] = []
        for group_id, spec in enumerate(self.group_effective_specs):
            transfer_size = self.group_transfer_chunk_sizes[group_id]
            effective_block_size = self.group_effective_block_sizes[group_id]
            num_chunks = aligned_token_len // effective_block_size
            transfer_num_chunks = aligned_token_len // transfer_size
            if group_id not in self.prefix_cacheable_group_ids:
                masks.append([False] * transfer_num_chunks)
                continue
            if not _uses_reachable_mask(self.group_cache_families[group_id]):
                masks.append([True] * transfer_num_chunks)
                continue
            group = self.kv_cache_groups[group_id]
            manager_cls = (
                group.manager_cls
                if hasattr(group, "manager_cls")
                else _get_manager_class(_unwrap_spec(get_group_layout(group)))
            )
            mask = _reachable_block_mask(
                manager_cls,
                start_block=0,
                end_block=num_chunks,
                alignment_tokens=self.lcm_block_size,
                **self._manager_layout_args(group_id, spec),
                use_eagle=group_id in self.eagle_reachable_group_ids,
                retention_interval=self.retention_interval,
                num_prompt_tokens=num_prompt_tokens,
            )
            if mask is None:
                masks.append([True] * transfer_num_chunks)
                continue
            transfer_mask: list[bool] = []
            for chunk_id in range(transfer_num_chunks):
                raw_start = chunk_id * transfer_size
                raw_end = min(raw_start + transfer_size, aligned_token_len)
                block_start, block_end = self.transfer_value_block_range(group_id, raw_start, raw_end)
                block_mask = mask[block_start:block_end]
                transfer_mask.append(len(block_mask) == block_end - block_start and all(block_mask))
            masks.append(transfer_mask)
        return tuple(masks)

    def transfer_value_block_range(self, group_id: int, raw_start: int, raw_end: int) -> tuple[int, int]:
        """Map one external chunk to the complete native blocks it needs."""
        effective_block_size = self.group_effective_block_sizes[group_id]
        block_end = _num_chunks(raw_end, effective_block_size)
        if not _uses_reachable_mask(self.group_cache_families[group_id]):
            block_start = raw_start // effective_block_size
            return block_start, block_end

        spec = self.group_effective_specs[group_id]
        sliding_window = getattr(spec, "sliding_window", None)
        if sliding_window is None:
            block_start = raw_start // effective_block_size
        else:
            window_blocks = _num_chunks(sliding_window, effective_block_size)
            block_start = max(raw_start // effective_block_size, block_end - window_blocks)
        return block_start, block_end

    def block_hashes_for_spec(self, block_hashes: list[BlockHash], spec: KVCacheSpec) -> BlockHashList:
        if spec.block_size == self.hash_block_size:
            return block_hashes
        return cast(BlockHashList, get_block_hashes(block_hashes, spec.block_size, self.hash_block_size))

    def _manager_layout_args(self, group_id: int, spec: KVCacheSpec) -> dict[str, Any]:
        return {"block_size": spec.block_size, "manager_config": self.kv_cache_groups[group_id].manager_config}

    def _find_hit_blocks(
        self,
        block_hashes: list[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        if not self.attention_groups:
            return tuple([] for _ in self.kv_cache_groups), 0
        if len(self.attention_groups) == 1:
            spec, group_ids, manager_cls = self.attention_groups[0]
            hashes = self.block_hashes_for_spec(block_hashes, spec)
            hit_blocks, hit_length = _find_longest_cache_hit(
                manager_cls,
                block_hashes=hashes,
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool.with_hash_block_size(spec.block_size)),
                **self._manager_layout_args(group_ids[0], spec),
                alignment_tokens=spec.block_size,
            )
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(len(self.kv_cache_groups))]
            for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[group_id] = blocks
            return tuple(blocks_by_group), hit_length

        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * len(self.kv_cache_groups)
        hit_length_by_group: list[int] = [0] * len(self.kv_cache_groups)
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0][2], FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for spec, group_ids, manager_cls in self.attention_groups:
                first_group_id = group_ids[0]
                cached = hit_blocks_by_group[first_group_id]
                if issubclass(manager_cls, FullAttentionManager) and cached is not None:
                    curr_hit_length = min(curr_hit_length, hit_length_by_group[first_group_id])
                    continue

                hashes = self.block_hashes_for_spec(block_hashes, spec)
                hit_blocks, new_hit_length = _find_longest_cache_hit(
                    manager_cls,
                    block_hashes=hashes,
                    max_length=curr_hit_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool.with_hash_block_size(spec.block_size)),
                    **self._manager_layout_args(group_ids[0], spec),
                    alignment_tokens=self.lcm_block_size,
                )
                curr_hit_length = new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[group_id] = blocks
                    hit_length_by_group[group_id] = new_hit_length

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        spec0, group_ids0, manager_cls0 = self.attention_groups[0]
        if issubclass(manager_cls0, FullAttentionManager):
            num_blocks = _num_chunks(hit_length, spec0.block_size)
            for group_id in group_ids0:
                full_blocks = hit_blocks_by_group[group_id]
                assert full_blocks is not None
                del full_blocks[num_blocks:]
                hit_length_by_group[group_id] = hit_length

        return (
            tuple(blocks if blocks is not None else [] for blocks in hit_blocks_by_group),
            hit_length,
        )


def _unwrap_spec(spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec


def _copy_spec_with_block_size(spec: KVCacheSpec, block_size: int) -> KVCacheSpec:
    if spec.block_size == block_size:
        return spec
    copy_with_new_block_size = getattr(spec, "copy_with_new_block_size", None)
    if copy_with_new_block_size is not None:
        return copy_with_new_block_size(block_size)
    return replace(spec, block_size=block_size)


def _cache_family_granularity(block_size: int, cache_family: str | None) -> int:
    if not cache_family or not cache_family.startswith("c"):
        return block_size
    ratio = cache_family[1:]
    return block_size * int(ratio) if ratio.isdigit() else block_size


def _uses_reachable_mask(cache_family: str | None) -> bool:
    return cache_family in (None, "default", "c1")


def _num_chunks(token_len: int, block_size: int) -> int:
    return (token_len + block_size - 1) // block_size
