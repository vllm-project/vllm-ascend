# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

_ORIGINAL_ADD_LOCAL_COMPUTED_BLOCKS = SingleTypeKVCacheManager.add_local_computed_blocks


def _refresh_skipped_local_blocks(
    manager: SingleTypeKVCacheManager,
    new_computed_blocks: Sequence[KVCacheBlock],
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
) -> None:
    """Refresh LRU order for cached local hits skipped by an external prefix."""
    if not manager.enable_caching or num_external_computed_tokens <= 0 or not new_computed_blocks:
        return

    num_total_computed_tokens = num_local_computed_tokens + num_external_computed_tokens
    num_skipped_blocks = manager.get_num_skipped_tokens(num_total_computed_tokens) // manager.block_size
    if num_skipped_blocks <= 0:
        return

    # Windowed and stateful managers return null padding followed by a
    # contiguous matched tail. Walk backward from the skip boundary to avoid
    # scanning long null prefixes, keeping tail-first eviction order to match
    # BlockPool.free_blocks.
    end = min(num_skipped_blocks, len(new_computed_blocks))
    skipped_idle: list[KVCacheBlock] = []
    for idx in range(end - 1, -1, -1):
        block = new_computed_blocks[idx]
        if block.is_null:
            break
        if block.ref_cnt == 0 and block.block_hash is not None:
            skipped_idle.append(block)

    if skipped_idle:
        manager.block_pool.touch(skipped_idle)
        manager.block_pool.free_blocks(skipped_idle)


def add_local_computed_blocks(
    self: SingleTypeKVCacheManager,
    request_id: str,
    new_computed_blocks: Sequence[KVCacheBlock],
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
) -> None:
    _refresh_skipped_local_blocks(
        self,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    )
    _ORIGINAL_ADD_LOCAL_COMPUTED_BLOCKS(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    )


SingleTypeKVCacheManager.add_local_computed_blocks = add_local_computed_blocks
