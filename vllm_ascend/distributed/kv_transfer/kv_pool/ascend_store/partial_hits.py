# SPDX-License-Identifier: Apache-2.0
"""Arbitrate hash-aligned external hits using the Core cache managers."""

from collections.abc import Callable, Iterable, Sequence

from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import block_hash_to_bytes


def lookup_partial_hit(
    coordinator: AscendStoreCoordinator,
    block_hashes: Sequence[BlockHash],
    prompt_tokens: int,
    local_tokens: int,
    apply_eagle: bool,
    query: Callable[[list[tuple[int, int, BlockHash]]], Iterable[int]],
) -> StoreLookupResult:
    """Probe all nonlocal candidates once. A sparse state hit need not be monotonic."""
    unit = coordinator.hash_block_size
    hashes = block_hashes[: prompt_tokens // unit]
    if not hashes:
        return StoreLookupResult(0)
    candidates = [
        (group, (i + 1) * unit, hashes[i])
        for group in coordinator.cacheable_group_ids
        for i in range(local_tokens // unit, len(hashes))
    ]
    present = {(candidates[i][0], block_hash_to_bytes(candidates[i][2])) for i in query(candidates)}
    pool = ExternalCachedBlockPool(unit, present, num_hash_lookahead_tokens=coordinator.num_hash_lookahead_tokens)
    hit = coordinator.find_partial_hit_tokens(
        hashes, prompt_tokens, pool, hbm_hit_tokens=local_tokens, apply_eagle=apply_eagle
    )
    if hit <= local_tokens:
        return StoreLookupResult(hit)

    boundaries = []
    for group in coordinator.cacheable_group_ids:
        page = coordinator.group_effective_block_sizes[group]
        # A later attention key in the same page can supply a shorter prefix.
        # Recurrent state must be the exact checkpoint accepted by Core.
        end = hit if group in coordinator.mamba_group_ids else ((hit - 1) // page + 1) * page
        for index in range(hit // unit - 1, min(end // unit, len(hashes))):
            if pool.contains(group, hashes[index]):
                boundaries.append(TailKeyBoundary(group, (index + 1) * unit))
                break
        else:
            raise ValueError(f"No recoverable tail value for group {group} at {hit}")
    return StoreLookupResult(hit, tuple(boundaries))
