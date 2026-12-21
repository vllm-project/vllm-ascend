import pytest
import torch

from vllm_ascend.hisparse.unified_memory_pool import (
    RetrievalGranularity,
    UnifiedMemoryPool,
)


def test_block_ids_are_stable_across_repeated_requests():
    pool = UnifiedMemoryPool(4)

    assert pool.bind_block("prefix-a", 2) == 2
    assert pool.bind_block("prefix-a") == 2
    assert pool.bind_block("prefix-b") == 0
    assert pool.lookup_blocks(["prefix-a", "missing", "prefix-b"]) == (2, None, 0)
    assert pool.lookup(RetrievalGranularity.BLOCK, block_keys=["prefix-a", "prefix-b"]) == (2, 0)


def test_tensor_lookup_uses_the_same_block_namespace():
    pool = UnifiedMemoryPool(4)
    cache = torch.empty((8, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)

    rows = pool.lookup_tensor_rows("indexer", [2, 1], [1, 0])

    assert [(item.block_id, item.row) for item in rows] == [(2, 1), (1, 0)]
    assert rows[0].address == cache.data_ptr() + 5 * cache.stride(0) * cache.element_size()
    assert rows[0].size_bytes == cache[0].numel() * cache.element_size()
    assert pool.lookup(
        "tensor",
        tensor_name="indexer",
        block_ids=[2],
        rows=[1],
    ) == (rows[0],)


def test_tensor_lookup_rejects_a_block_beyond_the_registered_tensor():
    pool = UnifiedMemoryPool(4)
    cache = torch.empty((4, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)

    with pytest.raises(ValueError, match="out of bounds"):
        pool.lookup_tensor_rows("indexer", [2], [0])


def test_recycled_block_invalidates_old_key_and_can_be_reactivated():
    pool = UnifiedMemoryPool(2)
    cache = torch.empty((4, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)
    pool.bind_block("old-prefix", 1)

    pool.invalidate_blocks([1])

    assert pool.lookup_block("old-prefix") is None
    with pytest.raises(RuntimeError, match="no longer active"):
        pool.lookup_tensor_rows("indexer", [1], [0])

    pool.activate_blocks([1])
    assert pool.bind_block("new-prefix", 1) == 1
    assert pool.lookup_tensor_rows("indexer", [1], [0])[0].block_id == 1
