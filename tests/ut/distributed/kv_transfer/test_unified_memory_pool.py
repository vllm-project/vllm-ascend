from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import BlockTransferPlan, TransferJobStatus

from vllm_ascend.hisparse.umbp_runtime import _HiSparsePageHandle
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


@pytest.mark.parametrize("host_block,device_result", [(3, [0]), (2, [-1]), (2, [])])
def test_failed_mixed_page_load_does_not_complete(host_block, device_result):
    handle = object.__new__(_HiSparsePageHandle)
    handle.prefix = "epoch"
    handle.pool = Mock()
    handle.pool._transfer_layout.host_num_blocks = 3
    handle.pool.num_blocks = 8
    handle.pool._transfer_layout.host_memory_group_ids = {0}
    handle.pool.kv_cache_config.prefix_cacheable_group_ids = (0, 1)
    handle.pool.token_database.prepare_value.return_value = ([1024], [128], 0)
    handle.pool.m_store.get.side_effect = [[0], device_result]
    plans = [BlockTransferPlan("host", host_block, group_id=0), BlockTransferPlan("indexer", 5, group_id=1)]
    result = handle.load_blocks(plans)
    assert result.status == TransferJobStatus.FAILED
    assert result.failed_keys == {"host", "indexer"}
    if host_block == 3:
        handle.pool.m_store.get.assert_not_called()
    else:
        assert handle.pool.m_store.get.call_count == 2
