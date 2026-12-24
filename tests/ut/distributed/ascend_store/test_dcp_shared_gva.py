# SPDX-License-Identifier: Apache-2.0
"""Shared GVA shard layout without device execution."""

import ctypes
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np
import pytest
import torch

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec


# PCP-only shards, TP shards with replicas, and shards spanning both PCP and TP.
@pytest.mark.parametrize("tp_size,pcp_size,dcp_size", [(1, 8, 8), (4, 1, 2), (2, 4, 8)])
def test_shared_main_shards_round_trip_and_windows_remain_replicated(tp_size, pcp_size, dcp_size):
    plan = NS(
        num_blocks=32,
        hash_block_size=128,
        cache_hit_alignment_tokens=128 * dcp_size,
        prefix_cache_retention_interval=1,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.attn"],
                AscendMLAAttentionSpec(
                    block_size=128, num_kv_heads=1, head_size=2, dtype=torch.bfloat16, dcp_sharded=True
                ),
            ),
            KVCacheGroupSpec(
                ["model.layers.1.window"],
                AscendSlidingWindowMLASpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=2,
                    dtype=torch.bfloat16,
                    sliding_window=128,
                    dcp_sharded=False,
                ),
            ),
        ],
    )
    owners = [[], []]
    regions = {}
    readers = []
    for pcp_rank in range(pcp_size):
        for tp_rank in range(tp_size):
            dcp_rank = (tp_rank % (dcp_size // pcp_size)) * pcp_size + pcp_rank
            case = TestCase()
            try:
                worker = make_worker(
                    case,
                    use_layerwise=True,
                    use_mla=True,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    pcp_size=pcp_size,
                    pcp_rank=pcp_rank,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                    cache_block_size=128,
                    kv_cache_config=plan,
                    extra_config={"backend": "memcache"},
                )
                worker.group_block_len = {0: [16, 8], 1: [24]}
                worker.group_num_layers = {0: 1, 1: 1}
                worker.total_layers = 2
                db = worker.token_database
                db.group_block_len = worker.group_block_len
                db.group_block_stride = worker.group_block_len
                db.group_layer_cache_entry_offsets = {0: [0, 2], 1: [0, 1]}
                local = [
                    np.full(32, dcp_rank + 1, dtype=np.uint8),
                    np.full(16, dcp_rank + 11, dtype=np.uint8),
                    np.full(48, 42, dtype=np.uint8),
                ]
                db.group_kv_caches_base_addr = {
                    0: [local[0].ctypes.data, local[1].ctypes.data],
                    1: [local[2].ctypes.data],
                }
                assert worker.group_tp_replication_factors == (
                    tp_size * pcp_size // dcp_size,
                    tp_size * pcp_size,
                )
                for group, builder in enumerate(worker._build_group_layer_builders()):
                    key = worker._make_layerwise_full_key(group, "hash")
                    hit_keys = worker.layerwise_keys.make_hit_check_keys(group, "hash", 1)
                    separate_shards = group == 0 and tp_size == 1 and pcp_size == dcp_size
                    if separate_shards:
                        assert key.endswith(f"@dcp_rank:{dcp_rank}")
                        assert len(set(hit_keys)) == dcp_size and key in hit_keys
                    else:
                        assert "@dcp_rank:" not in key
                        assert hit_keys == [key]
                    shared_region = group == 0 and not separate_shards
                    assert builder.page_size_bytes == (dcp_size * 2 * 1024 * 1024 if shared_region else 24)
                    region = regions.setdefault(key, ctypes.create_string_buffer(builder.page_size_bytes))
                    addresses, sizes, pool_addresses = builder._build_transfer_arrays(
                        np.array([1]), np.array([ctypes.addressof(region)]), 0
                    )
                    expected = [dcp_rank + 1, dcp_rank + 11] if group == 0 else [42]
                    readers.append((addresses, sizes, pool_addresses, expected, local))
                    if worker._is_layerwise_save_owner(group):
                        owners[group].append(dcp_rank)
                        for address, size, pool_address in zip(addresses, sizes, pool_addresses):
                            ctypes.memmove(int(pool_address), int(address), int(size))
            finally:
                case.doCleanups()
    assert sorted(owners[0]) == list(range(dcp_size))
    assert owners[1] == [0]
    # Perform the inverse copy after all writes. A missing shard offset makes
    # every rank receive the last writer's payload instead of its own shard.
    for addresses, sizes, pool_addresses, expected, local in readers:
        for address, size, pool_address, value in zip(addresses, sizes, pool_addresses, expected):
            ctypes.memset(int(address), 0, int(size))
            ctypes.memmove(int(address), int(pool_address), int(size))
            assert ctypes.string_at(int(address), int(size)) == bytes([value]) * int(size)
