# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator


def ring_spec():
    return AttentionSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=1024,
        head_size_v=0,
        dtype=torch.float32,
        dcp_sharded=False,
    )


def test_ring_lifetime_reuse_and_external_tokens():
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=32)
    spec = ring_spec()
    layout = KVCacheGroup.from_layers({"ring": CircularBufferManager.layer_config(spec)})
    manager = CircularBufferManager(
        layout,
        pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=128,
        needs_kv_cache_zeroing=True,
    )
    free = pool.get_num_free_blocks()
    assert manager.get_num_blocks_to_allocate("a", 129, [], 0, 0, 129) == 1
    a = manager.allocate_new_blocks("a", 129, 129)
    b = manager.allocate_new_blocks("b", 1, 1)
    assert len(a) == len(b) == 1 and a[0].block_id != b[0].block_id
    assert not a[0].is_null and pool.get_num_free_blocks() == free - 2
    for tokens in (130, 1024, 65536):
        assert manager.get_num_blocks_to_allocate("a", tokens, [], tokens - 1, 0, tokens) == 0
        assert manager.allocate_new_blocks("a", tokens, tokens) == []
        manager.allocate_external_computed_blocks("a", 0, tokens)
        manager.remove_skipped_blocks("a", tokens)
        manager.cache_blocks(
            SimpleNamespace(request_id="a"),
            tokens,
            **{"replay_boundaries": [tokens - 1]},
        )
        assert manager.req_to_blocks["a"] == a
    assert manager.take_new_block_ids() == []
    # vLLM main moved the prefix-block query up to ``KVCacheManager`` and
    # dropped it from single-type managers, so check the ring's own view.
    assert manager.get_num_skipped_tokens(65536) == 0
    manager.free("a")  # Finish or preempt, then resume under a new allocation.
    manager.free("b")
    assert pool.get_num_free_blocks() == free
    manager.allocate_external_computed_blocks("a", 0, 65536)
    assert len(manager.req_to_blocks["a"]) == 1
    manager.free("a")
    assert pool.get_num_free_blocks() == free


def test_ascend_circular_buffer_manager_contracts_and_zeroing():
    spec = ring_spec()
    layer_cfg = AscendCircularBufferManager.layer_config(spec)
    group = KVCacheGroup.from_layers({"s0": layer_cfg, "s1": layer_cfg})
    assert spec.page_size_bytes == 131072
    assert layer_cfg.max_memory_usage_bytes(None) == 131072
    assert group.max_num_blocks_per_req(None, 65536) == 1
    assert not group.prefix_cacheable

    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=32)
    manager = AscendCircularBufferManager(
        group,
        pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=128,
        needs_kv_cache_zeroing=True,
    )
    allocated = manager.allocate_new_blocks("req", 128, 128)
    assert manager.take_new_block_ids() == [allocated[0].block_id]
    assert manager.take_new_block_ids() == []


def test_scratch_groups_do_not_reduce_prefix_hits_or_truncation():
    full = AttentionSpec(block_size=128, num_kv_heads=1, head_size=8, dtype=torch.float32)
    scratch = ring_spec()
    groups = [
        KVCacheGroup.from_layers({"kv": FullAttentionManager.layer_config(full)}),
        KVCacheGroup.from_layers({"state": CircularBufferManager.layer_config(scratch)}),
    ]
    coordinator = AscendHybridKVCacheCoordinator.__new__(AscendHybridKVCacheCoordinator)
    coordinator.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
    coordinator.single_type_managers = (SimpleNamespace(), SimpleNamespace())
    coordinator.dcp_world_size = 1
    coordinator.scheduler_block_size = 128
    coordinator.verify_and_split_kv_cache_groups()
    assert len(coordinator.attention_groups) == 1
    assert coordinator.attention_groups[0].group_ids == [0]
    host = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        coordinator=SimpleNamespace(
            single_type_managers=[SimpleNamespace(block_size=128), SimpleNamespace(block_size=32)]
        ),
        create_kv_cache_blocks=lambda blocks: blocks,
    )
    assert KVCacheManager.truncate_computed_blocks(host, SimpleNamespace(blocks=([1, 2], [])), 128) == ([1], [])

    mamba = MambaSpec(block_size=128, shapes=((1,),), dtypes=(torch.float32,))
    host.kv_cache_config.kv_cache_groups = [
        groups[0],
        KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba)}),
        groups[1],
    ]
    host.coordinator.single_type_managers = [
        SimpleNamespace(block_size=128),
        SimpleNamespace(block_size=128),
        SimpleNamespace(block_size=32),
    ]
    assert KVCacheManager.truncate_computed_blocks(host, SimpleNamespace(blocks=([1, 2], [], [])), 128) == ([1], [], [])
