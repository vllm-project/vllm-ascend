# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Window allocation, global transfer IDs, and independent admission."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    pytest.skip("Released vLLM 0.34 cache bridge", allow_module_level=True)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec, SlidingWindowSpec

from tests.ut.core.test_paired_sfa_cache import make_config, make_specs
from vllm_ascend.core.independent_block_pools import IndependentDeviceBlockPools, OffsetBlockPool
from vllm_ascend.core.independent_block_pools import IndependentKVCacheConfig as KVCacheConfig
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_fixed_pool_bytes,
    paired_sfa_pool_bytes,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    AscendHybridKVCacheCoordinator,
    get_kv_cache_coordinator,
)


@pytest.fixture(autouse=True)
def registered_specs():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()


def _pool_kwargs():
    return dict(enable_caching=True, hash_block_size=128, enable_kv_cache_events=False)


def test_offset_ids_preserve_capacity_lookup_and_mixed_pool_free():
    main = BlockPool(num_gpu_blocks=64, **_pool_kwargs())
    draft = OffsetBlockPool(64, 269, **_pool_kwargs())
    pools = IndependentDeviceBlockPools(main, {4: draft})
    target_blocks = main.get_new_blocks(7)
    draft_blocks = draft.get_new_blocks(205)
    assert [b.block_id for b in draft_blocks] == list(range(64, 269))
    assert all(pools.blocks[b.block_id] is b for b in target_blocks + draft_blocks)
    assert draft.get_num_free_blocks() == 0
    assert main.get_num_free_blocks() == 56
    assert not pools.reset_prefix_cache()
    pools.touch(draft_blocks[:1])
    pools.free_blocks(reversed(target_blocks + draft_blocks))
    assert main.get_num_free_blocks() == 63
    assert draft.get_num_free_blocks() == 204
    pools.free_blocks(draft_blocks[:1])
    assert draft.get_num_free_blocks() == 205
    assert pools.reset_prefix_cache()


def _coordinator(main_blocks=64, draft_blocks=3, *, enable_caching=True, use_factory=False, dcp_world_size=1):
    full = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    window = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=256,
        is_draft=True,
    )
    config = KVCacheConfig(
        num_blocks=main_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["draft"], window)],
        independent_pool_ranges={1: (main_blocks, main_blocks + draft_blocks)},
    )
    coordinator_factory = get_kv_cache_coordinator if use_factory else AscendHybridKVCacheCoordinator
    return coordinator_factory(
        config,
        max_model_len=2048,
        max_in_flight_tokens=128,
        use_eagle=False,
        enable_caching=enable_caching,
        enable_kv_cache_events=False,
        dcp_world_size=dcp_world_size,
        pcp_world_size=1,
        hash_block_size=128,
        scheduler_block_size=128,
    )


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("dcp_world_size", [1, 8])
def test_factory_keeps_window_admission_separate_from_target_pool(enable_caching, dcp_world_size):
    coordinator = _coordinator(
        draft_blocks=20, enable_caching=enable_caching, use_factory=True, dcp_world_size=dcp_world_size
    )
    args = dict(
        request_id="new",
        num_tokens=128,
        new_computed_blocks=([], []),
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=128,
    )
    # Only the target page is charged to the primary allocator. The window
    # still limits admission independently when prefix lookup is disabled.
    assert coordinator.get_num_blocks_to_allocate(**args) == 1
    target_pool = coordinator.single_type_managers[0].block_pool
    window_pool = coordinator.single_type_managers[1].block_pool
    held = window_pool.get_new_blocks(20)
    assert target_pool.get_num_free_blocks() == 63
    assert coordinator.get_num_blocks_to_allocate(**args) > coordinator.block_pool.get_num_free_blocks()
    window_pool.free_blocks(held)
    assert coordinator.get_num_blocks_to_allocate(**args) == 1


def test_offset_pool_hash_lookup_and_eviction_after_cached_block_reuse():
    pool = OffsetBlockPool(128, 356, **_pool_kwargs())
    allocated = pool.get_new_blocks(228)
    block = allocated[-1]
    block_hash = BlockHash(b"x" * 32)
    key = make_block_hash_with_group_id(block_hash, 4)
    block.set_block_hash(key)
    pool.cached_block_hash_to_block.insert(key, block)
    assert block.block_id == 355
    assert pool.get_cached_block(block_hash, [4]) == [block]
    pool.free_blocks(reversed(allocated))
    assert pool.get_num_free_blocks() == 228
    reused = pool.get_new_blocks(228)
    assert block in reused
    assert block.block_hash is None
    assert pool.get_cached_block(block_hash, [4]) is None
    pool.free_blocks(reused)
    assert pool.reset_prefix_cache()


def test_exhausted_window_pool_blocks_admission_without_spending_target_pages():
    coordinator = _coordinator()
    args = dict(
        request_id="new",
        num_tokens=128,
        new_computed_blocks=([], []),
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=128,
    )
    assert coordinator.get_num_blocks_to_allocate(**args) == 1
    window = coordinator.single_type_managers[1].block_pool
    held = window.get_new_blocks(3)
    assert coordinator.get_num_blocks_to_allocate(**args) > coordinator.block_pool.get_num_free_blocks()
    assert coordinator.primary_block_pool.get_num_free_blocks() == 63
    window.free_blocks(held)
    assert coordinator.get_num_blocks_to_allocate(**args) == 1


def test_target_exhaustion_cannot_be_hidden_by_free_window_pages():
    coordinator = _coordinator(main_blocks=3, draft_blocks=300)
    primary = coordinator.primary_block_pool
    held = primary.get_new_blocks(2)
    need = coordinator.get_num_blocks_to_allocate(
        "new",
        128,
        ([], []),
        0,
        0,
        0,
        128,
    )
    assert need > coordinator.block_pool.get_num_free_blocks()
    primary.free_blocks(held)


def test_real_69_kda_24_dsa_and_5_gqa_geometry_has_independent_window_capacity():
    config = make_config()
    config.model_config.max_model_len = 143360
    config.scheduler_config.max_num_seqs = 16
    config.max_in_flight_tokens = 128
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    specs = {}
    for name, spec in make_specs().items():
        if isinstance(spec, MambaSpec):
            specs[name] = replace(spec, block_size=12288, page_size_padded=12288 * 656)
        else:
            specs[name] = replace(spec, block_size=12288)
    for layer in range(93, 98):
        specs[f"model.layers.{layer}.attn"] = SlidingWindowSpec(
            block_size=128,
            num_kv_heads=16,
            head_size=64,
            dtype=torch.bfloat16,
            sliding_window=2048,
            extra_retained_tokens=3,
            is_draft=True,
            dcp_sharded=False,
        )
    groups = paired_sfa_cache_groups(config, specs)
    plan = paired_sfa_cache_config(config, groups, num_blocks=64)
    start, end = plan.independent_pool_ranges[4]
    assert start == 64
    assert end - start >= 16 * 18
    assert end - start > 12 * 17
    assert [len(g.layer_names) for g in groups] == [48, 23, 23, 23, 5]
    assert {plan.num_blocks_of(t) for t in plan.kv_cache_tensors[:5]} == {64}
    assert {plan.num_blocks_of(t) for t in plan.kv_cache_tensors[5:]} == {end}
    expected_bytes = 64 * paired_sfa_pool_bytes(groups) + paired_sfa_fixed_pool_bytes(config, groups)
    assert {t.size for t in plan.kv_cache_tensors} == {expected_bytes}
    for descriptor in plan.kv_cache_tensors:
        pages = plan.num_blocks_of(descriptor)
        assert descriptor.offset + len(descriptor.layers) * descriptor.layer_stride <= expected_bytes
        assert descriptor.layer_stride == pages * descriptor.block_stride
    for copied in [copy.deepcopy(plan), replace(plan)]:
        assert copied.independent_pool_ranges == plan.independent_pool_ranges
        assert copied.num_blocks_of(copied.kv_cache_tensors[-1]) == end
