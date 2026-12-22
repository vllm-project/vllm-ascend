# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.patch.platform import patch_single_type_kv_cache_manager  # noqa: F401


def _make_manager(kind: str, *, block_size: int = 4, num_gpu_blocks: int = 12, enable_caching: bool = True):
    register_all_kvcache_specs(None)
    common = dict(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    if kind == "sliding":
        cls = SlidingWindowManager
        spec = SlidingWindowSpec(sliding_window=2 * block_size, **common)
    elif kind == "chunked":
        cls = ChunkedLocalAttentionManager
        spec = ChunkedLocalAttentionSpec(attention_chunk_size=2 * block_size, **common)
    elif kind == "mamba":
        cls = MambaManager
        spec = LegacyMambaSpec(
            block_size=block_size,
            shapes=((1,),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
        )
    else:
        cls = FullAttentionManager
        spec = FullAttentionSpec(**common)

    pool = BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=enable_caching, hash_block_size=block_size)
    manager = cls(
        kv_cache_group=KVCacheGroupSpec(["layer"], spec),
        block_pool=pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    return manager, pool


def _alloc_cached_idle(pool: BlockPool, names: list[bytes]):
    blocks = pool.get_new_blocks(len(names))
    for block, name in zip(blocks, names):
        block.set_block_hash(make_block_hash_with_group_id(BlockHash(name), 0))
    pool.free_blocks(blocks)
    return blocks


@pytest.mark.parametrize(
    "kind, local_blocks, ext_blocks, expected_nulls",
    [
        ("sliding", 2, 3, 4),
        ("chunked", 2, 1, 2),
        ("mamba", 1, 1, 1),
    ],
)
def test_external_hit_refreshes_fully_skipped_local_blocks(kind, local_blocks, ext_blocks, expected_nulls):
    block_size = 4
    manager, pool = _make_manager(kind, block_size=block_size)
    names = [f"hot{i}".encode() for i in range(local_blocks)] + [b"cold"]
    blocks = _alloc_cached_idle(pool, names)
    hot_blocks, cold = blocks[:-1], blocks[-1]

    # Leading null plus contiguous matched tail (mirrors find_longest_cache_hit).
    matched = ([pool.null_block] if kind == "sliding" else []) + hot_blocks
    local_tokens = len(matched) * block_size
    ext_tokens = ext_blocks * block_size

    manager.add_local_computed_blocks("req", matched, local_tokens, ext_tokens)

    assert all(b.ref_cnt == 0 for b in hot_blocks)
    assert manager.req_to_blocks["req"] == [pool.null_block] * expected_nulls
    free_order = pool.free_block_queue.get_all_free_blocks()
    for b in hot_blocks:
        assert free_order.index(cold) < free_order.index(b)
    # Multi-block chains preserve tail-first eviction priority (tail before head).
    if len(hot_blocks) > 1:
        assert free_order.index(hot_blocks[-1]) < free_order.index(hot_blocks[0])


def test_external_hit_partial_skip_refreshes_skipped_and_retains_active():
    block_size = 4
    manager, pool = _make_manager("sliding", block_size=block_size)
    skipped, retained, cold = _alloc_cached_idle(pool, [b"skip", b"keep", b"cold"])

    manager.add_local_computed_blocks(
        "req",
        [pool.null_block, skipped, retained],
        num_local_computed_tokens=3 * block_size,
        num_external_computed_tokens=block_size,
    )

    assert manager.req_to_blocks["req"] == [pool.null_block, pool.null_block, retained]
    assert skipped.ref_cnt == 0
    assert retained.ref_cnt == 1
    free_order = pool.free_block_queue.get_all_free_blocks()
    assert free_order.index(cold) < free_order.index(skipped)


def test_mixed_pinned_and_idle_skipped_blocks_only_refresh_idle():
    block_size = 4
    manager, pool = _make_manager("sliding", block_size=block_size)
    idle_early, pinned_mid, idle_late, cold = _alloc_cached_idle(pool, [b"early", b"pinned", b"late", b"cold"])
    pool.touch([pinned_mid])

    manager.add_local_computed_blocks(
        "req",
        [pool.null_block, idle_early, pinned_mid, idle_late],
        num_local_computed_tokens=4 * block_size,
        num_external_computed_tokens=4 * block_size,
    )

    assert pinned_mid.ref_cnt == 1
    assert idle_early.ref_cnt == 0
    assert idle_late.ref_cnt == 0
    free_order = pool.free_block_queue.get_all_free_blocks()
    assert free_order.index(cold) < free_order.index(idle_late) < free_order.index(idle_early)


def test_full_attention_and_local_only_paths_keep_upstream_behavior():
    block_size = 4
    full_mgr, full_pool = _make_manager("full", block_size=block_size)
    b0, b1 = _alloc_cached_idle(full_pool, [b"f0", b"f1"])
    full_mgr.add_local_computed_blocks("req", [b0, b1], 2 * block_size, block_size)
    assert full_mgr.req_to_blocks["req"] == [b0, b1]
    assert b0.ref_cnt == 1 and b1.ref_cnt == 1

    swa_mgr, swa_pool = _make_manager("sliding", block_size=block_size)
    s0, s1 = _alloc_cached_idle(swa_pool, [b"s0", b"s1"])
    swa_mgr.add_local_computed_blocks("req", [swa_pool.null_block, s0, s1], 3 * block_size, 0)
    assert swa_mgr.req_to_blocks["req"] == [swa_pool.null_block, s0, s1]
    assert s0.ref_cnt == 1 and s1.ref_cnt == 1

    uncached_mgr, _ = _make_manager("sliding", block_size=block_size, enable_caching=False)
    uncached_mgr.add_local_computed_blocks("req", [], 0, 3 * block_size)
    assert uncached_mgr.req_to_blocks["req"] == [uncached_mgr._null_block]


def test_hybrid_external_allocation_preserves_skipped_swa_prefix():
    """Two-phase allocation must not evict just-matched SWA prefix blocks."""
    block_size = 4
    init_none_hash(sha256)
    register_all_kvcache_specs(None)

    common = dict(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    config = KVCacheConfig(
        # 1 null + 12 usable blocks: warm caches 6 blocks (3 full + 3 SWA),
        # filler consumes the 6 remaining uncached slots and appends 4 cached
        # blocks behind warm, leaving 5 phase-2 external blocks to evict from
        # the LRU head (indices 0..4).
        num_blocks=13,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], FullAttentionSpec(**common)),
            KVCacheGroupSpec(["swa"], SlidingWindowSpec(sliding_window=2 * block_size, **common)),
        ],
    )
    kv_mgr = KVCacheManager(
        config,
        max_model_len=64,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )

    def make_req(req_id: str, tokens: list[int]) -> Request:
        return Request(
            request_id=req_id,
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256),
        )

    shared_prefix = list(range(1, 3 * block_size + 1))

    # 1. Warm the shared 12-token prefix in both Full and SWA groups, then free.
    warm = make_req("warm", shared_prefix + [99])
    assert kv_mgr.allocate_slots(warm, num_new_tokens=len(warm.prompt_token_ids)) is not None
    kv_mgr.cache_blocks(warm, len(warm.prompt_token_ids))
    kv_mgr.free(warm)

    # 2. Consume the 6 uncached free slots (3 blocks/group) without evicting
    # warm's cached blocks, so warm's SWA blocks sit ahead of filler in LRU.
    filler = make_req("filler", list(range(100, 100 + 2 * block_size + 1)))
    assert kv_mgr.allocate_slots(filler, num_new_tokens=len(filler.prompt_token_ids)) is not None
    kv_mgr.cache_blocks(filler, len(filler.prompt_token_ids))
    kv_mgr.free(filler)

    # 3. A new request hits the 12-token local prefix plus a 12-token external suffix.
    # Phase-2 external allocation needs 5 blocks (3 full + 2 SWA). Without the
    # skipped-block refresh, warm's SWA blocks stay at the LRU head and are evicted.
    ext_req = make_req("ext", shared_prefix + list(range(200, 200 + 3 * block_size + 1)))
    computed_blocks, num_local_computed, _ = kv_mgr.get_computed_blocks(ext_req)
    assert num_local_computed == 3 * block_size
    allocated = kv_mgr.allocate_slots(
        ext_req,
        num_new_tokens=0,
        num_new_computed_tokens=num_local_computed,
        new_computed_blocks=computed_blocks,
        num_external_computed_tokens=3 * block_size,
        delay_cache_blocks=True,
    )
    assert allocated is not None

    # 4. Subsequent request sharing the same prefix must still hit locally.
    probe = make_req("probe", shared_prefix + [777])
    _, probe_local_hit, _ = kv_mgr.get_computed_blocks(probe)
    assert probe_local_hit == 3 * block_size
