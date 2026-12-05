# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

from vllm_ascend.patch.platform import patch_hybrid_prefix_cache  # noqa: F401
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        SlidingWindowSpec,
    )

pytestmark = pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="v0.34.0 compatibility patch")


@pytest.mark.parametrize("swa_eviction,expected_hit", [("all", 0), ("tail", 32), ("none", 60)])
def test_connector_lookup_reconciles_only_missing_window_history(swa_eviction, expected_hit):
    init_none_hash(sha256)
    register_all_kvcache_specs(VllmConfig())
    config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["fa"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
            ),
            KVCacheGroupSpec(
                ["mamba"],
                MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,), mamba_cache_mode="align"),
            ),
            KVCacheGroupSpec(
                ["swa"],
                SlidingWindowSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=128),
            ),
        ],
    )
    manager = KVCacheManager(config, max_model_len=128, scheduler_block_size=16, hash_block_size=4)
    fill = Request(
        request_id="fill",
        prompt_token_ids=[0] * 64,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    for _ in range(4):
        assert manager.allocate_slots(fill, 16) is not None
        fill.num_computed_tokens += 16
    _, mamba_ids, swa_ids = manager.get_block_ids(fill.request_id)
    manager.free(fill)
    evicted = set(mamba_ids)
    if swa_eviction == "all":
        evicted.update(swa_ids)
    elif swa_eviction == "tail":
        evicted.update(swa_ids[-2:])
    evicted.discard(manager.block_pool.null_block.block_id)
    manager.block_pool.evict_blocks(evicted)

    replay = Request(
        request_id="replay",
        prompt_token_ids=[0] * 60 + [1] * 20,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    blocks, hit, _, diverged = manager.get_computed_blocks_for_connector(replay)
    assert hit == expected_hit
    assert diverged == (swa_eviction == "none")
    if expected_hit == 0:
        assert all(not group for group in blocks.blocks)
    else:
        assert len(blocks.blocks[2]) == expected_hit // 4
