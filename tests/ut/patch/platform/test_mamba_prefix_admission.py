# SPDX-License-Identifier: Apache-2.0
"""Admission counts must distinguish locally computed and transferred state."""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.request import Request

import vllm_ascend.patch.platform  # noqa: F401
from tests.ut.cache_fixtures import MambaLayout, make_cache_group
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator
from vllm_ascend.utils import vllm_version_is


def _num_free_blocks(manager: KVCacheManager) -> int:
    if vllm_version_is("0.36.0"):
        return manager.block_pool.get_num_free_blocks()
    return manager.get_num_free_blocks()


def _make_request(request_id: str, num_tokens: int, hash_block_size: int, seed: int = 1) -> Request:
    num_hashes = num_tokens // hash_block_size
    block_hashes = [f"{seed}:{i}".encode().ljust(32, b"\0") for i in range(num_hashes)]
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(),
        pooling_params=None,
        block_hashes=block_hashes,
    )


def _make_mamba_kv_manager(
    num_blocks: int,
    *,
    block_size: int = 64,
    enable_prefix_caching: bool = True,
    num_speculative_blocks: int = 0,
    hybrid_attn_block_size: int | None = None,
) -> KVCacheManager:
    groups = []
    if hybrid_attn_block_size is not None:
        attn_spec = AttentionSpec(
            block_size=hybrid_attn_block_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
        )
        groups.append(KVCacheGroup.from_layers({"attn": FullAttentionManager.layer_config(attn_spec)}))
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((1,),),
        dtypes=(torch.float32,),
    )
    groups.append(
        KVCacheGroup.from_layers(
            {
                "mamba": MambaManager.layer_config(
                    mamba_spec,
                    enable_prefix_caching=enable_prefix_caching,
                    num_speculative_blocks=num_speculative_blocks,
                )
            }
        )
    )
    config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups)
    hash_block_size = hybrid_attn_block_size if hybrid_attn_block_size is not None else block_size
    return KVCacheManager(
        kv_cache_config=config,
        max_model_len=4096,
        scheduler_block_size=block_size,
        hash_block_size=hash_block_size,
        enable_caching=enable_prefix_caching,
    )


def make_coordinator():
    specs = [
        AttentionSpec(block_size=b, num_kv_heads=1, head_size=8, dtype=torch.bfloat16) for b in (251904, 50688)
    ] + [
        MambaLayout(
            block_size=1536,
            shapes=((1,),),
            dtypes=(torch.float32,),
            params=MambaManager.Params(enable_prefix_caching=True),
        )
        for _ in range(3)
    ]
    config = KVCacheConfig(
        num_blocks=12,
        kv_cache_tensors=[],
        kv_cache_groups=[make_cache_group([str(i)], spec) for i, spec in enumerate(specs)],
    )
    return AscendHybridKVCacheCoordinator(
        config,
        max_model_len=16384,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=768,
        scheduler_block_size=8312832,
        max_in_flight_tokens=4096,
    )


def test_mamba_manager_uses_native_upstream_allocator():
    """Verify patch_mamba_manager is retired and upstream MambaManager runs unpatched."""
    assert MambaManager.get_num_blocks_to_allocate.__module__ == "vllm.v1.core.single_type_kv_cache_manager"


def test_partial_boundary_decode_fits_available_blocks():
    """Regression for a real 768-token request preempting with six free pages."""
    coordinator = make_coordinator()
    request = SimpleNamespace(
        request_id="boundary",
        block_hashes=[b"x" * 32],
        num_prompt_tokens=768,
        shared_prefix_boundary=0,
    )
    coordinator.allocate_new_blocks(request.request_id, 768, 768)
    coordinator.cache_blocks(request, 768)
    coordinator.new_step_starts()
    available = coordinator.block_pool.get_num_free_blocks()
    needed = coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=769,
        new_computed_blocks=tuple(() for _ in range(5)),
        num_encoder_tokens=0,
        total_computed_tokens=768,
        num_local_computed_tokens=768,
        num_tokens_main_model=769,
    )
    assert available == 6
    assert needed <= available
    coordinator.allocate_new_blocks(request.request_id, 769, 769)
    assert coordinator.block_pool.get_num_free_blocks() >= 0


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize(
    "ext_tokens,new_tokens,spec_blocks,expected_blocks",
    [
        (64, 32, 0, 2),
        (64, 1, 0, 2),
        (60, 1, 0, 1),
        (64, 0, 0, 1),
        (64, 32, 2, 4),
        (64, 0, 2, 3),
    ],
)
@pytest.mark.parametrize("free_delta", [-1, 0, 1])
def test_mamba_external_load_first_admission_boundaries(
    prefix_caching: bool,
    ext_tokens: int,
    new_tokens: int,
    spec_blocks: int,
    expected_blocks: int,
    free_delta: int,
):
    """Verify exact/-1/+1 free-block boundaries across prefix-caching and sync/async loads."""
    # Reserve 1 block for the pool's null block.
    num_blocks = 1 + expected_blocks + free_delta
    manager = _make_mamba_kv_manager(
        num_blocks=num_blocks,
        block_size=64,
        enable_prefix_caching=prefix_caching,
        num_speculative_blocks=spec_blocks,
    )
    request = _make_request("req", max(ext_tokens + new_tokens, 65), hash_block_size=64)
    result = manager.allocate_slots(
        request,
        num_new_tokens=new_tokens,
        num_external_computed_tokens=ext_tokens,
        delay_cache_blocks=(new_tokens == 0),
    )
    if free_delta < 0:
        assert result is None
        assert _num_free_blocks(manager) == expected_blocks - 1
    else:
        assert result is not None
        assert _num_free_blocks(manager) == free_delta


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("spec_blocks", [0, 2])
@pytest.mark.parametrize("free_delta", [-1, 0, 1])
def test_mamba_existing_blocks_after_async_external_load_boundaries(
    prefix_caching: bool,
    spec_blocks: int,
    free_delta: int,
):
    """Verify follow-up step with existing blocks after an async external load."""
    step1_blocks = 1 + spec_blocks
    step2_blocks = 1
    num_blocks = 1 + step1_blocks + step2_blocks + free_delta
    manager = _make_mamba_kv_manager(
        num_blocks=num_blocks,
        block_size=64,
        enable_prefix_caching=prefix_caching,
        num_speculative_blocks=spec_blocks,
    )
    request = _make_request("req", 128, hash_block_size=64)
    step1 = manager.allocate_slots(
        request,
        num_new_tokens=0,
        num_external_computed_tokens=64,
        delay_cache_blocks=True,
    )
    assert step1 is not None
    assert _num_free_blocks(manager) == step2_blocks + free_delta

    request.num_computed_tokens = 64
    manager.new_step_starts()
    step2 = manager.allocate_slots(request, num_new_tokens=1)
    if free_delta < 0:
        assert step2 is None
        assert _num_free_blocks(manager) == step2_blocks - 1
    else:
        assert step2 is not None
        assert _num_free_blocks(manager) == free_delta


@pytest.mark.parametrize(
    "ext_tokens,new_tokens,expected_blocks",
    [
        # local=32 (2 attn blocks + 1 partial mamba block), all evictable in pool:
        # no external, sync +1 token: 2 attn hits + 1 attn new + 1 mamba hit + 1 mamba CoW = 5
        (0, 1, 5),
        # sync external inside same mamba block (total=48, main=49):
        # 2 attn hits + 1 attn ext + 1 attn new + 1 mamba hit + 1 mamba CoW = 6
        (16, 1, 6),
        # async external inside same mamba block (total=48, main=48):
        # 2 attn hits + 1 attn ext + 1 mamba hit + 1 mamba CoW = 5
        (16, 0, 5),
        # sync external crossing into next mamba block (total=80, main=81):
        # mamba block 0 is skipped (not touched/no CoW); 2 attn hits + 3 attn ext + 1 attn new + 1 mamba ext = 7
        (48, 1, 7),
        # async external crossing into next mamba block (total=80, main=80):
        # mamba block 0 is skipped; 2 attn hits + 3 attn ext + 1 mamba ext = 6
        (48, 0, 6),
    ],
)
@pytest.mark.parametrize("free_delta", [-1, 0, 1])
def test_mamba_partial_hit_with_external_load_boundaries(
    ext_tokens: int,
    new_tokens: int,
    expected_blocks: int,
    free_delta: int,
):
    """Verify exact/-1/+1 boundaries when combining partial local hits with sync/async external loads."""
    # Seed uses 2 attn blocks + 1 mamba block (3 total); after free all blocks are free/evictable.
    num_blocks = 1 + expected_blocks + free_delta
    manager = _make_mamba_kv_manager(
        num_blocks=num_blocks,
        block_size=64,
        enable_prefix_caching=True,
        hybrid_attn_block_size=16,
    )
    seed_req = _make_request("seed", 33, hash_block_size=16, seed=7)
    assert manager.allocate_slots(seed_req, num_new_tokens=32) is not None
    manager.free(seed_req)
    manager.new_step_starts()
    assert _num_free_blocks(manager) == expected_blocks + free_delta

    req = _make_request("reuse", 128, hash_block_size=16, seed=7)
    computed_blocks, num_local_tokens, _ = manager.get_computed_blocks(req)
    assert num_local_tokens == 32

    result = manager.allocate_slots(
        req,
        num_new_tokens=new_tokens,
        num_new_computed_tokens=num_local_tokens,
        new_computed_blocks=computed_blocks,
        num_external_computed_tokens=ext_tokens,
        delay_cache_blocks=(new_tokens == 0),
    )
    if free_delta < 0:
        assert result is None
        assert _num_free_blocks(manager) == expected_blocks - 1
    else:
        assert result is not None
        assert _num_free_blocks(manager) == free_delta


def test_dcp8_prefix_reuses_checkpoint_and_copies_partial_attention_tail():
    specs = [AttentionSpec(block_size=1536, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)] + [
        MambaLayout(
            block_size=1536,
            shapes=((1,),),
            dtypes=(torch.float32,),
            params=MambaManager.Params(enable_prefix_caching=True),
        )
        for _ in range(3)
    ]
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[make_cache_group([str(i)], spec) for i, spec in enumerate(specs)],
    )
    coordinator = AscendHybridKVCacheCoordinator(
        config,
        max_model_len=262144,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=8,
        hash_block_size=1536,
        scheduler_block_size=12288,
        max_in_flight_tokens=4096,
    )
    assert coordinator.enable_partial_hash_hits
    assert coordinator._cache_hit_alignment_tokens == 1536
    assert [m.block_size for m in coordinator.single_type_managers] == [12288, 1536, 1536, 1536]
    request = SimpleNamespace(
        request_id="seed", block_hashes=[b"s" * 32], num_prompt_tokens=1537, shared_prefix_boundary=0
    )
    coordinator.allocate_new_blocks("seed", 1536, 1536)
    coordinator.cache_blocks(request, 1536)
    coordinator.new_step_starts()
    hits, length, *_ = coordinator.find_longest_cache_hit(request.block_hashes, 1536)
    assert length == 1536
    assert all(len(blocks) == 1 for blocks in hits)
    allocation_kwargs = {"num_tokens_main_model": 1537}
    coordinator.allocate_new_computed_blocks("reuse", hits, 1536, 0, **allocation_kwargs)
    coordinator.allocate_new_blocks("reuse", 1537, 1537)
    attention = coordinator.single_type_managers[0]
    assert attention.req_to_blocks["reuse"][0] is not attention.req_to_blocks["seed"][0]
    for state in coordinator.single_type_managers[1:]:
        assert state.req_to_blocks["reuse"][-1] is not state.req_to_blocks["seed"][-1]
