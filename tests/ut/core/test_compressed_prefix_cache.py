# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compressed-prefix (PCP replay boundary) behavior of the MLA spec and manager."""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashListWithBlockSize,
    get_block_hash,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, is_kv_cache_spec_uniform, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash_seed():
    register_all_kvcache_specs(None)
    init_none_hash(sha256)


def _make_request(request_id: str, token_ids: list[int], hash_block_size: int) -> Request:
    sampling_params = SamplingParams(max_tokens=1)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def _make_full_manager(
    physical_block_size: int = 128,
    compress_ratio: int = 4,
) -> tuple[AscendMLAAttentionSpec, BlockPool, FullAttentionManager]:
    logical_block_size = physical_block_size * compress_ratio
    spec = AscendMLAAttentionSpec(
        block_size=logical_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        model_version="deepseek_v4",
        tokens_per_state=compress_ratio,
    )
    block_pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=physical_block_size,
    )
    layout = KVCacheGroupSpec(["layer"], spec)
    manager = FullAttentionManager(
        layout,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=logical_block_size,
    )
    return spec, block_pool, manager


def full_cache_lookup_kwargs(spec):
    return {"block_size": spec.block_size, "manager_config": FullAttentionManager.config()}


def test_ascend_mla_spec_is_not_uniform_with_mamba() -> None:
    mla_spec, _, _ = _make_full_manager()
    mamba_spec = MambaSpec(
        block_size=1,
        shapes=((1,),),
        dtypes=(torch.float32,),
    )

    assert not is_kv_cache_spec_uniform(
        {
            "mla": mla_spec,
            "mamba": mamba_spec,
        }
    )


@pytest.mark.parametrize("physical_block_size", [32, 64, 128])
@pytest.mark.parametrize("compress_ratio", [4, 128])
def test_compressed_spec_separates_logical_and_storage_blocks(
    physical_block_size: int,
    compress_ratio: int,
) -> None:
    spec, _, manager = _make_full_manager(physical_block_size, compress_ratio)
    logical_block_size = physical_block_size * compress_ratio

    assert spec.block_size == logical_block_size
    assert spec.num_states == physical_block_size
    assert spec.page_size_bytes == physical_block_size * torch.tensor([], dtype=torch.float32).element_size()
    assert isinstance(manager, FullAttentionManager)

    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=logical_block_size * 3),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    assert spec.max_memory_usage_bytes(config) == spec.page_size_bytes * 3

    request_id = f"p{physical_block_size}-c{compress_ratio}"
    expected_blocks = {
        1: 1,
        logical_block_size - 1: 1,
        logical_block_size: 1,
        logical_block_size + 1: 2,
    }
    for num_tokens, expected in expected_blocks.items():
        manager.req_to_blocks.pop(request_id, None)
        manager.allocate_new_blocks(
            request_id,
            num_tokens=num_tokens,
            num_tokens_main_model=num_tokens,
        )
        assert len(manager.req_to_blocks[request_id]) == expected


def test_compressed_prefix_cache_uses_logical_block_hash() -> None:
    physical_block_size = 128
    compress_ratio = 4
    logical_block_size = physical_block_size * compress_ratio
    spec, block_pool, manager = _make_full_manager(
        physical_block_size,
        compress_ratio,
    )

    request_a_tokens = list(range(logical_block_size))
    request_b_tokens = request_a_tokens.copy()
    request_b_tokens[physical_block_size + 7] = 999_999

    request_a = _make_request("a", request_a_tokens, physical_block_size)
    request_b = _make_request("b", request_b_tokens, physical_block_size)

    manager.allocate_new_blocks(
        request_a.request_id,
        num_tokens=logical_block_size,
        num_tokens_main_model=logical_block_size,
    )
    manager.cache_blocks(
        request_a,
        num_tokens=logical_block_size,
        replay_boundaries=(logical_block_size,),
    )

    cached_hash = get_block_hash(manager.req_to_blocks[request_a.request_id][0].block_hash)
    expected_hash = BlockHashListWithBlockSize(
        request_a.block_hashes,
        physical_block_size,
        logical_block_size,
    )[0]
    assert cached_hash == expected_hash

    request_b_hashes = BlockHashListWithBlockSize(
        request_b.block_hashes,
        physical_block_size,
        logical_block_size,
    )
    hit_result = FullAttentionManager.find_longest_cache_hit(
        block_hashes=request_b_hashes,
        max_length=logical_block_size,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        **full_cache_lookup_kwargs(spec),
        alignment_tokens=logical_block_size,
    )
    hit_blocks = hit_result[0][0]

    assert hit_blocks == []


@pytest.mark.parametrize("shared, expected", [(511, 0), (512, 512), (1632, 1536)])
def test_c128_short_prompt_reuses_complete_pages(shared: int, expected: int) -> None:
    spec, pool, manager = _make_full_manager(physical_block_size=4, compress_ratio=128)
    tokens = list(range(1700))
    first = _make_request("first", tokens, 4)
    second = _make_request("second", tokens[:shared] + [9999] * (1700 - shared), 4)
    manager.allocate_new_blocks(first.request_id, num_tokens=1700, num_tokens_main_model=1700)
    manager.cache_blocks(first, num_tokens=1700, replay_boundaries=(512, 1024, 1536))
    hits = FullAttentionManager.find_longest_cache_hit(
        block_hashes=BlockHashListWithBlockSize(second.block_hashes, 4, spec.block_size),
        max_length=1699,
        kv_cache_group_ids=[0],
        block_pool=pool,
        **full_cache_lookup_kwargs(spec),
        alignment_tokens=spec.block_size,
    )
    assert len(hits[0][0]) * spec.block_size == expected


def test_compressed_prefix_cache_hits_identical_logical_block() -> None:
    physical_block_size = 128
    compress_ratio = 4
    logical_block_size = physical_block_size * compress_ratio
    spec, block_pool, manager = _make_full_manager(
        physical_block_size,
        compress_ratio,
    )

    request = _make_request("a", list(range(logical_block_size)), physical_block_size)
    manager.allocate_new_blocks(
        request.request_id,
        num_tokens=logical_block_size,
        num_tokens_main_model=logical_block_size,
    )
    manager.cache_blocks(
        request,
        num_tokens=logical_block_size,
        replay_boundaries=(logical_block_size,),
    )

    logical_hashes = BlockHashListWithBlockSize(
        request.block_hashes,
        physical_block_size,
        logical_block_size,
    )
    hit_result = FullAttentionManager.find_longest_cache_hit(
        block_hashes=logical_hashes,
        max_length=logical_block_size,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        **full_cache_lookup_kwargs(spec),
        alignment_tokens=logical_block_size,
    )
    hit_blocks = hit_result[0][0]

    assert hit_blocks == manager.req_to_blocks[request.request_id]
