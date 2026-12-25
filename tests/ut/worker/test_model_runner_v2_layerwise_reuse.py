# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import utils as worker_utils

from vllm_ascend.attention.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.worker.kv_cache_placement import prepare_kv_cache_placement


@pytest.mark.parametrize("zero_stride", [False, True])
@pytest.mark.parametrize("cache_kind", ["full", "sfa_c8", "indexer", "indexer_scale", "indexer_mixed"])
def test_real_allocator_aliases_only_planned_slots(monkeypatch, zero_stride, cache_kind):
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16)
    if cache_kind == "sfa_c8":
        spec = AscendMLAAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.int8,
            cache_sparse_sfa_c8=True,
        )
    elif cache_kind.startswith("indexer"):
        spec = AscendSFAIndexerCacheSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.int8,
            scale_dim=1 if cache_kind == "indexer_scale" else 0,
        )
    names = ["model.layers.0.attn", "model.layers.1.attn"]
    specs = dict.fromkeys(names, spec)
    if cache_kind == "indexer_mixed":
        specs[names[0]] = AscendSFAIndexerCacheSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
        )
        specs[names[1]] = AscendSFAIndexerCacheSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        )
        if not (zero_stride):
            pytest.skip("Mixed private layers are covered by the per-spec allocator tests")
    max_page_size = max(s.page_size_bytes for s in specs.values())
    size = 3 * max_page_size
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size if zero_stride else 2 * size,
                layers=names,
                layer_stride=0 if zero_stride else size,
                block_stride=max_page_size,
                offset=0,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=names,
                kv_cache_spec=UniformTypeKVCacheSpecs(block_size=2, kv_cache_specs=specs),
            )
        ],
    )
    allocations = []

    def allocate(size, device):
        allocations.append(size)
        return torch.zeros(size, dtype=torch.int8, device=device)

    monkeypatch.setattr(worker_utils, "_allocate_kv_cache_buffer", allocate)
    raw = worker_utils.allocate_kv_cache(prepare_kv_cache_placement(config), torch.device("cpu"), KVCacheLayout.LBNHC)
    assert allocations == [config.kv_cache_tensors[0].size]
    first, second = (raw[name].view(torch.int8) for name in names)
    assert (first.data_ptr() == second.data_ptr()) == zero_stride
    first.fill_(7)
    assert torch.all(second == (7 if zero_stride else 0))
    assert config.kv_cache_tensors[0].layers == names
