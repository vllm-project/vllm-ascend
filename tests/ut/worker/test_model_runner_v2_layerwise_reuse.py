# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import utils as worker_utils

from vllm_ascend.attention.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec


@pytest.mark.parametrize("shared_slot", [False, True])
@pytest.mark.parametrize("cache_kind", ["full", "sfa_c8", "indexer", "indexer_scale", "indexer_mixed"])
def test_real_allocator_aliases_only_planned_slots(monkeypatch, shared_slot, cache_kind):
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
        if not (shared_slot):
            pytest.skip("Mixed private layers are covered by the per-spec allocator tests")
    max_page_size = max(s.page_size_bytes for s in specs.values())
    size = 3 * max_page_size
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size if shared_slot else 2 * size,
                layers=[name],
                layer_stride=size,
                block_stride=max_page_size,
                offset=0 if shared_slot else index * size,
            )
            for index, name in enumerate(names)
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
    raw = worker_utils.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.LBNHC)
    assert allocations == [config.kv_cache_tensors[0].size]
    first, second = (raw[name].view(torch.int8) for name in names)
    assert (first.data_ptr() == second.data_ptr()) == shared_slot
    first.fill_(7)
    assert torch.all(second == (7 if shared_slot else 0))
    assert [t.layers[0] for t in config.kv_cache_tensors] == names
