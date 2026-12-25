# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize("reuse_enabled", [False, True])
@pytest.mark.parametrize("shared_slot", [False, True])
@pytest.mark.parametrize("cache_kind", ["full", "sfa_c8", "indexer", "indexer_scale", "indexer_mixed"])
def test_real_allocator_aliases_only_planned_slots(monkeypatch, reuse_enabled, shared_slot, cache_kind):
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
        if not (reuse_enabled and shared_slot):
            pytest.skip("Mixed private layers are covered by the per-spec allocator tests")
    max_page_size = max(s.page_size_bytes for s in specs.values())
    size = 3 * max_page_size
    kv_cache_tensors = (
        [
            KVCacheTensor(
                size=size,
                layers=[name],
                layer_stride=size,
                block_stride=max_page_size,
                offset=0,
            )
            for name in names
        ]
        if shared_slot
        else [
            KVCacheTensor(
                size=2 * size,
                layers=names,
                layer_stride=size,
                block_stride=max_page_size,
                offset=0,
            )
        ]
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=names,
                kv_cache_spec=UniformTypeKVCacheSpecs(block_size=2, kv_cache_specs=specs),
            )
        ],
    )
    vllm_config = SimpleNamespace(kv_transfer_config=None)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: cache_kind == "sfa_c8")
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda _: False)
    shares = reuse_enabled and shared_slot
    view_sizes = {name: (config.num_blocks - 1) * max_page_size + spec.page_size_bytes for name, spec in specs.items()}
    reuse_layout = SimpleNamespace(cache_view_sizes=view_sizes) if shares else None
    monkeypatch.setattr(attn_utils, "get_layerwise_reuse_layout", lambda _: reuse_layout)
    layer = SimpleNamespace(get_attn_backend=lambda: SimpleNamespace(is_sparse=lambda: False))
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: dict.fromkeys(names, layer))
    allocations = []

    def allocate(size, alignment, device):
        allocations.append(size)
        return torch.zeros(size, dtype=torch.int8, device=device)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    raw = attn_utils._allocate_kv_cache(config, shared_layers={}, device=torch.device("cpu"))
    assert len(allocations) == (1 if shares else 2)
    if shares:
        assert allocations == [size]
        assert {name: tensor.numel() for name, tensor in raw.items()} == view_sizes
    first = raw[names[0]] if isinstance(raw[names[0]], torch.Tensor) else raw[names[0]][0]
    second = raw[names[1]] if isinstance(raw[names[1]], torch.Tensor) else raw[names[1]][0]
    assert (first.data_ptr() == second.data_ptr()) == shares
    first.fill_(7)
    shared_bytes = min(first.numel(), second.numel()) if shares else 0
    assert torch.all(second[:shared_bytes] == 7)
    assert torch.all(second[shared_bytes:] == 0)
    assert [name for t in config.kv_cache_tensors for name in t.layers] == names
