# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize("reuse_enabled", [False, True])
@pytest.mark.parametrize("zero_stride", [False, True])
def test_real_allocator_aliases_only_planned_slots(monkeypatch, reuse_enabled, zero_stride):
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16)
    names = ["model.layers.0.attn", "model.layers.1.attn"]
    specs = dict.fromkeys(names, spec)
    page_size = spec.page_size_bytes
    size = 3 * page_size
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size if zero_stride else 2 * size,
                layers=names,
                layer_stride=0 if zero_stride else size,
                block_stride=page_size,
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
    vllm_config = SimpleNamespace(kv_transfer_config=None)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    shares = reuse_enabled and zero_stride
    view_sizes = dict.fromkeys(names, size)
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
    assert config.kv_cache_tensors[0].layers == names
