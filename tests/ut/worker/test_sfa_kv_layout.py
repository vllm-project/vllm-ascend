# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normal SFA uses Core's layer/block placements for main and indexer KV."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import KVCacheGroupSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.worker.v2 import attn_utils


def setup_cache(monkeypatch, layout, packed, quant_indexer):
    main = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656 if packed else 576,
        dtype=torch.int8 if packed else torch.bfloat16,
        cache_sparse_sfa_c8=packed,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8 if quant_indexer else torch.bfloat16,
        scale_dim=int(quant_indexer),
        scale_dtype=torch.float16,
        cache_sparse_li_c8=quant_indexer,
    )
    groups = [
        KVCacheGroupSpec(["main.0", "main.1"], main),
        KVCacheGroupSpec(["indexer.0", "indexer.1"], indexer),
    ]
    runtime = NS(
        additional_config={},
        kv_transfer_config=None,
        attention_config=NS(hisparse_config=None),
        model_config=NS(hf_config=NS()),
        parallel_config=NS(tensor_parallel_size=1, cp_kv_cache_interleave_size=1),
        cache_config=NS(
            cache_dtype="auto",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: True)
    monkeypatch.setattr(attn_utils, "_get_attention_kv_cache_dims", lambda *_: (512, 64))
    allocations = []

    def allocate(size, alignment, device):
        tensor = torch.full((size,), 37, dtype=torch.int8, device=device)
        allocations.append(tensor)
        return tensor

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    budget = 3 * kv_cache_planning._get_kv_cache_bytes_per_block(groups, layout)
    config = kv_cache_planning.get_kv_cache_config_from_groups(runtime, groups, budget)
    return runtime, config, main, indexer, allocations


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize("packed", [False, True], ids=["bf16-main", "c8-main"])
@pytest.mark.parametrize("quant_indexer", [False, True], ids=["bf16-indexer", "c8-indexer"])
def test_main_and_indexer_follow_upstream_block_outermost_descriptors(monkeypatch, layout, packed, quant_indexer):
    _, config, main, indexer, allocations = setup_cache(monkeypatch, layout, packed, quant_indexer)
    raw = attn_utils._allocate_kv_cache(config, {}, torch.device("cpu"))
    assert len(allocations) == 1
    backing = allocations[0]
    assert backing.numel() == config.kv_cache_tensors[0].size
    for tensor in config.kv_cache_tensors:
        for layer, name in enumerate(tensor.layers):
            assert raw[name].data_ptr() == backing.data_ptr() + tensor.offset + layer * tensor.layer_stride
            assert raw[name].stride(0) == tensor.block_stride
            page_bytes = main.page_size_bytes if name.startswith("main") else indexer.page_size_bytes
            assert raw[name].shape == (config.num_blocks, page_bytes)
    backend = NS(get_kv_cache_shape=lambda b, n, h, c, *args: (b, n, h, c))
    groups = [
        NS(
            kernel_block_size=None,
            kv_cache_group_id=i,
            kv_cache_spec=g.kv_cache_spec,
            layer_names=g.layer_names,
            backend=backend,
        )
        for i, g in enumerate(config.kv_cache_groups)
    ]
    caches = attn_utils._reshape_kv_cache_v2(groups, raw, "int8" if packed else "auto", [128, 128], {}, config)
    # Different groups deliberately overlay their pages, as Core specifies.
    # Exercise each group's layer and block isolation independently.
    for name in ("main.1", "indexer.1"):
        backing.fill_(37)
        before = backing.clone()
        parts = caches[name]
        expected = before.clone()
        for component, part in enumerate(parts):
            payload = part[1].view(torch.uint8)
            payload.fill_(70 + component)
            for token in range(payload.shape[0]):
                row = payload[token]
                assert row.is_contiguous()
                start = row.data_ptr() - backing.data_ptr()
                expected[start : start + row.numel()].fill_(70 + component)
            assert part.stride(0) * part.element_size() == raw[name].stride(0)
        torch.testing.assert_close(backing, expected, rtol=0, atol=0)
        if name.startswith("indexer") and quant_indexer:
            assert parts[1].data_ptr() == parts[0].data_ptr() + parts[0][0].nbytes
        if name.startswith("main") and not packed:
            assert parts[0].stride(1) == parts[1].stride(1) == 576
            assert parts[1].data_ptr() - parts[0].data_ptr() == 512 * parts[0].element_size()
    for group in config.kv_cache_groups:
        first, second = (caches[name][0] for name in group.layer_names)
        assert second.data_ptr() - first.data_ptr() == group.kv_cache_spec.page_size_bytes


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
def test_layer_outermost_keeps_existing_sfa_allocation(monkeypatch, layout):
    runtime, config, main, indexer, allocations = setup_cache(monkeypatch, KVCacheLayout.BLHNC, True, True)
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    specs = {
        name: main if name.startswith("main") else indexer for name in ("main.0", "main.1", "indexer.0", "indexer.1")
    }
    assert attn_utils._allocate_block_outermost_sfa_cache(config, specs, torch.device("cpu")) is None
    assert not allocations


def test_block_outermost_rejects_split_interleaved_kernel_pages(monkeypatch):
    _, config, main, _, _ = setup_cache(monkeypatch, KVCacheLayout.BLHNC, True, True)
    raw = attn_utils._allocate_kv_cache(config, {}, torch.device("cpu"))
    spec = replace(main, block_size=256)
    with pytest.raises(ValueError, match="cannot split interleaved manager pages"):
        attn_utils._reshape_block_outermost_sfa_cache(raw["main.0"], spec, 128, "main.0")


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize("packed", [False, True], ids=["bf16-main", "c8-main"])
def test_layerwise_reuse_keeps_aliases_and_row_packed_main(monkeypatch, layout, packed):
    _, config, main, indexer, _ = setup_cache(monkeypatch, layout, packed, True)
    monkeypatch.setattr(attn_utils, "get_layerwise_reuse_layout", lambda _: NS())
    shared_main = torch.full((config.num_blocks * main.page_size_bytes,), 37, dtype=torch.int8)
    raw = {"main.0": shared_main, "main.1": shared_main}
    for name in ("indexer.0", "indexer.1"):
        raw[name] = torch.full((config.num_blocks * indexer.page_size_bytes,), 37, dtype=torch.int8)
    backend = NS(get_kv_cache_shape=lambda b, n, h, c, *args: (b, n, h, c))
    groups = [
        NS(
            kernel_block_size=None,
            kv_cache_group_id=i,
            kv_cache_spec=g.kv_cache_spec,
            layer_names=g.layer_names,
            backend=backend,
        )
        for i, g in enumerate(config.kv_cache_groups)
    ]
    caches = attn_utils._reshape_kv_cache_v2(groups, raw, "int8" if packed else "auto", [128, 128], {}, config)
    first, second = caches["main.0"], caches["main.1"]
    assert first[0].data_ptr() == second[0].data_ptr() == shared_main.data_ptr()
    assert first[0].stride(0) * first[0].element_size() == main.page_size_bytes
    if not packed:
        assert first[0].stride(1) == first[1].stride(1) == 576
        assert first[1].data_ptr() - first[0].data_ptr() == 512 * first[0].element_size()
