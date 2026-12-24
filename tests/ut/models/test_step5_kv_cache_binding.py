# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for legacy Step5 cache views and unified allocation through layer binding."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
)
from vllm_ascend.models.step5.sparse_attention import (
    AscendStep5CSATailRing,
    AscendStep5DSABackend,
    AscendStep5SparseSummaryCacheLayer,
)
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

BLOCK = 128
MAIN_PAGE = 98304
SUMMARY_PAGE = 4096
# The CSA tail ring mirrors the main page class (96 KiB, capacity 96 rows).
RING_PAGE = MAIN_PAGE

L0 = "model.layers.0.self_attn"
L1 = "model.layers.1.self_attn"
L2 = "model.layers.2.self_attn"
RING = f"{L0}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


def _specs():
    main = FullAttentionSpec(block_size=BLOCK, num_kv_heads=4, head_size=48, head_size_v=48, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=4,
        head_size=48,
        head_size_v=48,
        dtype=torch.bfloat16,
        sliding_window=4096,
    )
    summary = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.float8_e4m3fn)
    ring = CircularBufferSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=384,
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=1024,
    )
    return {
        L0: main,
        L2: main,
        L1: sliding,
        SUMMARY0: summary,
        SUMMARY2: summary,
        RING: ring,
    }


def _orig_groups(vllm_config, kv_cache_spec):
    full = [name for name, spec in kv_cache_spec.items() if type(spec) is FullAttentionSpec]
    sliding = [name for name, spec in kv_cache_spec.items() if isinstance(spec, SlidingWindowSpec)]
    groups = [KVCacheGroupSpec(full, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in full}))]
    groups.append(KVCacheGroupSpec(sliding, UniformTypeKVCacheSpecs.from_specs({n: kv_cache_spec[n] for n in sliding})))
    return groups


def _vllm_config(num_blocks: int):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=8192,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=num_blocks,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        additional_config={},
        kv_transfer_config=None,
    )


def _plan(num_blocks: int = 3):
    vllm_config = _vllm_config(num_blocks)
    groups = get_step5_kv_cache_groups(vllm_config, _specs(), _orig_groups)
    config = get_step5_kv_cache_config_from_groups(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=num_blocks,
                prefix_cache_retention_interval=None,
            )
        ),
        groups,
        num_blocks=num_blocks,
    )
    return vllm_config, groups, config


@pytest.mark.parametrize("model_type", ["step5", "step5_vl", "step5_mtp"])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_step5_unified_cache_binding(monkeypatch, model_type, layout):
    config = _vllm_config(num_blocks=3)
    config.model_config.hf_text_config.model_type = model_type
    config.model_config.supports_kv_cache_grouping = False
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.cache_config.block_size = BLOCK
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    spec = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=192, head_size_v=192, dtype=torch.bfloat16)
    layers = {
        L0: SimpleNamespace(
            get_attn_backend=lambda: AscendStep5DSABackend,
            get_kv_cache_config=lambda _: FullAttentionManager.layer_config(spec),
            is_draft_layer=False,
        ),
        L1: SimpleNamespace(
            get_attn_backend=lambda: AscendAttentionBackend,
            get_kv_cache_config=lambda _: SlidingWindowManager.layer_config(spec, sliding_window=512),
            is_draft_layer=False,
        ),
    }
    impl = SimpleNamespace()
    AscendStep5SparseSummaryCacheLayer(prefix=SUMMARY0, target_impl=impl, static_forward_context=layers)
    ring = AscendStep5CSATailRing(
        prefix=RING, main_layer_name=L0, num_speculative_tokens=3, static_forward_context=layers
    )
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, attn_utils_v2.get_kv_cache_layer_configs(config))
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    caches = attn_utils_v2.allocate_kv_cache_main(plan, torch.device("cpu"), layout, [BLOCK] * len(groups))
    (packed_summary,) = caches[SUMMARY0]
    bind_kv_cache_to_layers(caches, layers)
    assert layers[SUMMARY0].kv_cache is packed_summary

    k, v = layers[L0].kv_cache
    summary = impl.summary_cache.mean
    assert k.shape == v.shape == (3, BLOCK, 1, 192)
    assert k.stride(0) == v.stride(0) == MAIN_PAGE // k.element_size()
    assert v.data_ptr() == k.data_ptr() + MAIN_PAGE // 2
    assert summary.shape == (3, BLOCK // 8, 256)
    assert summary.dtype == torch.uint8
    assert summary.stride() == (SUMMARY_PAGE, 256, 1)
    assert summary.data_ptr() == k.data_ptr() + 3 * MAIN_PAGE
    assert ring.capacity == ring.rows_per_block == 96
    sliding_k, _ = layers[L1].kv_cache
    assert sliding_k.shape == ((3, BLOCK, 1, 192) if layout is KVCacheLayout.LBNHC else (3, 1, BLOCK, 192))
    assert k.data_ptr() == sliding_k.data_ptr() == ring.rows.data_ptr()
    # Each group owns a different live block ID in the same backing.
    k[0].fill_(1)
    v[0].fill_(2)
    summary[0].fill_(3)
    sliding_k[1].fill_(4)
    ring.rows[2 * ring.rows_per_block :].fill_(5)
    assert torch.all(k[0] == 1) and torch.all(v[0] == 2)
    assert torch.all(summary[0] == 3) and torch.all(sliding_k[1] == 4)
    assert torch.all(caches[RING][2] == 5)


def test_step5_summary_binds_legacy_tensor():
    impl = SimpleNamespace()
    layer = AscendStep5SparseSummaryCacheLayer(prefix=SUMMARY0, target_impl=impl, static_forward_context={})
    packed = torch.empty((3, 1, BLOCK // 8, 256), dtype=torch.uint8)
    layer.bind_kv_cache(packed)
    assert layer.kv_cache is packed
    assert impl.summary_cache.mean.data_ptr() == packed.data_ptr()


def _allocate(config, vllm_config, monkeypatch):
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    backend = SimpleNamespace(full_cls_name=lambda: "step5-cache-test")
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: backend, num_heads=1)
        for group in config.kv_cache_groups
        for name in group.layer_names
    }
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    return attn_utils_v2._allocate_kv_cache(config, {}, torch.device("cpu"))


def _reshape(config, raw, monkeypatch):
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: {})
    backend = SimpleNamespace(
        get_kv_cache_shape=lambda num_blocks, block_size, heads, head_size, *a, **k: (
            2,
            num_blocks,
            block_size,
            heads,
            head_size,
        )
    )
    groups = [
        SimpleNamespace(
            kernel_block_size=None,
            kv_cache_group_id=index,
            kv_cache_spec=group.kv_cache_spec,
            layer_names=group.layer_names,
            backend=backend,
        )
        for index, group in enumerate(config.kv_cache_groups)
    ]
    return attn_utils_v2._reshape_kv_cache_v2(
        groups,
        raw,
        "auto",
        [BLOCK] * len(groups),
        {},
        config,
    )


def test_step5_allocation_uses_one_envelope_sized_backing(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    raw = _allocate(config, vllm_config, monkeypatch)

    # Every planned layer draws its view from the single envelope backing:
    # one distinct storage of num_blocks x envelope bytes.
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in raw.values()}
    assert set(storages.values()) == {config.num_blocks * get_step5_pool_bytes_per_block(groups)}


def test_step5_reshape_builds_typed_aux_views(monkeypatch) -> None:
    vllm_config, groups, config = _plan(num_blocks=3)
    raw = _allocate(config, vllm_config, monkeypatch)
    caches = _reshape(config, raw, monkeypatch)

    # Auxiliary layers get the typed page view: one page per block id.
    for aux, page_bytes, dtype in (
        (RING, RING_PAGE, torch.bfloat16),
        (SUMMARY0, SUMMARY_PAGE, torch.float8_e4m3fn),
        (SUMMARY2, SUMMARY_PAGE, torch.float8_e4m3fn),
    ):
        view = caches[aux]
        assert isinstance(view, torch.Tensor), aux
        assert view.dtype is dtype, aux
        assert view.element_size() * view.numel() == config.num_blocks * page_bytes, aux
        assert view.stride(0) * view.element_size() == page_bytes, aux
        assert view.shape[0] == config.num_blocks, aux

    # Main attention layers keep the Ascend per-layer (k, v) tuple layout
    # over one 96 KiB page per block id.
    for main in (L0, L2, L1):
        entry = caches[main]
        tensors = entry if isinstance(entry, tuple) else (entry,)
        assert all(isinstance(tensor, torch.Tensor) for tensor in tensors), main
        assert all(tensor.dtype is torch.bfloat16 for tensor in tensors), main
        assert sum(tensor.element_size() * tensor.numel() for tensor in tensors) == (config.num_blocks * MAIN_PAGE), (
            main
        )
