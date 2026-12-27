# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""End-to-end CPU tests for the Step5 KV cache materialization path:

plan (step5 cache_config) -> allocate (attn_utils._allocate_kv_cache) ->
reshape (attn_utils._reshape_kv_cache_v2) -> bind (patch_bind_kv_cache).
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

import vllm_ascend.worker.v2.attn_utils as attn_utils_v2
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.step5 import cache_config, sparse_attention
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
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


def _plan(num_blocks: int = 3, *, summary_spec=None):
    vllm_config = SimpleNamespace(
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
    specs = _specs()
    if summary_spec is not None:
        specs[SUMMARY0] = specs[SUMMARY2] = summary_spec
    groups = get_step5_kv_cache_groups(vllm_config, specs, _orig_groups)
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


@pytest.mark.parametrize("device_type, row_bytes", [(AscendDeviceType.A3, 288), (AscendDeviceType.A5, 256)])
def test_step5_summary_worker_config_to_binding(monkeypatch, device_type, row_bytes) -> None:
    profile = get_hardware_profile(device_type)
    monkeypatch.setattr(sparse_attention, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: profile)
    target = SimpleNamespace()
    context: dict[str, sparse_attention.AscendStep5SparseSummaryCacheLayer] = {}
    layer = sparse_attention.AscendStep5SparseSummaryCacheLayer(
        prefix=SUMMARY0, target_impl=target, static_forward_context=context
    )
    # Collect the real layer config through the worker. A legacy spec-only
    # override would leave the inherited 256-byte FP8 row on A3.
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: context)
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=BLOCK, cache_dtype="auto"))
    collected = attn_utils_v2.get_kv_cache_layer_configs(config)[SUMMARY0]
    assert collected.manager_cls is FullAttentionManager
    assert collected.spec.page_size_bytes == (BLOCK // 8) * row_bytes
    vllm_config, _, plan = _plan(summary_spec=collected.spec)
    raw = _allocate(plan, vllm_config, monkeypatch)
    pages = _reshape(plan, raw, monkeypatch)[SUMMARY0]
    assert pages.shape == (plan.num_blocks, 1, BLOCK // 8, row_bytes)
    assert pages.stride(0) == collected.spec.page_size_bytes
    bind_kv_cache_to_layers({SUMMARY0: pages}, context)
    assert layer.kv_cache is pages
    assert target.summary_layer_name == SUMMARY0
    summary = target.summary_cache
    assert summary.mean.data_ptr() == pages.data_ptr()
    if device_type == AscendDeviceType.A3:
        assert summary.mean.dtype == torch.int8
        assert summary.scale.dtype == torch.float16
        assert summary.scale.data_ptr() == pages.data_ptr() + 256
    else:
        assert summary.mean.dtype == torch.uint8
        assert not hasattr(summary, "scale")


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
