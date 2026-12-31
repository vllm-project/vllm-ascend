# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2 import attn_utils


def _config():
    layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
    return SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="gemma4"),
            hf_text_config=SimpleNamespace(model_type="gemma4_text"),
            use_mla=False,
        ),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout, cache_dtype="auto"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        kv_transfer_config=None,
    )


def _cache_config(sliding_groups=5, dtype=torch.bfloat16, *, head_size=8):
    # Different head dimensions and block sizes, but equal physical pages.
    full = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=head_size, dtype=dtype)
    sliding = SlidingWindowSpec(block_size=4, num_kv_heads=1, head_size=head_size // 2, dtype=dtype, sliding_window=8)
    assert full.page_size_bytes == sliding.page_size_bytes
    num_blocks = 8
    layer_size = num_blocks * full.page_size_bytes
    groups = []
    descriptors = []
    for group_index, spec in enumerate([full, *[sliding] * sliding_groups]):
        names = [f"model.layers.{2 * group_index + index}.self_attn.attn" for index in range(2)]
        groups.append(KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec))
        # Split the descriptor to exercise a nonzero offset as well as aliasing.
        for index, name in enumerate(names):
            descriptors.append(
                KVCacheTensor(
                    size=2 * layer_size,
                    layers=[name],
                    offset=index * layer_size,
                    layer_stride=layer_size,
                    block_stride=spec.page_size_bytes,
                )
            )
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=descriptors, kv_cache_groups=groups)


def _specs(cache_config):
    return {name: group.kv_cache_spec for group in cache_config.kv_cache_groups for name in group.layer_names}


def _native_groups(cache_config):
    return [
        KVCacheGroup.from_layers(make_layer_cache_configs(dict.fromkeys(group.layer_names, group.kv_cache_spec)))
        for group in cache_config.kv_cache_groups
    ]


@pytest.mark.parametrize("sliding_groups", [4, 5])
@pytest.mark.parametrize("is_310p", [True, False])
@pytest.mark.parametrize("model_type", ["gemma4_text", "muse_glimmer_text", "step3p5", "step3p7"])
def test_budget_tracks_physical_shared_allocation(monkeypatch, sliding_groups, is_310p, model_type):
    from vllm_ascend.core import kv_cache_config_builder as builder_module
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups)
    profile = get_hardware_profile(AscendDeviceType._310P if is_310p else AscendDeviceType.A3)
    monkeypatch.setattr(builder_module, "get_current_hardware_profile", lambda: profile)
    builder = builder_module.AscendKVCacheConfigBuilder()
    groups = _native_groups(cache)
    per_group_bytes = sum(spec.page_size_bytes for spec in _specs(cache).values()) // (sliding_groups + 1)
    expected = None if not is_310p else per_group_bytes * (sliding_groups + 1)
    assert builder._get_pool_bytes_per_block(config, groups) == expected


def test_inkling_cache_budget_and_allocation_follow_both_backends(monkeypatch):
    pytest.importorskip("vllm.models.inkling2.configs")
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    attention = import_module("vllm_ascend.models.inkling2.model").AscendInkling2AttentionBackend
    sconv_mod = import_module("vllm_ascend.models.inkling2.sconv")
    conv = sconv_mod.AscendInklingSconvBackend
    config = _config()
    config.model_config.hf_text_config.model_type = "inkling2_model"
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    config.compilation_config = SimpleNamespace()
    cache = _cache_config(sliding_groups=1)
    full, sliding = cache.kv_cache_groups
    # Mirror InklingConvState: single packed head_size (head_size_v=0) padded to the attention page.
    conv_spec = replace(sliding.kv_cache_spec, head_size_v=0, page_size_padded=full.kv_cache_spec.page_size_bytes)
    sliding.kv_cache_spec = conv_spec
    owners = {name: SimpleNamespace(get_attn_backend=Mock(return_value=attention)) for name in full.layer_names}
    for name in sliding.layer_names:
        state = sconv_mod.AscendInklingConvState.__new__(sconv_mod.AscendInklingConvState)
        torch.nn.Module.__init__(state)
        state.block_size = conv_spec.block_size
        state.kv_cache = torch.tensor([])
        owners[name] = state
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    layout = config.cache_config.get_resolved_kv_cache_layout()
    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, ())
    assert AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(config, _native_groups(cache)) is None
    assert attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups)
    shapes, _ = attention.get_runtime_shapes_and_dtypes(full.kv_cache_spec, cache.num_blocks)
    assert shapes == ((cache.num_blocks, 2, 1, 8),) * 2
    conv_shapes, conv_dtypes = conv.get_runtime_shapes_and_dtypes(conv_spec, cache.num_blocks, layout)
    assert conv_shapes == ((cache.num_blocks, 1, 4, 4),)
    assert conv_dtypes == (torch.bfloat16,)

    caches = attn_utils.allocate_kv_cache_main(
        cache, torch.device("cpu"), layout, [full.kv_cache_spec.block_size, conv_spec.block_size]
    )
    bind_kv_cache_to_layers(caches, owners)
    first_conv, second_conv = (owners[name] for name in sliding.layer_names)
    layer_size = cache.num_blocks * conv_spec.page_size_bytes
    assert first_conv.kv_cache.shape == (cache.num_blocks, 1, 4, 4)
    assert first_conv.kv_cache.dtype == torch.bfloat16
    assert first_conv.cache_block_size == 4
    assert first_conv.kv_cache.stride(0) * first_conv.kv_cache.element_size() == conv_spec.page_size_padded
    assert first_conv.kv_cache.data_ptr() == caches[full.layer_names[0]][0].data_ptr()
    assert second_conv.kv_cache.data_ptr() - first_conv.kv_cache.data_ptr() == layer_size
    first_conv.kv_cache[1].fill_(7)
    assert torch.all(first_conv.kv_cache[1] == 7)
    assert torch.count_nonzero(first_conv.kv_cache[0]) == 0
    assert torch.count_nonzero(second_conv.kv_cache) == 0

    monkeypatch.delattr(conv, "get_runtime_shapes_and_dtypes")
    assert not attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups)


@pytest.mark.parametrize("budget_source", ["profiled", "explicit", "startup_plan"])
@pytest.mark.parametrize(
    "model_type,sliding_groups",
    [("muse_glimmer_text", 5), ("gemma4_text", 5), ("step3p5", 5), ("step3p7", 5), ("muse_glimmer_text", 0)],
)
def test_memory_budget_sources_preserve_physical_capacity(monkeypatch, budget_source, model_type, sliding_groups):
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups)
    # Use the same physical headroom for all three sources, divisible by six.
    available = 60 * cache.kv_cache_tensors[0].size
    config.cache_config.kv_cache_memory_bytes = available if budget_source == "explicit" else None
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.cache_config = config.cache_config
    worker.device = torch.device("cpu")
    worker.init_snapshot = SimpleNamespace(free_memory=2 * available)
    worker.requested_memory = available + 3
    worker.model_runner = SimpleNamespace(profile_run=Mock(), model_memory_usage=1)
    worker._kvpp_cache_allocation_plan = None
    worker._apply_kv_offload_decode_memory_constraints = Mock(side_effect=lambda size: size)
    profile = SimpleNamespace(
        non_torch_increase=1,
        torch_peak_increase=1,
        weights_memory=1,
        total_consumed=2,
        non_kv_cache_memory=3,
        before_profile=SimpleNamespace(torch_peak=1),
        after_profile=SimpleNamespace(free_memory=2 * available - 2, torch_allocated=1),
    )

    def apply_startup_plan(target):
        if budget_source == "startup_plan":
            target.cache_config.kv_cache_memory_bytes = available

    memory_profiling = Mock(side_effect=lambda *args, **kwargs: nullcontext(profile))
    monkeypatch.setattr(worker_module, "maybe_apply_startup_plan", apply_startup_plan)
    monkeypatch.setattr(worker_module, "memory_profiling", memory_profiling)
    monkeypatch.setattr(worker_module, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr("vllm.envs.VLLM_RANDOMIZE_DP_DUMMY_INPUTS", False)
    monkeypatch.setattr(worker_module.torch.npu, "memory_stats", lambda _: {"allocated_bytes.all.peak": 2})

    result = worker.determine_available_memory()

    assert result == available
    assert worker.available_kv_cache_memory_bytes == available
    worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(available)
    worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
    assert memory_profiling.call_count == (budget_source == "profiled")

    builder = AscendKVCacheConfigBuilder()
    assert builder._get_pool_bytes_per_block(config, _native_groups(cache)) is None


@pytest.mark.parametrize("model_type", ["step3p5", "step3p7"])
def test_step3p5_and_step3p7_unified_full_and_sliding_cache(monkeypatch, model_type):
    config = _config()
    config.additional_config = {}
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups=3)
    layer = SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: dict.fromkeys(_specs(cache), layer))
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))

    kernel_sizes = [group.kv_cache_spec.block_size for group in cache.kv_cache_groups]
    caches = attn_utils.allocate_kv_cache_main(cache, torch.device("cpu"), KVCacheLayout.LBNHC, kernel_sizes)

    # Full and sliding layers overlay the same slots, but own distinct live block IDs.
    for group_id, group in enumerate(cache.kv_cache_groups):
        spec = group.kv_cache_spec
        for slot, name in enumerate(group.layer_names):
            k, v = caches[name]
            assert k.shape == v.shape == (cache.num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
            assert k.data_ptr() == caches[cache.kv_cache_groups[0].layer_names[slot]][0].data_ptr()
            k[group_id].fill_(group_id + slot + 1)
            v[group_id].fill_(-group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            k, v = caches[name]
            assert torch.all(k[group_id] == group_id + slot + 1)
            assert torch.all(v[group_id] == -group_id - slot - 1)


def _make_fake_fa3_backend():
    class _FakeFA3Backend:
        @classmethod
        def get_runtime_shapes_and_dtypes(cls, spec, num_blocks, layout=None, kernel_block_size=None):
            return AscendAttentionBackend.get_runtime_shapes_and_dtypes(
                spec,
                num_blocks,
                layout=layout,
                kernel_block_size=kernel_block_size,
            )

        @classmethod
        def get_name(cls):
            return "ASCEND_FA3"

        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec=None):
            return AscendAttentionBackend.get_supported_kernel_block_sizes(kv_cache_spec)

        @classmethod
        def get_supported_kernel_block_sizes_for_layers(cls, kv_cache_spec=None, layer_names=None):
            return AscendAttentionBackend.get_supported_kernel_block_sizes_for_layers(kv_cache_spec, layer_names)

        @classmethod
        def full_cls_name(cls):
            return ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")

    return _FakeFA3Backend


@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_text", "gemma4_mtp", "gemma4_unified", "gemma4_unified_text"])
@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("full_backend_kind", ["fa3", "fia"])
def test_gemma4_uses_unified_kv_cache_and_keeps_blocks_isolated(
    monkeypatch, model_type, layout_name, full_backend_kind
):
    layout = getattr(KVCacheLayout, layout_name)
    full_backend = _make_fake_fa3_backend() if full_backend_kind == "fa3" else AscendAttentionBackend
    cache = _cache_config(head_size=512)
    full_layer_name = cache.kv_cache_groups[0].layer_names[0]
    sliding_layer_name = cache.kv_cache_groups[1].layer_names[0]

    owners = {
        name: SimpleNamespace(
            get_attn_backend=lambda b=(full_backend if spec.sliding_window is None else AscendAttentionBackend): b,
            num_heads=4,
            kv_sharing_target_layer_name=None,
        )
        for name, spec in _specs(cache).items()
    }
    owners["g0.shared"] = SimpleNamespace(
        get_attn_backend=lambda b=full_backend: b,
        num_heads=4,
        kv_sharing_target_layer_name=full_layer_name,
    )
    shared_layers = {"g0.shared": full_layer_name}

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    config.compilation_config = SimpleNamespace(static_forward_context=owners, cudagraph_mode=None)

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: shared_layers)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))

    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2] * len(cache.kv_cache_groups))
    assert attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups)

    caches = attn_utils.allocate_kv_cache_main(
        cache,
        torch.device("cpu"),
        layout,
        [2] * len(cache.kv_cache_groups),
    )
    assert caches["g0.shared"] is caches[full_layer_name]
    full_k, full_v = caches[full_layer_name]
    sliding_k, sliding_v = caches[sliding_layer_name]
    assert full_k.untyped_storage().data_ptr() == sliding_k.untyped_storage().data_ptr()
    if layout_name == "LBNHC":
        assert full_k.shape == (8, 2, 1, 512)
        assert sliding_k.shape == (16, 2, 1, 256)
    else:
        assert full_k.shape == (8, 1, 2, 512)
        assert sliding_k.shape == (16, 1, 2, 256)

    # Verify concrete block strides and K/V byte offsets within each physical page.
    elem_bytes = full_k.element_size()
    full_page_bytes = cache.kv_cache_groups[0].kv_cache_spec.page_size_bytes
    sliding_page_bytes = cache.kv_cache_groups[1].kv_cache_spec.page_size_bytes
    assert full_k.stride(0) * elem_bytes == full_page_bytes
    assert full_v.stride(0) * elem_bytes == full_page_bytes
    assert (full_v.storage_offset() - full_k.storage_offset()) * elem_bytes == full_page_bytes // 2
    assert sliding_k.stride(0) * elem_bytes == sliding_page_bytes // 2
    assert sliding_v.stride(0) * elem_bytes == sliding_page_bytes // 2
    assert (sliding_v.storage_offset() - sliding_k.storage_offset()) * elem_bytes == sliding_page_bytes // 4

    # Groups overlay slot 0 while distinct layers in the same group advance by layer_stride.
    first, second = cache.kv_cache_groups[0].layer_names
    assert caches[first][0].data_ptr() == caches[sliding_layer_name][0].data_ptr()
    assert caches[second][0].data_ptr() - caches[first][0].data_ptr() == cache.kv_cache_tensors[0].layer_stride

    # Each group owns a distinct manager block ID in the shared pool. Writing live
    # blocks across all six groups must not clobber any other group's K or V data.
    for k_cache, v_cache in caches.values():
        k_cache.zero_()
        v_cache.zero_()
    for group_id, group in enumerate(cache.kv_cache_groups):
        ratio = group.kv_cache_spec.block_size // 2
        start = group_id * ratio
        end = start + ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = caches[name]
            k_cache[start:end].fill_(10 * group_id + slot + 1)
            v_cache[start:end].fill_(-10 * group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        ratio = group.kv_cache_spec.block_size // 2
        start = group_id * ratio
        end = start + ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = caches[name]
            assert torch.all(k_cache[start:end] == 10 * group_id + slot + 1)
            assert torch.all(v_cache[start:end] == -10 * group_id - slot - 1)
            assert torch.count_nonzero(k_cache[-ratio:]) == 0
            assert torch.count_nonzero(v_cache[-ratio:]) == 0


def test_gemma4_unified_kv_cache_rejects_blhnc_layout(monkeypatch):
    cache = _cache_config(head_size=512)
    owners = {
        name: SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend, num_heads=4) for name in _specs(cache)
    }
    config = _config()
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: {})

    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2] * len(cache.kv_cache_groups))
    assert not attn_utils._can_use_unified_kv_cache(config, cache, KVCacheLayout.BLHNC, attn_groups)


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize("model_type", ["gemma4_text", "step3p5", "other_dense_hybrid"])
def test_shared_dense_multi_group_budget_uses_per_layer_sum_for_block_outer_layout(monkeypatch, layout, model_type):
    from vllm_ascend.core import kv_cache_config_builder as builder_module
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    monkeypatch.setattr(
        builder_module,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    builder = builder_module.AscendKVCacheConfigBuilder()
    cache = _cache_config(head_size=512)
    groups = _native_groups(cache)
    expected_sum = sum(spec.page_size_bytes for spec in _specs(cache).values())

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    # Block-outer layouts bypass unified allocation and fall back to per-layer allocation,
    # so budget per-layer totals instead of rejecting other models or under-budgeting.
    assert builder._get_pool_bytes_per_block(config, groups) == expected_sum

    # Native upstream AttentionSpec groups (including unequal page sizes when max_model_len <= sliding_window)
    # must also trigger per-layer budgeting under block-outer layouts.
    full_native = AttentionSpec(block_size=128, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
    sliding_native = AttentionSpec(block_size=128, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    native_attn_groups = [
        replace(groups[0], kv_cache_specs=dict.fromkeys(groups[0].layer_names, full_native)),
        replace(groups[1], kv_cache_specs=dict.fromkeys(groups[1].layer_names, sliding_native)),
    ]
    expected_native_sum = len(groups[0].layer_names) * full_native.page_size_bytes + (
        len(groups[1].layer_names) * sliding_native.page_size_bytes
    )
    assert builder._get_pool_bytes_per_block(config, native_attn_groups) == expected_native_sum

    # Compact LBNHC shares the pool by default, but PA forces per-layer sums.
    from vllm.config.compilation import CUDAGraphMode

    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    config.model_config.hf_text_config.model_type = "muse_glimmer_text"
    assert builder._get_pool_bytes_per_block(config, groups) is None
    config.additional_config = {"pa_shape_list": [32]}
    config.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    assert builder._get_pool_bytes_per_block(config, groups) == expected_sum
    config.additional_config = {}
    config.compilation_config = None
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout

    # A PP stage with only one nonempty group does not trigger the multi-group fallback.
    config.model_config.hf_text_config.model_type = model_type
    single_nonempty_groups = [groups[0], replace(groups[1], kv_cache_specs={})]
    assert builder._get_pool_bytes_per_block(config, single_nonempty_groups) is None

    # Mixed host+device offload bypasses unified allocation even under compact LBNHC,
    # so device groups must also use per-layer budgeting (and tolerate hf_text_config=None).
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _HostOffloadSpec:
        page_size_bytes: int
        store_on_host: bool = True

    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    config.model_config.hf_text_config = None
    host_spec = _HostOffloadSpec(page_size_bytes=full_native.page_size_bytes)
    host_group = replace(groups[0], kv_cache_specs={"host.0": host_spec}, host_resident=True)
    assert builder._get_pool_bytes_per_block(config, [*groups, host_group]) == expected_sum
