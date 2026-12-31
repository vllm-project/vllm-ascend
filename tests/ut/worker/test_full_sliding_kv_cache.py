# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests import kv_cache_utils as cache_storage
from tests.kv_cache_utils import allocate_cache, cache_groups
from tests.ut.cache_fixtures import make_cache_group
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.kv_cache_binding import KVCacheViewMixin
from vllm_ascend.worker import worker as worker_module


def _config():
    layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
    return SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="gemma4_text"), use_mla=False),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout, cache_dtype="auto"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        kv_transfer_config=None,
    )


def _cache_config(sliding_groups=5, dtype=torch.bfloat16, *, head_size=8):
    # Different head dimensions and block sizes, but equal physical pages.
    full = AttentionSpec(block_size=2, num_kv_heads=1, head_size=head_size, dtype=dtype)
    sliding = AttentionSpec(block_size=4, num_kv_heads=1, head_size=head_size // 2, dtype=dtype)
    assert full.page_size_bytes == sliding.page_size_bytes
    num_blocks = 8
    layer_size = num_blocks * full.page_size_bytes
    groups = []
    descriptors = []
    for group_index, spec in enumerate([full, *[sliding] * sliding_groups]):
        names = [f"model.layers.{2 * group_index + index}.self_attn.attn" for index in range(2)]
        layer = (
            SlidingWindowManager.layer_config(spec, sliding_window=8)
            if group_index
            else FullAttentionManager.layer_config(spec)
        )
        groups.append(KVCacheGroup.from_layers(dict.fromkeys(names, layer)))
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
    return {name: spec for group in cache_config.kv_cache_groups for name, spec in group.kv_cache_specs.items()}


@pytest.mark.parametrize("sliding_groups", [4, 5])
@pytest.mark.parametrize("is_310p", [True, False])
@pytest.mark.parametrize("model_type", ["gemma4_text", "muse_glimmer_text", "step3p5", "step3p7"])
def test_budget_tracks_physical_shared_allocation(monkeypatch, sliding_groups, is_310p, model_type):
    from vllm_ascend.core import kv_cache_accounting
    from vllm_ascend.core import kv_cache_config_builder as builder_module
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups)
    profile = get_hardware_profile(AscendDeviceType._310P if is_310p else AscendDeviceType.A3)
    monkeypatch.setattr(kv_cache_accounting, "get_current_hardware_profile", lambda: profile)
    builder = builder_module.AscendKVCacheConfigBuilder()
    groups = cache.kv_cache_groups
    total = sum(spec.page_size_bytes for spec in _specs(cache).values())
    # MRv2 uses one Core backing. The 310P runner allocates these groups separately.
    assert builder._get_pool_bytes_per_block(config, groups) == (total if is_310p else None)


@pytest.mark.parametrize("budget_source", ["profiled", "explicit", "startup_plan"])
@pytest.mark.parametrize(
    "model_type,sliding_groups",
    [("gemma3_text", 5), ("gemma4_text", 5), ("step3p5", 5), ("step3p7", 5), ("gemma3_text", 0)],
)
def test_memory_budget_sources_preserve_physical_capacity(monkeypatch, budget_source, model_type, sliding_groups):
    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups)
    config.compilation_config = SimpleNamespace()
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
    worker.get_kv_cache_spec = lambda: _specs(cache)
    worker.get_kv_cache_layer_configs = lambda: {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in cache.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
    }
    worker.model_runner = SimpleNamespace(
        profile_run=Mock(),
        model_memory_usage=1,
        use_sparse=False,
        use_compress=False,
    )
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

    expected = available
    assert result == expected
    assert worker.available_kv_cache_memory_bytes == expected
    worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected)
    worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
    assert memory_profiling.call_count == (budget_source == "profiled")


def _allocate_shared(monkeypatch, cache, allocate, kernel_block_size=2, model_type="unregistered_dense_model"):
    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    backend = AscendAttentionBackend
    owners = {
        name: SimpleNamespace(get_attn_backend=lambda: backend) for g in cache.kv_cache_groups for name in g.layer_names
    }
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr("vllm.v1.worker.utils._allocate_kv_cache_buffer", lambda size, *_: allocate(size))
    return allocate_cache(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [kernel_block_size or group.block_size for group in cache.kv_cache_groups],
        attn_groups=cache_groups(cache, owners),
        shared_layers={"shared_layer": cache.kv_cache_groups[0].layer_names[0]},
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kernel_block_size", [1, 2])
def test_v2_shares_storage_and_keeps_distinct_blocks_isolated(monkeypatch, dtype, kernel_block_size):
    cache = _cache_config(dtype=dtype)
    allocate = Mock(side_effect=lambda size: torch.zeros(size, dtype=torch.int8))
    reshaped = _allocate_shared(monkeypatch, cache, allocate, kernel_block_size)
    assert reshaped["shared_layer"] is reshaped[cache.kv_cache_groups[0].layer_names[0]]
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size)
    assert len({tensor.untyped_storage().data_ptr() for pair in reshaped.values() for tensor in pair}) == 1
    specs = _specs(cache)
    views = {
        name: tuple(tensor.unflatten(0, (cache.num_blocks, -1)) for tensor in reshaped[name])
        for name, spec in specs.items()
    }
    # Each group owns a distinct block ID in the common pool. All six groups
    # can write both K and V without modifying another group's live block.
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = views[name]
            assert k_cache.stride(0) == v_cache.stride(0) == 2 * k_cache[0].numel()
            k_cache[group_id].fill_(10 * group_id + slot + 1)
            v_cache[group_id].fill_(-10 * group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = views[name]
            assert torch.all(k_cache[group_id] == 10 * group_id + slot + 1)
            assert torch.all(v_cache[group_id] == -10 * group_id - slot - 1)
            assert torch.count_nonzero(k_cache[-1]) == 0
            assert torch.count_nonzero(v_cache[-1]) == 0
    first, second = cache.kv_cache_groups[0].layer_names
    alias = cache.kv_cache_groups[1].layer_names[0]
    assert reshaped[first][0].data_ptr() == reshaped[alias][0].data_ptr()
    assert reshaped[first][0].data_ptr() != reshaped[second][0].data_ptr()


def test_uniform_group_wrappers_share_the_same_pool(monkeypatch):
    cache = _cache_config()
    cache.kv_cache_groups = [
        make_cache_group(group.layer_names, group.kv_cache_specs) for group in cache.kv_cache_groups
    ]
    allocate = Mock(side_effect=lambda size: torch.zeros(size, dtype=torch.int8))
    raw = _allocate_shared(monkeypatch, cache, allocate)
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size)
    assert len({tensor.untyped_storage().data_ptr() for pair in raw.values() for tensor in pair}) == 1


def test_group_descriptors_with_multiple_layers(monkeypatch):
    cache = _cache_config()
    cache.kv_cache_tensors = [
        replace(descriptor, layers=group.layer_names)
        for descriptor, group in zip(cache.kv_cache_tensors[::2], cache.kv_cache_groups)
    ]
    raw = _allocate_shared(monkeypatch, cache, lambda size: torch.zeros(size, dtype=torch.int8))
    first, second = cache.kv_cache_groups[0].layer_names
    assert raw[second][0].data_ptr() - raw[first][0].data_ptr() == cache.kv_cache_tensors[0].layer_stride
    assert raw[first][0].data_ptr() == raw[cache.kv_cache_groups[-1].layer_names[0]][0].data_ptr()


def test_core_rejects_inconsistent_pool_sizes_before_allocating(monkeypatch):
    cache = _cache_config()
    cache.kv_cache_tensors[0].size += 1
    allocate = Mock()
    with pytest.raises(AssertionError, match="share one backing allocation"):
        _allocate_shared(monkeypatch, cache, allocate)
    allocate.assert_not_called()


@pytest.mark.parametrize("model_type", ["step3p5", "step3p7"])
def test_step3p5_and_step3p7_unified_full_and_sliding_cache(monkeypatch, model_type):
    cache = _cache_config(sliding_groups=3)
    allocate = Mock(side_effect=lambda size: torch.zeros(size, dtype=torch.int8))
    caches = _allocate_shared(monkeypatch, cache, allocate, kernel_block_size=None, model_type=model_type)
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size)
    # Full and sliding layers overlay the same slots, but own distinct live block IDs.
    for group_id, group in enumerate(cache.kv_cache_groups):
        spec = group.kv_cache_specs[group.layer_names[0]]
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
    class _FakeFA3Backend(KVCacheViewMixin):
        customize_spec = staticmethod(AscendAttentionBackend.customize_spec)
        resolve_kv_cache_spec = staticmethod(AscendAttentionBackend.resolve_kv_cache_spec)
        get_dense_kv_cache_layout = staticmethod(AscendAttentionBackend.get_dense_kv_cache_layout)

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
    full_names = set(cache.kv_cache_groups[0].layer_names)
    full_layer_name = cache.kv_cache_groups[0].layer_names[0]
    sliding_layer_name = cache.kv_cache_groups[1].layer_names[0]

    owners = {
        name: SimpleNamespace(
            get_attn_backend=lambda b=(full_backend if name in full_names else AscendAttentionBackend): b,
            num_heads=4,
            kv_sharing_target_layer_name=None,
        )
        for name in _specs(cache)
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

    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: owners)

    caches = allocate_cache(
        cache,
        torch.device("cpu"),
        layout,
        [2] * len(cache.kv_cache_groups),
        shared_layers=shared_layers,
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
    full_page_bytes = _specs(cache)[full_layer_name].page_size_bytes
    sliding_page_bytes = _specs(cache)[sliding_layer_name].page_size_bytes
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
        ratio = group.block_size // 2
        start = group_id * ratio
        end = start + ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = caches[name]
            k_cache[start:end].fill_(10 * group_id + slot + 1)
            v_cache[start:end].fill_(-10 * group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        ratio = group.block_size // 2
        start = group_id * ratio
        end = start + ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = caches[name]
            assert torch.all(k_cache[start:end] == 10 * group_id + slot + 1)
            assert torch.all(v_cache[start:end] == -10 * group_id - slot - 1)
            assert torch.count_nonzero(k_cache[-ratio:]) == 0
            assert torch.count_nonzero(v_cache[-ratio:]) == 0
