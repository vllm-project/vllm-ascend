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
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, KVQuantMode
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.kv_cache_utils import allocate_cache, cache_groups
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2 import kv_cache as cache_storage
from vllm_ascend.worker.v2.kv_cache import can_share_full_and_sliding_kv_cache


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


def _cache_config(sliding_groups=5, dtype=torch.bfloat16):
    # Different head dimensions and block sizes, but equal physical pages.
    full = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=dtype)
    sliding = SlidingWindowSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=dtype, sliding_window=8)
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


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(),
        SimpleNamespace(model_config=SimpleNamespace()),
        SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace())),
    ],
)
def test_partial_model_configs_keep_existing_path(config):
    assert not can_share_full_and_sliding_kv_cache(
        config, ((spec, AscendAttentionBackend) for spec in _specs(_cache_config()).values())
    )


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
    config.compilation_config = SimpleNamespace()
    owners = dict.fromkeys(_specs(cache), SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend))
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: owners)
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.get_kv_cache_spec = lambda: _specs(cache)
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=supports_shared, use_sparse=False, use_compress=False
    )
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)
    # Divisible by both five and six; the unsupported runner must retain scaling.
    available = 60 * cache.kv_cache_tensors[0].size
    expected = available if supports_shared else available // (sliding_groups + 1)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == expected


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
    owners = {
        name: SimpleNamespace(get_attn_backend=Mock(return_value=backend))
        for group, backend in ((full, attention), (sliding, conv))
        for name in group.layer_names
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.get_kv_cache_spec = lambda: _specs(cache)
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False
    )
    available = cache.kv_cache_tensors[0].size
    layout = KVCacheLayout.LBNHC
    attn_groups = cache_groups(cache, owners)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available
    assert cache_storage._can_use_unified_kv_cache(config, cache, layout, attn_groups)
    shapes, _ = attention.get_runtime_shapes_and_dtypes(full.kv_cache_spec, cache.num_blocks)
    assert shapes == ((cache.num_blocks, 2, 1, 8),) * 2
    conv_shapes, conv_dtypes = conv.get_runtime_shapes_and_dtypes(conv_spec, cache.num_blocks, layout)
    assert conv_shapes == ((cache.num_blocks, 1, 4, 4),)
    assert conv_dtypes == (torch.bfloat16,)

    monkeypatch.setattr(conv, "supports_unified_kv_cache", False)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available // 2
    assert not cache_storage._can_use_unified_kv_cache(config, cache, layout, attn_groups)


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
    config.compilation_config = SimpleNamespace()
    owners = dict.fromkeys(_specs(cache), SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend))
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: owners)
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

    expected = available
    assert result == expected
    assert worker.available_kv_cache_memory_bytes == expected
    worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected)
    worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
    assert memory_profiling.call_count == (budget_source == "profiled")

    per_group_bytes = sum(spec.page_size_bytes for spec in _specs(cache).values()) // (sliding_groups + 1)
    builder = AscendKVCacheConfigBuilder()
    pool_bytes = builder._get_pool_bytes_per_block(config, _native_groups(cache))
    shares_pool = sliding_groups == 0 or model_type in ("step3p5", "step3p7", "gemma4_text")
    assert pool_bytes == (None if shares_pool else per_group_bytes * (sliding_groups + 1))


def _allocate_shared(monkeypatch, cache, allocate, kernel_block_size=2):
    config = _config()
    config.model_config.hf_text_config.model_type = "unregistered_dense_model"
    backend = AscendAttentionBackend
    owners = {
        name: SimpleNamespace(get_attn_backend=lambda: backend) for g in cache.kv_cache_groups for name in g.layer_names
    }
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr("vllm.v1.worker.utils._allocate_kv_cache_buffer", lambda size, *_: allocate(size))
    monkeypatch.setattr(
        cache_storage, "allocate_split_kv_cache", Mock(side_effect=AssertionError("expected Core allocation"))
    )
    return allocate_cache(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [kernel_block_size] * len(cache.kv_cache_groups),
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
        name: tuple(
            tensor.view(cache.num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
            for tensor in reshaped[name]
        )
        for name, spec in specs.items()
    }
    # Each group owns a distinct block ID in the common pool. All six groups
    # can write both K and V without modifying another group's live block.
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = views[name]
            assert k_cache.is_contiguous() and v_cache.is_contiguous()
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
    for group in cache.kv_cache_groups:
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=group.kv_cache_spec.block_size,
            kv_cache_specs={name: group.kv_cache_spec for name in group.layer_names},
        )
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


@pytest.mark.parametrize(
    "unsupported",
    [
        "empty",
        "full_only",
        "transfer",
        "dcp",
        "pcp",
        "layout",
        "padding",
        "quantized",
        "unequal_kv",
        "unsupported_backend",
        "unequal_pages",
        "custom_cache_dtype",
    ],
)
def test_unsupported_layouts_keep_private_allocation(unsupported):
    config = _config()
    specs = list(_specs(_cache_config()).values())
    backend = AscendAttentionBackend
    if unsupported == "empty":
        specs = []
    elif unsupported == "full_only":
        specs = specs[:2]
    elif unsupported == "transfer":
        config.kv_transfer_config = object()
    elif unsupported in ("dcp", "pcp"):
        field = "decode_context_parallel_size" if unsupported == "dcp" else "prefill_context_parallel_size"
        setattr(config.parallel_config, field, 2)
    elif unsupported == "layout":
        config.cache_config.get_resolved_kv_cache_layout().is_layer_compact = False
    elif unsupported == "padding":
        specs = [replace(spec, page_size_padded=spec.page_size_bytes * 2) for spec in specs]
    elif unsupported == "quantized":
        specs = [replace(spec, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR) for spec in specs]
    elif unsupported == "unsupported_backend":
        assert not can_share_full_and_sliding_kv_cache(
            config, [(spec, backend) for spec in specs[:-1]] + [(specs[-1], object)]
        )
        return
    elif unsupported == "unequal_pages":
        specs[0] = replace(specs[0], block_size=specs[0].block_size * 2)
    elif unsupported == "custom_cache_dtype":
        config.cache_config.cache_dtype = "mxfp8"
    else:
        specs[0] = replace(specs[0], head_size_v=4)
    assert not can_share_full_and_sliding_kv_cache(config, ((spec, backend) for spec in specs))


@pytest.mark.parametrize("invalid", ["size", "layer_stride", "block_stride", "zero"])
def test_invalid_descriptors_fail_before_allocating(monkeypatch, invalid):
    cache = _cache_config()
    descriptor = cache.kv_cache_tensors[0]
    if invalid == "size":
        descriptor.size += 1
    elif invalid in ("layer_stride", "block_stride"):
        setattr(descriptor, invalid, 1)
    else:
        cache.num_blocks = 0
    allocate = Mock()
    with pytest.raises(ValueError, match="Unified KV cache|Invalid shared attention"):
        _allocate_shared(monkeypatch, cache, allocate)
    allocate.assert_not_called()
