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

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.attn_utils import (
    allocate_shared_attention_kv_cache,
    can_share_full_and_sliding_kv_cache,
)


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


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(),
        SimpleNamespace(model_config=SimpleNamespace()),
        SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace())),
    ],
)
def test_partial_model_configs_keep_existing_path(config):
    assert not can_share_full_and_sliding_kv_cache(config, _specs(_cache_config()).values())


@pytest.mark.parametrize("sliding_groups", [4, 5])
@pytest.mark.parametrize("supports_shared", [False, True])
@pytest.mark.parametrize("model_type", ["gemma4_text", "other_full_sliding_model", "step3p5", "step3p7"])
def test_budget_tracks_physical_shared_allocation(monkeypatch, sliding_groups, supports_shared, model_type):
    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    cache = _cache_config(sliding_groups)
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
    shares_pool = supports_shared and model_type in ("step3p5", "step3p7", "gemma4_text")
    expected = available if shares_pool else available // (sliding_groups + 1)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == expected


def test_inkling_cache_budget_and_allocation_follow_both_backends(monkeypatch):
    pytest.importorskip("vllm.models.inkling2.configs")
    attention = import_module("vllm_ascend.models.inkling2.model").AscendInkling2AttentionBackend
    conv = import_module("vllm_ascend.models.inkling2.sconv").AscendInklingSconvBackend
    config = _config()
    config.model_config.hf_text_config.model_type = "inkling2_model"
    config.compilation_config = SimpleNamespace()
    cache = _cache_config(sliding_groups=1)
    full, sliding = cache.kv_cache_groups
    owners = {
        name: SimpleNamespace(get_attn_backend=Mock(return_value=backend))
        for group, backend in ((full, attention), (sliding, conv))
        for name in group.layer_names
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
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
    layout = config.cache_config.get_resolved_kv_cache_layout()
    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, ())
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available
    assert attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups)
    shapes, _ = attention.get_runtime_shapes_and_dtypes(full.kv_cache_spec, cache.num_blocks)
    assert shapes == ((cache.num_blocks, 2, 1, 8),) * 2
    assert conv.uses_upstream_cache_view

    monkeypatch.setattr(conv, "supports_unified_kv_cache", False)
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available // 2
    assert not attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups)


@pytest.mark.parametrize("budget_source", ["profiled", "explicit", "startup_plan"])
@pytest.mark.parametrize(
    "model_type,sliding_groups",
    [("gemma3_text", 5), ("gemma4_text", 5), ("step3p5", 5), ("step3p7", 5), ("gemma3_text", 0)],
)
def test_memory_budget_sources_preserve_physical_capacity(monkeypatch, budget_source, model_type, sliding_groups):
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
    worker.get_kv_cache_spec = lambda: _specs(cache)
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
    worker.model_runner = SimpleNamespace(
        profile_run=Mock(),
        model_memory_usage=1,
        supports_standardized_shared_kv_backing=True,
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
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)

    result = worker.determine_available_memory()

    shares_pool = model_type in ("step3p5", "step3p7", "gemma4_text")
    expected = available if shares_pool else available // (sliding_groups + 1)
    assert result == expected
    assert worker.available_kv_cache_memory_bytes == expected
    worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected)
    worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
    assert memory_profiling.call_count == (budget_source == "profiled")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kernel_block_size", [1, 2])
def test_v2_shares_storage_and_keeps_distinct_blocks_isolated(monkeypatch, dtype, kernel_block_size):
    config = _config()
    cache = _cache_config(dtype=dtype)
    backend = SimpleNamespace(
        get_kv_cache_shape=lambda blocks, block_size, heads, head_size, *_: (2, blocks, block_size, heads, head_size)
    )
    groups = [
        SimpleNamespace(
            kernel_block_size=None,
            kv_cache_group_id=index,
            kv_cache_spec=group.kv_cache_spec,
            layer_names=group.layer_names,
            backend=backend,
        )
        for index, group in enumerate(cache.kv_cache_groups)
    ]
    kernel_sizes = [kernel_block_size] * len(groups)
    allocate = Mock(side_effect=lambda size: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: False)
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", lambda size, *_: allocate(size))
    raw = attn_utils._allocate_kv_cache(cache, {}, torch.device("cpu"))
    reshaped = attn_utils._reshape_kv_cache_v2(
        groups, raw, "auto", kernel_sizes, {"shared_layer": groups[0].layer_names[0]}, cache
    )
    assert reshaped["shared_layer"] is reshaped[groups[0].layer_names[0]]
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size)
    assert len({tensor.untyped_storage().data_ptr() for pair in raw.values() for tensor in pair}) == 1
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
    assert raw[first][0].data_ptr() == raw[alias][0].data_ptr()
    assert raw[first][0].data_ptr() != raw[second][0].data_ptr()


def test_uniform_group_wrappers_share_the_same_pool():
    cache = _cache_config()
    for group in cache.kv_cache_groups:
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=group.kv_cache_spec.block_size,
            kv_cache_specs={name: group.kv_cache_spec for name in group.layer_names},
        )
    allocate = Mock(side_effect=lambda size: torch.zeros(size, dtype=torch.int8))
    raw = allocate_shared_attention_kv_cache(cache, allocate)
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size)
    assert len({tensor.untyped_storage().data_ptr() for pair in raw.values() for tensor in pair}) == 1


def test_group_descriptors_with_multiple_layers():
    cache = _cache_config()
    cache.kv_cache_tensors = [
        replace(descriptor, layers=group.layer_names)
        for descriptor, group in zip(cache.kv_cache_tensors[::2], cache.kv_cache_groups)
    ]
    raw = allocate_shared_attention_kv_cache(cache, lambda size: torch.zeros(size, dtype=torch.int8))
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
        "other_model",
        "custom_cache_dtype",
    ],
)
def test_unsupported_layouts_keep_private_allocation(unsupported):
    config = _config()
    specs = list(_specs(_cache_config()).values())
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
    elif unsupported == "other_model":
        config.model_config.hf_text_config.model_type = "other_full_sliding_model"
    elif unsupported == "custom_cache_dtype":
        config.cache_config.cache_dtype = "mxfp8"
    else:
        specs[0] = replace(specs[0], head_size_v=4)
    assert not can_share_full_and_sliding_kv_cache(config, specs)


@pytest.mark.parametrize("invalid", ["size", "layer_stride", "block_stride", "zero"])
def test_invalid_descriptors_fail_before_allocating(invalid):
    cache = _cache_config()
    descriptor = cache.kv_cache_tensors[0]
    if invalid == "size":
        descriptor.size += 1
    elif invalid in ("layer_stride", "block_stride"):
        setattr(descriptor, invalid, 1)
    else:
        cache.num_blocks = 0
    allocate = Mock()
    with pytest.raises(ValueError, match="Shared attention|Invalid shared attention"):
        allocate_shared_attention_kv_cache(cache, allocate)
    allocate.assert_not_called()


def _gemma4_unified_setup(
    monkeypatch,
    *,
    model_type="gemma4_text",
    layout=None,
    backend_cls=None,
    impl=None,
    cache_dtype="auto",
    kv_transfer_config=None,
    enable_c8_quant=False,
    shared_layer_name=None,
):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl

    resolved_layout = KVCacheLayout.LBNHC if layout is None else layout
    backend = AscendAttentionBackend if backend_cls is None else backend_cls
    cache = _cache_config(head_size=512)
    owners = {}
    for name, spec in _specs(cache).items():
        layer_impl = impl
        if layer_impl is None:
            layer_impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
            layer_impl.sliding_window = spec.sliding_window
        owners[name] = SimpleNamespace(
            get_attn_backend=lambda b=backend: b,
            impl=layer_impl,
            num_heads=4,
            kv_sharing_target_layer_name=None,
        )
    shared_layers = {}
    if shared_layer_name is not None:
        target = cache.kv_cache_groups[0].layer_names[0]
        owners[shared_layer_name] = SimpleNamespace(
            get_attn_backend=owners[target].get_attn_backend,
            impl=owners[target].impl,
            num_heads=4,
            kv_sharing_target_layer_name=target,
        )
        shared_layers[shared_layer_name] = target

    config = SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type),
            use_mla=False,
            runner_type="generate",
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: resolved_layout,
            cache_dtype=cache_dtype,
            kv_cache_layout=resolved_layout.name,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        compilation_config=SimpleNamespace(static_forward_context=owners),
        quant_config=SimpleNamespace(enable_c8_quant=enable_c8_quant) if enable_c8_quant else None,
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: shared_layers)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: False)
    return config, cache, owners, shared_layers, resolved_layout


@pytest.mark.parametrize("model_type", ["gemma4_text", "gemma4", "gemma4_mtp"])
@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
def test_gemma4_unified_allocation_shares_pool_across_layouts_and_kv_sharing(monkeypatch, model_type, layout_name):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layout = getattr(KVCacheLayout, layout_name)
    config, cache, _, _, _ = _gemma4_unified_setup(
        monkeypatch,
        model_type=model_type,
        layout=layout,
        shared_layer_name="model.layers.99.self_attn.attn",
    )
    monkeypatch.setattr(attn_utils, "requires_contiguous_pa_kv_cache", lambda *_: False)
    allocate = Mock(side_effect=lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)

    kernel_sizes = [2] * len(cache.kv_cache_groups)
    caches = attn_utils.allocate_kv_cache_main(cache, torch.device("cpu"), layout, kernel_sizes)

    allocate.assert_called_once_with(
        cache.kv_cache_tensors[0].size, attn_utils.KV_CACHE_BUFFER_ALIGNMENT, torch.device("cpu")
    )
    if hasattr(caches, "memory"):
        assert len(caches.memory.base_tensors) == 1
    target_name = cache.kv_cache_groups[0].layer_names[0]
    assert caches["model.layers.99.self_attn.attn"] is caches[target_name]
    assert len({t.untyped_storage().data_ptr() for pair in caches.values() for t in pair}) == 1

    # Verify shapes (including ratio=2 kernel-block split on sliding groups) and block isolation.
    specs = _specs(cache)
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            spec = specs[name]
            ratio = spec.block_size // 2
            expected_shape = (
                (cache.num_blocks * ratio, spec.num_kv_heads, 2, spec.head_size)
                if layout is KVCacheLayout.LBHNC
                else (cache.num_blocks * ratio, 2, spec.num_kv_heads, spec.head_size)
            )
            k_cache, v_cache = caches[name]
            assert k_cache.shape == v_cache.shape == expected_shape
            assert not k_cache.is_contiguous() and not v_cache.is_contiguous()
            blk = group_id * ratio
            k_cache[blk : blk + ratio].fill_(10 * group_id + slot + 1)
            v_cache[blk : blk + ratio].fill_(-10 * group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        for slot, name in enumerate(group.layer_names):
            ratio = specs[name].block_size // 2
            blk = group_id * ratio
            k_cache, v_cache = caches[name]
            assert torch.all(k_cache[blk : blk + ratio] == 10 * group_id + slot + 1)
            assert torch.all(v_cache[blk : blk + ratio] == -10 * group_id - slot - 1)
            assert torch.count_nonzero(k_cache[-ratio:]) == 0
            assert torch.count_nonzero(v_cache[-ratio:]) == 0


@pytest.mark.parametrize(
    "device_type,spec_decode,unified",
    [(AscendDeviceType.A3, False, False), (AscendDeviceType.A3, True, True), (AscendDeviceType.A5, False, True)],
)
def test_gemma4_pa_routing_preserves_shared_pool_and_budget(monkeypatch, device_type, spec_decode, unified):
    config, cache, _, _, layout = _gemma4_unified_setup(monkeypatch)
    config.speculative_config = SimpleNamespace() if spec_decode else None
    monkeypatch.setattr(attention_utils, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    allocate = Mock(side_effect=lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)

    assert attn_utils.can_use_unified_kv_cache(config, cache.kv_cache_groups, layout=layout) is unified
    caches = attn_utils.allocate_kv_cache_main(cache, torch.device("cpu"), layout, [2] * len(cache.kv_cache_groups))
    allocate.assert_called_once()
    for k_cache, v_cache in caches.values():
        assert k_cache.is_contiguous() is not unified
        assert v_cache.is_contiguous() is not unified

    # Both unified allocation and the contiguous PA fallback share a single pool.
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False
    )
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)
    available = 60 * cache.kv_cache_tensors[0].size
    assert worker._scale_kv_cache_memory_for_multi_group(available) == available


def test_gemma4_guards_leave_other_allowlisted_models_unchanged(monkeypatch):
    config, cache, owners, _, layout = _gemma4_unified_setup(monkeypatch, model_type="qwen3_5_text")
    _, _, groups = attn_utils._resolve_cache_attention_groups(config, cache, [2] * len(cache.kv_cache_groups))

    monkeypatch.setattr(attn_utils, "requires_contiguous_pa_kv_cache", lambda *_: True)
    assert attn_utils._can_use_unified_kv_cache(config, cache, layout, groups, attn_layers=owners)


@pytest.mark.parametrize("case", ["unoverridden_subclass", "c8_impl", "static_c8_config", "blhnc", "store_on_host"])
def test_unified_kv_cache_guards_reject_unsupported_gqa_paths(monkeypatch, case):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendC8AttentionBackendImpl

    class _Backend310Like(AscendAttentionBackend):
        pass

    backend_cls = _Backend310Like if case == "unoverridden_subclass" else AscendAttentionBackend
    impl = AscendC8AttentionBackendImpl.__new__(AscendC8AttentionBackendImpl) if case == "c8_impl" else None
    layout = KVCacheLayout.BLHNC if case == "blhnc" else KVCacheLayout.LBNHC
    config, cache, owners, _, resolved_layout = _gemma4_unified_setup(
        monkeypatch,
        layout=layout,
        backend_cls=backend_cls,
        impl=impl,
        cache_dtype="int8" if case == "static_c8_config" else "auto",
        enable_c8_quant=(case == "static_c8_config"),
    )
    if case == "store_on_host":
        monkeypatch.setattr(FullAttentionSpec, "store_on_host", True, raising=False)
    monkeypatch.setattr(attn_utils, "requires_contiguous_pa_kv_cache", lambda *_: False)
    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2] * len(cache.kv_cache_groups))

    assert not attn_utils.can_use_unified_kv_cache(config, cache.kv_cache_groups, layout=resolved_layout)
    assert not attn_utils._can_use_unified_kv_cache(config, cache, resolved_layout, attn_groups, attn_layers=owners)


@pytest.mark.parametrize(
    "model_type,supports_shared,full_budget",
    [("gemma4_text", False, False), ("gemma4_text", True, True), ("qwen3_5_text", True, False)],
)
def test_unified_budget_for_hnd_and_kv_transfer(monkeypatch, model_type, supports_shared, full_budget):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    config, cache, _, _, _ = _gemma4_unified_setup(
        monkeypatch,
        model_type=model_type,
        layout=KVCacheLayout.LBHNC,
        kv_transfer_config=SimpleNamespace(is_kv_producer=True),
    )
    monkeypatch.setattr(attn_utils, "requires_contiguous_pa_kv_cache", lambda *_: False)
    # Legacy contiguous sharing rejects KV transfer, so only unified allocation can keep the full budget.
    assert not can_share_full_and_sliding_kv_cache(config, _specs(cache).values())

    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=supports_shared, use_sparse=False, use_compress=False
    )
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)
    available = 60 * cache.kv_cache_tensors[0].size
    expected = available if full_budget else available // 6
    assert worker._scale_kv_cache_memory_for_multi_group(available) == expected
