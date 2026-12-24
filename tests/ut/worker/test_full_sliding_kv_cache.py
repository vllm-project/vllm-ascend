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

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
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
        before_profile=SimpleNamespace(torch_peak=0),
        after_profile=SimpleNamespace(free_memory=available),
    )

    def apply_startup_plan(target):
        if budget_source == "startup_plan":
            target.cache_config.kv_cache_memory_bytes = available

    memory_profiling = Mock(side_effect=lambda *args, **kwargs: nullcontext(profile))
    monkeypatch.setattr(worker_module, "maybe_apply_startup_plan", apply_startup_plan)
    monkeypatch.setattr(worker_module, "memory_profiling", memory_profiling)
    monkeypatch.setattr(worker_module, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr("vllm.envs.VLLM_RANDOMIZE_DP_DUMMY_INPUTS", False)
    monkeypatch.setattr(worker_module.torch.npu, "memory_stats", lambda _: {"allocated_bytes.all.peak": 1})
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)

    result = worker.determine_available_memory()

    shares_pool = model_type in ("step3p5", "step3p7", "gemma4_text")
    expected = available if shares_pool else available // (sliding_groups + 1)
    assert result == expected
    assert worker.available_kv_cache_memory_bytes == expected
    worker._apply_kv_offload_decode_memory_constraints.assert_called_once_with(expected)
    worker.model_runner.profile_run.assert_called_once_with(randomize_inputs=False)
    assert memory_profiling.call_count == (budget_source == "profiled")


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
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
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
