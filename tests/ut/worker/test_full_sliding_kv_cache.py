# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayout, KVCacheTensor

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


def test_partial_model_configs_and_block_outermost_scale_budget(monkeypatch):
    cache = _cache_config()
    for config in (
        SimpleNamespace(
            attention_config=AttentionConfig(),
            model_config=SimpleNamespace(),
            cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_block_compact=True)),
            kv_transfer_config=None,
        ),
        SimpleNamespace(
            attention_config=AttentionConfig(),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
            cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_block_compact=True)),
            kv_transfer_config=None,
        ),
        SimpleNamespace(
            attention_config=AttentionConfig(),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="gemma4_text")),
            cache_config=SimpleNamespace(
                get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_block_compact=True, is_block_outermost=True)
            ),
            kv_transfer_config=None,
        ),
    ):
        worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
        worker.vllm_config = config
        worker.model_config = config.model_config
        worker.get_kv_cache_spec = lambda: _specs(cache)
        worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(_specs(cache))
        worker.model_runner = SimpleNamespace(
            supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False
        )
        monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: cache.kv_cache_groups)
        available = 60 * cache.kv_cache_tensors[0].size
        assert worker._scale_kv_cache_memory_for_multi_group(available) == available // 6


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
    monkeypatch.setattr(worker_module.envs, "VLLM_RANDOMIZE_DP_DUMMY_INPUTS", False)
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kernel_block_size", [1, 2])
@pytest.mark.parametrize("pa_enabled", [False, True])
def test_v2_shares_storage_and_keeps_distinct_blocks_isolated(monkeypatch, dtype, kernel_block_size, pa_enabled):
    config = _config()
    cache = _cache_config(dtype=dtype)
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend)
        for group in cache.kv_cache_groups
        for name in group.layer_names
    }
    shared_name = "shared_layer"
    layers[shared_name] = SimpleNamespace(
        get_attn_backend=lambda: AscendAttentionBackend,
        kv_sharing_target_layer_name=cache.kv_cache_groups[0].layer_names[0],
    )
    kernel_sizes = [kernel_block_size] * len(cache.kv_cache_groups)
    allocate = Mock(side_effect=lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    monkeypatch.setattr("vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm_ascend.attention.attention_v1.using_paged_attention", lambda *_: pa_enabled)
    reshaped = attn_utils.allocate_kv_cache_main(cache, torch.device("cpu"), KVCacheLayout.LBNHC, kernel_sizes)
    assert reshaped[shared_name] is reshaped[cache.kv_cache_groups[0].layer_names[0]]
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size, attn_utils.KV_CACHE_BUFFER_ALIGNMENT, torch.device("cpu"))
    assert len({tensor.untyped_storage().data_ptr() for pair in reshaped.values() for tensor in pair}) == 1
    specs = _specs(cache)
    # Each group owns a distinct block ID in the common pool. All six groups
    # can write both K and V without modifying another group's live block.
    for group_id, group in enumerate(cache.kv_cache_groups):
        ratio = specs[group.layer_names[0]].block_size // kernel_block_size
        start = group_id * ratio
        end = (group_id + 1) * ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = reshaped[name]
            assert k_cache.is_contiguous() is pa_enabled
            assert v_cache.is_contiguous() is pa_enabled
            k_cache[start:end].fill_(10 * group_id + slot + 1)
            v_cache[start:end].fill_(-10 * group_id - slot - 1)
    for group_id, group in enumerate(cache.kv_cache_groups):
        ratio = specs[group.layer_names[0]].block_size // kernel_block_size
        start = group_id * ratio
        end = (group_id + 1) * ratio
        for slot, name in enumerate(group.layer_names):
            k_cache, v_cache = reshaped[name]
            assert torch.all(k_cache[start:end] == 10 * group_id + slot + 1)
            assert torch.all(v_cache[start:end] == -10 * group_id - slot - 1)
            assert torch.count_nonzero(k_cache[-ratio:]) == 0
            assert torch.count_nonzero(v_cache[-ratio:]) == 0
    first, second = cache.kv_cache_groups[0].layer_names
    alias = cache.kv_cache_groups[1].layer_names[0]
    assert reshaped[first][0].data_ptr() == reshaped[alias][0].data_ptr()
    assert reshaped[first][0].data_ptr() != reshaped[second][0].data_ptr()


def test_single_group_pa_uses_contiguous_kv_views(monkeypatch):
    config = _config()
    cache = _cache_config(sliding_groups=0)
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend) for name in cache.kv_cache_groups[0].layer_names}
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr("vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm_ascend.attention.attention_v1.using_paged_attention", lambda *_: True)
    caches = attn_utils.allocate_kv_cache_main(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [cache.kv_cache_groups[0].kv_cache_spec.block_size],
    )
    k_cache, v_cache = caches[cache.kv_cache_groups[0].layer_names[0]]
    assert k_cache.is_contiguous() and v_cache.is_contiguous()


def _make_attn_groups(cache):
    return [
        attn_utils.AttentionGroup(
            backend=AscendAttentionBackend,
            layer_names=group.layer_names,
            kv_cache_spec=group.kv_cache_spec,
            kv_cache_group_id=index,
        )
        for index, group in enumerate(cache.kv_cache_groups)
    ]


def test_uniform_group_wrappers_share_the_same_pool(monkeypatch):
    cache = _cache_config()
    for group in cache.kv_cache_groups:
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=group.kv_cache_spec.block_size,
            kv_cache_specs={name: group.kv_cache_spec for name in group.layer_names},
        )
    allocate = Mock(side_effect=lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    caches = attn_utils.unified_allocate_kv_cache(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [1] * len(cache.kv_cache_groups),
        attn_groups=_make_attn_groups(cache),
        shared_layers={},
    )
    allocate.assert_called_once_with(cache.kv_cache_tensors[0].size, attn_utils.KV_CACHE_BUFFER_ALIGNMENT, torch.device("cpu"))
    assert len({tensor.untyped_storage().data_ptr() for pair in caches.values() for tensor in pair}) == 1


def test_group_descriptors_with_multiple_layers(monkeypatch):
    cache = _cache_config()
    cache.kv_cache_tensors = [
        replace(descriptor, layers=group.layer_names)
        for descriptor, group in zip(cache.kv_cache_tensors[::2], cache.kv_cache_groups)
    ]
    monkeypatch.setattr(
        attn_utils,
        "_allocate_int8_cache_tensor",
        lambda size, *_: torch.zeros(size, dtype=torch.int8),
    )
    caches = attn_utils.unified_allocate_kv_cache(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [1] * len(cache.kv_cache_groups),
        attn_groups=_make_attn_groups(cache),
        shared_layers={},
    )
    first, second = cache.kv_cache_groups[0].layer_names
    assert caches[second][0].data_ptr() - caches[first][0].data_ptr() == cache.kv_cache_tensors[0].layer_stride
    assert caches[first][0].data_ptr() == caches[cache.kv_cache_groups[-1].layer_names[0]][0].data_ptr()


def test_gemma4_routes_to_unified_with_transfer_cp_fp8_and_non_contiguous_fallback(monkeypatch):
    config = _config()
    config.kv_transfer_config = object()
    config.parallel_config.decode_context_parallel_size = 2
    config.cache_config.cache_dtype = "fp8"
    cache = _cache_config(dtype=torch.float8_e4m3fn)
    # Asymmetric K/V forces block-local non-contiguous fallback instead of [all K | all V].
    cache.kv_cache_groups[0].kv_cache_spec = replace(cache.kv_cache_groups[0].kv_cache_spec, head_size_v=4)
    groups = _make_attn_groups(cache)
    assert attn_utils._should_use_unified_kv_cache(config, cache, groups, [1] * len(groups), KVCacheLayout.LBNHC)
    monkeypatch.setattr(
        attn_utils,
        "_allocate_int8_cache_tensor",
        lambda size, *_: torch.zeros(size, dtype=torch.int8),
    )
    caches = attn_utils.unified_allocate_kv_cache(
        cache,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [g.kv_cache_spec.block_size for g in groups],
        attn_groups=groups,
        shared_layers={},
    )
    first_k, first_v = caches[cache.kv_cache_groups[0].layer_names[0]]
    assert not first_k.is_contiguous() and not first_v.is_contiguous()


@pytest.mark.parametrize("invalid", ["size", "offset", "block_stride", "zero"])
def test_invalid_descriptors_fail_before_allocating(monkeypatch, invalid):
    cache = _cache_config()
    groups = _make_attn_groups(cache)
    descriptor = cache.kv_cache_tensors[0]
    if invalid == "size":
        descriptor.size += 1
    elif invalid == "offset":
        descriptor.offset = descriptor.size
    elif invalid == "block_stride":
        descriptor.block_stride = 1
    else:
        cache.num_blocks = 0
    allocate = Mock(side_effect=lambda size, *_: torch.zeros(size, dtype=torch.int8))
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    with pytest.raises(ValueError, match="Unified KV cache|exceeds its backing allocation"):
        attn_utils.unified_allocate_kv_cache(
            cache,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [1] * len(groups),
            attn_groups=groups,
            shared_layers={},
        )
    if invalid in ("size", "zero"):
        allocate.assert_not_called()
