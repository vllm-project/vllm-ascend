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
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheTensor, KVQuantMode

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
    shares_pool = not is_310p and model_type in ("step3p5", "step3p7", "gemma4_text")
    expected = None if shares_pool else per_group_bytes * (sliding_groups + 1)
    assert builder._get_pool_bytes_per_block(config, groups) == expected
    if not is_310p and model_type == "gemma4_text":
        config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnector")
        assert builder._get_pool_bytes_per_block(config, groups) == per_group_bytes * (sliding_groups + 1)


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

    per_group_bytes = sum(spec.page_size_bytes for spec in _specs(cache).values()) // (sliding_groups + 1)
    builder = AscendKVCacheConfigBuilder()
    pool_bytes = builder._get_pool_bytes_per_block(config, _native_groups(cache))
    shares_pool = sliding_groups == 0 or model_type in ("step3p5", "step3p7", "gemma4_text")
    assert pool_bytes == (None if shares_pool else per_group_bytes * (sliding_groups + 1))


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


def _make_fake_fa3_backend():
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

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
        def full_cls_name(cls):
            return ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")

        @classmethod
        def get_supported_kernel_block_sizes_for_layers(cls, kv_cache_spec, layer_names):
            del layer_names
            return [kv_cache_spec.block_size]

    return _FakeFA3Backend


def _gemma4_unified_setup(
    monkeypatch,
    *,
    model_type="gemma4_text",
    layout=None,
    full_backend_cls=None,
    sliding_backend_cls=None,
    full_impl=None,
    sliding_impl=None,
    cache_dtype="auto",
    kv_transfer_config=None,
    enable_c8_quant=False,
    shared_layer_name=None,
):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl

    resolved_layout = KVCacheLayout.LBNHC if layout is None else layout
    full_backend = AscendAttentionBackend if full_backend_cls is None else full_backend_cls
    sliding_backend = AscendAttentionBackend if sliding_backend_cls is None else sliding_backend_cls
    cache = _cache_config(head_size=512)
    owners = {}
    for name, spec in _specs(cache).items():
        is_full = spec.sliding_window is None
        backend = full_backend if is_full else sliding_backend
        layer_impl = full_impl if is_full else sliding_impl
        if layer_impl is None:
            layer_impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
            layer_impl.sliding_window = spec.sliding_window
        owners[name] = SimpleNamespace(
            get_attn_backend=lambda b=backend: b,
            impl=layer_impl,
            num_heads=4,
            kv_sharing_target_layer_name=None,
        )
    full_layer_name = cache.kv_cache_groups[0].layer_names[0]
    shared_layers = {}
    if shared_layer_name is not None:
        owners[shared_layer_name] = SimpleNamespace(
            get_attn_backend=lambda b=full_backend: b,
            impl=owners[full_layer_name].impl,
            num_heads=4,
            kv_sharing_target_layer_name=full_layer_name,
        )
        shared_layers[shared_layer_name] = full_layer_name

    config = _config()
    config.model_config.hf_text_config.model_type = model_type
    config.model_config.runner_type = "generate"
    config.cache_config.cache_dtype = cache_dtype
    config.cache_config.get_resolved_kv_cache_layout = lambda: resolved_layout
    config.kv_transfer_config = kv_transfer_config
    config.speculative_config = None
    config.quant_config = SimpleNamespace(enable_c8_quant=enable_c8_quant) if enable_c8_quant else None
    config.compilation_config = SimpleNamespace(static_forward_context=owners, cudagraph_mode=None)

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: owners)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: shared_layers)
    return config, cache, resolved_layout, owners


@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_text", "gemma4_mtp"])
@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
def test_gemma4_a3_fa3_full_and_fia_sliding_uses_unified_kv_cache(monkeypatch, model_type, layout_name):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layout = getattr(KVCacheLayout, layout_name)
    fa3_backend = _make_fake_fa3_backend()
    fa3_impl = SimpleNamespace(sliding_window=None)
    monkeypatch.setattr(
        attention_utils,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    config, cache, resolved_layout, _ = _gemma4_unified_setup(
        monkeypatch,
        model_type=model_type,
        layout=layout,
        full_backend_cls=fa3_backend,
        full_impl=fa3_impl,
        shared_layer_name="g0.shared",
    )
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))

    attn_layers, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2, 2, 2, 2, 2, 2])
    assert attn_utils._can_use_unified_kv_cache(config, cache, resolved_layout, attn_groups, attn_layers=attn_layers)
    caches = attn_utils.allocate_kv_cache_main(
        cache,
        torch.device("cpu"),
        resolved_layout,
        [2, 2, 2, 2, 2, 2],
    )
    full_layer_name = cache.kv_cache_groups[0].layer_names[0]
    sliding_layer_name = cache.kv_cache_groups[1].layer_names[0]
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
    # Verify K/V write isolation inside the shared block-strided pool.
    full_k.zero_()
    full_v.zero_()
    full_k[0].fill_(3.0)
    full_v[0].fill_(7.0)
    assert torch.all(full_k[0] == 3.0)
    assert torch.all(full_v[0] == 7.0)


@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
def test_gemma4_a5_homogeneous_fia_uses_unified_kv_cache(monkeypatch, layout_name):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layout = getattr(KVCacheLayout, layout_name)
    monkeypatch.setattr(
        attention_utils,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A5),
    )
    config, cache, resolved_layout, _ = _gemma4_unified_setup(monkeypatch, layout=layout)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))

    attn_layers, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2, 2, 2, 2, 2, 2])
    assert attn_utils._can_use_unified_kv_cache(config, cache, resolved_layout, attn_groups, attn_layers=attn_layers)
    caches = attn_utils.allocate_kv_cache_main(
        cache,
        torch.device("cpu"),
        resolved_layout,
        [2, 2, 2, 2, 2, 2],
    )
    full_layer_name = cache.kv_cache_groups[0].layer_names[0]
    sliding_layer_name = cache.kv_cache_groups[1].layer_names[0]
    assert (
        caches[full_layer_name][0].untyped_storage().data_ptr()
        == caches[sliding_layer_name][0].untyped_storage().data_ptr()
    )


def test_gemma4_a3_pa_fallback_stays_off_unified_kv_cache(monkeypatch):
    monkeypatch.setattr(
        attention_utils,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    config, cache, resolved_layout, _ = _gemma4_unified_setup(monkeypatch)
    attn_layers, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2, 2, 2, 2, 2, 2])
    assert not attn_utils._can_use_unified_kv_cache(
        config, cache, resolved_layout, attn_groups, attn_layers=attn_layers
    )


@pytest.mark.parametrize("guard_case", ["310p_subclass", "c8_impl", "c8_config", "blhnc"])
def test_gemma4_unified_kv_cache_guards(monkeypatch, guard_case):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendC8AttentionBackendImpl

    monkeypatch.setattr(
        attention_utils,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A5),
    )
    kwargs = {}
    if guard_case == "310p_subclass":

        class _Unoverridden310PBackend(AscendAttentionBackend):
            pass

        kwargs["full_backend_cls"] = _Unoverridden310PBackend
    elif guard_case == "c8_impl":
        c8_impl = AscendC8AttentionBackendImpl.__new__(AscendC8AttentionBackendImpl)
        c8_impl.sliding_window = None
        kwargs["full_impl"] = c8_impl
    elif guard_case == "c8_config":
        kwargs["enable_c8_quant"] = True
        kwargs["cache_dtype"] = "int8"
    elif guard_case == "blhnc":
        kwargs["layout"] = KVCacheLayout.BLHNC

    config, cache, resolved_layout, _ = _gemma4_unified_setup(monkeypatch, **kwargs)
    attn_layers, _, attn_groups = attn_utils._resolve_cache_attention_groups(config, cache, [2, 2, 2, 2, 2, 2])
    assert not attn_utils._can_use_unified_kv_cache(
        config, cache, resolved_layout, attn_groups, attn_layers=attn_layers
    )


def test_gemma4_worker_budget_preserves_full_pool_for_fa3_unified_hnd(monkeypatch):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core import kv_cache_config_builder as builder_module

    fa3_backend = _make_fake_fa3_backend()
    fa3_impl = SimpleNamespace(sliding_window=None)
    monkeypatch.setattr(
        attention_utils,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    monkeypatch.setattr(
        builder_module,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    config, cache, _, _ = _gemma4_unified_setup(
        monkeypatch,
        layout=KVCacheLayout.LBHNC,
        full_backend_cls=fa3_backend,
        full_impl=fa3_impl,
        kv_transfer_config=object(),
    )
    builder = builder_module.AscendKVCacheConfigBuilder()
    assert builder._get_pool_bytes_per_block(config, _native_groups(cache)) is None
