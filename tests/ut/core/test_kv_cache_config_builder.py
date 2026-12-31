# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# ruff: noqa: E402
"""Dispatch contract of ``AscendKVCacheConfigBuilder``.

Covers hybrid HiSparse dispatch and device layout, ordinary grouping precedence,
and TurboQuant pool accounting.
"""

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip(
    "vllm.v1.core.kv_cache_config_builder",
    reason="the pluggable KV cache builder requires the v0.33.0 lane or newer",
)

import torch
from vllm.config import KVTransferConfig, SpeculativeConfig
from vllm.config.attention import HiSparseConfig
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core import kv_cache_config_builder as upstream_builder_module
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _get_kv_cache_bytes_per_block,
    _max_memory_usage_bytes_from_groups,
    _pool_bytes_per_block_from_builder,
)
from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import get_hisparse_layers, get_hisparse_page_layer_configs
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup, allocate_kv_cache

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.core import kv_cache_config_builder as builder_module
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMLAAttentionSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
    get_group_layout,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.hisparse.backend import AscendHiSparseBackend
from vllm_ascend.hisparse.binding import (
    align_hisparse_indexer_specs,
    prepare_hisparse_cache_views,
    prepare_hisparse_zero_views,
)
from vllm_ascend.hisparse.indexer_pool import IndexerManager
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.models.deepseek_v4.cache_config import place_deepseek_v4_cache
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig
from vllm_ascend.quantization.methods.kv_cache.turboquant import (
    SLOT_BYTES,
    TURBOQUANT_CACHE_DTYPE,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache


@pytest.fixture(autouse=True)
def registered_specs():
    register_all_kvcache_specs(None)


@pytest.fixture
def hisparse_builder(monkeypatch):
    monkeypatch.setattr("vllm.v1.hisparse.layout.use_shared_hisparse_host_pool", lambda _: False)
    return AscendKVCacheConfigBuilder()


def make_runtime():
    hf_config = SimpleNamespace(model_type="qwen3")
    return SimpleNamespace(
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False,
            hf_config=hf_config,
            hf_text_config=hf_config,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def make_hisparse_runtime(model_type="mixed_sparse_model", layout=None):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = model_type
    runtime.model_config.hf_config.index_topk = 2048
    runtime.model_config.max_model_len = 2048
    runtime.attention_config.hisparse_config = SimpleNamespace(
        device_buffer_size=None, eager_host_mirror=True, auto_total_host_mem_gib=None
    )
    runtime.speculative_config = None
    runtime.kv_transfer_config = None
    runtime.max_in_flight_tokens = 1024
    runtime.parallel_config = SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1)
    runtime.cache_config = SimpleNamespace(
        kv_cache_layout=layout,
        block_size=128,
        enable_prefix_caching=False,
        prefix_match_unit=None,
        prefix_cache_retention_interval=0,
        mamba_cache_mode="align",
        get_resolved_kv_cache_layout=lambda: layout,
    )
    return runtime


def sparse_attention_specs():
    return {
        "main": MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=656,
            dtype=torch.float8_e4m3fn,
            cache_role=SparseCacheRole.SPARSE,
            state_content_bytes=656,
            block_stride_alignment=128 * 656,
            is_index_group_leader=True,
        ),
        "indexer": AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            cache_role=SparseCacheRole.INDEXER,
            cache_sparse_li_c8=True,
            scale_dim=1,
            scale_dtype=torch.float32,
        ),
    }


def generic_specs():
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    return {"layer.a": spec, "layer.b": spec}


def builder_inputs(specs):
    return make_layer_cache_configs(specs)


def test_kimi_k31_grouping_precedes_generic_hybrid_promotion(monkeypatch):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "kimi_k31"
    runtime.scheduler_config.disable_hybrid_kv_cache_manager = True
    specs = generic_specs()
    paired = Mock(side_effect=ValueError("Paired SFA cache requires the hybrid KV cache manager."))
    group_generic = Mock()
    monkeypatch.setattr(builder_module, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(builder_module.DefaultKVCacheConfigBuilder, "get_kv_cache_groups", group_generic)
    inputs = builder_inputs(specs)
    with pytest.raises(ValueError, match="requires the hybrid KV cache manager"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    paired.assert_called_once_with(runtime, inputs)
    group_generic.assert_not_called()


def test_kimi_k31_builder_uses_paired_grouping_and_pool_accounting(monkeypatch):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "kimi_k31"
    specs = generic_specs()
    inputs = builder_inputs(specs)
    groups = [KVCacheGroup.from_layers({"layer.a": inputs["layer.a"]})]
    paired = Mock(return_value=groups)
    bytes_per_block = 14487552
    pool = Mock(return_value=bytes_per_block)
    num_blocks = 2
    expected = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[])
    place = Mock(return_value=expected)
    monkeypatch.setattr(builder_module, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(builder_module, "paired_sfa_pool_bytes", pool)
    monkeypatch.setattr(builder_module, "paired_sfa_cache_config", place)
    builder = AscendKVCacheConfigBuilder()
    resolved = builder.get_kv_cache_groups(runtime, inputs)
    paired.assert_called_once_with(runtime, inputs)
    assert resolved is groups
    assert builder._get_pool_bytes_per_block(runtime, resolved) == bytes_per_block
    pool.assert_called_once_with(groups)
    assert builder.get_kv_cache_config_from_groups(runtime, resolved, num_blocks) is expected
    place.assert_called_once_with(runtime, groups, num_blocks)


@pytest.mark.parametrize("model_type", ["kimi_k31", "mixed_sparse_model"])
def test_hybrid_hisparse_uses_native_indexer_page_and_separate_recurrent_groups(model_type):
    runtime = make_hisparse_runtime(model_type)
    state = MambaSpec(
        block_size=128,
        shapes=((32, 64), (16, 64, 64)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(
        runtime, builder_inputs({**sparse_attention_specs(), "state.0": state, "state.1": state})
    )

    host, pooled_indexer, resident, hot, *states = groups
    assert host.host_resident
    assert host.layer_names == ["main"]
    assert pooled_indexer.role is KVCacheGroupRole.HISPARSE_INDEXER and not pooled_indexer.host_resident
    indexer = get_group_layer_layouts(pooled_indexer)["indexer"]
    assert indexer.block_size == 128
    assert (indexer.block_table_block_size or indexer.block_size) == 128
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager, HiSparseHostManager, HiSparseHotManager

    assert (host.manager_cls, resident.manager_cls, hot.manager_cls) == (
        HiSparseHostManager,
        HiSparseDeviceManager,
        HiSparseHotManager,
    )
    assert all(group.kv_cache_specs == {group.layer_names[0]: state} for group in states)
    hot_page = get_group_layout(hot)
    assert hot_page.get_block_stride_alignment() == hot_page.page_size_bytes == 128 * 656
    assert [group.layer_names for group in states] == [["state.0"], ["state.1"]]
    assert all(not group.host_resident for group in states)


def _make_pooled_hisparse_fixture(monkeypatch, *, dtype_mode: str = "fp8", tp_size: int | None = None):
    from vllm_ascend import feature_validation
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily
    from vllm_ascend.models.glm5next import kv_cache

    is_int8 = dtype_mode == "int8"
    tp = (16 if is_int8 else 8) if tp_size is None else tp_size
    family = DeviceAdaptorFamily.STANDARD if is_int8 else DeviceAdaptorFamily.FP8_OPTIMIZED
    cache_dtype = torch.int8 if is_int8 else torch.float8_e4m3fn
    config = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    config.cache_config.cache_dtype = config.attention_config.indexer_kv_dtype = dtype_mode
    config.cache_config.block_size = config.cache_config.mamba_block_size = 128
    config.cache_config.enable_prefix_caching = True
    config.cache_config.prefix_match_unit = None
    config.kv_transfer_config = None
    config.model_config.hf_text_config = SimpleNamespace(index_kpool=4, qk_rope_head_dim=0, index_topk=2048)
    config.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        max_dcp_size=1,
    )
    config.compilation_config = SimpleNamespace(static_forward_context={})
    monkeypatch.setattr(kv_cache, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        feature_validation, "get_current_hardware_profile", lambda: SimpleNamespace(device_adaptor_family=family)
    )
    index = kv_cache.Glm5NextIndexerCache(
        head_dim=128,
        dtype=cache_dtype,
        cache_role="indexer",
        cache_config=config.cache_config,
        prefix="idx",
        compress_ratio=4,
    ).get_kv_cache_spec(config)
    main = replace(
        sparse_attention_specs()["main"],
        dtype=cache_dtype,
        head_size=528,
        state_content_bytes=528,
        block_stride_alignment=128 * 528,
    )
    # MTP5 conv_state_width = kernel_size(4) - 1 + num_spec(5) = 8; 64 KDA heads sharded by TP.
    local_heads = 64 // tp
    state = MambaSpec(
        block_size=128,
        shapes=((8, 24576 // tp), (local_heads, 128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16 if is_int8 else torch.float32),
    )
    return config, main, index, state


@pytest.mark.parametrize("layout_kind", ["default", "hybrid", "pooled"])
def test_hisparse_mamba_padding_is_layout_specific(monkeypatch, layout_kind):
    if layout_kind == "pooled":
        config, main, indexer, state = _make_pooled_hisparse_fixture(monkeypatch)
        specs = {"main": main, "indexer": indexer}
    else:
        config = make_hisparse_runtime()
        specs = sparse_attention_specs()
        if layout_kind == "default":
            specs["indexer"] = MLAAttentionSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
            )
        state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))

    padding = config.cache_config.mamba_page_size_padded = 2 * state.page_size_bytes
    specs["state"] = replace(state, page_size_padded=padding)
    specs["other"] = replace(state, page_size_padded=2 * padding)
    final = get_hisparse_layout(specs.values()).finalize_specs(config, specs)
    assert final["state"].page_size_bytes == (padding if layout_kind == "default" else state.page_size_bytes)
    assert final["other"].page_size_bytes == 2 * padding


@pytest.mark.parametrize(
    ("dtype_mode", "tp_size", "row_bytes", "expected_bs", "expected_stride", "expected_kda_sizes"),
    [
        ("fp8", 8, 132, 2048, 743424, [1] * 34),
        ("int8", 16, 130, 2048, 743424, [4, 4, 4, 4, 4, 4, 4, 3, 3]),
        ("int8", 1, 130, 6912, 2500608, [1] * 34),
    ],
)
def test_pooled_hisparse_layout_and_fine_grained_hits(
    monkeypatch, dtype_mode, tp_size, row_bytes, expected_bs, expected_stride, expected_kda_sizes
):
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.kv_cache_utils import (
        partial_hash_hits_enabled,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, MambaManager
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec

    config, main, index, state = _make_pooled_hisparse_fixture(monkeypatch, dtype_mode=dtype_mode, tp_size=tp_size)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
        sliding_window=4,
        ring_capacity=9,
        compress_ratio=4,
    )
    layers = {}
    for i in range(45):
        if i % 4 == 3:
            layers[f"model.layers.{i}.attn"], layers[f"model.layers.{i}.idx"], layers[f"model.layers.{i}.tail"] = (
                main,
                index,
                tail,
            )
        else:
            layers[f"model.layers.{i}.state"] = state
    layer_configs = builder_inputs(layers)
    for name, lc in list(layer_configs.items()):
        if isinstance(lc.spec, MambaSpec):
            layer_configs[name] = MambaManager.layer_config(
                lc.spec, enable_prefix_caching=True, num_speculative_blocks=5
            )
        elif isinstance(lc.spec, AscendIndexerKPoolTailSpec):
            layer_configs[name] = CircularBufferManager.layer_config(lc.spec)

    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layer_configs)
    host, indexer, _, _, tail_group, *states = groups
    assert host.host_resident and not indexer.host_resident and len(tail_group.layer_names) == 11
    assert [len(g.layer_names) for g in states] == expected_kda_sizes
    spec = indexer.kv_cache_specs["model.layers.3.idx"]
    expected_rows = expected_bs // 4
    assert (indexer.block_size, spec.num_states, spec.page_size_bytes) == (
        expected_bs,
        expected_rows,
        expected_rows * row_bytes,
    )
    assert all(g.block_size == expected_bs for g in states)
    assert (
        kv_cache_planning._pool_bytes_per_block(config, [g for g in groups if not g.host_resident]) == expected_stride
    )

    kv_cfg = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, config)
    hit_align = resolve_cache_hit_alignment_tokens(kv_cfg, config, sched_bs, hash_bs)
    assert (sched_bs, hash_bs, hit_align) == (expected_bs, 128, 128)
    assert partial_hash_hits_enabled(groups, hash_bs, 1, [g.manager_cls for g in groups])


def test_pooled_hisparse_cann_cap_worker_sync_and_validation(monkeypatch):
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_ascend.feature_validation import _validate_hisparse_config
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    config, main, index, state = _make_pooled_hisparse_fixture(monkeypatch)
    small_layers = {f"model.layers.{i}.state": state for i in range(4)}
    small_layers.update({"model.layers.7.attn": main, "model.layers.7.idx": index})
    small_groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, builder_inputs(small_layers))
    _, small_indexer, _, _, *small_states = small_groups
    assert (small_indexer.block_size, small_indexer.kv_cache_specs["model.layers.7.idx"].num_states) == (8192, 2048)
    assert all(g.block_size == 8192 for g in small_states)

    model_state = object.__new__(AscendMambaHybridModelState)
    model_state.vllm_config, model_state.cache_config = config, config.cache_config
    monkeypatch.setattr(MambaHybridModelState, "initialize_kv_cache", lambda *_: None)
    kv_cfg = KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=small_groups, hisparse_host_num_blocks=8)
    model_state.initialize_kv_cache(kv_cfg, None)
    assert model_state.cache_config.mamba_block_size == 8192

    ascend_cfg = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    _validate_hisparse_config(config, ascend_cfg)
    for bad_idx in ("fp8_e4m3", "int8"):
        config.attention_config.indexer_kv_dtype = bad_idx
        with pytest.raises(ValueError, match="Pooled HiSparse"):
            _validate_hisparse_config(config, ascend_cfg)
    config.attention_config.indexer_kv_dtype = "fp8"
    config.kv_transfer_config = SimpleNamespace(has_connector=lambda name: name == "AscendStoreConnector")
    with pytest.raises(ValueError, match="AscendStore"):
        _validate_hisparse_config(config, ascend_cfg)


def test_hybrid_hisparse_keeps_different_physical_page_sizes_separate():
    @dataclass(frozen=True, kw_only=True)
    class PaddedState(MambaSpec):
        # A backend can exclude physical padding from its grouping equality.
        page_size_padded: int | None = field(default=None, compare=False)

    state = PaddedState(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    padded = replace(state, page_size_padded=256)
    assert state == padded and state.page_size_bytes != padded.page_size_bytes
    inputs = builder_inputs({**sparse_attention_specs(), "state.0": state, "state.1": padded})
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(make_hisparse_runtime(), inputs)
    assert [group.layer_names for group in groups if isinstance(get_group_layout(group), MambaSpec)] == [
        ["state.0"],
        ["state.1"],
    ]


def test_hybrid_hisparse_preserves_recurrent_manager_policy():
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    inputs = builder_inputs({**sparse_attention_specs(), "state.0": state, "state.1": state})
    first = inputs["state.0"].manager_config
    second = first.replace_params(num_speculative_blocks=1)
    inputs["state.1"] = replace(inputs["state.1"], manager_config=second)

    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(make_hisparse_runtime(), inputs)
    assert [
        (group.layer_names, group.manager_config) for group in groups if state in group.kv_cache_specs.values()
    ] == [
        (["state.0"], first),
        (["state.1"], second),
    ]


def _hybrid_speculative_config(method, model_config, num_speculative_tokens=1):
    # Resolve Core's actual speculator type without loading a checkpoint.
    spec = object.__new__(SpeculativeConfig)
    spec.method = method
    spec.custom_method = None
    spec.num_speculative_tokens = num_speculative_tokens
    spec.draft_model_config = model_config
    spec.parallel_drafting = spec.speculator_config.parallel_drafting
    return spec


@pytest.mark.parametrize("method", ["ngram", "ngram_gpu", "suffix"])
def test_hybrid_hisparse_reserves_verify_rows_without_draft_cache(method):
    runtime = make_hisparse_runtime("kimi_k31")
    specs = {
        **sparse_attention_specs(),
        "state": MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,)),
    }
    builder = AscendKVCacheConfigBuilder()
    target_groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    runtime.speculative_config = _hybrid_speculative_config(method, runtime.model_config)
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    host, indexer, resident, hot, *states = groups
    base_host, base_indexer, base_resident, base_hot, *base_states = target_groups
    assert (host, indexer, resident, states) == (base_host, base_indexer, base_resident, base_states)
    assert base_hot.manager_config.params.blocks_per_request == 32
    assert hot == replace(base_hot, manager_config=base_hot.manager_config.replace_params(blocks_per_request=48))

    # Packing must reserve the enlarged Hot budget when admitting APC hits.
    config, inputs = _hybrid_c8_inputs(num_spec_tokens=1)
    config.speculative_config = runtime.speculative_config
    _, packed_indexer, *others = builder.get_kv_cache_groups(config, inputs)
    params = packed_indexer.manager_config.params
    assert params.blocks_per_slab == 2
    assert params.other_blocks == sum(g.max_allocated_blocks_per_request(config) for g in others)


@pytest.mark.parametrize("method", [None, "ngram", "ngram_gpu", "mtp", "eagle", "dflash"])
def test_hybrid_hisparse_rejects_draft_caches(method):
    runtime = make_hisparse_runtime("kimi_k31")
    specs = sparse_attention_specs()
    specs["state"] = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    inputs = builder_inputs(specs)
    inputs["draft"] = replace(inputs["main"], is_draft=True)
    if method is not None:
        runtime.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=1)

    with pytest.raises(ValueError, match=rf"draft caches, got {method!r}"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)


def test_hybrid_hisparse_rejects_unsupported_attention():
    runtime = make_hisparse_runtime("kimi_k31")
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    specs = {**sparse_attention_specs(), "state": state, **generic_specs()}

    with pytest.raises(ValueError, match=r"Unsupported cache spec in Ascend hybrid SFA HiSparse: layer\.a"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, builder_inputs(specs))


def test_decode_capacity_preserves_native_resident_admission():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import is_hisparse_ascendstore_enabled

    runtime = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"host_pool_gib": 1},
                },
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                },
                {"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer"},
            ],
        },
    )
    assert not is_hisparse_ascendstore_enabled(runtime, SimpleNamespace(hisparse_host_num_blocks=8))
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(sparse_attention_specs()))
    assert not any(
        getattr(spec, "requires_aligned_device_slab", False)
        for group in groups
        for spec in group.kv_cache_specs.values()
    )
    runtime.kv_transfer_config.kv_connector_extra_config["connectors"].pop()
    control = builder.get_kv_cache_groups(runtime, builder_inputs(sparse_attention_specs()))
    assert [group.manager_cls for group in groups] == [group.manager_cls for group in control]


def test_hybrid_hisparse_groups_recurrent_layers_by_resolved_device_stride():
    runtime = make_hisparse_runtime()
    sparse = sparse_attention_specs()
    state = MambaSpec(
        block_size=128,
        shapes=((25_000,),),
        dtypes=(torch.bfloat16,),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    specs = {f"{name}.{i}": spec for i in range(6) for name, spec in {**sparse, "state": state}.items()}
    builder = AscendKVCacheConfigBuilder()
    baseline = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    layout = KVCacheLayout.BLHNC
    runtime = make_hisparse_runtime(layout=layout)
    selected = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    # The six Indexer pages occupy 101,376 bytes. Aligning to a full MLA
    # page already costs 167,936 bytes, enough for a third state per block.
    baseline_device = [group for group in baseline if not group.host_resident]
    selected_device = [group for group in selected if not group.host_resident]
    assert _get_kv_cache_bytes_per_block(baseline_device, layout) == _get_kv_cache_bytes_per_block(
        selected_device, layout
    )
    assert _max_memory_usage_bytes_from_groups(builder, runtime, selected) < _max_memory_usage_bytes_from_groups(
        builder, runtime, baseline
    )
    old_states = [group for group in baseline if isinstance(get_group_layout(group), MambaSpec)]
    new_states = [group for group in selected if isinstance(get_group_layout(group), MambaSpec)]
    assert [len(group.layer_names) for group in old_states] == [2, 2, 2]
    assert [len(group.layer_names) for group in new_states] == [3, 3]
    assert {name for group in new_states for name in group.layer_names} == {f"state.{i}" for i in range(6)}
    (indexer,) = [group for group in selected if group.role is KVCacheGroupRole.HISPARSE_INDEXER]
    assert all(spec.block_size == 128 for spec in get_group_layer_layouts(indexer).values())


@pytest.mark.parametrize(
    "unit_width, state_kib, max_model_len, stride_kib, expected_sizes",
    [
        (1, 1, 131_072, 410, [5, 5, 5, 5, 4]),
        (2, 1, 131_072, 410, [4] * 6),
        (1, 491, 131_072, 492, [6] * 4),
        # With a short context, reducing the Hot groups pays for the larger
        # stride. The 1 KiB state alone cannot trigger this candidate.
        (1, 1, 256, 492, [6] * 4),
    ],
)
def test_hybrid_hisparse_packs_whole_index_units_into_the_device_stride(
    unit_width, state_kib, max_model_len, stride_kib, expected_sizes
):
    layout = KVCacheLayout.BLHNC
    runtime = make_hisparse_runtime(layout=layout)
    runtime.model_config.max_model_len = max_model_len
    sparse = sparse_attention_specs()
    # Keep 390 KiB of native indexer pages in both cases. Each leader and
    # its followers share one indexer and must stay in the same hot group.
    native_indexer = replace(
        sparse["indexer"], head_size=128 * unit_width, scale_dim=unit_width, scale_dtype=torch.bfloat16
    )
    layer_names = [f"main.{i}" for i in range(24)]
    # A 491 KiB state forces a 492 KiB stride with room for a sixth MLA page.
    specs = {"state": MambaSpec(block_size=128, shapes=((state_kib * 1024,),), dtypes=(torch.uint8,))}
    for i, name in enumerate(layer_names):
        leader = i % unit_width == 0
        specs[name] = replace(sparse["main"], is_index_group_leader=leader)
        if leader:
            specs[f"indexer.{i}"] = native_indexer

    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))
    host, indexer, *pages, state = groups
    assert host.host_resident and host.layer_names == layer_names
    assert state.layer_names == ["state"]
    assert indexer.role is KVCacheGroupRole.HISPARSE_INDEXER
    assert indexer.layer_names == [f"indexer.{i}" for i in range(0, len(layer_names), unit_width)]
    for spec in get_group_layer_layouts(indexer).values():
        assert spec.block_size == (spec.block_table_block_size or spec.block_size) == native_indexer.block_size
        assert spec.page_size_bytes == native_indexer.page_size_bytes

    assert _get_kv_cache_bytes_per_block(groups[1:], layout) == stride_kib * 1024
    assert len(pages) == 2 * len(expected_sizes)
    device_suffix = "device"
    for suffix, role_groups in ((device_suffix, pages[: len(expected_sizes)]), ("hot", pages[len(expected_sizes) :])):
        assert [len(group.layer_names) for group in role_groups] == expected_sizes
        assert [name for group in role_groups for name in group.layer_names] == [
            f"{name}.hisparse_{suffix}" for name in layer_names
        ]


def _hybrid_c8_inputs(
    num_layers=24,
    num_states=69,
    state_bytes=795 * 1024,
    max_len=131_072,
    dtype=torch.float8_e4m3fn,
    *,
    apc=True,
    layout=KVCacheLayout.BLHNC,
    num_spec_tokens=0,
    use_replayssm=False,
    **indexer_overrides,
):
    """Default to the Kimi K3.1 TP8 layout with an FP8 Indexer and sparse KDA checkpoints."""
    runtime = make_hisparse_runtime(layout=layout)
    runtime.model_config.max_model_len = max_len
    runtime.cache_config.enable_prefix_caching = apc
    runtime.cache_config.mamba_block_size = 128
    runtime.cache_config.use_replayssm = use_replayssm
    runtime.num_spec_tokens_for_verification = num_spec_tokens
    runtime.cache_config.num_gpu_blocks_override = None
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 8}
    )
    sparse = sparse_attention_specs()
    sparse["indexer"] = replace(
        sparse["indexer"],
        dtype=dtype,
        scale_dtype=torch.float16 if dtype == torch.int8 else torch.float32,
        **indexer_overrides,
    )
    sparse = align_hisparse_indexer_specs(sparse)
    inputs = builder_inputs({f"{name}.{i}": spec for i in range(num_layers) for name, spec in sparse.items()})
    state = MambaSpec(block_size=128, shapes=((state_bytes,),), dtypes=(torch.uint8,))
    state_layer = MambaManager.layer_config(
        state, enable_prefix_caching=apc, num_speculative_blocks=get_mamba_num_speculative_blocks(runtime)
    )
    inputs.update(dict.fromkeys((f"state.{i}" for i in range(num_states)), state_layer))
    return runtime, inputs


def _hybrid_dspark_inputs(tp=8, budget=8192, depth=5, *, apc=True, use_replayssm=False):
    runtime, layers = _hybrid_c8_inputs(
        state_bytes=6576 * 1024 // tp, apc=apc, num_spec_tokens=3, use_replayssm=use_replayssm
    )
    runtime.max_in_flight_tokens = 2 * budget
    runtime.speculative_config = _hybrid_speculative_config(
        "dspark", runtime.model_config, runtime.num_spec_tokens_for_verification
    )
    # Include the device and hot layers that resolve_hisparse_specs adds on the worker.
    layers.update(get_hisparse_page_layer_configs(runtime, get_hisparse_layers(layers)))
    speculator = runtime.speculative_config.speculator_config
    spec = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=16 // tp,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=2048,
        block_stride_alignment=MultipleOf(128),
    )
    draft = DFlashSlidingWindowManager.layer_config(
        spec,
        sliding_window=spec.sliding_window,
        num_speculative_tokens=speculator.num_speculative_tokens,
        num_lookahead_tokens=speculator.num_lookahead_tokens,
        max_in_flight_steps=2,
    )
    layers.update(dict.fromkeys((f"draft.{i}" for i in range(depth)), replace(draft, is_draft=True)))
    return runtime, layers


@pytest.mark.parametrize(
    "tp,budget,use_replayssm",
    [(1, 2048, False), (2, 8192, False), (4, 8192, False), (4, 8192, True), (8, 8192, False), (16, 2048, False)],
)
def test_hybrid_dspark_preserves_native_blocks(tp, budget, use_replayssm):
    runtime, layers = _hybrid_dspark_inputs(tp, budget, use_replayssm=use_replayssm)
    builder = AscendKVCacheConfigBuilder()
    target_layers = {name: layer for name, layer in layers.items() if not layer.is_draft}
    target = builder.get_kv_cache_groups(runtime, target_layers)
    groups = builder.get_kv_cache_groups(runtime, layers)
    draft = groups[-1]
    assert draft.draft_prefix_only and draft.manager_config == layers["draft.0"].manager_config
    assert draft.kv_cache_specs == {name: layer.spec for name, layer in layers.items() if layer.is_draft}
    assert resolve_kv_cache_block_sizes(KVCacheConfig(1, [], groups), runtime) == (128, 128)

    # These draft layers fit the target stride. Only the packed Indexer's budget changes.
    target_stride = _pool_bytes_per_block_from_builder(builder, runtime, target)
    assert _pool_bytes_per_block_from_builder(builder, runtime, groups) == target_stride
    if target[1].manager_cls is IndexerManager:
        config = target[1].manager_config
        other_blocks = config.params.other_blocks + draft.max_allocated_blocks_per_request(runtime)
        target[1] = replace(target[1], manager_config=config.replace_params(other_blocks=other_blocks))
    assert groups[:-1] == target


def test_hybrid_dspark_preserves_full_attention_draft():
    # Without APC, Core does not resize KDA to match a wider full-attention draft.
    runtime, layers = _hybrid_dspark_inputs(depth=1, apc=False)
    runtime.cache_config.block_size = 1536
    spec = AscendMLAAttentionSpec(block_size=1536, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    layers["draft.0"] = replace(FullAttentionManager.layer_config(spec), is_draft=True)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, layers)
    assert groups[-1].manager_cls is FullAttentionManager
    assert resolve_kv_cache_block_sizes(KVCacheConfig(1, [], groups), runtime)[0] == 1536
    assert groups[2].max_allocated_blocks_per_request(runtime) == 128
    assert groups[1].manager_cls is FullAttentionManager


@pytest.mark.parametrize("apc", [True, False])
def test_hybrid_dspark_regroups_wide_draft_before_packing_indexer(apc, hisparse_builder):
    runtime, layers = _hybrid_dspark_inputs(depth=18, apc=apc)
    runtime.cache_config.block_size = 1536
    runtime.cache_config.kv_cache_layout = None
    provisional = hisparse_builder.get_kv_cache_groups(runtime, layers)
    assert len(provisional[-1].layer_names) == 18

    # Split the 1152 KiB draft group to fit the target stride. Both draft
    # groups must contribute to the packed Indexer's admission budget.
    runtime.cache_config.kv_cache_layout = KVCacheLayout.BLHNC
    groups = hisparse_builder.get_kv_cache_groups(runtime, layers)
    assert _pool_bytes_per_block_from_builder(hisparse_builder, runtime, groups) == 984 * 1024
    first, last = groups[-2:]
    names = provisional[-1].layer_names
    assert (first.layer_names, last.layer_names) == (names[:15], names[15:])
    assert first.block_size == last.block_size == 128
    assert groups[1].manager_config.params.other_blocks == sum(
        g.max_allocated_blocks_per_request(runtime) for g in groups[2:]
    )
    assert runtime.cache_config.block_size == 1536

    config = hisparse_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert config.dspark_draft_only_group_ids == (len(groups) - 2, len(groups) - 1)


@pytest.mark.parametrize(
    "dtype, state_bytes, apc, in_flight, pages, stride_kib",
    [
        (torch.int8, 407_040, True, 1024, 1, 410),
        (torch.int8, 814_080, True, 2048, 2, 820),
        (torch.float8_e4m3fn, 814_080, False, 1024, 2, 820),
        # Two in-flight batches of 8192 tokens used to widen the pool to 2050 KiB.
        (torch.float8_e4m3fn, 814_080, True, 16_384, 2, 820),
        # 1024 logical pages require 342 slabs, including a partial final slab.
        (torch.float8_e4m3fn, 1200 * 1024, True, 1024, 3, 1230),
    ],
)
def test_hybrid_hisparse_packs_indexer_in_existing_stride(dtype, state_bytes, apc, in_flight, pages, stride_kib):
    runtime, inputs = _hybrid_c8_inputs(state_bytes=state_bytes, dtype=dtype, apc=apc)
    runtime.max_in_flight_tokens = in_flight
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.manager_cls is (IndexerManager if pages > 1 else FullAttentionManager)
    assert indexer.max_num_blocks_per_req(runtime) == 1024
    assert indexer.max_allocated_blocks_per_request(runtime) == (1024 + pages - 1) // pages
    assert indexer.page_size_bytes == 24 * inputs["indexer.0"].spec.page_size_bytes
    assert _get_kv_cache_bytes_per_block(groups[1:], KVCacheLayout.BLHNC) == stride_kib * 1024
    assert groups[2].max_allocated_blocks_per_request(runtime) == in_flight // 128
    assert groups[-1].max_allocated_blocks_per_request(runtime) == 1 + apc


@pytest.mark.parametrize("overrides", [{"indexer_cp_size": 2}, {"tokens_per_state": 2}])
def test_hybrid_hisparse_skips_packing_for_non_native_rows(overrides):
    runtime, inputs = _hybrid_c8_inputs(**overrides)
    indexer = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)[1]
    assert indexer.manager_cls is FullAttentionManager


def test_hybrid_hisparse_preserves_mixed_indexer_formats():
    runtime, inputs = _hybrid_c8_inputs(max_len=16_384)
    runtime.max_in_flight_tokens = 8192
    runtime.cache_config.block_size = 1536
    layer = inputs["indexer.1"]
    inputs["indexer.1"] = replace(layer, spec=replace(layer.spec, dtype=torch.int8, scale_dtype=torch.float16))
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.manager_cls is FullAttentionManager
    assert indexer.kv_cache_specs["indexer.0"].dtype == torch.float8_e4m3fn
    assert indexer.kv_cache_specs["indexer.1"].dtype == torch.int8
    assert groups[-1].block_size == 128
    assert groups[2].max_allocated_blocks_per_request(runtime) == 64
    assert _get_kv_cache_bytes_per_block(groups[1:], KVCacheLayout.BLHNC) == 820 * 1024


@pytest.mark.parametrize(
    "max_len, in_flight, alignment, stride_kib, pages",
    [
        (131_072, 1024, None, 820, 2),
        # Two 396 KiB pages fit, but the second would violate 4 KiB alignment at 410 KiB.
        (131_072, 1024, 4096, 820, 1),
        # Core sizes Mamba's decode hold from the pre-resize global block size.
        (16_384, 8192, None, 820, 2),
        (19_456, 8192, None, 820, 2),
        (24_576, 8192, None, 820, 2),
    ],
)
def test_hybrid_hisparse_ignores_pre_resize_indexer_span(max_len, in_flight, alignment, stride_kib, pages):
    # Core resizes the hybrid page before updating the global block size.
    runtime, inputs = _hybrid_c8_inputs(max_len=max_len, block_table_block_size=1536, block_stride_alignment=alignment)
    runtime.max_in_flight_tokens = in_flight
    runtime.cache_config.block_size = 1536
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.manager_cls is (IndexerManager if pages > 1 else FullAttentionManager)
    assert all(spec.block_table_block_size == 128 for spec in indexer.kv_cache_specs.values())
    assert groups[-1].max_allocated_blocks_per_request(runtime) == 3
    assert _get_kv_cache_bytes_per_block(groups[1:], KVCacheLayout.BLHNC) == stride_kib * 1024
    blocks = sum(g.max_allocated_blocks_per_request(runtime) for g in groups[1:])
    if pages > 1:
        params = indexer.manager_config.params
        assert params.blocks_per_slab == pages
        assert params.other_blocks == blocks - indexer.max_allocated_blocks_per_request(runtime)
    assert _max_memory_usage_bytes_from_groups(builder, runtime, groups) == blocks * stride_kib * 1024
    assert runtime.cache_config.block_size == 1536


@pytest.mark.parametrize(
    "prefix_match_unit, retention, pcp",
    [(128, 0, 1), (None, None, 1), (None, 0, 2)],
    ids=["explicit-match-unit", "dense-retention", "pcp"],
)
def test_hybrid_hisparse_preserves_native_apc_alignment(prefix_match_unit, retention, pcp):
    runtime, inputs = _hybrid_c8_inputs(max_len=16_384)
    runtime.cache_config.prefix_match_unit = prefix_match_unit
    runtime.cache_config.prefix_cache_retention_interval = retention
    runtime.parallel_config.prefill_context_parallel_size = pcp
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    assert groups[1].manager_config.params.blocks_per_slab == 2
    assert groups[-1].max_allocated_blocks_per_request(runtime) == 2
    config = KVCacheConfig(1, [], groups)
    sizes = resolve_kv_cache_block_sizes(config, runtime)
    assert sizes == (128, 128)
    assert resolve_cache_hit_alignment_tokens(config, runtime, *sizes) == 128


@pytest.mark.parametrize(
    "layout, dtype", [(KVCacheLayout.BLHNC, torch.float8_e4m3fn), (KVCacheLayout.BLNHC, torch.int8)]
)
def test_hybrid_hisparse_interleaves_kernel_pages_in_the_core_slab(hisparse_builder, dtype, layout):
    # Two states set the stride to 410 KiB. Six pages fit in bytes, but
    # only five can divide the stride into equal, aligned kernel pages.
    runtime, inputs = _hybrid_c8_inputs(4, 64, 197 * 1024, 4096, dtype, apc=False, layout=layout)
    groups = hisparse_builder.get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.block_size == 128
    pages = indexer.manager_config.params.blocks_per_slab
    assert pages == 5
    config = hisparse_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    AscendHiSparseBackend().validate_kv_cache_config(config)
    tensor = next(t for t in config.kv_cache_tensors if "indexer.0" in t.layers)
    assert tensor.block_stride == 410 * 1024
    # Exercise both a nonzero offset in the block and a sliced pool base.
    tensor = replace(tensor, offset=1024)
    device = KVCacheConfig(config.num_blocks, [tensor], [indexer], kv_cache_layout=layout.name)
    backing = torch.zeros(tensor.size + 256, dtype=torch.int8)
    caches = allocate_kv_cache(device, torch.device("cpu"), layout, allocate=lambda _: backing[256:])
    context = {name: SimpleNamespace() for name in indexer.layer_names}
    bad_tensor = replace(tensor, block_stride=tensor.block_stride + 128)
    with pytest.raises(ValueError, match="packed HiSparse block stride"):
        prepare_hisparse_cache_views(replace(device, kv_cache_tensors=[bad_tensor]), caches, context)
    if hasattr(caches, "memory"):
        spans = caches.memory.layer_spans
        name = indexer.layer_names[0]
        original = spans[name]
        spans[name] = original * 2
        with pytest.raises(ValueError, match="one contiguous memory span"):
            prepare_hisparse_cache_views(device, caches, context)
        spans[name] = original
    prepare_hisparse_cache_views(device, caches, context)
    if hasattr(caches, "kernel_block_sizes"):
        assert caches.kernel_block_sizes == (indexer.block_size,)

    spec = indexer.kv_cache_specs["indexer.0"]
    assert spec.block_table_block_size == spec.block_size == indexer.block_size
    native = inputs["indexer.0"].spec
    for i, name in enumerate(indexer.layer_names):
        key, scale = caches[name]
        assert len(key) == len(scale) == config.num_blocks * pages
        assert key.stride(0) == scale.stride(0) * scale.element_size() == 82 * 1024
        start = tensor.offset + i * native.page_size_bytes
        assert key.data_ptr() == backing.data_ptr() + 256 + start
        if hasattr(caches, "memory"):
            spans = caches.memory.layer_spans[name]
            assert len(spans) == pages
            assert all(s.block_stride == tensor.block_stride and s.length == native.page_size_bytes for s in spans)
            for j, span in enumerate(spans):
                assert caches.memory.address(span) == key[j].data_ptr()
                assert caches.memory.span_view(span, config.num_blocks)[2].data_ptr() == key[10 + j].data_ptr()
        context[name].kv_cache = caches[name]

    group = AttentionGroup(AscendHiSparseIndexerBackend, indexer.layer_names, spec, 0)
    _check_hisparse_zeroing(backing, [group], context, config.num_blocks)


def _check_hisparse_zeroing(backing, groups, context, num_blocks):
    from vllm_ascend.worker.v2.utils import AscendV2KVBlockZeroer

    groups, context = prepare_hisparse_zero_views(groups, context)
    kernel_block_sizes = [group.kv_cache_spec.block_size for group in groups]
    zeroer = AscendV2KVBlockZeroer(backing.device, groups, kernel_block_sizes, context, num_blocks)
    # Core coalesces overlapping segments. Check physical block 1 one
    # component at a time so an Indexer key cannot mask a missing Draft V.
    assert len(zeroer._zeroers) == 2
    for i, component in enumerate(zeroer._zeroers):
        backing.fill_(1)
        actual = backing.clone()
        addrs, strides, sizes = component._meta[:3]
        for addr, stride, size in zip(addrs.tolist(), strides.tolist(), sizes.tolist(), strict=True):
            start = addr + 4 * stride - backing.data_ptr()
            assert 0 <= start < start + 4 * size <= backing.numel()
            actual[start : start + 4 * size].zero_()
        for layer in context.values():
            view = layer.kv_cache[i]
            pages = len(view) // num_blocks
            view[pages : 2 * pages].zero_()
        assert torch.equal(actual, backing)


def test_hybrid_dspark_binds_and_zeros_shared_device_blocks(hisparse_builder):
    runtime, layers = _hybrid_dspark_inputs()
    groups = hisparse_builder.get_kv_cache_groups(runtime, layers)
    config = hisparse_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    indexer, draft = groups[1], groups[-1]
    # Keep the actual device placements without allocating the Host pool.
    tensors = [t for t in config.kv_cache_tensors if t.layers[0] in ("indexer.0", "draft.0")]
    device = KVCacheConfig(config.num_blocks, tensors, [indexer, draft], kv_cache_layout="BLHNC")
    backing = torch.zeros(tensors[0].size, dtype=torch.int8)
    caches = allocate_kv_cache(device, backing.device, KVCacheLayout.BLHNC, allocate=lambda _: backing)
    context = {name: SimpleNamespace() for name in indexer.layer_names}
    for name in draft.layer_names:
        context[name] = SimpleNamespace(get_attn_backend=lambda: AscendFlashAttentionBackend)
    prepare_hisparse_cache_views(device, caches, context)
    for name, layer in context.items():
        layer.kv_cache = caches[name]

    key, scale = caches["indexer.0"]
    k, v = caches["draft.0"]
    assert len(key) == len(scale) == 2 * config.num_blocks
    assert k.shape == v.shape == (config.num_blocks, 128, 2, 64)
    assert k[1].data_ptr() == key[2].data_ptr()
    assert v[1].data_ptr() == k[1].data_ptr() + k[1].nbytes
    attention = [
        AttentionGroup(AscendHiSparseIndexerBackend, indexer.layer_names, indexer.kv_cache_specs["indexer.0"], 0),
        AttentionGroup(AscendFlashAttentionBackend, draft.layer_names, draft.kv_cache_specs["draft.0"], 1),
    ]
    _check_hisparse_zeroing(backing, attention, context, config.num_blocks)


def test_hybrid_hisparse_considers_stride_from_later_unequal_units():
    layout = KVCacheLayout.BLHNC
    runtime = make_hisparse_runtime(layout=layout)
    runtime.model_config.max_model_len = 1024
    sparse = sparse_attention_specs()
    specs = {"state": MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))}
    for i, unit_width in enumerate((2, 6, 6, 3)):
        specs[f"indexer.{i}"] = sparse["indexer"]
        for j in range(unit_width):
            specs[f"main.{i}.{j}"] = replace(sparse["main"], is_index_group_leader=j == 0)

    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))
    # The 6+3 suffix sets the winning stride. A scan of only the prefixes
    # would skip it and miss the best two-group layout.
    assert _get_kv_cache_bytes_per_block(groups[1:], layout) == 9 * sparse["main"].page_size_bytes
    assert [len(group.layer_names) for group in groups[2:-1]] == [8, 9, 8, 9]


@pytest.mark.parametrize("model_type", ["kimi_k31", "mixed_sparse_model"])
def test_hisparse_without_recurrent_state_preserves_upstream_grouping(model_type):
    runtime = make_hisparse_runtime(model_type)
    specs = sparse_attention_specs()
    expected = DefaultKVCacheConfigBuilder().get_kv_cache_groups(runtime, builder_inputs(specs))
    assert AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, builder_inputs(specs)) == expected


@pytest.mark.parametrize(
    "model_type, include_recurrent",
    [("mixed_sparse_model", True), ("kimi_k31", False), ("kimi_k31", True)],
)
def test_hisparse_placement_uses_the_core_device_block_stride(monkeypatch, model_type, include_recurrent):
    from vllm.v1.hisparse import layout as hisparse_layout

    layout = KVCacheLayout.BLHNC
    runtime = make_hisparse_runtime(model_type, layout=layout)
    runtime.cache_config.num_gpu_blocks_override = None
    runtime.cache_config.prefix_cache_retention_interval = None
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": 1},
    )
    monkeypatch.setattr(hisparse_layout, "use_shared_hisparse_host_pool", lambda _: False)
    specs = sparse_attention_specs()
    if include_recurrent:
        specs["state"] = MambaSpec(block_size=128, shapes=((65_536,),), dtypes=(torch.float32,))
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    device_groups = [group for group in groups if not group.host_resident]
    stride = _get_kv_cache_bytes_per_block(device_groups, layout)
    assert _pool_bytes_per_block_from_builder(builder, runtime, device_groups) == stride
    assert _max_memory_usage_bytes_from_groups(builder, runtime, groups) > 0

    num_blocks = 64
    # Core puts Host first even if the caller supplies the device groups first.
    host_group = next(group for group in groups if group.host_resident)
    config = builder.get_kv_cache_config_from_groups(runtime, [*device_groups, host_group], num_blocks)
    assert config.num_blocks == num_blocks
    assert config.hisparse_host_num_blocks > 0
    assert config.kv_cache_groups == [host_group, *device_groups]
    assert config.kv_transfer_config is runtime.kv_transfer_config
    assert {layer for tensor in config.kv_cache_tensors if tensor.host_resident for layer in tensor.layers} == {"main"}
    device_layers = {layer for tensor in config.kv_cache_tensors if not tensor.host_resident for layer in tensor.layers}
    assert "indexer" in device_layers
    if include_recurrent:
        assert "state" in device_layers
        (state_group,) = [group for group in device_groups if isinstance(get_group_layout(group), MambaSpec)]
        assert state_group.layer_names == ["state"]
    assert all(
        tensor.block_stride == stride and tensor.size == stride * num_blocks
        for tensor in config.kv_cache_tensors
        if not tensor.host_resident
    )


@pytest.mark.parametrize(("model_type", "shared"), [("kimi_k31", True), ("qwen4_exp", False)])
def test_core_placement_uses_selected_host_pool(monkeypatch, model_type, shared):
    from vllm_ascend.hisparse.host_pool import share_host_pool_for_planning

    runtime = make_hisparse_runtime(model_type)
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                },
            ]
        },
    )
    groups = [KVCacheGroupSpec(["source"], generic_specs()["layer.a"], host_resident=True)]
    expected = KVCacheConfig(num_blocks=16, kv_cache_groups=groups, kv_cache_tensors=[])

    def place_in_core(self, config, groups, num_blocks):
        assert share_host_pool_for_planning.get() is shared
        return expected

    monkeypatch.setattr(DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", place_in_core)
    assert AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(runtime, groups, 16) is expected
    assert not share_host_pool_for_planning.get()


@pytest.mark.parametrize("draft_sharded", [True, False])
def test_kimi_grouping_requires_matching_dcp_layout(draft_sharded):
    target = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    draft = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, dcp_sharded=draft_sharded
    )
    state = MambaSpec(block_size=16, shapes=((32, 16),), dtypes=(torch.bfloat16,))
    assert target.page_size_bytes == draft.page_size_bytes == state.page_size_bytes
    specs = {
        "language_model.model.layers.0.attn": target,
        "language_model.model.layers.1.state": state,
        "model.layers.0.attn": draft,
    }
    groups = builder_module._get_kimi_k3_dspark_mixed_kv_cache_groups(builder_inputs(specs))
    if draft_sharded:
        assert groups is not None
        assert set(groups[0].layer_names) == {"language_model.model.layers.0.attn", "model.layers.0.attn"}
    else:
        assert groups is None


def test_generic_uniform_spec_falls_back_to_default_grouping():
    runtime = make_runtime()
    specs = builder_inputs(generic_specs())
    result = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, specs)
    expected = DefaultKVCacheConfigBuilder().get_kv_cache_groups(runtime, specs)
    assert result == expected
    assert len(result) == 1
    assert set(result[0].layer_names) == {"layer.a", "layer.b"}


@pytest.mark.parametrize("use_hisparse", [False, True])
def test_glm52_uses_core_grouping(use_hisparse):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "glm_moe_dsa"
    runtime.model_config.hf_text_config = runtime.model_config.hf_config
    runtime.model_config.hf_text_config.index_topk = 2048
    runtime.model_config.max_model_len = 4096
    runtime.speculative_config = None
    runtime.kv_transfer_config = None
    attrs = dict(block_size=128, num_kv_heads=1, dtype=torch.bfloat16)
    specs = {
        "model.layers.0.attn": MLAAttentionSpec(head_size=576, cache_role=SparseCacheRole.SPARSE, **attrs),
        "model.layers.0.indexer": AscendSFAIndexerCacheSpec(head_size=128, cache_role=SparseCacheRole.INDEXER, **attrs),
    }
    if use_hisparse:
        runtime.attention_config.hisparse_config = HiSparseConfig()
    inputs = builder_inputs(specs)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs.copy())
    assert groups == DefaultKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs.copy())
    assert any(group.host_resident for group in groups) == use_hisparse


@pytest.mark.parametrize("mode", ["producer", "local", "consumer"])
def test_glm54_pd_expands_window_retention_without_changing_page_layout(mode):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "glm_loop_text"
    runtime.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    runtime.cache_config = SimpleNamespace(enable_prefix_caching=True)
    runtime.num_hash_lookahead_tokens = 5
    retain = mode == "consumer"
    runtime.kv_transfer_config = SimpleNamespace(
        kv_connector="HiSparseConnector" if mode == "local" else "MultiConnector",
        is_kv_consumer=mode != "producer",
        kv_connector_extra_config={}
        if mode == "local"
        else {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer" if retain else "kv_producer",
                    "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                }
            ]
        },
    )
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.hisparse.layout import Glm54HiSparseLayout, get_hisparse_layout

    spec = AscendMLAAttentionSpec(
        kv_lora_rank=8,
        qk_rope_head_dim=8,
        block_size=128,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    expanded = AscendSFAIndexerCacheSpec(block_size=1792, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    capacity = expanded.page_size_bytes // spec.page_size_bytes
    windows = {
        f"window{i}": Glm54WindowLayerConfig(
            spec=spec, manager_config=SlidingWindowManager.config(sliding_window=128), source_layer_name=f"attn{i}"
        )
        for i in range(capacity + 1)
    }
    assert not Glm54HiSparseLayout.matches([spec, expanded])
    assert Glm54HiSparseLayout.matches([spec, expanded], windows)
    planner = get_hisparse_layout([spec, expanded], windows)
    groups = [
        KVCacheGroup.from_layers(
            {"indexer": FullAttentionManager.layer_config(expanded)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        ),
        KVCacheGroup.from_layers(windows),
    ]
    adapted = planner.adapt_groups(runtime, groups)
    assert adapted[0] is groups[0]
    assert len(adapted) == 3
    for window in adapted[1:]:
        assert window.manager_config.params.sliding_window == window.block_size == 128
        assert all(layer is spec for layer in window.kv_cache_specs.values())
        assert window.manager_config.params.extra_retained_tokens == (1796 if retain else 0)
        if retain:
            assert window.sliding_window_reach == 1796 + 127
            mask = window.manager_cls.reachable_block_mask(
                start_block=0,
                end_block=14,
                alignment_tokens=1792,
                block_size=128,
                manager_config=window.manager_config,
                retention_interval=0,
                reachable_boundaries=(1792,),
            )
            assert mask == [False] * 13 + [True]
    assert planner.get_pd_window_alignment(runtime, groups) == (1792 if retain else 0)


@pytest.mark.parametrize(
    ("backend", "supported_backends", "error"),
    [
        ("memcache", ("memcache",), None),
        ("mooncake", ("memcache", "mooncake"), None),
        ("mooncake", ("memcache",), "requires the memcache backend"),
        ("memcache", None, "requires an explicitly supported backend"),
    ],
)
def test_layerwise_offload_budget_uses_one_block_backing(monkeypatch, backend, supported_backends, error):
    runtime = make_runtime()
    runtime.model_config.hf_text_config = SimpleNamespace(model_type="test_cache_reuse_model")
    runtime.cache_config = SimpleNamespace(
        num_gpu_blocks_override=None,
        prefix_cache_retention_interval=0,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
    )
    runtime.model_config.get_total_num_hidden_layers = lambda: 4
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"backend": backend, "use_layerwise": True, "layerwise_num_shared_buffers": 1},
    )
    builder = AscendKVCacheConfigBuilder()
    spec = generic_specs()["layer.a"]
    layers = {f"model.layers.{layer}.attn": spec for layer in range(4)}
    from vllm.v1.kv_cache_interface import KVCacheGroup

    groups = [KVCacheGroup.from_layers(make_layer_cache_configs(layers))]
    rules = {FullAttentionSpec: True}
    kwargs = {} if supported_backends is None else {"supported_backends": supported_backends}
    policy = cache_planner.CacheReusePolicy(spec_reuse_rules=rules, **kwargs)
    monkeypatch.setattr(builder_module, "get_cache_reuse_policy", lambda _: policy)
    monkeypatch.setattr(cache_planner, "get_cache_reuse_policy", lambda _: policy)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            builder._get_pool_bytes_per_block(runtime, groups)
        return

    backing_bytes_per_block = builder._get_pool_bytes_per_block(runtime, groups)
    assert backing_bytes_per_block is not None and backing_bytes_per_block == 2 * spec.page_size_bytes
    native_config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert native_config.num_blocks == 3
    assert get_layerwise_reuse_backing_bytes(native_config) == 3 * backing_bytes_per_block
    assert LAYERWISE_REUSE_BACKING_BYTES not in runtime.kv_transfer_config.kv_connector_extra_config


def test_glm_next_layout_takes_precedence_over_ascend_grouping(monkeypatch):
    specs = generic_specs()
    sentinel = [KVCacheGroupSpec(["layer.a"], specs["layer.a"])]
    glm_mock = Mock(return_value=sentinel)
    ascend_mock = Mock()
    monkeypatch.setattr(builder_module, "is_glm5_next_cache_spec", lambda spec: True)
    monkeypatch.setattr(builder_module, "get_glm5_next_kv_cache_groups", glm_mock)
    monkeypatch.setattr(builder_module, "group_and_unify_kv_cache_specs", ascend_mock)
    result = AscendKVCacheConfigBuilder().get_kv_cache_groups(make_runtime(), builder_inputs(specs))
    assert [get_group_layer_layouts(group) for group in result] == [{"layer.a": specs["layer.a"]}]
    ascend_mock.assert_not_called()


def test_ascend_layout_takes_precedence_over_kimi_dspark(monkeypatch):
    sentinel = [KVCacheGroupSpec(["tuple"], generic_specs()["layer.a"])]
    ascend_mock = Mock(return_value=sentinel)
    kimi_mock = Mock(return_value=None)
    monkeypatch.setattr(builder_module, "is_glm5_next_cache_spec", lambda spec: False)
    monkeypatch.setattr(builder_module, "is_deepseek_v41_cache", lambda spec: True)
    monkeypatch.setattr(builder_module, "group_layer_configs", ascend_mock)
    monkeypatch.setattr(builder_module, "_get_kimi_k3_dspark_mixed_kv_cache_groups", kimi_mock)
    inputs = builder_inputs(generic_specs())
    assert AscendKVCacheConfigBuilder().get_kv_cache_groups(make_runtime(), inputs) is sentinel
    ascend_mock.assert_called_once_with(inputs)
    kimi_mock.assert_not_called()


def test_turboquant_groups_use_packed_pool_bytes():
    tq_spec = AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=SLOT_BYTES,
        dtype=torch.uint8,
        cache_dtype_str=TURBOQUANT_CACHE_DTYPE,
        model_version="deepseek_v4",
    )
    lc = SlidingWindowManager.layer_config(tq_spec, sliding_window=128)
    # A PP rank with only identical SWA layers has a single distinct layout and no MLA group.
    groups = [KVCacheGroup.from_layers({"l0": lc, "l1": lc})]
    builder = AscendKVCacheConfigBuilder()
    assert tq_cache.uses_turboquant_groups(groups)
    pool_bytes = builder._get_pool_bytes_per_block(make_runtime(), groups)
    assert pool_bytes == tq_cache.pool_bytes_per_block(groups)
    assert pool_bytes >= sum(spec.page_size_bytes for spec in groups[0].kv_cache_specs.values())
    runtime = make_runtime()
    runtime.cache_config = SimpleNamespace(prefix_cache_retention_interval=4096)
    config = place_deepseek_v4_cache(runtime, groups, num_blocks=3)
    assert config.num_blocks == 3 and config.prefix_cache_retention_interval == 4096
    assert config.kv_cache_tensors == tq_cache.cache_config(groups, num_blocks=3)[1]
    native_config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert native_config.kv_cache_tensors == config.kv_cache_tensors
    assert native_config.kv_cache_groups == groups


@pytest.mark.parametrize("override", [None, 11])
def test_core_applies_capacity_and_converges_worker_layouts(monkeypatch, override):
    builder = AscendKVCacheConfigBuilder()
    config = make_runtime()
    config.cache_config = SimpleNamespace(
        num_gpu_blocks_override=override, prefix_cache_retention_interval=None, enable_extensible_kv_cache=False
    )
    config.model_config.original_max_model_len = config.model_config.max_model_len = 16
    config.max_in_flight_tokens = config.model_config.max_model_len
    config.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, decode_context_parallel_size=1, max_dcp_size=1, pipeline_parallel_size=1
    )
    spec = LegacyMLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, model_version="deepseek_v4"
    )
    from vllm.v1.kv_cache_interface import KVCacheGroup

    specs = make_layer_cache_configs({"target": spec})
    groups = [KVCacheGroup.from_layers(specs)]
    monkeypatch.setattr(upstream_builder_module, "get_kv_cache_config_builder", lambda _: builder)
    if hasattr(kv_cache_planning, "get_kv_cache_config_builder"):
        monkeypatch.setattr(kv_cache_planning, "get_kv_cache_config_builder", lambda _: builder)
    p = builder._get_pool_bytes_per_block(config, groups)
    config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC
    scheduler, results = kv_cache_planning.plan_kv_cache(config, [specs, specs], [100 * p, 80 * p], groups)
    assert not scheduler.kv_cache_tensors
    assert scheduler.kv_cache_groups == groups
    assert scheduler.num_blocks == results[0].num_blocks
    expected_n = override if override is not None else 80
    expected = builder.get_kv_cache_config_from_groups(config, groups, expected_n)
    assert [result.num_blocks for result in results] == [expected_n, expected_n]
    assert all(result.kv_cache_tensors == expected.kv_cache_tensors for result in results)
    # A later materialization follows Core's current N without reapplying override.
    config.cache_config.num_gpu_blocks_override = 99
    replanned = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    assert replanned.num_blocks == 3
    assert {tensor.size for tensor in replanned.kv_cache_tensors} == {3 * p}


def test_planner_sets_zeroing_when_one_pipeline_stage_needs_it(monkeypatch):
    from vllm.v1.kv_cache_interface import KVCacheGroup

    builder = AscendKVCacheConfigBuilder()
    config = make_runtime()
    config.cache_config = SimpleNamespace(
        num_gpu_blocks_override=None,
        prefix_cache_retention_interval=None,
        enable_extensible_kv_cache=False,
        kv_cache_layout=KVCacheLayout.LBNHC,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
    )
    config.model_config.original_max_model_len = config.model_config.max_model_len = 16
    config.max_in_flight_tokens = config.model_config.max_model_len
    config.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, decode_context_parallel_size=1, max_dcp_size=1, pipeline_parallel_size=2
    )
    attention = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32)
    mamba = MambaSpec(block_size=16, shapes=((2, 16),), dtypes=(torch.float32,))
    first = make_layer_cache_configs({"attn": attention})
    second = make_layer_cache_configs({"linear": mamba})
    groups = [KVCacheGroup.from_layers(first), KVCacheGroup.from_layers(second)]
    assert not any(isinstance(layer.spec, MambaSpec) for layer in first.values())
    assert any(isinstance(layer.spec, MambaSpec) for layer in second.values())
    monkeypatch.setattr(upstream_builder_module, "get_kv_cache_config_builder", lambda _: builder)
    if hasattr(kv_cache_planning, "get_kv_cache_config_builder"):
        monkeypatch.setattr(kv_cache_planning, "get_kv_cache_config_builder", lambda _: builder)
    # Stub placement and memory accounting so the test only asserts the flag
    # planning resolves from every stage's projected groups.
    monkeypatch.setattr(builder, "_get_pool_bytes_per_block", lambda *args, **kwargs: 16)
    monkeypatch.setattr(kv_cache_planning, "_max_memory_usage_bytes_from_groups", lambda *args, **kwargs: 0)

    def stage_config(_vllm_config, stage_groups, num_blocks):
        return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=list(stage_groups))

    monkeypatch.setattr(builder, "get_kv_cache_config_from_groups", stage_config)
    scheduler, workers = kv_cache_planning.plan_kv_cache(
        config,
        [first, second],
        [64 * 16, 64 * 16],
        groups,
    )
    # Only the second PP stage holds a Mamba layer; planning owns the flag.
    assert scheduler.needs_kv_cache_zeroing
    assert [worker.has_mamba_layers for worker in workers] == [False, True]
    assert [worker.needs_kv_cache_zeroing for worker in workers] == [True, True]


def test_multi_group_pool_bytes_follow_hardware_and_model_type(monkeypatch):
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    attn_spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, head_size_v=4, dtype=torch.float16)
    uniform_mamba = MambaSpec(block_size=2, shapes=((2, 4),), dtypes=(torch.float32,))
    mismatched_mamba = MambaSpec(block_size=2, shapes=((4, 4),), dtypes=(torch.float32,))
    assert attn_spec.page_size_bytes == uniform_mamba.page_size_bytes

    def _groups(first_name, first_spec, second_name, second_spec):
        return [
            KVCacheGroup.from_layers(make_layer_cache_configs({first_name: first_spec})),
            KVCacheGroup.from_layers(make_layer_cache_configs({second_name: second_spec})),
        ]

    uniform_groups = _groups("attn", attn_spec, "linear_attn", uniform_mamba)
    mismatched_groups = _groups("attn", attn_spec, "linear_attn", mismatched_mamba)
    legacy_groups = _groups("encoder_attn", attn_spec, "decoder_attn", attn_spec)

    runtime = make_runtime()
    runtime.cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC)
    runtime.kv_transfer_config = None
    builder = AscendKVCacheConfigBuilder()

    for device_type, model_type, groups, expected in (
        (AscendDeviceType.A3, "qwen3_5_text", mismatched_groups, None),
        (AscendDeviceType.A3, "cohere_asr", legacy_groups, 2 * attn_spec.page_size_bytes),
        (AscendDeviceType._310P, "qwen3_5_text", uniform_groups, None),
        (
            AscendDeviceType._310P,
            "qwen3_5_text",
            mismatched_groups,
            attn_spec.page_size_bytes + mismatched_mamba.page_size_bytes,
        ),
    ):
        runtime.model_config.hf_text_config = SimpleNamespace(model_type=model_type)
        monkeypatch.setattr(
            builder_module,
            "get_current_hardware_profile",
            lambda dt=device_type: get_hardware_profile(dt),
        )
        assert builder._get_pool_bytes_per_block(runtime, groups) == expected
