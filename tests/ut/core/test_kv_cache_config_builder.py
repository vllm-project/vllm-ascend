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
from vllm.config import KVTransferConfig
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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole, MambaSpec, MLAAttentionSpec, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup, allocate_kv_cache

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.core import kv_cache_config_builder as builder_module
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMLAAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    get_group_layout,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.hisparse.backend import AscendHiSparseBackend
from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs, prepare_hisparse_cache_views
from vllm_ascend.quantization.methods.kv_cache.turboquant import (
    SLOT_BYTES,
    TURBOQUANT_CACHE_DTYPE,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.utils import prepare_kv_cache_copy_pages


@pytest.fixture(autouse=True)
def registered_specs():
    register_all_kvcache_specs(None)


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
    runtime.parallel_config = SimpleNamespace(
        decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1
    )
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
    expected_kwargs = {"layer_configs": inputs}
    paired.assert_called_once_with(runtime, specs, **expected_kwargs)
    group_generic.assert_not_called()


def test_kimi_k31_builder_uses_paired_grouping_and_pool_accounting(monkeypatch):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "kimi_k31"
    specs = generic_specs()
    groups = [KVCacheGroupSpec(["layer.a"], specs["layer.a"])]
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
    inputs = builder_inputs(specs)
    resolved = builder.get_kv_cache_groups(runtime, inputs)
    expected_kwargs = {"layer_configs": inputs}
    paired.assert_called_once_with(runtime, specs, **expected_kwargs)
    assert [get_group_layer_layouts(group) for group in resolved] == [{"layer.a": specs["layer.a"]}]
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
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager

    if vllm_version_is("0.35.0"):
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseSourceManager as HiSparseHostManager
    else:
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager, HiSparseHostManager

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


@pytest.mark.parametrize("method", ["ngram", "ngram_gpu"])
def test_hybrid_hisparse_reserves_verify_rows_with_ngram(method):
    runtime = make_hisparse_runtime("kimi_k31")
    specs = {
        **sparse_attention_specs(),
        "state": MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,)),
    }
    builder = AscendKVCacheConfigBuilder()
    target_groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    runtime.speculative_config = SimpleNamespace(
        method=method,
        num_speculative_tokens=1,
        max_num_new_slots_for_drafting=0,
        parallel_drafting=False,
        draft_model_config=runtime.model_config,
    )
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(specs))

    host, indexer, resident, hot, *states = groups
    base_host, base_indexer, base_resident, base_hot, *base_states = target_groups
    assert (host, indexer, resident, states) == (base_host, base_indexer, base_resident, base_states)
    assert base_hot.manager_config.params.blocks_per_request == 32
    assert hot == replace(base_hot, manager_config=base_hot.manager_config.replace_params(blocks_per_request=48))


@pytest.mark.parametrize("method", [None, "ngram", "ngram_gpu"])
def test_hybrid_hisparse_rejects_draft_caches(method):
    runtime = make_hisparse_runtime("kimi_k31")
    specs = sparse_attention_specs()
    specs["state"] = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    inputs = builder_inputs(specs)
    inputs["draft"] = replace(inputs["main"], is_draft=True)
    if method is not None:
        runtime.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=1)

    with pytest.raises(ValueError, match="does not support draft caches"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)


@pytest.mark.parametrize("method", ["dspark", "mtp", "eagle"])
def test_hybrid_hisparse_rejects_other_speculative_methods(method):
    runtime = make_hisparse_runtime("kimi_k31")
    runtime.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=1)
    specs = {
        **sparse_attention_specs(),
        "state": MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,)),
    }

    with pytest.raises(ValueError, match=rf"only supports ngram and ngram_gpu speculative decoding, got '{method}'"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, builder_inputs(specs))


def test_hybrid_hisparse_rejects_unsupported_attention():
    runtime = make_hisparse_runtime("kimi_k31")
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    specs = {**sparse_attention_specs(), "state": state, **generic_specs()}

    with pytest.raises(ValueError, match=r"Unsupported cache spec in Ascend hybrid SFA HiSparse: layer\.a"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, builder_inputs(specs))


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
    device_suffix = "resident" if vllm_version_is("0.35.0") else "device"
    for suffix, role_groups in ((device_suffix, pages[: len(expected_sizes)]), ("hot", pages[len(expected_sizes) :])):
        assert [len(group.layer_names) for group in role_groups] == expected_sizes
        assert [name for group in role_groups for name in group.layer_names] == [
            f"{name}.hisparse_{suffix}" for name in layer_names
        ]


def _hybrid_c8_inputs(num_layers, num_states, state_bytes, max_len, dtype, *, apc=True):
    runtime = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    runtime.model_config.max_model_len = max_len
    runtime.cache_config.enable_prefix_caching = apc
    runtime.cache_config.mamba_block_size = 128
    runtime.cache_config.num_gpu_blocks_override = None
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 8}
    )
    sparse = sparse_attention_specs()
    sparse["indexer"] = replace(
        sparse["indexer"], dtype=dtype, scale_dtype=torch.float16 if dtype == torch.int8 else torch.float32
    )
    sparse = align_hisparse_indexer_specs(sparse)
    inputs = builder_inputs({f"{name}.{i}": spec for i in range(num_layers) for name, spec in sparse.items()})
    state = MambaSpec(block_size=128, shapes=((state_bytes,),), dtypes=(torch.uint8,))
    inputs.update(
        {f"state.{i}": MambaManager.layer_config(state, enable_prefix_caching=apc) for i in range(num_states)}
    )
    return runtime, inputs


@pytest.mark.parametrize(
    "dtype, state_bytes, max_len, apc, pages, stride_kib",
    [
        (torch.int8, 407_040, 131_072, False, 1, 410),
        # At 1024 native pages, 280 * 2050 KiB beats 701 * 820 KiB.
        (torch.float8_e4m3fn, 814_080, 131_072, False, 5, 2050),
        (torch.int8, 407_040, 131_072, True, 1, 410),
        (torch.float8_e4m3fn, 814_080, 131_072, True, 2, 820),
        (torch.float8_e4m3fn, 814_080, 1_048_576, True, 8, 3198),
        # At 16K the extra decode state costs more than packing saves.
        # vLLM 0.35 retains the latest native state without that extra block.
        (torch.float8_e4m3fn, 814_080, 16_384, True, 2 if vllm_version_is("0.35.0") else 1, 820),
        # Two more native pages reverse the result because the last
        # five-page block would have only one page of useful data.
        (torch.float8_e4m3fn, 814_080, 131_328, False, 2, 820),
    ],
)
def test_hybrid_hisparse_scores_packed_indexer(dtype, state_bytes, max_len, apc, pages, stride_kib):
    runtime, inputs = _hybrid_c8_inputs(24, 69, state_bytes, max_len, dtype, apc=apc)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.manager_cls is FullAttentionManager
    assert indexer.block_size == pages * 128
    assert indexer.page_size_bytes == pages * 24 * inputs["indexer.0"].spec.page_size_bytes
    assert _get_kv_cache_bytes_per_block(groups[1:], KVCacheLayout.BLHNC) == stride_kib * 1024
    if apc:
        config = KVCacheConfig(1, [], groups)
        sizes = resolve_kv_cache_block_sizes(config, runtime)
        assert sizes == (pages * 128, 128)
        assert resolve_cache_hit_alignment_tokens(config, runtime, *sizes) == pages * 128
    assert runtime.cache_config.block_size == runtime.cache_config.mamba_block_size == 128
    decode_hold = apc and pages > 1 and not vllm_version_is("0.35.0")
    for group in groups[2:]:
        assert group.block_size == 128
        if isinstance(next(iter(group.kv_cache_specs.values())), MambaSpec):
            assert group.manager_cls is MambaManager
            assert group.max_allocated_blocks_per_request(runtime) == 1 + apc + decode_hold
            for name, spec in group.kv_cache_specs.items():
                assert spec == inputs[name].spec

    cost = _max_memory_usage_bytes_from_groups(builder, runtime, groups)
    # Without the local connector, use the existing single-page grouping.
    runtime.kv_transfer_config = None
    baseline = builder.get_kv_cache_groups(runtime, inputs)
    assert baseline[1].block_size == runtime.cache_config.mamba_block_size == 128
    baseline_cost = _max_memory_usage_bytes_from_groups(builder, runtime, baseline)
    if pages > 1:
        assert cost < baseline_cost
    else:
        assert cost == baseline_cost


def test_hybrid_hisparse_prefix_match_unit_does_not_change_packing():
    runtime, inputs = _hybrid_c8_inputs(24, 69, 795 * 1024, 131_072, torch.float8_e4m3fn)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    runtime.cache_config.prefix_match_unit = 128
    assert builder.get_kv_cache_groups(runtime, inputs) == groups
    config = KVCacheConfig(1, [], groups)
    sizes = resolve_kv_cache_block_sizes(config, runtime)
    assert sizes == (256, 128)
    assert resolve_cache_hit_alignment_tokens(config, runtime, *sizes) == 256


def test_hybrid_hisparse_distinguishes_native_pages_from_manager_blocks():
    from vllm.v1.kv_cache_interface import KVCacheGroup

    indexer = sparse_attention_specs()["indexer"]
    with pytest.raises(ValueError, match="128-token pages"):
        align_hisparse_indexer_specs({"indexer": replace(indexer, block_size=256)})

    invalid = replace(indexer, block_size=192)
    group = KVCacheGroup.from_layers({"indexer": FullAttentionManager.layer_config(invalid)})
    with pytest.raises(ValueError, match="128-token kernel pages"):
        AscendHiSparseBackend().validate_kv_cache_config(KVCacheConfig(1, [], [group]))


def test_hybrid_hisparse_dense_retention_keeps_native_state_budget():
    runtime, inputs = _hybrid_c8_inputs(24, 69, 795 * 1024, 16384, torch.float8_e4m3fn)
    runtime.cache_config.prefix_cache_retention_interval = None
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    # No separate decode checkpoint under dense retention. Two pages win
    # even at 16K, where a third state block would favor a single page.
    assert groups[1].block_size == 256
    assert groups[-1].max_allocated_blocks_per_request(runtime) == 2
    assert runtime.cache_config.block_size == runtime.cache_config.mamba_block_size == 128


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_hybrid_hisparse_interleaves_kernel_pages_in_the_core_slab(monkeypatch, dtype):
    from vllm.v1.hisparse import layout as hisparse_layout

    # Five pages at 410 KiB fit two states per block. Keeping the original
    # 328 KiB stride would miss both the fifth page and the second state.
    runtime, inputs = _hybrid_c8_inputs(4, 32, 197 * 1024, 4096, dtype, apc=False)
    monkeypatch.setattr(hisparse_layout, "use_shared_hisparse_host_pool", lambda _: False)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    indexer = groups[1]
    assert indexer.block_size == 5 * 128
    assert [len(g.layer_names) for g in groups[4:]] == [2] * 16
    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    AscendHiSparseBackend().validate_kv_cache_config(config)
    tensor = next(t for t in config.kv_cache_tensors if "indexer.0" in t.layers)
    assert tensor.block_stride == 410 * 1024
    device = KVCacheConfig(config.num_blocks, [tensor], [indexer])
    backing = torch.zeros(tensor.size + 256, dtype=torch.int8)
    caches = allocate_kv_cache(device, torch.device("cpu"), KVCacheLayout.BLHNC, allocate=lambda _: backing[256:])
    context = {name: SimpleNamespace() for name in indexer.layer_names}
    bad_tensor = replace(tensor, block_stride=tensor.block_stride + 128)
    with pytest.raises(ValueError, match="packed HiSparse Indexer block stride"):
        prepare_hisparse_cache_views(replace(device, kv_cache_tensors=[bad_tensor]), caches, context)
    prepare_hisparse_cache_views(device, caches, context)
    if hasattr(caches, "kernel_block_sizes"):
        assert caches.kernel_block_sizes == (128,)

    # Exercise Core's manager-to-kernel mapping, including the last partial block.
    spec = indexer.kv_cache_specs["indexer.0"]
    group = AttentionGroup(AscendHiSparseIndexerBackend, indexer.layer_names, spec, 0)
    runtime.scheduler_config.max_num_seqs = 1
    monkeypatch.setattr(AscendHiSparseIndexerBackend, "get_builder_cls", lambda: Mock(requires_block_table_width=False))
    group.create_metadata_builders(runtime, torch.device("cpu"), indexer.block_size, kv_cache_group=indexer)
    table = group.map_to_kernel_block_table(torch.tensor([[2, 1, 2, 1, 2, 1, 2]], dtype=torch.int32))
    assert table.shape == (1, 35)
    assert table[0, -10:].tolist() == [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    native = inputs["indexer.0"].spec
    for i, name in enumerate(indexer.layer_names):
        key, scale = caches[name]
        assert context[name].hisparse_block_stride == 1
        assert key.shape == (15, 128, 1, 128)
        assert scale.shape == (15, 128, 1, 1)
        assert key.stride(0) == scale.stride(0) * scale.element_size() == 82 * 1024
        start = i * native.page_size_bytes
        assert key.data_ptr() == backing.data_ptr() + 256 + start
        assert scale.data_ptr() == key.data_ptr() + 128 * 128
        if hasattr(caches, "memory"):
            spans = caches.memory.layer_spans[name]
            assert [s.offset for s in spans] == [start + j * 82 * 1024 for j in range(5)]
            assert all(s.block_stride == tensor.block_stride and s.length == native.page_size_bytes for s in spans)
        key.view(torch.int8)[14].fill_(i + 1)
        scale[14].fill_(i + 1)
    for view in prepare_kv_cache_copy_pages(list(caches.values()), config.num_blocks):
        view[1].copy_(view[2])
    for i, (key, scale) in enumerate(caches.values()):
        assert torch.all(key.view(torch.int8)[9] == i + 1) and torch.all(scale[9] == i + 1)
        assert not key.view(torch.int8)[:9].any() and not scale[:9].any()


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
    groups = builder_module._get_kimi_k3_dspark_mixed_kv_cache_groups(specs)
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
    from vllm.v1.kv_cache_interface import KVCacheGroup

    tq_spec = AscendSlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=SLOT_BYTES,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str=TURBOQUANT_CACHE_DTYPE,
        model_version="deepseek_v4",
    )
    uniform = UniformTypeKVCacheSpecs.from_specs({"l0": tq_spec, "l1": tq_spec})
    groups = [KVCacheGroupSpec(layer_names=["l0", "l1"], kv_cache_spec=uniform)]
    builder = AscendKVCacheConfigBuilder()
    assert tq_cache.uses_turboquant_groups(groups)
    pool_bytes = builder._get_pool_bytes_per_block(make_runtime(), groups)
    assert pool_bytes == tq_cache.pool_bytes_per_block(groups)
    assert pool_bytes >= sum(spec.page_size_bytes for spec in uniform.kv_cache_specs.values())
    runtime = make_runtime()
    runtime.cache_config = SimpleNamespace(prefix_cache_retention_interval=4096)
    config = builder_module._get_kv_cache_config_deepseek_v4_main(runtime, groups, num_blocks=3)
    assert config.num_blocks == 3 and config.prefix_cache_retention_interval == 4096
    assert config.kv_cache_tensors == tq_cache.cache_config(groups, num_blocks=3)[1]

    # A PP rank with only identical SWA layers has a single distinct layout and no MLA group.
    native_groups = [KVCacheGroup.from_layers(make_layer_cache_configs(uniform.kv_cache_specs))]
    assert tq_cache.uses_turboquant_groups(native_groups)
    assert builder._get_pool_bytes_per_block(runtime, native_groups) == pool_bytes
    native_config = builder.get_kv_cache_config_from_groups(runtime, native_groups, num_blocks=3)
    assert native_config.kv_cache_tensors == config.kv_cache_tensors
    assert native_config.kv_cache_groups == native_groups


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
        tensor_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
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
    if vllm_version_is("0.35.0"):
        results = kv_cache_planning.get_kv_cache_configs(config, [specs, specs], [100 * p, 80 * p], groups)
    else:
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
