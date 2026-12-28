# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm import envs as vllm_envs
from vllm.config import KVTransferConfig
from vllm.config.attention import HiSparseConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_config_builder import KVCacheConfigBuilder
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import HiSparseHotPageSpec as HiSparseHotSpec
from vllm.v1.kv_cache_interface import HiSparsePageSpec as HiSparseResidentSpec
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheGroupRole,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.models.glm54.attention import Glm54SFAImpl
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig
from vllm_ascend.models.glm54.config import GlmLoopTextConfig
from vllm_ascend.models.glm54.loop import LoopKVCache
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils


def make_specs(layers=6, index_stride=2, loop_layers=(2, 3)):
    specs = {}
    for index in range(layers):
        name = f"model.layers.{index}"
        specs[name + ".attn"] = AscendMLAAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, kv_lora_rank=512, qk_rope_head_dim=64
        )
        if index % index_stride == 0:
            specs[name + ".indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            )
        if index in loop_layers:
            specs[name + ".loop_kv"] = specs[name + ".attn"]
    return specs


def make_layer_configs(specs):
    layers = {}
    for name, spec in specs.items():
        if name.endswith(".loop_kv"):
            layers[name] = Glm54WindowLayerConfig(
                manager_config=SlidingWindowManager.config(sliding_window=128),
                spec=spec,
                source_layer_name=name.removesuffix(".loop_kv") + ".attn",
            )
        else:
            layers[name] = replace(FullAttentionManager.layer_config(spec), is_draft=getattr(spec, "is_draft", False))
    return layers


def make_config(layout=KVCacheLayout.LBNHC):
    text = GlmLoopTextConfig(architectures=["GlmLoopForCausalLM"])
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=text, hf_text_config=text, max_model_len=1024),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def layer_offsets(plan):
    return {
        name: tensor.offset + idx * tensor.layer_stride
        for tensor in plan.kv_cache_tensors
        for idx, name in enumerate(tensor.layers)
    }


def make_builder(config):
    return resolve_obj_by_qualname(NPUPlatform.get_kv_cache_config_builder_cls(config))()


def make_groups(config, specs):
    return make_builder(config).get_kv_cache_groups(config, make_layer_configs(specs))


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
@pytest.mark.parametrize(
    "requested,expected", [(None, KVCacheLayout.LBNHC), ("LBHNC", KVCacheLayout.LBHNC), ("BLHNC", KVCacheLayout.BLHNC)]
)
def test_init_cache_with_source_layout(monkeypatch, requested, expected):
    config = make_config(expected)
    assert type(make_builder(config)) is AscendKVCacheConfigBuilder
    config.kv_transfer_config = None
    config.cache_config.kv_cache_layout = None
    config.cache_config.enable_extensible_kv_cache = False
    config.num_reprefillable_tokens = 0
    config.max_in_flight_tokens = 256
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.tensor_parallel_size = 1
    monkeypatch.setattr(
        current_platform, "get_kv_cache_config_builder_cls", NPUPlatform.get_kv_cache_config_builder_cls
    )
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", requested)

    specs = make_specs(layers=1, loop_layers=())
    main = specs["model.layers.0.attn"]
    backends = config.model_config.hf_text_config.get_ascend_mla_backends()
    source = SimpleNamespace(
        layer_name="model.layers.0.attn",
        kv_lora_rank=main.kv_lora_rank,
        qk_rope_head_dim=main.qk_rope_head_dim,
        impl=Glm54SFAImpl.__new__(Glm54SFAImpl),
        get_attn_backend=lambda: backends[0],
        get_kv_cache_spec=lambda _: main,
    )
    window = LoopKVCache(source, "model.layers.1.attn", 128, config)
    layers = make_layer_configs(specs)
    layers[window.layer_name] = window.get_kv_cache_config(config)
    assert layers[window.layer_name].spec is main
    layouts = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    assert all(backend.supported_kv_cache_layouts() is None for backend in backends)
    assert resolve_kv_cache_layout(config, layouts, layers.values()) is expected

    groups = kv_cache_planning.get_global_kv_cache_groups(config, [layers])
    cost = sum(spec.page_size_bytes for spec in specs.values())
    if expected == KVCacheLayout.BLHNC:
        with pytest.raises(ValueError, match="BLHNC"):
            kv_cache_planning.plan_kv_cache(config, [layers], [16 * cost], groups)
        return
    _, (plan,) = kv_cache_planning.plan_kv_cache(config, [layers], [16 * cost], groups)
    full, sliding = plan.kv_cache_groups
    assert full.dcp_sharded == sliding.dcp_sharded == main.dcp_sharded
    assert sliding.manager_cls is SlidingWindowManager
    assert full.source_layers == {window.layer_name: source.layer_name}
    assert plan.kv_cache_layout == expected.name
    assert plan.num_blocks == 16
    assert plan.kv_cache_tensors[0].layers == [source.layer_name]
    assert plan.kv_cache_tensors[-1].layers == [window.layer_name]
    assert plan.kv_cache_tensors[0].offset == plan.kv_cache_tensors[-1].offset == 0
    caches = allocate_plan(monkeypatch, config, plan, expected)
    for main_view, window_view in zip(caches[source.layer_name], caches[window.layer_name], strict=True):
        assert main_view.data_ptr() == window_view.data_ptr()


def test_glm54_rejects_block_outer_layout_before_worker_allocation():
    config = make_config(KVCacheLayout.BLHNC)
    groups = make_groups(config, make_specs())
    with pytest.raises(ValueError, match="BLHNC"):
        make_builder(config).get_kv_cache_config_from_groups(config, groups, num_blocks=8)


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
def test_replicated_draft_keeps_default_layout_restrictions():
    config = make_config()
    specs = make_specs(layers=1, loop_layers=())
    specs["model.layers.1.attn"] = replace(specs["model.layers.0.attn"], dcp_sharded=False, is_draft=True)
    layers = tuple(make_layer_configs(specs).values())
    with pytest.raises(ValueError, match="block-outer"):
        make_builder(config).filter_kv_cache_layouts(config, [KVCacheLayout.LBNHC], layers)


@pytest.mark.parametrize(
    "model_type,dtype,scale_dtype,push",
    [
        ("glm_loop_text", torch.float8_e4m3fn, torch.float32, False),
        ("glm_loop_text", torch.int8, torch.float16, False),
        ("glm_moe_dsa", torch.float8_e4m3fn, torch.float32, False),
        ("glm_moe_dsa", torch.float8_e4m3fn, torch.float32, True),
        ("glm_moe_dsa", torch.int8, torch.float16, True),
        ("glm_loop_text", torch.float8_e4m3fn, torch.float32, True),
        ("glm_loop_text", torch.int8, torch.float16, True),
    ],
)
def test_c8_hisparse_slab_preserves_whole_indexer_pages(monkeypatch, model_type, dtype, scale_dtype, push):
    specs = {}
    indexers = {0, 1, *range(2, 78, 4)}
    for layer in range(78):
        name = f"model.layers.{layer}"
        if layer in indexers:
            specs[name + ".indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=dtype,
                scale_dim=1,
                scale_dtype=scale_dtype,
                cache_sparse_li_c8=True,
                cache_role=SparseCacheRole.INDEXER,
            )
        specs[name + ".attn"] = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=656,
            dtype=dtype,
            topk_buffer_width=2048,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=layer in indexers,
            block_stride_alignment=656,
        )
        if model_type == "glm_loop_text" and 26 <= layer < 54:
            specs[name + ".loop_kv"] = AscendMLAAttentionSpec(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_size=128,
                num_kv_heads=1,
                head_size=656,
                dtype=dtype,
                block_stride_alignment=128 * 656,
                cache_sparse_sfa_c8=True,
            )
    config = make_config()
    config.compilation_config.static_forward_context = {
        name: SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64) for name in specs
    }
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.model_config.max_model_len = 1048576 if push else 33792
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1)
    config.scheduler_config.max_num_batched_tokens = 2048
    config.max_in_flight_tokens = 2048
    config.model_config.hf_text_config = SimpleNamespace(model_type=model_type, index_topk=2048)
    config.model_config.supports_kv_cache_grouping = False
    config.cache_config.kv_cache_layout = KVCacheLayout.BLNHC
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLNHC
    config.speculative_config = None
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 12}
    )
    if push:
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"host_pool_gib": 80},
                    },
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric", "use_layerwise": True},
                    },
                ],
            },
        )
    monkeypatch.setattr("vllm.v1.hisparse.layout.use_shared_hisparse_host_pool", lambda _: False)
    builder = AscendKVCacheConfigBuilder()
    aligned = align_hisparse_indexer_specs(specs, packed_row_bytes=656)
    layout = get_hisparse_layout(specs.values(), make_layer_configs(specs))
    final = layout.finalize_specs(config, aligned)
    for name, spec in aligned.items():
        if not name.endswith(".loop_kv"):
            assert final[name] == spec
    inputs = make_layer_configs(final)
    core_groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, inputs.copy())
    (core_indexer,) = [group for group in core_groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER]
    expected_manager_size = core_indexer.block_size

    groups = builder.get_kv_cache_groups(config, inputs)
    (indexer,) = [group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER]
    manager_size = indexer.block_size
    assert manager_size == expected_manager_size
    if model_type == "glm_loop_text":
        assert manager_size > specs["model.layers.0.indexer"].block_size
    window_names = {name for name in specs if name.endswith(".loop_kv")}
    assert all(spec.block_size == manager_size for spec in indexer.kv_cache_specs.values())
    windows = [group for group in groups if window_names.intersection(group.layer_names)]
    assert sorted(name for group in windows for name in group.layer_names) == sorted(window_names)
    assert all(group.block_size == 128 for group in windows)

    stride = _pool_bytes_per_block_from_builder(builder, config, groups)
    spec = specs["model.layers.0.indexer"]
    assert stride % spec.head_size == 0
    assert stride % 656 == 0
    if model_type == "glm_moe_dsa":
        # Do not impose whole C8 pages on models without a packed window.
        native = make_layer_configs(align_hisparse_indexer_specs(specs, packed_row_bytes=656))
        native_groups = builder.get_kv_cache_groups(config, native)
        assert stride == _pool_bytes_per_block_from_builder(builder, config, native_groups)
    if manager_size > spec.block_size:
        assert stride % spec.page_size_bytes == 0
    if window_names and push:
        # Compare the entire 1M request with the Indexer alone at the native page size.
        request_bytes = kv_cache_planning._max_memory_usage_bytes_from_groups(builder, config, groups)
        native_blocks = config.model_config.max_model_len // spec.block_size
        native_stride = sum(specs[name].page_size_bytes for name in window_names)
        assert request_bytes < native_blocks * native_stride
    placement = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=32)
    assert placement.num_blocks == 32


def test_native_pages_and_indexer_ownership_survive_grouping():
    specs = make_specs()
    config = make_config()
    specs = {name: replace(spec, page_size_padded=128 * 576 * 2) for name, spec in specs.items()}
    groups = make_groups(config, specs)
    assert [len(group.layer_names) for group in groups] == [9, 2]
    specs = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
    assert {spec.page_size_bytes for spec in specs.values()} == {147456, 32768}
    assert all(spec.page_size_padded is None for spec in specs.values())
    for name in groups[0].layer_names:
        if name.endswith(".indexer"):
            assert name.removesuffix(".indexer") + ".attn" in groups[0].layer_names
    assert groups[-1].manager_cls is SlidingWindowManager
    assert groups[-1].block_size == 128
    assert _pool_bytes_per_block_from_builder(make_builder(config), config, groups) == 983040


def test_window_reads_its_source_independently_of_its_slot():
    layers = {}
    for name, layer in make_layer_configs(make_specs()).items():
        index = int(name.split(".")[2])
        if layer.manager_cls is SlidingWindowManager:
            name = f"model.layers.{index + 2}.attn"
        elif index >= 4:
            name = name.replace(f"layers.{index}.", f"layers.{index + 2}.")
        layers[name] = layer
    config = make_config()
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, layers)
    assert set(groups[1].layer_names) == {"model.layers.4.attn", "model.layers.5.attn"}
    plan = builder.get_kv_cache_config_from_groups(config, groups, 8)
    assert groups[0].source_layers == {
        "model.layers.4.attn": "model.layers.2.attn",
        "model.layers.5.attn": "model.layers.3.attn",
    }
    offsets = layer_offsets(plan)
    assert offsets["model.layers.4.attn"] == offsets["model.layers.0.attn"]
    assert offsets["model.layers.5.attn"] == offsets["model.layers.1.attn"]
    # An exact read dependency must not silently fall back to a matching numeric index.
    first_window = layers["model.layers.4.attn"]
    for invalid in ("model.layers.99.attn", "other.layers.2.attn", "model.layers.5.attn"):
        with pytest.raises(ValueError, match="no physical attention owner"):
            builder.get_kv_cache_groups(
                config, {**layers, "model.layers.4.attn": replace(first_window, source_layer_name=invalid)}
            )


@pytest.mark.parametrize("cycles, window_counts", [(2, [28]), (3, [56]), (4, [78, 6])])
def test_full_checkpoint_packs_windows_before_indexer_pages(cycles, window_counts):
    specs = make_specs(layers=78, index_stride=4, loop_layers=tuple(range(26, 54)))
    for name in list(specs):
        if name.endswith(".indexer"):
            del specs[name]
    for index in range(78):
        leader = index < 3 or index % 4 == 2
        name = f"model.layers.{index}"
        spec = replace(specs[f"{name}.attn"], is_index_group_leader=leader, topk_buffer_width=2048)
        specs[f"{name}.attn"] = spec
        if f"{name}.loop_kv" in specs:
            specs[f"{name}.loop_kv"] = spec
        if leader:
            specs[f"{name}.indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            )
    layers = make_layer_configs(specs)
    for cycle in range(2, cycles):
        for index in range(26, 54):
            layers[f"model.layers.{78 + (cycle - 2) * 28 + index - 26}.attn"] = layers[f"model.layers.{index}.loop_kv"]
    config = make_config()
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, layers)
    assert [len(group.layer_names) for group in groups] == [99, *window_counts]
    assert all(type(group) is KVCacheGroup and group.manager_cls is SlidingWindowManager for group in groups[1:])
    assert len(groups[0].source_layers) == sum(window_counts)
    cost = (78 * 144 + 21 * 32) * 1024
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == cost
    plan = builder.get_kv_cache_config_from_groups(config, groups, 8)
    # Core groups layers by spec, so leaders and followers can occupy separate regions.
    full, *windows = plan.kv_cache_groups
    assert full.kv_cache_specs["model.layers.1.attn"].is_index_group_leader
    assert not windows[0].kv_cache_specs["model.layers.27.loop_kv"].is_index_group_leader
    assert full.source_layers["model.layers.27.loop_kv"] == "model.layers.27.attn"
    offsets = layer_offsets(plan)
    mla_stride = 8 * 144 * 1024
    indexer_stride = 8 * 32 * 1024
    assert sorted(offsets[f"model.layers.{i}.attn"] for i in range(78)) == [i * mla_stride for i in range(78)]
    assert sorted(offsets[name] for name in full.layer_names if name.endswith(".indexer")) == [
        78 * mla_stride + i * indexer_stride for i in range(21)
    ]
    for window, count in zip(windows, window_counts, strict=True):
        assert sorted(offsets[name] for name in window.layer_names) == [i * mla_stride for i in range(count)]
    for tensor in plan.kv_cache_tensors:
        assert tensor.size == 8 * cost
        assert tensor.layer_stride == plan.num_blocks * tensor.block_stride > 0


def test_projected_groups_reuse_the_selected_layout_policy(monkeypatch):
    config = make_config()
    specs = make_specs()
    groups = make_groups(config, specs)
    # Keep one owner and its window. Core projects the specs onto the worker
    # while the full group keeps the global read dependencies.
    owner = "model.layers.2.attn"
    window = "model.layers.2.loop_kv"
    groups = [
        replace(
            group, kv_cache_specs={name: spec for name, spec in group.kv_cache_specs.items() if name in (owner, window)}
        )
        for group in groups
    ]

    # A fresh builder must use the grouped plan without reselecting from layers.
    monkeypatch.delattr(Glm54WindowLayerConfig, "ascend_layout_policy")
    cost = _pool_bytes_per_block_from_builder(make_builder(config), config, groups)
    plan = make_builder(config).get_kv_cache_config_from_groups(config, groups, 8)
    assert cost == specs[owner].page_size_bytes
    assert layer_offsets(plan) == {owner: 0, window: 0}
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {8 * cost}


def test_later_cycles_in_one_group_do_not_share_an_allocation():
    layers = make_layer_configs(make_specs(layers=3, loop_layers=(2,)))
    window = layers.pop("model.layers.2.loop_kv")
    source = "model.layers.2.attn"
    windows = ("model.layers.3.attn", "model.layers.4.attn")
    for name in windows:
        layers[name] = window
    config = make_config()
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, layers)
    assert groups[0].source_layers == dict.fromkeys(windows, source)
    cost = sum(layer.spec.page_size_bytes for name, layer in layers.items() if name not in windows)
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == cost
    plan = builder.get_kv_cache_config_from_groups(config, groups, 8)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {8 * cost}

    offsets = layer_offsets(plan)
    assert offsets[windows[0]] != offsets[windows[1]]


@pytest.mark.parametrize(
    "layers,index_stride,loop_layers",
    [(6, 2, (2, 3)), (7, 2, (2, 3, 4)), (8, 1, (1, 2, 3)), (78, 4, tuple(range(20, 60)))],
)
def test_every_group_has_distinct_slots_and_uses_core_block_count(layers, index_stride, loop_layers):
    specs = make_specs(layers, index_stride, loop_layers)
    config = make_config()
    groups = make_groups(config, specs)
    assert len(groups) == 2
    assert set(groups[0].layer_names) == {name for name in specs if not name.endswith(".loop_kv")}
    assert set(groups[1].layer_names) == {name for name in specs if name.endswith(".loop_kv")}
    cost = _pool_bytes_per_block_from_builder(make_builder(config), config, groups)
    plan = make_builder(config).get_kv_cache_config_from_groups(config, groups, 7)
    assert plan.num_blocks == 7
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {7 * cost}
    offsets = layer_offsets(plan)
    assert offsets.keys() == specs.keys()
    for group in groups:
        assert len({offsets[name] for name in group.layer_names}) == len(group.layer_names)
    assert all(t.layer_stride == plan.num_blocks * t.block_stride > 0 for t in plan.kv_cache_tensors)
    main, indexers, windows = plan.kv_cache_tensors
    assert main.offset == windows.offset == 0
    assert indexers.offset == len(main.layers) * main.layer_stride
    assert indexers.offset + len(indexers.layers) * indexers.layer_stride == 7 * cost


def test_grouping_depends_on_retention_and_not_registration_order():
    config = make_config()
    layers = make_layer_configs(make_specs())
    name = "model.layers.3.loop_kv"
    layers[name] = replace(layers[name], manager_config=SlidingWindowManager.config(sliding_window=256))
    groups = make_builder(config).get_kv_cache_groups(config, dict(reversed(list(layers.items()))))
    assert len(groups) == 3
    assert [group.manager_config.params.sliding_window for group in groups[1:]] == [128, 256]
    assert set(groups[1].layer_names) == {"model.layers.2.loop_kv"}
    assert set(groups[2].layer_names) == {"model.layers.3.loop_kv"}


def allocate_worker_cache(monkeypatch, specs, num_blocks, layout=KVCacheLayout.LBNHC):
    config = make_config(layout)
    config.kv_transfer_config = None
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, make_layer_configs(specs))
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    return allocate_plan(monkeypatch, config, plan, layout)


def allocate_plan(monkeypatch, config, plan, layout):
    layers = {}
    sfa_backend, indexer_backend = config.model_config.hf_text_config.get_ascend_mla_backends()
    for group in plan.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            backend = indexer_backend if isinstance(spec, AscendSFAIndexerCacheSpec) else sfa_backend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
    layers.update(config.compilation_config.static_forward_context)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *args: layers)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: {})
    return attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), layout, [128] * len(plan.kv_cache_groups))


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_mtp_cache_is_distinct_from_the_same_numbered_target_window(monkeypatch, layout):
    specs = make_specs(layers=4, loop_layers=(2,))
    draft = "mtp.model.layers.4"
    for role in ("attn", "indexer"):
        specs[f"{draft}.{role}"] = replace(specs[f"model.layers.0.{role}"], is_draft=True)
    layers = make_layer_configs(specs)
    layers["model.layers.4.attn"] = layers.pop("model.layers.2.loop_kv")
    config = make_config(layout)
    config.kv_transfer_config = None
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, layers)
    full, window = groups
    assert {f"{draft}.attn", f"{draft}.indexer"} <= set(full.layer_names)
    assert set(window.layer_names) == {"model.layers.4.attn"}
    cost = sum(spec.page_size_bytes for name, spec in specs.items() if not name.endswith(".loop_kv"))
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == cost
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    caches = allocate_plan(monkeypatch, config, plan, layout)
    assert caches[f"{draft}.attn"][0].data_ptr() != caches["model.layers.4.attn"][0].data_ptr()
    assert caches[f"{draft}.indexer"][0].data_ptr() != caches["model.layers.0.indexer"][0].data_ptr()


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_shared_backings_preserve_live_first_pass_pages(monkeypatch, layout):
    sizes = []

    def allocate(size, alignment, device):
        sizes.append(size)
        return torch.zeros(size, dtype=torch.int8)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    caches = allocate_worker_cache(monkeypatch, make_specs(), 8, layout)
    assert sizes == [983040 * 8]
    main = caches["model.layers.0.attn"]
    window = caches["model.layers.2.loop_kv"]
    for first, second in zip(main, window, strict=True):
        assert first.data_ptr() == second.data_ptr()
        assert first.is_contiguous() and second.is_contiguous()
    # Each group owns different block IDs in both the latent and RoPE planes.
    for index, (first, second) in enumerate(zip(main, window, strict=True)):
        first[2].fill_(3 + index)
        second[4].fill_(7 + index)
    for index, (first, second) in enumerate(zip(main, window, strict=True)):
        assert torch.all(first[2] == 3 + index)
        assert torch.all(second[4] == 7 + index)


def test_window_admission_keeps_the_entire_prefill_chunk():
    layer = make_layer_configs(make_specs())["model.layers.2.loop_kv"]
    assert SlidingWindowManager.max_admission_blocks(layer.manager_config, layer.spec.block_size, 32, 1024) == 3
    assert SlidingWindowManager.max_admission_blocks(layer.manager_config, layer.spec.block_size, 256, 4096) == 4


def test_window_manager_recycles_pages_without_reusing_live_full_ids():
    specs = make_specs()
    pool = BlockPool(num_gpu_blocks=64, enable_caching=False, hash_block_size=128)
    inputs = make_layer_configs(specs)
    full_input = KVCacheGroup.from_layers({"model.layers.2.attn": inputs["model.layers.2.attn"]})
    window_input = KVCacheGroup.from_layers({"model.layers.2.loop_kv": inputs["model.layers.2.loop_kv"]})
    full = FullAttentionManager(
        full_input,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=128,
    )
    window = SlidingWindowManager(
        window_input,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=1,
        scheduler_block_size=128,
        max_admission_blocks_per_request=4,
    )
    computed = 0
    for total in (256, 512, 768, 895, 903):
        window.remove_skipped_blocks("request", computed)
        full.allocate_new_blocks("request", total, total)
        window.allocate_new_blocks("request", total, total)
        full_ids = {block.block_id for block in full.req_to_blocks["request"] if not block.is_null}
        window_ids = {block.block_id for block in window.req_to_blocks["request"] if not block.is_null}
        assert not full_ids & window_ids
        assert len(window_ids) <= 4
        computed = total
    assert len(full_ids) == 8


def test_worker_reshapes_window_pages_as_split_mla(monkeypatch):
    caches = allocate_worker_cache(monkeypatch, make_specs(), 8)
    for index in (2, 3):
        latent, rope = caches[f"model.layers.{index}.loop_kv"]
        assert latent.shape == (8, 128, 1, 512)
        assert rope.shape == (8, 128, 1, 64)
        assert latent.is_contiguous() and rope.is_contiguous()
        assert rope.data_ptr() == latent.data_ptr() + latent.nbytes
        main = caches[f"model.layers.{index - 2}.attn"]
        assert main[0].data_ptr() == latent.data_ptr() and main[1].data_ptr() == rope.data_ptr()


@pytest.mark.parametrize("name", ["model.layers.2.loop_kv", "model.layers.0.attn"])
def test_shared_window_rejects_a_different_component_layout(monkeypatch, name):
    specs = make_specs()
    specs[name] = replace(specs[name], kv_lora_rank=448, qk_rope_head_dim=128)
    with pytest.raises(ValueError, match="matching component layouts"):
        allocate_worker_cache(monkeypatch, specs, 4)


@pytest.mark.parametrize(("cache_dtype", "dtype"), [("fp8", torch.float8_e4m3fn), ("int8", torch.int8)])
@pytest.mark.parametrize("indexer_replicas", [1, 4])
def test_c8_cache_preserves_native_page_sizes_and_window_aliases(monkeypatch, cache_dtype, dtype, indexer_replicas):
    specs = make_specs()
    for name, spec in specs.items():
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            specs[name] = replace(
                spec,
                dtype=dtype,
                scale_dim=1,
                scale_dtype=torch.float32,
                sfa_dcp_replicated_indexer_size=indexer_replicas,
            )
        else:
            specs[name] = replace(spec, head_size=656, dtype=dtype, cache_sparse_sfa_c8=True)
    assert {spec.page_size_bytes for spec in specs.values()} == {128 * 656, 128 * 132 * indexer_replicas}
    caches = allocate_worker_cache(monkeypatch, specs, 4)
    main, window = "model.layers.0.attn", "model.layers.2.loop_kv"
    indexer_name = "model.layers.2.indexer"
    key, scale = caches[indexer_name]
    assert key.shape == (4 * indexer_replicas, 128, 1, 128) and key.dtype == dtype
    assert scale.shape == (4 * indexer_replicas, 128, 1, 1) and scale.dtype == torch.float32
    assert scale.data_ptr() == key.data_ptr() + key.nbytes
    (rows,) = caches[window]
    assert rows.shape == (4, 128, 1, 656)
    assert rows.dtype == dtype
    assert rows.data_ptr() == caches[main][0].data_ptr()


@pytest.mark.parametrize("override", [None, 5, 99])
def test_builder_uses_the_same_native_cost_for_planning_and_materialization(override):
    specs = make_specs()
    config = make_config()
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, make_layer_configs(specs))
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.kv_transfer_config = None
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == 983040
    config.cache_config.num_gpu_blocks_override = override
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=11)
    assert plan.num_blocks == 11
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {983040 * 11}


def test_planner_charges_shared_backing_once(monkeypatch):
    config = make_config()
    config.kv_transfer_config = None
    config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC
    config.cache_config.enable_extensible_kv_cache = False
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.max_in_flight_tokens = config.model_config.max_model_len
    config.num_reprefillable_tokens = 0
    config.parallel_config.pipeline_parallel_size = config.parallel_config.tensor_parallel_size = 1
    monkeypatch.setattr(
        current_platform, "get_kv_cache_config_builder_cls", NPUPlatform.get_kv_cache_config_builder_cls
    )
    layers = make_layer_configs(make_specs())
    groups = make_builder(config).get_kv_cache_groups(config, layers.copy())
    budget = 128 * 1024 * 1024
    if hasattr(kv_cache_planning, "plan_kv_cache"):
        _, (plan,) = kv_cache_planning.plan_kv_cache(config, [layers], [budget], groups)
    else:
        (plan,) = kv_cache_planning.get_kv_cache_configs(config, [layers], [budget], groups)
    assert plan.num_blocks == 136
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {136 * 983040}


def test_disabled_hybrid_management_is_rejected():
    specs = make_specs()
    config = make_config()
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    with pytest.raises(ValueError, match="hybrid"):
        make_groups(config, specs)


def make_hisparse_config(specs, model_type="glm_loop_text"):
    architecture = "GlmLoopForCausalLM" if model_type == "glm_loop_text" else "GlmMoeDsaForCausalLM"
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture], model_type=model_type),
            max_model_len=1024,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        compilation_config=SimpleNamespace(
            static_forward_context={name: SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64) for name in specs}
        ),
    )


@pytest.mark.parametrize("use_ascend_store,use_memfabric_pd", [(False, False), (True, False), (False, True)])
def test_hisparse_groups_keep_loop_windows_on_device(monkeypatch, use_ascend_store, use_memfabric_pd):
    specs = {
        "model.layers.0.attn": MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            topk_buffer_width=2048,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
        ),
        "model.layers.0.indexer": AscendSFAIndexerCacheSpec(
            block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
        ),
        "model.layers.1.attn": AscendMLAAttentionSpec(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_size=128,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
        ),
    }
    config = make_hisparse_config(specs)
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.model_config.hf_text_config = SimpleNamespace(model_type="glm_loop_text", index_topk=2048)
    config.model_config.supports_kv_cache_grouping = False
    config.cache_config.kv_cache_layout = KVCacheLayout.BLNHC
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLNHC
    config.speculative_config = None
    host_connector = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 1},
    }
    config.kv_transfer_config = KVTransferConfig(**host_connector)
    if use_ascend_store:
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [host_connector, {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"}]
            },
        )
    if not use_memfabric_pd:
        monkeypatch.setattr("vllm.v1.hisparse.layout.use_shared_hisparse_host_pool", lambda _: False)
    else:
        from vllm.v1.hisparse import backend as core_hisparse_backend

        from vllm_ascend.platform import NPUPlatform

        config.parallel_config = SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=2,
            nnodes_within_dp=1,
            distributed_executor_backend="mp",
        )
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    host_connector,
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    },
                ]
            },
        )
        monkeypatch.setattr(core_hisparse_backend, "current_platform", NPUPlatform)

    builder = make_builder(config)
    assert type(builder) is AscendKVCacheConfigBuilder
    layers = builder_inputs(specs)
    layers["model.layers.1.attn"] = SlidingWindowManager.layer_config(specs["model.layers.1.attn"], sliding_window=128)
    groups = builder.get_kv_cache_groups(config, layers)

    host, indexer, resident, hot, window = groups
    assert host.host_resident
    if vllm_version_is("0.35.0"):
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseSourceManager as HiSparseHostManager
    else:
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseHostManager

    assert host.manager_cls is HiSparseHostManager
    assert host.layer_names == ["model.layers.0.attn"]
    assert indexer.role is KVCacheGroupRole.HISPARSE_INDEXER
    if use_ascend_store:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
            AscendStoreHiSparseResidentSpec,
        )
    resident_spec_type = AscendStoreHiSparseResidentSpec if use_ascend_store else HiSparseResidentSpec
    assert all(type(spec) is resident_spec_type for spec in resident.kv_cache_specs.values())
    assert all(isinstance(spec, HiSparseHotSpec) for spec in hot.kv_cache_specs.values())
    assert window.layer_names == ["model.layers.1.attn"] and not window.host_resident
    assert window.manager_cls is SlidingWindowManager
    placement = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=32)
    assert placement.num_blocks == 32
    assert placement.hisparse_host_num_blocks > 0
    assert placement.hisparse_shared_host_pool is use_memfabric_pd
    sizes = {tensor.size for tensor in placement.kv_cache_tensors if not tensor.host_resident}
    assert sizes == {32 * _pool_bytes_per_block_from_builder(builder, config, groups)}


@pytest.mark.parametrize("model_type", ["glm_loop_text", "glm_moe_dsa"])
def test_local_c8_hisparse_slab_preserves_whole_indexer_pages(monkeypatch, model_type):
    specs = {}
    indexers = {0, 1, *range(2, 78, 4)}
    for layer in range(78):
        name = f"model.layers.{layer}"
        if layer in indexers:
            specs[name + ".indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
                scale_dim=1,
                scale_dtype=torch.float32,
                cache_sparse_li_c8=True,
                cache_role=SparseCacheRole.INDEXER,
            )
        specs[name + ".attn"] = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=656,
            dtype=torch.float8_e4m3fn,
            topk_buffer_width=2048,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=layer in indexers,
            block_stride_alignment=656,
        )
        if 26 <= layer < 54:
            specs[name + ".loop"] = AscendMLAAttentionSpec(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_size=128,
                num_kv_heads=1,
                head_size=656,
                dtype=torch.float8_e4m3fn,
                block_stride_alignment=656,
                cache_sparse_sfa_c8=True,
            )
    config = make_hisparse_config(specs, model_type)
    config.attention_config = SimpleNamespace(hisparse_config=HiSparseConfig())
    config.model_config.max_model_len = 33792
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1)
    config.scheduler_config.max_num_batched_tokens = 2048
    config.max_in_flight_tokens = 2048
    config.model_config.hf_text_config = SimpleNamespace(model_type=model_type, index_topk=2048)
    config.model_config.supports_kv_cache_grouping = False
    config.cache_config.kv_cache_layout = KVCacheLayout.BLNHC
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLNHC
    config.speculative_config = None
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 12}
    )
    monkeypatch.setattr("vllm.v1.hisparse.layout.use_shared_hisparse_host_pool", lambda _: False)
    builder = make_builder(config)
    assert type(builder) is AscendKVCacheConfigBuilder
    layers = builder_inputs(align_hisparse_indexer_specs(specs, packed_row_bytes=656))
    for name, spec in specs.items():
        if name.endswith(".loop"):
            layers[name] = SlidingWindowManager.layer_config(spec, sliding_window=128)
    groups = builder.get_kv_cache_groups(config, layers)

    (indexer,) = [group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER]
    assert indexer.block_size == 128
    assert all(spec.block_size == 128 for spec in indexer.kv_cache_specs.values())
    window_names = {name for name in specs if name.endswith(".loop")}
    windows = [group for group in groups if window_names.intersection(group.layer_names)]
    assert sorted(name for group in windows for name in group.layer_names) == sorted(window_names)
    assert all(group.block_size == 128 for group in windows)

    stride = _pool_bytes_per_block_from_builder(builder, config, groups)
    spec = specs["model.layers.0.indexer"]
    assert stride % spec.head_size == 0
    assert stride % 656 == 0
    placement = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=32)
    assert placement.num_blocks == 32
