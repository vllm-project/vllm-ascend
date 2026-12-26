# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm import envs as vllm_envs
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_config_builder import KVCacheConfigBuilder
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.models.glm54.attention import Glm54SFAImpl
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig
from vllm_ascend.models.glm54.config import GlmLoopTextConfig
from vllm_ascend.models.glm54.loop import LoopKVCache
from vllm_ascend.platform import NPUPlatform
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
            layers[name] = replace(FullAttentionManager.layer_config(spec), is_draft=spec.is_draft)
    return layers


def make_config():
    text = GlmLoopTextConfig(architectures=["GlmLoopForCausalLM"])
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=text, hf_text_config=text, max_model_len=1024),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def make_builder(config):
    return resolve_obj_by_qualname(NPUPlatform.get_kv_cache_config_builder_cls(config))()


def make_groups(config, specs):
    return make_builder(config).get_kv_cache_groups(config, make_layer_configs(specs))


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
@pytest.mark.parametrize(
    "requested,expected", [(None, KVCacheLayout.LBNHC), ("LBHNC", KVCacheLayout.LBHNC), ("BLHNC", None)]
)
@pytest.mark.parametrize("dcp_size", [1, 4])
def test_init_cache_with_source_layout(monkeypatch, requested, expected, dcp_size):
    config = make_config()
    config.parallel_config.decode_context_parallel_size = dcp_size
    assert type(make_builder(config)) is AscendKVCacheConfigBuilder
    config.kv_transfer_config = None
    config.cache_config.kv_cache_layout = None
    config.cache_config.enable_extensible_kv_cache = False
    config.num_reprefillable_tokens = 0
    config.max_in_flight_tokens = 256
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.tensor_parallel_size = dcp_size
    monkeypatch.setattr(
        current_platform, "get_kv_cache_config_builder_cls", NPUPlatform.get_kv_cache_config_builder_cls
    )
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", requested)

    specs = make_specs(layers=1, loop_layers=())
    indexer = "model.layers.0.indexer"
    specs[indexer] = replace(specs[indexer], sfa_dcp_replicated_indexer_size=dcp_size)
    main = specs["model.layers.0.attn"]
    source = SimpleNamespace(
        layer_name="model.layers.0.attn",
        kv_lora_rank=main.kv_lora_rank,
        qk_rope_head_dim=main.qk_rope_head_dim,
        impl=Glm54SFAImpl.__new__(Glm54SFAImpl),
        get_kv_cache_spec=lambda _: main,
    )
    window = LoopKVCache(source, "model.layers.1.attn", 128, config)
    layers = make_layer_configs(specs)
    layers[window.layer_name] = window.get_kv_cache_config(config)
    window_spec = layers[window.layer_name].spec
    if dcp_size == 1:
        assert window_spec is main
    else:
        assert main.dcp_sharded and window_spec == replace(main, dcp_sharded=False)
    assert window_spec.page_size_bytes == main.page_size_bytes == 128 * 576 * 2
    backends = config.model_config.hf_text_config.get_ascend_mla_backends()
    layouts = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    if expected is None:
        with pytest.raises(ValueError, match="BLHNC"):
            resolve_kv_cache_layout(config, layouts, layers.values())
        return
    assert resolve_kv_cache_layout(config, layouts, layers.values()) is expected

    workers = [layers.copy() for _ in range(dcp_size)]
    groups = kv_cache_planning.get_global_kv_cache_groups(config, workers)
    cost = sum(spec.page_size_bytes for spec in specs.values())
    _, plans = kv_cache_planning.plan_kv_cache(config, workers, [16 * cost] * dcp_size, groups)
    assert len(plans) == dcp_size
    plan = plans[0]
    full, sliding = plan.kv_cache_groups
    assert full.dcp_sharded
    assert sliding.dcp_sharded == (dcp_size == 1)
    assert sliding.manager_cls is SlidingWindowManager
    assert sliding.source_layers == {window.layer_name: source.layer_name}
    assert plan.kv_cache_layout == expected.name
    assert plan.num_blocks == 16
    if dcp_size == 1:
        assert plan.kv_cache_tensors[0].layers == [source.layer_name, window.layer_name]
        return

    # Check the final placements published to Core, including the native
    # positive layer strides of the replicated window and sharded history.
    placements: dict[str, tuple[int, int, int]] = {}
    layer_spans = type(plan).layer_spans

    def capture_placements(self, layout):
        for tensor in self.kv_cache_tensors:
            for i, name in enumerate(tensor.layers):
                placements[name] = (
                    tensor.offset + i * tensor.layer_stride,
                    tensor.block_stride,
                    tensor.layer_stride,
                )
        return layer_spans(self, layout)

    monkeypatch.setattr(type(plan), "layer_spans", capture_placements)
    page = main.page_size_bytes
    for worker_plan in plans:
        placements.clear()
        caches = allocate_plan(monkeypatch, config, worker_plan, expected)
        assert (
            placements[source.layer_name] == placements[window.layer_name] == (0, page, worker_plan.num_blocks * page)
        )
        assert placements[indexer][0] == worker_plan.num_blocks * page
        assert caches.memory.layer_spans[source.layer_name] == caches.memory.layer_spans[window.layer_name]
        for history, swa in zip(caches[source.layer_name], caches[window.layer_name], strict=True):
            assert history.data_ptr() == swa.data_ptr()
            history[1].fill_(3)
            swa[2].fill_(7)
            assert torch.all(history[1] == 3)
            assert torch.all(swa[2] == 7)


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
def test_replicated_draft_keeps_default_layout_restrictions():
    config = make_config()
    config.parallel_config.decode_context_parallel_size = 4
    specs = make_specs(layers=1, loop_layers=())
    specs["model.layers.1.attn"] = replace(specs["model.layers.0.attn"], dcp_sharded=False, is_draft=True)
    layers = tuple(make_layer_configs(specs).values())
    with pytest.raises(ValueError, match="block-outer"):
        make_builder(config).filter_kv_cache_layouts(config, [KVCacheLayout.LBNHC], layers)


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


def test_expanded_window_slots_alias_only_their_first_cycle_owners():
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
    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners["model.layers.4.attn"] == owners["model.layers.2.attn"]
    assert owners["model.layers.5.attn"] == owners["model.layers.3.attn"]
    assert len({owners[name] for name in groups[0].layer_names}) == len(groups[0].layer_names)
    # An exact read dependency must not silently fall back to a matching numeric index.
    first_window = layers["model.layers.4.attn"]
    for invalid in ("model.layers.99.attn", "other.layers.2.attn", "model.layers.5.attn"):
        with pytest.raises(ValueError, match="no physical attention owner"):
            builder.get_kv_cache_groups(
                config, {**layers, "model.layers.4.attn": replace(first_window, source_layer_name=invalid)}
            )


def test_full_checkpoint_uses_two_retention_groups_with_native_page_sizes():
    specs = make_specs(layers=78, index_stride=4, loop_layers=tuple(range(26, 54)))
    for name in list(specs):
        if name.endswith(".indexer"):
            del specs[name]
    for index in range(78):
        if index < 3 or index % 4 == 2:
            specs[f"model.layers.{index}.indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            )
    config = make_config()
    groups = make_groups(config, specs)
    assert [len(group.layer_names) for group in groups] == [99, 28]
    assert {spec.page_size_bytes for spec in specs.values()} == {144 * 1024, 32 * 1024}
    assert _pool_bytes_per_block_from_builder(make_builder(config), config, groups) == (78 * 144 + 21 * 32) * 1024
    plan = make_builder(config).get_kv_cache_config_from_groups(config, groups, 8)
    assert len(plan.kv_cache_tensors) == 99
    assert sum(len(tensor.layers) == 2 for tensor in plan.kv_cache_tensors) == 28


def test_projected_groups_reuse_the_selected_layout_policy(monkeypatch):
    config = make_config()
    specs = make_specs()
    groups = make_groups(config, specs)
    # Keep one owner and its window. Core projects the specs onto the worker
    # while the group's backing map still describes the global model.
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
    (tensor,) = plan.kv_cache_tensors
    assert tensor.layers == [owner, window]
    assert tensor.size == 8 * cost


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
    assert groups[1].source_layers == dict.fromkeys(windows, source)
    assert groups[1].backing_layers == {windows[0]: source}
    cost = sum(layer.spec.page_size_bytes for layer in layers.values()) - window.spec.page_size_bytes
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == cost
    plan = builder.get_kv_cache_config_from_groups(config, groups, 8)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {8 * cost}

    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners[windows[0]] == owners[source]
    assert owners[windows[1]] != owners[source]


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
    owners = {name: slot for slot, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners.keys() == specs.keys()
    for group in groups:
        assert len({owners[name] for name in group.layer_names}) == len(group.layer_names)
    offset = 0
    for tensor in plan.kv_cache_tensors:
        assert tensor.offset == offset
        offset += plan.num_blocks * tensor.block_stride
    assert offset == 7 * cost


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
    config = make_config()
    config.kv_transfer_config = None
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, make_layer_configs(specs))
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    return allocate_plan(monkeypatch, config, plan, layout)


def allocate_plan(monkeypatch, config, plan, layout):
    specs = {name: spec for group in plan.kv_cache_groups for name, spec in group.kv_cache_specs.items()}
    layers = {}
    sfa_backend, indexer_backend = config.model_config.hf_text_config.get_ascend_mla_backends()
    for name, spec in specs.items():
        backend = indexer_backend if isinstance(spec, AscendSFAIndexerCacheSpec) else sfa_backend
        layers[name] = config.compilation_config.static_forward_context.get(
            name, SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
        )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *args: layers)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: {})
    return attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), layout, [128] * len(plan.kv_cache_groups))


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_shared_backings_preserve_live_first_pass_pages(monkeypatch, layout):
    sizes = []

    def allocate(size, alignment, device):
        sizes.append(size)
        return torch.zeros(size, dtype=torch.int8)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    caches = allocate_worker_cache(monkeypatch, make_specs(), 8, layout)
    assert sizes == [983040 * 8]
    first, _ = caches["model.layers.2.attn"]
    second, _ = caches["model.layers.2.loop_kv"]
    assert first.data_ptr() == second.data_ptr()
    first[2].fill_(3)
    saved = first[2].clone()
    second[4].fill_(7)
    torch.testing.assert_close(first[2], saved)
    assert second[4, 0, 0, 0] == 7
    assert first.is_contiguous() and second.is_contiguous()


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
        main = caches[f"model.layers.{index}.attn"]
        assert main[0].data_ptr() == latent.data_ptr() and main[1].data_ptr() == rope.data_ptr()


def test_shared_window_rejects_a_different_component_layout(monkeypatch):
    specs = make_specs()
    name = "model.layers.2.loop_kv"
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
    main, window = "model.layers.2.attn", "model.layers.2.loop_kv"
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
