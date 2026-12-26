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

from tests.ut.core.test_kv_cache_config_builder import builder_inputs
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.models.glm54.attention import Glm54SFAImpl
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.config import GlmLoopTextConfig
from vllm_ascend.models.glm54.loop import LoopKVCache
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize("packed", [False, True])
def test_window_cache_merge_preserves_packed_layout(packed):
    spec = Glm54WindowCacheSpec(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=128,
        num_kv_heads=1,
        head_size=656 if packed else 576,
        dtype=torch.float8_e4m3fn if packed else torch.bfloat16,
        sliding_window=128,
        uses_packed_sfa_main_cache=packed,
    )
    merged = Glm54WindowCacheSpec.merge([spec, replace(spec, source_layer_name="model.layers.1.attn")])
    assert merged.uses_packed_sfa_main_cache is packed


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
            specs[name + ".loop_kv"] = Glm54WindowCacheSpec(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_size=128,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                sliding_window=128,
            )
    return specs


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
    return make_builder(config).get_kv_cache_groups(config, builder_inputs(specs))


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
@pytest.mark.parametrize(
    "requested,expected", [(None, KVCacheLayout.LBNHC), ("LBHNC", KVCacheLayout.LBHNC), ("BLHNC", None)]
)
@pytest.mark.parametrize("dcp_size", [1, 4])
def test_init_cache_with_replicated_window(monkeypatch, requested, expected, dcp_size):
    config = make_config()
    assert type(make_builder(config)) is AscendKVCacheConfigBuilder
    config.kv_transfer_config = None
    config.cache_config.kv_cache_layout = None
    config.cache_config.enable_extensible_kv_cache = False
    config.num_reprefillable_tokens = 0
    config.max_in_flight_tokens = 256
    config.model_config.original_max_model_len = config.model_config.max_model_len
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.tensor_parallel_size = config.parallel_config.decode_context_parallel_size = dcp_size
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
    layers = builder_inputs(specs)
    layers[window.layer_name] = window.get_kv_cache_config(config)
    backends = config.model_config.hf_text_config.get_ascend_mla_backends()
    layouts = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    if expected is None:
        with pytest.raises(ValueError, match="BLHNC"):
            resolve_kv_cache_layout(config, layouts, layers.values())
        return
    assert resolve_kv_cache_layout(config, layouts, layers.values()) is expected

    groups = kv_cache_planning.get_global_kv_cache_groups(config, [layers])
    cost = sum(spec.page_size_bytes for spec in specs.values())
    _, (plan,) = kv_cache_planning.plan_kv_cache(config, [layers], [16 * cost], groups)
    full, sliding = plan.kv_cache_groups
    assert full.dcp_sharded and not sliding.dcp_sharded
    assert sliding.manager_cls is SlidingWindowManager
    assert plan.kv_cache_layout == expected.name
    assert plan.num_blocks == 16
    assert plan.kv_cache_tensors[0].layers == [source.layer_name, window.layer_name]


@pytest.mark.skipif(
    not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts"),
    reason="vLLM 0.35.0 resolves layouts before consulting the platform builder",
)
def test_replicated_draft_keeps_default_layout_restrictions():
    config = make_config()
    specs = make_specs(layers=1, loop_layers=())
    specs["model.layers.1.attn"] = replace(specs["model.layers.0.attn"], dcp_sharded=False, is_draft=True)
    layers = tuple(builder_inputs(specs).values())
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
    original = make_specs()
    specs = {}
    for name, spec in original.items():
        index = int(name.split(".")[2])
        if isinstance(spec, Glm54WindowCacheSpec):
            name = f"model.layers.{index + 2}.attn"
            spec = replace(spec, source_layer_index=index)
        elif index >= 4:
            name = name.replace(f"layers.{index}.", f"layers.{index + 2}.")
        specs[name] = spec
    config = make_config()
    groups = make_groups(config, specs)
    assert set(groups[1].layer_names) == {"model.layers.4.attn", "model.layers.5.attn"}
    plan = make_builder(config).get_kv_cache_config_from_groups(config, groups, 8)
    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners["model.layers.4.attn"] == owners["model.layers.2.attn"]
    assert owners["model.layers.5.attn"] == owners["model.layers.3.attn"]
    assert len({owners[name] for name in groups[0].layer_names}) == len(groups[0].layer_names)
    # An exact read dependency must not silently fall back to a matching numeric index.
    first_window = specs["model.layers.4.attn"]
    for invalid in (
        replace(first_window, source_layer_index=99),
        replace(first_window, source_layer_name="other.layers.2.attn"),
    ):
        with pytest.raises(ValueError, match="no physical attention owner"):
            make_groups(config, {**specs, "model.layers.4.attn": invalid})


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

    # A fresh builder must use the grouped plan without reselecting from specs.
    monkeypatch.delattr(Glm54WindowCacheSpec, "ascend_layout_policy")
    cost = _pool_bytes_per_block_from_builder(make_builder(config), config, groups)
    plan = make_builder(config).get_kv_cache_config_from_groups(config, groups, 8)
    assert cost == specs[owner].page_size_bytes
    (tensor,) = plan.kv_cache_tensors
    assert tensor.layers == [owner, window]
    assert tensor.size == 8 * cost


def test_later_cycles_in_one_group_do_not_share_an_allocation():
    specs = make_specs(layers=3, loop_layers=(2,))
    window_spec = specs.pop("model.layers.2.loop_kv")
    source = "model.layers.2.attn"
    windows = ("model.layers.3.attn", "model.layers.4.attn")
    for name in windows:
        specs[name] = replace(window_spec, source_layer_name=source)
    config = make_config()
    groups = make_groups(config, specs)
    assert groups[1].source_layers == dict.fromkeys(windows, source)
    assert groups[1].backing_layers == {windows[0]: source}
    builder = make_builder(config)
    cost = sum(spec.page_size_bytes for spec in specs.values()) - window_spec.page_size_bytes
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
    specs = make_specs()
    specs["model.layers.3.loop_kv"] = replace(specs["model.layers.3.loop_kv"], sliding_window=256)
    groups = make_groups(make_config(), dict(reversed(list(specs.items()))))
    assert len(groups) == 3
    assert [next(iter(group.kv_cache_specs.values())).sliding_window for group in groups[1:]] == [128, 256]
    assert set(groups[1].layer_names) == {"model.layers.2.loop_kv"}
    assert set(groups[2].layer_names) == {"model.layers.3.loop_kv"}


def allocate_worker_cache(monkeypatch, specs, num_blocks, layout=KVCacheLayout.LBNHC):
    config = make_config()
    config.kv_transfer_config = None
    builder = make_builder(config)
    groups = builder.get_kv_cache_groups(config, builder_inputs(specs))
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    layers = {}
    sfa_backend, indexer_backend = config.model_config.hf_text_config.get_ascend_mla_backends()
    for name, spec in specs.items():
        backend = indexer_backend if isinstance(spec, AscendSFAIndexerCacheSpec) else sfa_backend
        layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *args: layers)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: {})
    return attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), layout, [128] * len(groups))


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
    spec = make_specs()["model.layers.2.loop_kv"]
    assert spec.num_retained_tokens == 127
    config = SlidingWindowManager.config(sliding_window=spec.sliding_window)
    assert SlidingWindowManager.max_admission_blocks(config, spec.block_size, 32, 1024) == 3
    assert SlidingWindowManager.max_admission_blocks(config, spec.block_size, 256, 4096) == 4


def test_window_manager_recycles_pages_without_reusing_live_full_ids():
    specs = make_specs()
    pool = BlockPool(num_gpu_blocks=64, enable_caching=False, hash_block_size=128)
    inputs = builder_inputs(specs)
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
        elif isinstance(spec, Glm54WindowCacheSpec):
            specs[name] = replace(spec, head_size=656, dtype=dtype, uses_packed_sfa_main_cache=True)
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
    groups = builder.get_kv_cache_groups(config, builder_inputs(specs))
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
    layers = builder_inputs(make_specs())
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
