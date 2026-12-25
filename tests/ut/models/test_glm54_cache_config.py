# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.core.test_kv_cache_config_builder import builder_inputs
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_compat import (
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.models.glm54.cache_config import (
    Glm54WindowCacheSpec,
    allocate_glm54_cache,
    glm54_cache_config,
    glm54_cache_groups,
    glm54_pool_bytes,
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize("packed", [False, True])
def test_window_cache_merge_preserves_packed_layout(packed):
    spec = Glm54WindowCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656 if packed else 576,
        dtype=torch.float8_e4m3fn if packed else torch.bfloat16,
        sliding_window=128,
        uses_packed_sfa_main_cache=packed,
    )
    merged = Glm54WindowCacheSpec.merge([spec, replace(spec, source_layer_index=1)])
    assert merged.uses_packed_sfa_main_cache is packed


def make_specs(layers=6, index_stride=2, loop_layers=(2, 3)):
    specs = {}
    for index in range(layers):
        name = f"model.layers.{index}"
        specs[name + ".attn"] = AscendMLAAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
        )
        if index % index_stride == 0:
            specs[name + ".indexer"] = AscendSFAIndexerCacheSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            )
        if index in loop_layers:
            specs[name + ".loop_kv"] = Glm54WindowCacheSpec(
                block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, sliding_window=128
            )
    return specs


def make_config(specs):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GlmLoopForCausalLM"], model_type="glm_loop_text"),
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


def test_native_pages_and_indexer_ownership_survive_grouping():
    specs = make_specs()
    config = make_config(specs)
    specs = {name: replace(spec, page_size_padded=128 * 576 * 2) for name, spec in specs.items()}
    groups = glm54_cache_groups(config, specs)
    assert [len(group.layer_names) for group in groups] == [9, 2]
    assert {spec.page_size_bytes for spec in specs.values()} == {147456, 32768}
    assert all(spec.page_size_padded is None for spec in specs.values())
    for name in groups[0].layer_names:
        if name.endswith(".indexer"):
            assert name.removesuffix(".indexer") + ".attn" in groups[0].layer_names
    assert isinstance(groups[-1].kv_cache_spec.first_spec, SlidingWindowSpec)
    assert groups[-1].kv_cache_spec.block_size == 128
    assert glm54_pool_bytes(groups) == 983040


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
    config = make_config(specs)
    groups = glm54_cache_groups(config, specs)
    assert set(groups[1].layer_names) == {"model.layers.4.attn", "model.layers.5.attn"}
    plan = glm54_cache_config(config, groups, 8)
    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners["model.layers.4.attn"] == owners["model.layers.2.attn"]
    assert owners["model.layers.5.attn"] == owners["model.layers.3.attn"]
    assert len({owners[name] for name in groups[0].layer_names}) == len(groups[0].layer_names)
    specs["model.layers.4.attn"] = replace(specs["model.layers.4.attn"], source_layer_index=99)
    with pytest.raises(ValueError, match="no physical attention owner"):
        glm54_cache_groups(config, specs)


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
    config = make_config(specs)
    config.model_config.hf_config = SimpleNamespace(model_type="glm_loop_text")
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, builder_inputs(specs))
    assert [len(group.layer_names) for group in groups] == [99, 28]
    assert {spec.page_size_bytes for spec in specs.values()} == {144 * 1024, 32 * 1024}
    assert glm54_pool_bytes(groups) == (78 * 144 + 21 * 32) * 1024
    plan = glm54_cache_config(config, groups, 8)
    assert len(plan.kv_cache_tensors) == 99
    assert sum(len(tensor.layers) == 2 for tensor in plan.kv_cache_tensors) == 28


def test_later_cycles_in_one_group_do_not_share_an_allocation():
    specs = make_specs(layers=3, loop_layers=(2,))
    window_spec = specs.pop("model.layers.2.loop_kv")
    for slot in (3, 4):
        specs[f"model.layers.{slot}.attn"] = replace(window_spec, source_layer_index=2)
    config = make_config(specs)
    groups = glm54_cache_groups(config, specs)
    plan = glm54_cache_config(config, groups, 8)

    owners = {name: index for index, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners["model.layers.3.attn"] == owners["model.layers.2.attn"]
    assert owners["model.layers.3.attn"] != owners["model.layers.4.attn"]


@pytest.mark.parametrize(
    "layers,index_stride,loop_layers",
    [(6, 2, (2, 3)), (7, 2, (2, 3, 4)), (8, 1, (1, 2, 3)), (78, 4, tuple(range(20, 60)))],
)
def test_every_group_has_distinct_slots_and_uses_core_block_count(layers, index_stride, loop_layers):
    specs = make_specs(layers, index_stride, loop_layers)
    config = make_config(specs)
    groups = glm54_cache_groups(config, specs)
    assert len(groups) == 2
    assert set(groups[0].layer_names) == {name for name in specs if not name.endswith(".loop_kv")}
    assert set(groups[1].layer_names) == {name for name in specs if name.endswith(".loop_kv")}
    cost = glm54_pool_bytes(groups)
    plan = glm54_cache_config(config, groups, 7)
    assert plan.num_blocks == 7
    assert sum(tensor.size for tensor in plan.kv_cache_tensors) == 7 * cost
    owners = {name: slot for slot, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    assert owners.keys() == specs.keys()
    for group in groups:
        assert len({owners[name] for name in group.layer_names}) == len(group.layer_names)
    assert all(tensor.size == plan.num_blocks * tensor.block_stride for tensor in plan.kv_cache_tensors)


def test_grouping_depends_on_retention_and_not_registration_order():
    specs = make_specs()
    specs["model.layers.3.loop_kv"] = replace(specs["model.layers.3.loop_kv"], sliding_window=256)
    groups = glm54_cache_groups(make_config(specs), dict(reversed(list(specs.items()))))
    assert len(groups) == 3
    assert [group.kv_cache_spec.first_spec.sliding_window for group in groups[1:]] == [128, 256]
    assert set(groups[1].layer_names) == {"model.layers.2.loop_kv"}
    assert set(groups[2].layer_names) == {"model.layers.3.loop_kv"}


def test_shared_backings_preserve_live_first_pass_pages():
    specs = make_specs()
    config = make_config(specs)
    groups = glm54_cache_groups(config, specs)
    plan = glm54_cache_config(config, groups, 8)
    sizes = []

    def allocate(size):
        sizes.append(size)
        return torch.zeros(size, dtype=torch.int8)

    caches = allocate_glm54_cache(config, plan, allocate)
    assert sum(sizes) == sum(tensor.size for tensor in plan.kv_cache_tensors)
    assert caches["model.layers.2.attn"][0] is caches["model.layers.2.loop_kv"][0]
    first = caches["model.layers.2.attn"][0].view(torch.bfloat16).view(8, 128, 1, 512)
    second = caches["model.layers.2.loop_kv"][0].view(torch.bfloat16).view(8, 128, 1, 512)
    first[2].fill_(3)
    saved = first[2].clone()
    second[4].fill_(7)
    torch.testing.assert_close(first[2], saved)
    assert second[4, 0, 0, 0] == 7
    assert first.is_contiguous() and second.is_contiguous()


def test_window_admission_keeps_the_entire_prefill_chunk():
    spec = make_specs()["model.layers.2.loop_kv"]
    assert spec.num_retained_tokens == 127
    if vllm_version_is("0.34.0"):
        admission_blocks = spec.max_admission_blocks_per_request
    else:
        from functools import partial

        from vllm_ascend.core.kv_cache_compat import legacy_manager_config

        admission_blocks = partial(
            SlidingWindowManager.max_admission_blocks, legacy_manager_config(spec), spec.block_size
        )
    assert admission_blocks(max_in_flight_tokens=32, max_model_len=1024) == 3
    assert admission_blocks(max_in_flight_tokens=256, max_model_len=4096) == 4


def test_window_manager_recycles_pages_without_reusing_live_full_ids():
    specs = make_specs()
    pool = BlockPool(num_gpu_blocks=64, enable_caching=False, hash_block_size=128)
    full_input = specs["model.layers.2.attn"]
    window_input = specs["model.layers.2.loop_kv"]
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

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
    specs = make_specs()
    config = make_config(specs)
    config.model_config.hf_text_config = config.model_config.hf_config
    config.kv_transfer_config = None
    groups = glm54_cache_groups(config, specs)
    plan = glm54_cache_config(config, groups, 8)
    raw = allocate_glm54_cache(config, plan, lambda size: torch.zeros(size, dtype=torch.int8))
    group = groups[-1]
    spec = group.kv_cache_spec.first_spec
    attention = AttentionGroup(
        backend=AscendSFABackend,
        layer_names=group.layer_names,
        kv_cache_spec=spec,
        kv_cache_group_id=len(groups) - 1,
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "_get_attention_kv_cache_dims", lambda *args: (512, 64))
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: True)
    caches = attn_utils._reshape_kv_cache_v2([attention], raw, "auto", [128] * len(groups), {}, plan)
    for name in group.layer_names:
        latent, rope = caches[name]
        assert latent.shape == (8, 128, 1, 512)
        assert rope.shape == (8, 128, 1, 64)
        assert latent.is_contiguous() and rope.is_contiguous()
        assert latent.untyped_storage().data_ptr() == raw[name][0].untyped_storage().data_ptr()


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
    config = make_config(specs)
    config.model_config.hf_text_config = config.model_config.hf_config
    config.kv_transfer_config = None
    groups = glm54_cache_groups(config, specs)
    assert {spec.page_size_bytes for spec in specs.values()} == {128 * 656, 128 * 132 * indexer_replicas}
    plan = glm54_cache_config(config, groups, 4)
    raw = allocate_glm54_cache(config, plan, lambda size: torch.zeros(size, dtype=torch.int8))
    main, window = "model.layers.2.attn", "model.layers.2.loop_kv"
    assert raw[main] is raw[window]
    assert raw[window].numel() == 4 * 128 * 656
    key, scale = raw["model.layers.2.indexer"]
    assert key.numel() == 4 * indexer_replicas * 128 * 128
    assert scale.numel() == 4 * indexer_replicas * 128 * 4

    group = groups[-1]
    attention = AttentionGroup(
        backend=AscendSFABackend,
        layer_names=group.layer_names,
        kv_cache_spec=group.kv_cache_spec.first_spec,
        kv_cache_group_id=1,
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "_get_attention_kv_cache_dims", lambda *args: (512, 64))
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: True)
    caches = attn_utils._reshape_kv_cache_v2([attention], raw, cache_dtype, [128, 128], {}, plan)
    (rows,) = caches[window]
    assert rows.shape == (4, 128, 1, 656)
    assert rows.dtype == dtype
    assert rows.data_ptr() == raw[main].data_ptr()


@pytest.mark.parametrize("override", [None, 5, 99])
def test_builder_uses_the_same_native_cost_for_planning_and_materialization(override):
    specs = make_specs()
    config = make_config(specs)
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, builder_inputs(specs))
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.kv_transfer_config = None
    assert _pool_bytes_per_block_from_builder(builder, config, groups) == 983040
    assert builder._get_native_pool_bytes_per_block(config, groups) == 983040
    config.cache_config.num_gpu_blocks_override = override
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=11)
    assert plan.num_blocks == 11
    assert sum(tensor.size for tensor in plan.kv_cache_tensors) == 983040 * 11


def test_worker_does_not_scale_the_shared_pool_budget_twice(monkeypatch):
    specs = make_specs()
    config = make_config(specs)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    groups = glm54_cache_groups(config, specs)
    worker = NPUWorker.__new__(NPUWorker)
    worker.vllm_config = config
    if vllm_version_is("0.34.0"):
        worker.get_kv_cache_spec = lambda: specs
    else:
        worker.get_kv_cache_layer_configs = lambda: builder_inputs(specs)
    monkeypatch.setattr("vllm_ascend.worker.worker.get_kv_cache_groups", lambda *args: groups)
    budget = 128 * 1024 * 1024
    assert worker._scale_kv_cache_memory_for_multi_group(budget) == budget
    assert glm54_cache_config(config, groups, budget // glm54_pool_bytes(groups)).num_blocks == 136


def test_disabled_hybrid_management_is_rejected():
    specs = make_specs()
    config = make_config(specs)
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    with pytest.raises(ValueError, match="hybrid"):
        glm54_cache_groups(config, specs)


@pytest.mark.parametrize("draft_dcp", [1, 2])
def test_dcp_history_replicated_window_and_dspark(draft_dcp):
    specs = make_specs()
    for name, spec in specs.items():
        specs[name] = replace(spec, dcp_sharded=not name.endswith("loop_kv"))
    draft = "draft.layers.0.attn"
    specs[draft] = replace(specs["model.layers.0.attn"], is_draft=True)
    config = make_config(specs)
    config.parallel_config.decode_context_parallel_size = 2
    config.speculative_config = SimpleNamespace(method="dspark", draft_decode_context_parallel_size=draft_dcp)
    groups = glm54_cache_groups(config, specs)
    assert len(groups) == 3 and groups[-1].is_eagle_group
    assert [g.kv_cache_spec.dcp_sharded for g in groups] == [True, False, draft_dcp == 2]
    assert specs[draft].dcp_sharded == (draft_dcp == 2)
    name = "model.layers.2.loop_kv"
    specs[name] = replace(specs[name], dcp_sharded=True)
    with pytest.raises(ValueError, match="windows must be replicated"):
        glm54_cache_groups(config, specs)
