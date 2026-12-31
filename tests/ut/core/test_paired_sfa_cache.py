# SPDX-License-Identifier: Apache-2.0
"""Allocation descriptors and ownership for uncompressed paired SFA caches."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import MambaSpec

from tests.ut.cache_fixtures import MambaLayout
from tests.ut.kvpp_utils import cache_block_bytes, cache_model_config, make_layer_cache_configs, project_cache_groups
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.kimi_k3 import cache_config as kimi_config
from vllm_ascend.models.kimi_k3 import paired_sfa_cache
from vllm_ascend.models.kimi_k3.cache_config import KimiK3CacheMixin
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
)


def make_specs():
    specs = {}
    sparse = [*range(3, 92, 4), 92]
    for layer in range(93):
        name = f"model.layers.{layer}"
        if layer in sparse:
            specs[name + ".attn"] = AscendMLAAttentionSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=656,
                dtype=torch.int8,
                cache_sparse_sfa_c8=True,
            )
            specs[name + ".indexer.k_cache"] = AscendSFAIndexerCacheSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.int8,
                scale_dim=1,
                scale_dtype=torch.float32,
                cache_sparse_li_c8=True,
            )
        else:
            specs[name + ".linear_attn"] = MambaLayout(
                block_size=1536,
                shapes=((3, 4608), (12, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                page_size_padded=1536 * 656,
                params=MambaManager.Params(enable_prefix_caching=True),
            )
    return specs


def make_config():
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=cache_model_config(
            KimiK3CacheMixin,
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(model_type="kimi_linear"),
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            mamba_cache_mode="align",
        ),
    )


def test_token_blocks_unchanged_and_components_share_ids():
    specs, config = make_specs(), make_config()
    groups = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    assert len(groups) == 4
    assert [len(g.layer_names) for g in groups] == [48, 23, 23, 23]
    assert all(all(isinstance(s, MambaSpec) for s in g.kv_cache_specs.values()) for g in groups[1:])
    assert {s.block_size for s in specs.values()} == {1536}
    assert {s.page_size_bytes for s in specs.values()} == {1007616, 202752}
    assert cache_block_bytes(config, groups) == 29048832
    config.cache_config.num_gpu_blocks_override = 99
    plan = paired_sfa_cache_config(config, groups, num_blocks=604)
    assert plan.num_blocks == 604
    backing_size = 29048832 * 604
    assert backing_size <= 17556701184
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {backing_size}
    assert len(plan.kv_cache_tensors) == 5
    assert len(groups[0].kv_cache_specs) == 48
    main, *recurrent, indexer = plan.kv_cache_tensors
    assert len(main.layers) == len(indexer.layers) == 24
    assert main.offset == 0
    assert main.layer_stride == 1007616 * 604
    assert main.block_stride == 1007616
    for tensor, group in zip(recurrent, groups[1:]):
        assert tensor.layers == group.layer_names
        assert tensor.offset == main.offset
        assert tensor.layer_stride == main.layer_stride
        assert tensor.block_stride == main.block_stride
    assert indexer.offset == 24 * main.layer_stride
    assert indexer.layer_stride == 202752 * 604
    assert indexer.block_stride == 202752
    assert indexer.offset + len(indexer.layers) * indexer.layer_stride == backing_size


@pytest.mark.parametrize("interval", [None, 5])
def test_paired_config_propagates_prefix_cache_retention_interval(interval):
    config = make_config()
    config.cache_config.prefix_cache_retention_interval = interval
    groups = paired_sfa_cache_groups(config, make_layer_cache_configs(make_specs()))
    plan = paired_sfa_cache_config(config, groups, num_blocks=604)
    assert plan.prefix_cache_retention_interval == interval


@pytest.mark.parametrize("end,expected", [(24, 6 * (1007616 + 202752)), (3, 1007616)])
def test_pipeline_projection_retains_only_local_slot_cost(end, expected):
    config = make_config()
    builder = AscendKVCacheConfigBuilder()
    specs = make_specs()
    groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(specs))
    local = [n for n in specs if int(n.split(".")[2]) < end]
    projected = project_cache_groups(groups, local)
    assert cache_block_bytes(config, projected) == expected
    plan = builder.get_kv_cache_config_from_groups(config, projected, 5)
    assert len(plan.kv_cache_groups) == len(groups)
    assert sorted(n for t in plan.kv_cache_tensors for n in t.layers) == sorted(local)
    assert {t.size for t in plan.kv_cache_tensors} == {5 * expected}
    if end == 3:
        assert not projected[0].kv_cache_specs
        assert all(t.offset == 0 and t.block_stride == expected for t in plan.kv_cache_tensors)


def test_gqa_dspark_keeps_native_pages_and_independent_window_groups():
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    inputs = make_layer_cache_configs(make_specs())
    layout = kvi.AttentionSpec(
        block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, page_size_padded=1536 * 656
    )
    names = [f"model.layers.{index}.attn" for index in range(93, 96)]
    for name, lookahead in zip(names, (4, 4, 5), strict=True):
        manager = DFlashSlidingWindowManager.config(
            sliding_window=2048, num_speculative_tokens=3, num_lookahead_tokens=lookahead
        )
        layer = kvi.KVCacheLayerConfig(manager, layout, is_draft=True)
        inputs[name] = layer

    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, inputs)
    assert [group.layer_names for group in groups[4:]] == [names[:2], names[2:]]
    assert [group.manager_config for group in groups[4:]] == [
        inputs[names[0]].manager_config,
        inputs[names[2]].manager_config,
    ]

    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=12)
    regions = plan.kv_cache_tensors[-len(names) :]
    page_bytes = 2 * 128 * 64 * torch.bfloat16.itemsize
    assert [region.layers for region in regions] == [[name] for name in names]
    assert [region.block_stride for region in regions] == [page_bytes] * len(names)


def test_dspark_preserves_target_recurrent_budget_and_order():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1)
    target = make_specs()
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(target))
    # Enough draft layers to change recurrent grouping if they were counted
    # as target overlay slots. Supply drafts first and targets in reverse order.
    draft = {
        f"model.layers.{layer}.attn": AscendMLAAttentionSpec(
            block_size=1536,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_draft=True,
            non_causal_multi_token_decode=True,
        )
        for layer in reversed(range(93, 108))
    }
    specs = {**draft, **dict(reversed(target.items()))}
    groups = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    draft_names = [f"model.layers.{layer}.attn" for layer in range(93, 108)]
    assert [len(g.layer_names) for g in groups] == [63, 23, 23, 23]
    assert groups[0].layer_names == target_groups[0].layer_names + draft_names
    assert all(groups[0].kv_cache_specs[name].non_causal_multi_token_decode for name in draft_names)
    assert groups[1:] == target_groups[1:]
    assert groups[0].kv_cache_specs == {**target_groups[0].kv_cache_specs, **draft}
    draft_bytes = sum(spec.page_size_bytes for spec in draft.values())
    assert cache_block_bytes(config, groups) == cache_block_bytes(config, target_groups) + draft_bytes

    projected = project_cache_groups(groups, draft)
    assert projected[0].kv_cache_specs == draft
    assert cache_block_bytes(config, projected) == draft_bytes


@pytest.mark.parametrize("dcp_size", [1, 8])
@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_dense_draft_retains_sharding_coverage_and_separate_storage(dcp_size, dcp_sharded):
    config = make_config()
    config.model_config.max_model_len = 32768
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp_size, max_dcp_size=dcp_size)
    specs = make_specs()
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    name = "model.layers.93.attn"
    draft = kvi.AttentionSpec(
        block_size=1536,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
    )
    inputs = {**specs, name: draft}
    layers = make_layer_cache_configs(inputs, draft_names=[name])
    groups = paired_sfa_cache_groups(config, layers)
    draft_group = next(group for group in groups if name in group.layer_names)
    assert draft_group.dcp_sharded == dcp_sharded
    assert layers[name].is_draft
    assert draft_group.kv_cache_specs[name] is draft
    original = kvi.KVCacheGroup.from_layers({name: layers[name]})
    assert draft_group.max_num_blocks_per_req(config, 32768) == original.max_num_blocks_per_req(config, 32768)
    assert (draft_group is groups[0]) == dcp_sharded
    assert groups[1:4] == target_groups[1:]
    assert cache_block_bytes(config, groups) == cache_block_bytes(config, target_groups) + draft.page_size_bytes
    plan = paired_sfa_cache_config(config, groups, num_blocks=(2**30) // cache_block_bytes(config, groups))
    draft_tensor = next(tensor for tensor in plan.kv_cache_tensors if tensor.layers == [name])
    assert draft_tensor.block_stride == draft.page_size_bytes
    assert draft_tensor.offset + draft_tensor.layer_stride == draft_tensor.size


def test_target_only_without_recurrent_layers_keeps_one_full_history_group():
    config = make_config()
    specs = {name: spec for name, spec in make_specs().items() if not isinstance(spec, MambaSpec)}
    groups = paired_sfa_cache_groups(make_config(), make_layer_cache_configs(specs))
    assert [len(g.layer_names) for g in groups] == [48]
    assert groups[0].kv_cache_specs == {
        name: replace(spec, contiguous_cache_components=False) for name, spec in specs.items()
    }
    assert cache_block_bytes(config, groups) == 29048832


def test_mismatched_component_blocks_rejected():
    specs = make_specs()
    name = next(n for n in specs if n.endswith(".k_cache"))
    specs[name] = replace(specs[name], block_size=3072)
    with pytest.raises(ValueError, match="same local token block"):
        paired_sfa_cache_groups(make_config(), make_layer_cache_configs(specs))


@pytest.mark.parametrize("model_type", ["kimi_k31", "kimi_k3", "deepseek_v32", "glm_moe_dsa"])
def test_paired_planner_selection_uses_outer_model_type(monkeypatch, model_type):
    config, specs = make_config(), make_specs()
    config.model_config.hf_config.model_type = model_type
    paired = Mock(return_value=[])
    upstream = Mock(return_value=[])
    monkeypatch.setattr(paired_sfa_cache, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(kimi_config, "get_kv_cache_groups", upstream)

    inputs = make_layer_cache_configs(specs)
    actual = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, inputs)

    # The same hybrid cache geometry must not opt unrelated models into K3.1.
    # K3.1's nested text config still reports kimi_linear.
    selected, other = (paired, upstream) if model_type == "kimi_k31" else (upstream, paired)
    if model_type == "kimi_k31":
        assert actual == selected.return_value
        selected.assert_called_once_with(config, inputs)
    else:
        assert actual is selected.return_value
        selected.assert_called_once_with(config, inputs)
    other.assert_not_called()


def test_grouping_preserves_platform_aligned_specs():
    config = make_config()
    specs = make_specs()
    original = specs.copy()
    first = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    second = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    assert specs == original
    assert cache_block_bytes(config, first) == cache_block_bytes(config, second) == 29048832


def test_generic_planner_reproduces_paired_sfa_pool_accounting():
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")

    specs, config = make_specs(), make_config()
    config.model_config.max_model_len = 4096
    config.max_in_flight_tokens = 4096
    config.cache_config.block_size = specs["model.layers.3.attn"].block_size
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    groups = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))

    # Admission must derive from the same per-group page counts and the same
    # paired-SFA pool divisor the tensors are materialized with.
    request_blocks = sum(group.max_allocated_blocks_per_request(config) for group in groups)
    assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
        request_blocks * cache_block_bytes(config, groups)
    )


def test_grouping_rejects_obsolete_state_padding():
    specs = {
        n: replace(s, page_size_padded=66502656) if isinstance(s, MambaSpec) else s for n, s in make_specs().items()
    }
    with pytest.raises(ValueError, match="recurrent pages must match"):
        paired_sfa_cache_groups(make_config(), make_layer_cache_configs(specs))


def test_a3_int8_fp16_pages_preserve_tp16_recurrent_ownership():
    specs = {}
    for name, spec in make_specs().items():
        if isinstance(spec, MambaSpec):
            spec = replace(spec, shapes=((3, 2304), (6, 128, 128)), page_size_padded=768 * 656)
        elif isinstance(spec, AscendSFAIndexerCacheSpec):
            spec = replace(spec, scale_dtype=torch.float16)
        specs[name] = replace(spec, block_size=768)
    config = make_config()
    groups = paired_sfa_cache_groups(config, make_layer_cache_configs(specs))
    # 24 packed-MLA pages (768*656 bytes) plus 24 INT8/FP16 indexer
    # pages (768*(128+2) bytes); recurrent checkpoints alias main slots.
    assert {spec.page_size_bytes for spec in specs.values()} == {503808, 99840}
    assert {spec.block_size for spec in specs.values()} == {768}
    assert cache_block_bytes(config, groups) == 14487552
    plan = paired_sfa_cache_config(config, groups, num_blocks=8)
    assert plan.num_blocks == 8
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {115900416}
    assert all(
        spec.sfa_dcp_replicated_indexer_size == 1
        for spec in specs.values()
        if isinstance(spec, AscendSFAIndexerCacheSpec)
    )


@pytest.mark.parametrize("layer_only", [False, True])
def test_dspark_c8_draft_uses_dense_fp8_regions_without_changing_target_groups(layer_only):
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1)
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(make_specs()))
    draft = {
        f"model.layers.{layer}.attn": AscendMLAAttentionSpec(
            block_size=1536,
            num_kv_heads=1,
            # QuantFlashMLA exposes 512 + 64 FP8 values within a 640-byte per-token budget.
            head_size=640,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            mla_cache_layout="token_interleaved",
            contiguous_cache_components=False,
            dtype=torch.float8_e4m3fn,
            is_draft=not layer_only,
            non_causal_multi_token_decode=True,
        )
        for layer in range(93, 98)
    }
    specs = {**make_specs(), **draft}
    layers = make_layer_cache_configs(specs, draft_names=draft)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    assert all(groups[0].kv_cache_specs[name].is_draft for name in draft)
    assert all(spec.is_draft == (not layer_only) for spec in draft.values())

    assert [len(group.layer_names) for group in groups] == [53, 23, 23, 23]
    assert groups[1:] == target_groups[1:]
    assert all(not spec.uses_packed_sfa_main_cache for spec in draft.values())
    target_bytes = cache_block_bytes(config, target_groups)
    draft_page_bytes = 1536 * 640
    assert {spec.page_size_bytes for spec in draft.values()} == {draft_page_bytes}
    assert cache_block_bytes(config, groups) == target_bytes + 5 * draft_page_bytes == 33964032

    plan = paired_sfa_cache_config(config, groups, num_blocks=2)
    assert plan.num_blocks == 2
    assert len(plan.kv_cache_tensors) == 10
    draft_tensors = plan.kv_cache_tensors[-5:]
    assert [tensor.layers for tensor in draft_tensors] == [[name] for name in draft]
    for i, tensor in enumerate(draft_tensors):
        assert tensor.block_stride == draft_page_bytes
        assert tensor.layer_stride == plan.num_blocks * draft_page_bytes
        assert tensor.offset == plan.num_blocks * (target_bytes + i * draft_page_bytes)
        spec = groups[0].kv_cache_specs[tensor.layers[0]]
        raw = torch.empty(plan.num_blocks * spec.page_size_bytes, dtype=torch.int8)
        views = spec.split(raw, kernel_block_size=128)
        assert tuple(v.shape for v in views) == ((24, 128, 1, 576),)
        assert tuple(v.dtype for v in views) == (torch.float8_e4m3fn,)
    assert draft_tensors[-1].offset + draft_tensors[-1].layer_stride == plan.kv_cache_tensors[0].size


def test_paired_sfa_builder_characterization():
    specs, config = make_specs(), make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    builder = AscendKVCacheConfigBuilder()
    inputs = make_layer_cache_configs(specs)
    groups = builder.get_kv_cache_groups(config, inputs)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=4)

    assert [len(g.layer_names) for g in groups] == [48, 23, 23, 23]
    assert [(t.size, t.block_stride, t.layer_stride, t.offset) for t in plan.kv_cache_tensors] == [
        (4 * 29048832, 1007616, 4 * 1007616, 0),
        (4 * 29048832, 1007616, 4 * 1007616, 0),
        (4 * 29048832, 1007616, 4 * 1007616, 0),
        (4 * 29048832, 1007616, 4 * 1007616, 0),
        (4 * 29048832, 202752, 4 * 202752, 24 * 4 * 1007616),
    ]


def test_paired_sfa_dspark_planner_is_pure_and_preserves_input_dict():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    target = make_specs()
    draft = {
        "model.layers.93.attn": AscendMLAAttentionSpec(
            block_size=1536,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_draft=True,
            non_causal_multi_token_decode=True,
        )
    }
    raw_specs = {**draft, **dict(reversed(target.items()))}
    raw_inputs = make_layer_cache_configs(raw_specs)
    raw_keys = list(raw_inputs.keys())
    raw_copy = dict(raw_inputs)

    builder = AscendKVCacheConfigBuilder()
    raw_groups = builder.get_kv_cache_groups(config, raw_inputs)
    assert raw_inputs == raw_copy
    assert list(raw_inputs.keys()) == raw_keys

    reordered = {**target, **draft}
    reordered_inputs = make_layer_cache_configs(reordered)
    reordered_groups = builder.get_kv_cache_groups(config, reordered_inputs)
    assert raw_groups == reordered_groups

    raw_plan = builder.get_kv_cache_config_from_groups(config, raw_groups, num_blocks=2)
    reordered_plan = builder.get_kv_cache_config_from_groups(config, reordered_groups, num_blocks=2)
    assert raw_plan.kv_cache_tensors == reordered_plan.kv_cache_tensors


def _window_case(target_block=12288, *, dcp=1, **overrides):
    config = make_config()
    config.model_config.max_model_len = 143360
    config.max_in_flight_tokens = 128
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp, max_dcp_size=dcp)
    target = {
        name: replace(spec, block_size=target_block, page_size_padded=target_block * 656)
        if isinstance(spec, MambaSpec)
        else replace(spec, block_size=target_block)
        for name, spec in make_specs().items()
    }
    layout = dict(block_size=128, num_kv_heads=16, head_size=64, dtype=torch.bfloat16, dcp_sharded=False)
    draft = kvi.AttentionSpec(**(layout | overrides))
    return config, target, draft


def _window_groups(config, target, drafts, *, policy=None):
    layers = make_layer_cache_configs(target)
    manager = SlidingWindowManager.config(sliding_window=2048, extra_retained_tokens=3)
    for name, spec in drafts.items():
        layers[name] = kvi.KVCacheLayerConfig((policy or {}).get(name, manager), spec, is_draft=True)
    return paired_sfa_cache_groups(config, layers), layers


@pytest.mark.parametrize(
    "target_block,overrides",
    [
        (1536, {}),
        (3072, {"dcp_sharded": True}),
        (12288, {"block_size": 1536}),
        (12288, {"dtype": torch.float32, "dcp_sharded": True}),
        (12288, {"page_size_padded": 12288 * 656}),
        (1536, {"num_kv_heads": 64}),
        (1536, {"block_size": 2048, "num_kv_heads": 1}),
    ],
)
def test_window_page_sizing_preserves_ownership_and_policy(target_block, overrides):
    config, target, original = _window_case(target_block, **overrides)
    before = replace(original)
    name = "model.layers.93.attn"
    groups, layers = _window_groups(config, target, {name: original})
    assert groups[:-1] == paired_sfa_cache_groups(config, make_layer_cache_configs(target))
    assert groups[-1].layer_names == [name]
    assert groups[-1].kv_cache_specs[name] == replace(original, page_size_padded=None)
    assert groups[-1].manager_config == layers[name].manager_config
    assert original == before


@pytest.mark.parametrize("expected_blocks", [[1536, 128], [128, 128]])
def test_window_transfer_peers_keep_local_manager_blocks(expected_blocks):
    transfer = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [{"kv_connector": "MooncakeConnectorV2"}, {"kv_connector": "PreemptOffloadConnector"}]
        },
    )
    blocks = []
    for (target_block, dcp), block in zip([(12288, 8), (1536, 1)], expected_blocks, strict=True):
        config, target, draft = _window_case(target_block, dcp=dcp, block_size=block)
        config.kv_transfer_config = transfer
        groups, _ = _window_groups(config, target, {"model.layers.93.attn": draft})
        assert groups[-1].layer_names == ["model.layers.93.attn"]
        blocks.append(groups[-1].block_size)
    assert blocks == expected_blocks


@pytest.mark.parametrize("block,expected_blocks", [(128, 19), (1536, 3)])
def test_window_layers_use_dense_regions_in_one_shared_pool(block, expected_blocks):
    config, target, original = _window_case(dcp=8, block_size=block)
    draft = {f"model.layers.{layer}.attn": original for layer in range(93, 98)}
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(target))
    groups, _ = _window_groups(config, target, draft)
    assert groups[:-1] == target_groups
    assert groups[-1].layer_names == list(draft)
    resized = groups[-1].kv_cache_specs
    assert resized == draft
    assert groups[-1].max_allocated_blocks_per_request(config) == expected_blocks
    assert cache_block_bytes(config, groups) == cache_block_bytes(config, target_groups) + sum(
        spec.page_size_bytes for spec in resized.values()
    )
    plan = paired_sfa_cache_config(config, groups, num_blocks=65)
    assert not getattr(plan, "independent_pool_ranges", {})
    assert {plan.num_blocks_of(t) for t in plan.kv_cache_tensors} == {65}
    assert {t.size for t in plan.kv_cache_tensors} == {65 * cache_block_bytes(config, groups)}
    tensors = [t for t in plan.kv_cache_tensors if t.layers[0] in draft]
    assert [t.layers for t in tensors] == [[name] for name in draft]
    cursor = max(t.offset + len(t.layers) * t.layer_stride for t in plan.kv_cache_tensors if t.layers[0] not in draft)
    for tensor in tensors:
        page = resized[tensor.layers[0]].page_size_bytes
        assert (tensor.offset, tensor.block_stride, tensor.layer_stride) == (cursor, page, page * 65)
        cursor += tensor.layer_stride
    assert cursor == plan.kv_cache_tensors[0].size


@pytest.mark.parametrize("role,override", [("kv_consumer", None), ("kv_both", None), ("kv_producer", 500)])
def test_pp_prefill_gqa_preserves_other_roles_and_explicit_pool_sizes(role, override):
    config, target, draft = _window_case(1536, dcp=8)
    config.parallel_config.pipeline_parallel_size = 4
    config.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role=role)
    config.cache_config.num_gpu_blocks_override = override
    groups, _ = _window_groups(config, target, {"model.layers.93.attn": draft})
    assert groups[-1].block_size == draft.block_size


@pytest.mark.parametrize(
    "block_size,override,expected_pool,expected_request",
    [(1536, None, 151, 17), (128, None, 169, 33), (128, 169, 169, 33)],
)
def test_mooncake_gqa_pool_capacity_for_128k_requests(
    record_property, block_size, override, expected_pool, expected_request
):
    config, target, draft = _window_case(block_size=block_size)
    config.cache_config.num_gpu_blocks_override = override
    config.model_config.max_model_len = 131072 + 1024
    config.cache_config.mamba_cache_mode = "none"
    # Prefix caching is off in this deployment: recurrent groups retain one
    # live state, while their manager alignment follows the service's 140K cap.
    target = {
        name: replace(spec, block_size=143360, params=replace(spec.params, enable_prefix_caching=False))
        if isinstance(spec, MambaSpec)
        else spec
        for name, spec in target.items()
    }
    config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    drafts = {f"model.layers.{layer}.attn": draft for layer in range(93, 98)}
    groups, _ = _window_groups(config, target, drafts)
    budget = int(37.2 * (1 << 30))
    pool_blocks = budget // cache_block_bytes(config, groups)
    request_blocks = sum(group.max_allocated_blocks_per_request(config) for group in groups)
    record_property("pool_blocks", pool_blocks)
    record_property("blocks_per_128k_request", request_blocks)
    record_property("draft_manager_block_size", groups[-1].block_size)
    assert groups[-1].block_size == block_size
    assert (pool_blocks, request_blocks) == (expected_pool, expected_request)
    if block_size == 1536:
        assert pool_blocks >= 8 * request_blocks
    if override is not None:
        plan = paired_sfa_cache_config(config, groups, num_blocks=override)
        assert max(t.size for t in plan.kv_cache_tensors) <= budget


@pytest.mark.parametrize("dcp,sharded,block_size", [(1, False, 128), (8, False, 128), (8, True, 1536)])
def test_window_api_page_policy(dcp, sharded, block_size):
    config, target, original = _window_case(1536, dcp=dcp, block_size=block_size, num_kv_heads=2, dcp_sharded=sharded)
    name = "draft_model.layers.0.attn"
    groups, layer_configs = _window_groups(config, target, {name: original})
    actual = groups[-1].kv_cache_specs[name]
    assert groups[-1].layer_names == [name]
    assert actual == original
    assert layer_configs[name].is_draft
    assert layer_configs[name].spec is original


@pytest.mark.parametrize("policy", [{"sliding_window": 4096}, {"extra_retained_tokens": 7}, {"bounded_replay": True}])
def test_window_policies_keep_separate_block_tables(policy):
    config, target, original = _window_case(block_size=1536)
    draft = {"model.layers.93.attn": original, "model.layers.94.attn": original}
    params = {"sliding_window": 2048, "extra_retained_tokens": 3} | policy
    groups, layer_configs = _window_groups(
        config, target, draft, policy={"model.layers.94.attn": SlidingWindowManager.config(**params)}
    )
    groups = groups[4:]
    assert [group.layer_names for group in groups] == [[name] for name in draft]
    assert [group.block_size for group in groups] == [1536, 1536]
    for group in groups:
        native = kvi.KVCacheGroup.from_layers(
            {name: replace(layer_configs[name], spec=spec) for name, spec in group.kv_cache_specs.items()}
        )
        assert native.layer_names == group.layer_names
        assert native.manager_config == layer_configs[group.layer_names[0]].manager_config


@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_window_and_full_history_drafts_follow_their_own_ownership(dcp_sharded):
    config, target, window = _window_case()
    full_name, window_name = "model.layers.93.attn", "model.layers.94.attn"
    full = AscendMLAAttentionSpec(
        block_size=12288,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        is_draft=True,
        non_causal_multi_token_decode=True,
        dcp_sharded=dcp_sharded,
    )
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(target))
    groups, _ = _window_groups(config, target | {full_name: full}, {window_name: window})
    window_group = next(group for group in groups if window_name in group.layer_names)
    assert window_group.layer_names == [window_name]
    assert window_group.block_size == window.block_size
    full_group = next(group for group in groups if full_name in group.layer_names)
    assert full_group.kv_cache_specs[full_name] is full
    assert full_group.kv_cache_specs[full_name].non_causal_multi_token_decode
    if dcp_sharded == target_groups[0].dcp_sharded:
        assert full_group is groups[0]
    else:
        assert full_group.layer_names == [full_name]
        assert groups[0] == target_groups[0]


@pytest.mark.parametrize("draft_kind", ["window", "separate_full", "shared_full"])
def test_only_shared_drafts_require_matching_block_table_coverage(monkeypatch, draft_kind):
    config, target, window = _window_case()
    target_groups = paired_sfa_cache_groups(config, make_layer_cache_configs(target))
    name = "model.layers.93.attn"
    draft = (
        window
        if draft_kind == "window"
        else AscendMLAAttentionSpec(
            block_size=12288,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_draft=True,
            non_causal_multi_token_decode=True,
            dcp_sharded=target_groups[0].dcp_sharded != (draft_kind == "separate_full"),
        )
    )
    specs = target | {name: draft}
    layer_configs = make_layer_cache_configs(specs)
    if draft_kind == "window":
        layer_configs[name] = replace(
            SlidingWindowManager.layer_config(window, sliding_window=2048, extra_retained_tokens=3), is_draft=True
        )

    def width(group, *args):
        return 999 if any("indexer" in key for key in group.layer_names) else 12

    monkeypatch.setattr(kvi.KVCacheGroup, "max_num_blocks_per_req", width)
    if draft_kind == "shared_full":
        with pytest.raises(ValueError, match="identical block-table coverage"):
            paired_sfa_cache_groups(config, layer_configs)
    else:
        groups = paired_sfa_cache_groups(config, layer_configs)
        assert groups[:-1] == target_groups
        assert groups[-1].layer_names == [name]
