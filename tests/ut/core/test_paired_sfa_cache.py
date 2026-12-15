# SPDX-License-Identifier: Apache-2.0
"""Allocation descriptors and ownership for uncompressed paired SFA caches."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)

from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3 import paired_sfa_cache
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)


def make_layer_configs() -> dict[str, KVCacheLayerConfig]:
    configs: dict[str, KVCacheLayerConfig] = {}
    sparse = [*range(3, 92, 4), 92]
    for layer in range(93):
        name = f"model.layers.{layer}"
        if layer in sparse:
            configs[name + ".attn"] = FullAttentionManager.layer_config(
                AscendMLAAttentionSpec(
                    block_size=1536,
                    num_kv_heads=1,
                    head_size=656,
                    dtype=torch.int8,
                    cache_sparse_sfa_c8=True,
                )
            )
            configs[name + ".indexer.k_cache"] = FullAttentionManager.layer_config(
                AscendSFAIndexerCacheSpec(
                    block_size=1536,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.int8,
                    scale_dim=1,
                    scale_dtype=torch.float32,
                    cache_sparse_li_c8=True,
                )
            )
        else:
            configs[name + ".linear_attn"] = MambaManager.layer_config(
                MambaSpec(
                    block_size=1536,
                    shapes=((3, 4608), (12, 128, 128)),
                    dtypes=(torch.bfloat16, torch.float32),
                    page_size_padded=1536 * 656,
                ),
                enable_prefix_caching=True,
            )
    return configs


def make_config():
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(model_type="kimi_linear"),
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            mamba_cache_mode="align",
        ),
        speculative_config=None,
        kv_transfer_config=None,
    )


def test_token_blocks_unchanged_and_components_share_ids():
    layer_configs, config = make_layer_configs(), make_config()
    groups = paired_sfa_cache_groups(config, layer_configs)
    assert len(groups) == 4
    assert [len(g.layer_names) for g in groups] == [48, 23, 23, 23]
    assert all(issubclass(g.manager_cls, MambaManager) for g in groups[1:])
    assert {lc.spec.block_size for lc in layer_configs.values()} == {1536}
    assert {lc.spec.page_size_bytes for lc in layer_configs.values()} == {1007616, 202752}
    assert paired_sfa_pool_bytes(groups) == 29048832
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
    groups = paired_sfa_cache_groups(config, make_layer_configs())
    plan = paired_sfa_cache_config(config, groups, num_blocks=604)
    assert plan.prefix_cache_retention_interval == interval


def test_pipeline_projection_retains_only_local_slot_cost():
    groups = paired_sfa_cache_groups(make_config(), make_layer_configs())
    projected = [
        replace(
            g,
            kv_cache_specs={n: s for n, s in g.kv_cache_specs.items() if int(n.split(".")[2]) < 24},
            unprojected_specs=g.distinct_specs,
        )
        for g in groups
    ]
    assert paired_sfa_pool_bytes(projected) == 6 * (1007616 + 202752)


def test_gqa_dspark_keeps_native_pages_and_independent_window_groups():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    inputs = make_layer_configs()
    layout = AttentionSpec(
        block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, page_size_padded=1536 * 656
    )
    names = [f"model.layers.{index}.attn" for index in range(93, 96)]
    for name, lookahead in zip(names, (4, 4, 5), strict=True):
        manager = DFlashSlidingWindowManager.config(
            sliding_window=2048, num_speculative_tokens=3, num_lookahead_tokens=lookahead
        )
        inputs[name] = KVCacheLayerConfig(manager, layout, is_draft=True)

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
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    target = make_layer_configs()
    target_groups = paired_sfa_cache_groups(config, target)
    # Enough draft layers to change recurrent grouping if they were counted
    # as target overlay slots. Supply drafts first and targets in reverse order.
    draft = {
        f"model.layers.{layer}.attn": KVCacheLayerConfig(
            FullAttentionManager.config(),
            AscendMLAAttentionSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            ),
            is_draft=True,
        )
        for layer in reversed(range(93, 108))
    }
    layer_configs = {**draft, **dict(reversed(target.items()))}
    groups = paired_sfa_cache_groups(config, layer_configs)
    draft_names = [f"model.layers.{layer}.attn" for layer in range(93, 108)]
    assert [len(g.layer_names) for g in groups] == [63, 23, 23, 23]
    assert groups[0].layer_names == target_groups[0].layer_names + draft_names
    assert groups[0].draft_layers == frozenset(draft)
    assert groups[1:] == target_groups[1:]
    assert groups[0].kv_cache_specs == {
        **target_groups[0].kv_cache_specs,
        **{name: lc.spec for name, lc in draft.items()},
    }
    draft_bytes = sum(lc.spec.page_size_bytes for lc in draft.values())
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + draft_bytes

    # PP filters only local layer names; unprojected_specs still identifies
    # the target geometry on a stage that owns only draft layers.
    projected = [
        replace(
            g,
            kv_cache_specs={n: s for n, s in g.kv_cache_specs.items() if n in draft},
            unprojected_specs=g.distinct_specs,
        )
        for g in groups
    ]
    assert projected[0].distinct_specs == groups[0].distinct_specs
    assert paired_sfa_pool_bytes(projected) == draft_bytes


@pytest.mark.parametrize("dcp_size", [1, 8])
@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_dense_draft_retains_sharding_coverage_and_separate_storage(dcp_size, dcp_sharded):
    config = make_config()
    config.model_config.max_model_len = 32768
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp_size)
    layer_configs = make_layer_configs()
    target_groups = paired_sfa_cache_groups(config, layer_configs)
    name = "model.layers.93.attn"
    draft_spec = AttentionSpec(
        block_size=1536,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
    )
    draft = KVCacheLayerConfig(FullAttentionManager.config(), draft_spec, is_draft=True)
    groups = paired_sfa_cache_groups(config, {**layer_configs, name: draft})
    draft_group = next(group for group in groups if name in group.layer_names)
    assert draft_group.dcp_sharded == dcp_sharded
    assert name in draft_group.draft_layers
    assert draft_group.max_num_blocks_per_req(config, 32768) == KVCacheGroup.from_layers(
        {name: draft}
    ).max_num_blocks_per_req(config, 32768)
    assert (draft_group is groups[0]) == dcp_sharded
    assert groups[1:4] == target_groups[1:]
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + draft_spec.page_size_bytes
    plan = paired_sfa_cache_config(config, groups, num_blocks=(2**30) // paired_sfa_pool_bytes(groups))
    draft_tensor = next(tensor for tensor in plan.kv_cache_tensors if tensor.layers == [name])
    assert draft_tensor.block_stride == draft_spec.page_size_bytes
    assert draft_tensor.offset + draft_tensor.layer_stride == draft_tensor.size


def test_target_only_without_recurrent_layers_keeps_one_full_history_group():
    layer_configs = {name: lc for name, lc in make_layer_configs().items() if not isinstance(lc.spec, MambaSpec)}
    groups = paired_sfa_cache_groups(make_config(), layer_configs)
    assert [len(g.layer_names) for g in groups] == [48]
    assert groups[0].kv_cache_specs == {name: lc.spec for name, lc in layer_configs.items()}
    assert paired_sfa_pool_bytes(groups) == 29048832


def test_mismatched_component_blocks_rejected():
    layer_configs = make_layer_configs()
    name = next(n for n in layer_configs if n.endswith(".k_cache"))
    layer_configs[name] = replace(layer_configs[name], spec=replace(layer_configs[name].spec, block_size=3072))
    with pytest.raises(ValueError, match="same local token block"):
        paired_sfa_cache_groups(make_config(), layer_configs)


@pytest.mark.parametrize("model_type", ["kimi_k31", "kimi_k3", "deepseek_v32", "glm_moe_dsa"])
def test_paired_planner_selection_uses_outer_model_type(monkeypatch, model_type):
    config, inputs = make_config(), make_layer_configs()
    config.model_config.hf_config.model_type = model_type
    paired = Mock(return_value=[])
    upstream = Mock(return_value=[])
    monkeypatch.setattr(kv_cache_config_builder, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(kv_cache_config_builder, "get_qwen4_exp_kv_cache_groups", lambda *_: None)
    monkeypatch.setattr(kv_cache_config_builder, "group_and_unify_kv_cache_specs", lambda *_: None)
    monkeypatch.setattr(kv_cache_config_builder, "_get_kimi_k3_dspark_mixed_kv_cache_groups", lambda *a, **k: None)
    monkeypatch.setattr(kv_cache_config_builder.DefaultKVCacheConfigBuilder, "get_kv_cache_groups", upstream)

    actual = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, inputs)

    # The same hybrid cache geometry must not opt unrelated models into K3.1.
    # K3.1's nested text config still reports kimi_linear.
    selected, other = (paired, upstream) if model_type == "kimi_k31" else (upstream, paired)
    assert actual is selected.return_value
    selected.assert_called_once_with(config, inputs)
    other.assert_not_called()


def test_grouping_preserves_platform_aligned_specs():
    layer_configs = make_layer_configs()
    original = layer_configs.copy()
    first = paired_sfa_cache_groups(make_config(), layer_configs)
    second = paired_sfa_cache_groups(make_config(), layer_configs)
    assert layer_configs == original
    assert paired_sfa_pool_bytes(first) == paired_sfa_pool_bytes(second) == 29048832


def test_generic_planner_reproduces_paired_sfa_pool_accounting():
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")

    layer_configs, config = make_layer_configs(), make_config()
    config.model_config.max_model_len = 4096
    config.max_in_flight_tokens = 4096
    config.cache_config.block_size = layer_configs["model.layers.3.attn"].spec.block_size
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    groups = paired_sfa_cache_groups(config, layer_configs)

    # Admission must derive from the same per-group page counts and the same
    # paired-SFA pool divisor the tensors are materialized with.
    request_blocks = sum(group.max_allocated_blocks_per_request(config) for group in groups)
    assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
        request_blocks * paired_sfa_pool_bytes(groups)
    )


def test_grouping_rejects_obsolete_state_padding():
    layer_configs = {
        n: replace(lc, spec=replace(lc.spec, page_size_padded=66502656)) if isinstance(lc.spec, MambaSpec) else lc
        for n, lc in make_layer_configs().items()
    }
    with pytest.raises(ValueError, match="recurrent pages must match"):
        paired_sfa_cache_groups(make_config(), layer_configs)


def test_a3_int8_fp16_pages_preserve_tp16_recurrent_ownership():
    layer_configs = {}
    for name, lc in make_layer_configs().items():
        spec = lc.spec
        if isinstance(spec, MambaSpec):
            spec = replace(spec, shapes=((3, 2304), (6, 128, 128)), page_size_padded=768 * 656)
        elif isinstance(spec, AscendSFAIndexerCacheSpec):
            spec = replace(spec, scale_dtype=torch.float16)
        layer_configs[name] = replace(lc, spec=replace(spec, block_size=768))
    config = make_config()
    groups = paired_sfa_cache_groups(config, layer_configs)
    # 24 packed-MLA pages (768*656 bytes) plus 24 INT8/FP16 indexer
    # pages (768*(128+2) bytes); recurrent checkpoints alias main slots.
    assert {lc.spec.page_size_bytes for lc in layer_configs.values()} == {503808, 99840}
    assert {lc.spec.block_size for lc in layer_configs.values()} == {768}
    assert paired_sfa_pool_bytes(groups) == 14487552
    plan = paired_sfa_cache_config(config, groups, num_blocks=8)
    assert plan.num_blocks == 8
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {115900416}
    assert all(
        lc.spec.sfa_dcp_replicated_indexer_size == 1
        for lc in layer_configs.values()
        if isinstance(lc.spec, AscendSFAIndexerCacheSpec)
    )


def test_dspark_c8_draft_uses_dense_fp8_regions_without_changing_target_groups():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    target_groups = paired_sfa_cache_groups(config, make_layer_configs())
    draft = {
        f"model.layers.{layer}.attn": KVCacheLayerConfig(
            FullAttentionManager.config(),
            AscendMLAAttentionSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.float8_e4m3fn,
            ),
            is_draft=True,
        )
        for layer in range(93, 98)
    }
    groups = paired_sfa_cache_groups(config, {**make_layer_configs(), **draft})

    assert [len(group.layer_names) for group in groups] == [53, 23, 23, 23]
    assert groups[1:] == target_groups[1:]
    assert all(not lc.spec.uses_packed_sfa_main_cache for lc in draft.values())
    draft_page_bytes = 1536 * 576
    assert {lc.spec.page_size_bytes for lc in draft.values()} == {draft_page_bytes}
    assert paired_sfa_pool_bytes(groups) == 29048832 + 5 * draft_page_bytes == 33472512

    plan = paired_sfa_cache_config(config, groups, num_blocks=2)
    assert plan.num_blocks == 2
    assert len(plan.kv_cache_tensors) == 10
    draft_tensors = plan.kv_cache_tensors[-5:]
    assert [tensor.layers for tensor in draft_tensors] == [[name] for name in draft]
    assert all(tensor.block_stride == draft_page_bytes for tensor in draft_tensors)
    assert [tensor.offset for tensor in draft_tensors] == sorted(tensor.offset for tensor in draft_tensors)
    assert draft_tensors[-1].offset + draft_tensors[-1].layer_stride == plan.kv_cache_tensors[0].size


def test_paired_sfa_builder_characterization():
    inputs, config = make_layer_configs(), make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    builder = AscendKVCacheConfigBuilder()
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
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    target = make_layer_configs()
    draft = {
        "model.layers.93.attn": KVCacheLayerConfig(
            FullAttentionManager.config(),
            AscendMLAAttentionSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            ),
            is_draft=True,
        )
    }
    raw_inputs = {**draft, **dict(reversed(target.items()))}
    raw_keys = list(raw_inputs.keys())
    raw_copy = dict(raw_inputs)

    builder = AscendKVCacheConfigBuilder()
    raw_groups = builder.get_kv_cache_groups(config, raw_inputs)
    assert raw_inputs == raw_copy
    assert list(raw_inputs.keys()) == raw_keys

    reordered_inputs = {**target, **draft}
    reordered_groups = builder.get_kv_cache_groups(config, reordered_inputs)
    assert raw_groups == reordered_groups

    raw_plan = builder.get_kv_cache_config_from_groups(config, raw_groups, num_blocks=2)
    reordered_plan = builder.get_kv_cache_config_from_groups(config, reordered_groups, num_blocks=2)
    assert raw_plan.kv_cache_tensors == reordered_plan.kv_cache_tensors


def _window_case(
    target_block=12288,
    *,
    dcp=1,
    sliding_window=2048,
    extra_retained_tokens=3,
    bounded_replay=False,
    **spec_overrides,
):
    config = make_config()
    config.model_config.max_model_len = 143360
    config.max_in_flight_tokens = 128
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp)
    target = {
        name: replace(lc, spec=replace(lc.spec, block_size=target_block, page_size_padded=target_block * 656))
        if isinstance(lc.spec, MambaSpec)
        else replace(lc, spec=replace(lc.spec, block_size=target_block))
        for name, lc in make_layer_configs().items()
    }
    spec = AttentionSpec(
        **(
            dict(
                block_size=128,
                num_kv_heads=16,
                head_size=64,
                dtype=torch.bfloat16,
                dcp_sharded=False,
            )
            | spec_overrides
        )
    )
    draft = KVCacheLayerConfig(
        SlidingWindowManager.config(
            sliding_window=sliding_window,
            extra_retained_tokens=extra_retained_tokens,
            bounded_replay=bounded_replay,
        ),
        spec,
        is_draft=True,
    )
    return config, target, draft


@pytest.mark.parametrize(
    "target_block,overrides",
    [
        (1536, {}),
        (3072, {"dcp_sharded": True}),
        (12288, {"page_size_padded": 12288 * 656}),
        (1536, {"block_size": 2048, "num_kv_heads": 1}),
    ],
)
def test_window_page_sizing_preserves_ownership_and_unpadded_policy(target_block, overrides):
    config, target, original = _window_case(target_block, **overrides)
    before = replace(original)
    name = "model.layers.93.attn"
    groups = paired_sfa_cache_groups(config, target | {name: original})
    assert groups[:-1] == paired_sfa_cache_groups(config, target)
    assert groups[-1].layer_names == [name]
    assert groups[-1].manager_config == original.manager_config
    assert groups[-1].kv_cache_specs[name] == replace(original.spec, page_size_padded=None)
    assert original == before


def test_window_transfer_peers_keep_local_manager_blocks():
    transfer = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [{"kv_connector": "MooncakeConnectorV2"}, {"kv_connector": "PreemptOffloadConnector"}]
        },
    )
    blocks = []
    for target_block, dcp in [(12288, 8), (1536, 1)]:
        config, target, draft = _window_case(target_block, dcp=dcp)
        config.kv_transfer_config = transfer
        groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": draft})
        assert groups[-1].layer_names == ["model.layers.93.attn"]
        blocks.append(groups[-1].block_size)
    assert blocks == [128, 128]


def test_window_layers_use_dense_regions_in_one_shared_pool():
    config, target, original = _window_case(dcp=8, page_size_padded=12288 * 656)
    draft = {f"model.layers.{layer}.attn": original for layer in range(93, 98)}
    target_groups = paired_sfa_cache_groups(config, target)
    groups = paired_sfa_cache_groups(config, target | draft)
    assert groups[:-1] == target_groups
    assert groups[-1].layer_names == list(draft)
    unpadded = replace(original.spec, page_size_padded=None)
    assert groups[-1].kv_cache_specs == {name: unpadded for name in draft}
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + len(draft) * unpadded.page_size_bytes
    plan = paired_sfa_cache_config(config, groups, num_blocks=65)
    assert not getattr(plan, "independent_pool_ranges", {})
    assert {plan.num_blocks_of(t) for t in plan.kv_cache_tensors} == {65}
    assert {t.size for t in plan.kv_cache_tensors} == {65 * paired_sfa_pool_bytes(groups)}
    tensors = [t for t in plan.kv_cache_tensors if t.layers[0] in draft]
    assert [t.layers for t in tensors] == [[name] for name in draft]
    cursor = max(t.offset + len(t.layers) * t.layer_stride for t in plan.kv_cache_tensors if t.layers[0] not in draft)
    for tensor in tensors:
        page = unpadded.page_size_bytes
        assert (tensor.offset, tensor.block_stride, tensor.layer_stride) == (cursor, page, page * 65)
        cursor += tensor.layer_stride
    assert cursor == plan.kv_cache_tensors[0].size


@pytest.mark.parametrize(
    "policy_change,spec_change",
    [
        ({"sliding_window": 4096}, {}),
        ({"extra_retained_tokens": 7}, {}),
        ({"bounded_replay": True}, {}),
        ({}, {"block_size": 256}),
        ({}, {"dcp_sharded": True}),
    ],
)
def test_window_policies_keep_separate_block_tables(policy_change, spec_change):
    config, target, original = _window_case()
    other = replace(
        original,
        manager_config=original.manager_config.replace_params(**policy_change)
        if policy_change
        else original.manager_config,
        spec=replace(original.spec, **spec_change) if spec_change else original.spec,
    )
    draft = {"model.layers.93.attn": original, "model.layers.94.attn": other}
    groups = paired_sfa_cache_groups(config, target | draft)[4:]
    assert [group.layer_names for group in groups] == [[name] for name in draft]
    assert [group.manager_config for group in groups] == [original.manager_config, other.manager_config]
    assert [group.block_size for group in groups] == [original.spec.block_size, other.spec.block_size]


@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_window_and_full_history_drafts_follow_their_own_ownership(dcp_sharded):
    config, target, window = _window_case()
    full_name, window_name = "model.layers.93.attn", "model.layers.94.attn"
    full_spec = AscendMLAAttentionSpec(
        block_size=12288,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
    )
    full = KVCacheLayerConfig(FullAttentionManager.config(), full_spec, is_draft=True)
    target_groups = paired_sfa_cache_groups(config, target)
    groups = paired_sfa_cache_groups(config, target | {full_name: full, window_name: window})
    window_group = next(group for group in groups if window_name in group.layer_names)
    assert window_group.layer_names == [window_name]
    assert window_group.block_size == window.spec.block_size
    full_group = next(group for group in groups if full_name in group.layer_names)
    assert full_group.kv_cache_specs[full_name] is full_spec
    assert full_name in full_group.draft_layers
    if dcp_sharded == target_groups[0].dcp_sharded:
        assert full_group is groups[0]
    else:
        assert full_group.layer_names == [full_name]
        assert groups[0] == target_groups[0]


@pytest.mark.parametrize("draft_kind", ["window", "separate_full", "shared_full"])
def test_only_shared_drafts_require_matching_block_table_coverage(monkeypatch, draft_kind):
    config, target, window = _window_case()
    target_groups = paired_sfa_cache_groups(config, target)
    name = "model.layers.93.attn"
    draft = (
        window
        if draft_kind == "window"
        else KVCacheLayerConfig(
            FullAttentionManager.config(),
            AscendMLAAttentionSpec(
                block_size=12288,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                dcp_sharded=target_groups[0].dcp_sharded != (draft_kind == "separate_full"),
            ),
            is_draft=True,
        )
    )
    layer_configs = target | {name: draft}

    def native_group(layers):
        return SimpleNamespace(
            max_num_blocks_per_req=lambda *args: 999 if any("indexer" in key for key in layers) else 12
        )

    monkeypatch.setattr(paired_sfa_cache, "KVCacheGroup", SimpleNamespace(from_layers=native_group), raising=False)
    if draft_kind == "shared_full":
        with pytest.raises(ValueError, match="identical block-table coverage"):
            paired_sfa_cache_groups(config, layer_configs)
    else:
        groups = paired_sfa_cache_groups(config, layer_configs)
        assert groups[:-1] == target_groups
        assert groups[-1].layer_names == [name]
