# SPDX-License-Identifier: Apache-2.0
"""Allocation descriptors and ownership for uncompressed paired SFA caches."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention import attention_v1
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBackend
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils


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
            specs[name + ".linear_attn"] = LegacyMambaSpec(
                block_size=1536,
                shapes=((3, 4608), (12, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                mamba_cache_mode="align",
                page_size_padded=1536 * 656,
            )
    return specs


def make_config():
    return SimpleNamespace(
        kv_transfer_config=None,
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
    )


@pytest.mark.parametrize(
    ("main_format", "indexer_format", "replicas"),
    [
        pytest.param("split", "plain", 1, id="split-main"),
        pytest.param("c8", "c8", 1, id="c8-main-and-indexer"),
        pytest.param("turboquant", "c4", 4, id="packed-main-replicated-c4-indexer"),
    ],
)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_paired_sfa_runtime_views(monkeypatch, main_format, indexer_format, replicas, layout):
    main_name = "model.layers.0.attn"
    indexer_name = "model.layers.0.indexer.k_cache"
    state_name = "model.layers.1.linear_attn"
    draft_name = "model.layers.2.attn"
    manager_block_size, kernel_block_size = 256, 128
    main_widths = {"split": (512, 64), "c8": (656,), "turboquant": (386,)}[main_format]
    main_dtype = torch.bfloat16 if main_format == "split" else torch.int8
    main_spec = AscendMLAAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=1,
        head_size=sum(main_widths),
        dtype=main_dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_sparse_sfa_c8=main_format == "c8",
        cache_sparse_sfa_turboquant=main_format == "turboquant",
    )
    indexer_width, indexer_dtype = {
        "plain": (128, torch.bfloat16),
        "c8": (128, torch.int8),
        "c4": (64, torch.uint8),
    }[indexer_format]
    scale_shape, scale_dtype = {
        "plain": ((), torch.int8),
        "c8": ((1,), torch.float32),
        "c4": ((2, 2), torch.float8_e8m0fnu),
    }[indexer_format]
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=manager_block_size,
        num_kv_heads=1,
        head_size=indexer_width,
        dtype=indexer_dtype,
        scale_dim={"plain": 0, "c8": 1, "c4": 4}[indexer_format],
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=indexer_format == "c8",
        cache_sparse_li_c4=indexer_format == "c4",
        sfa_dcp_replicated_indexer_size=replicas,
    )
    state_spec = LegacyMambaSpec(
        block_size=manager_block_size,
        shapes=((2, 4), (4,)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
        page_size_padded=main_spec.page_size_bytes,
    )
    draft_spec = FullAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        is_draft=True,
    )
    vllm_config = make_config()
    vllm_config.model_config.max_model_len = 32768
    vllm_config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    specs = {main_name: main_spec, indexer_name: indexer_spec, state_name: state_spec, draft_name: draft_spec}
    groups = paired_sfa_cache_groups(vllm_config, specs)
    config = paired_sfa_cache_config(vllm_config, groups, num_blocks=2)
    backends = {
        main_name: AscendSFABackend,
        indexer_name: AscendSFAIndexerBackend,
        state_name: KimiKDAHostMetadataBackend,
        draft_name: attention_v1.AscendAttentionBackend,
    }
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda backend=backend: backend) for name, backend in backends.items()
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: {})
    cache_layout = KVCacheLayout.LBHNC if layout == "HND" else KVCacheLayout.LBNHC

    kernel_block_sizes = [kernel_block_size, manager_block_size]
    caches = attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), cache_layout, kernel_block_sizes)
    main, indexer, states = (caches[name] for name in (main_name, indexer_name, state_name))
    main_prefix = (4, kernel_block_size, 1)
    indexer_prefix = (4 * replicas, kernel_block_size, 1)
    assert isinstance(main, tuple) and isinstance(indexer, tuple) and isinstance(states, list)
    assert [view.shape for view in main] == [(*main_prefix, width) for width in main_widths]
    assert [view.dtype for view in main] == [main_dtype] * len(main_widths)
    assert all(view.stride(0) * view.element_size() == main_spec.page_size_bytes // 2 for view in main)
    if len(main) > 1:
        assert main[1].data_ptr() - main[0].data_ptr() == main[0][0].nbytes
    assert indexer[0].shape == (*indexer_prefix, indexer_width)
    assert indexer[0].dtype == indexer_dtype
    assert len(indexer) == (2 if scale_shape else 1)
    if scale_shape:
        assert indexer[1].shape == (*indexer_prefix, *scale_shape)
        assert indexer[1].dtype == scale_dtype
        assert indexer[1].data_ptr() - indexer[0].data_ptr() == indexer[0][0].nbytes
    indexer_slot_bytes = indexer_spec.page_size_bytes // (2 * replicas)
    assert all(view.stride(0) * view.element_size() == indexer_slot_bytes for view in indexer)
    assert [view.shape for view in states] == [(2, *shape) for shape in state_spec.shapes]
    assert [view.dtype for view in states] == list(state_spec.dtypes)
    assert main[0].data_ptr() == states[0].data_ptr()
    assert indexer[0].data_ptr() - main[0].data_ptr() == 2 * main_spec.page_size_bytes

    draft = caches[draft_name]
    assert isinstance(draft, tuple) and len(draft) == 2
    key, value = draft
    expected_shape = (4, 2, kernel_block_size, 64) if layout == "HND" else (4, kernel_block_size, 2, 64)
    assert key.shape == value.shape == expected_shape
    assert key.dtype == value.dtype == draft_spec.dtype
    descriptor = next(tensor for tensor in config.kv_cache_tensors if tensor.layers == [draft_name])
    backing_base = main[0].data_ptr() - next(
        tensor.offset for tensor in config.kv_cache_tensors if tensor.layers == [main_name]
    )
    assert key.data_ptr() == backing_base + descriptor.offset
    assert value.data_ptr() - key.data_ptr() == key[0].nbytes
    assert (
        key.stride(0) * key.element_size() == value.stride(0) * value.element_size() == draft_spec.page_size_bytes // 2
    )


def test_token_blocks_unchanged_and_components_share_ids():
    specs, config = make_specs(), make_config()
    groups = paired_sfa_cache_groups(config, specs)
    assert len(groups) == 4
    assert [len(g.layer_names) for g in groups] == [48, 23, 23, 23]
    assert all(isinstance(g.kv_cache_spec, MambaSpec) for g in groups[1:])
    assert {s.block_size for s in specs.values()} == {1536}
    assert {s.page_size_bytes for s in specs.values()} == {1007616, 202752}
    assert paired_sfa_pool_bytes(groups) == 29048832
    config.cache_config.num_gpu_blocks_override = 99
    plan = paired_sfa_cache_config(config, groups, num_blocks=604)
    assert plan.num_blocks == 604
    backing_size = 29048832 * 604
    assert backing_size <= 17556701184
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {backing_size}
    assert len(plan.kv_cache_tensors) == 5
    assert len(groups[0].kv_cache_spec.kv_cache_specs) == 48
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
    groups = paired_sfa_cache_groups(config, make_specs())
    plan = paired_sfa_cache_config(config, groups, num_blocks=604)
    assert plan.prefix_cache_retention_interval == interval


def test_pipeline_projection_retains_only_local_slot_cost():
    groups = paired_sfa_cache_groups(make_config(), make_specs())
    projected = [
        KVCacheGroupSpec([n for n in g.layer_names if int(n.split(".")[2]) < 24], g.kv_cache_spec) for g in groups
    ]
    assert paired_sfa_pool_bytes(projected) == 6 * (1007616 + 202752)


def test_dspark_preserves_target_recurrent_budget_and_order():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    target = make_specs()
    target_groups = paired_sfa_cache_groups(config, target)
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
    groups = paired_sfa_cache_groups(config, specs)
    draft_names = [f"model.layers.{layer}.attn" for layer in range(93, 108)]
    assert [len(g.layer_names) for g in groups] == [63, 23, 23, 23]
    assert groups[0].layer_names == target_groups[0].layer_names + draft_names
    assert groups[0].is_eagle_group
    assert groups[1:] == target_groups[1:]
    assert groups[0].kv_cache_spec.kv_cache_specs == {**target_groups[0].kv_cache_spec.kv_cache_specs, **draft}
    draft_bytes = sum(spec.page_size_bytes for spec in draft.values())
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + draft_bytes

    # PP filters only local layer names; the global full-history specs still
    # identify the target geometry on a stage that owns only draft layers.
    projected = [replace(g, layer_names=[n for n in g.layer_names if n in draft]) for g in groups]
    assert projected[0].kv_cache_spec is groups[0].kv_cache_spec
    assert paired_sfa_pool_bytes(projected) == draft_bytes


@pytest.mark.parametrize("dcp_size", [1, 8])
@pytest.mark.parametrize("dcp_sharded", [False, True])
def test_dense_draft_retains_sharding_coverage_and_separate_storage(dcp_size, dcp_sharded):
    config = make_config()
    config.model_config.max_model_len = 32768
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp_size)
    specs = make_specs()
    target_groups = paired_sfa_cache_groups(config, specs)
    name = "model.layers.93.attn"
    draft = FullAttentionSpec(
        block_size=1536,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        is_draft=True,
        dcp_sharded=dcp_sharded,
    )
    groups = paired_sfa_cache_groups(config, {**specs, name: draft})
    draft_group = next(group for group in groups if name in group.layer_names)
    assert draft_group.kv_cache_spec.dcp_sharded == dcp_sharded
    assert not draft_group.is_eagle_group
    assert draft_group.kv_cache_spec.max_num_blocks_per_req(config, 32768) == draft.max_num_blocks_per_req(
        config, 32768
    )
    assert (draft_group is groups[0]) == dcp_sharded
    assert groups[1:4] == target_groups[1:]
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + draft.page_size_bytes
    plan = paired_sfa_cache_config(config, groups, num_blocks=(2**30) // paired_sfa_pool_bytes(groups))
    draft_tensor = next(tensor for tensor in plan.kv_cache_tensors if tensor.layers == [name])
    assert draft_tensor.block_stride == draft.page_size_bytes
    assert draft_tensor.offset + draft_tensor.layer_stride == draft_tensor.size


def test_target_only_without_recurrent_layers_keeps_one_full_history_group():
    specs = {name: spec for name, spec in make_specs().items() if not isinstance(spec, MambaSpec)}
    groups = paired_sfa_cache_groups(make_config(), specs)
    assert [len(g.layer_names) for g in groups] == [48]
    assert groups[0].kv_cache_spec.kv_cache_specs == specs
    assert paired_sfa_pool_bytes(groups) == 29048832


def test_mismatched_component_blocks_rejected():
    specs = make_specs()
    name = next(n for n in specs if n.endswith(".k_cache"))
    specs[name] = replace(specs[name], block_size=3072)
    with pytest.raises(ValueError, match="same local token block"):
        paired_sfa_cache_groups(make_config(), specs)


@pytest.mark.parametrize("model_type", ["kimi_k31", "kimi_k3", "deepseek_v32", "glm_moe_dsa"])
def test_paired_planner_selection_uses_outer_model_type(monkeypatch, model_type):
    config, specs = make_config(), make_specs()
    config.model_config.hf_config.model_type = model_type
    paired = Mock(return_value=[])
    upstream = Mock(return_value=[])
    monkeypatch.setattr(kv_cache_config_builder, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(kv_cache_config_builder, "get_qwen4_exp_kv_cache_groups", lambda *_: None)
    monkeypatch.setattr(kv_cache_config_builder, "group_and_unify_kv_cache_specs", lambda *_: None)
    monkeypatch.setattr(kv_cache_config_builder, "_get_kimi_k3_dspark_mixed_kv_cache_groups", lambda *a, **k: None)
    monkeypatch.setattr(kv_cache_config_builder.DefaultKVCacheConfigBuilder, "get_kv_cache_groups", upstream)

    inputs = specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)
    actual = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, inputs)

    # The same hybrid cache geometry must not opt unrelated models into K3.1.
    # K3.1's nested text config still reports kimi_linear.
    selected, other = (paired, upstream) if model_type == "kimi_k31" else (upstream, paired)
    if not vllm_version_is("0.34.0") and model_type == "kimi_k31":
        assert actual == selected.return_value
        selected.assert_called_once_with(config, specs, layer_configs=inputs)
    else:
        assert actual is selected.return_value
        selected.assert_called_once_with(config, inputs)
    other.assert_not_called()


def test_grouping_preserves_platform_aligned_specs():
    specs = make_specs()
    original = specs.copy()
    first = paired_sfa_cache_groups(make_config(), specs)
    second = paired_sfa_cache_groups(make_config(), specs)
    assert specs == original
    assert paired_sfa_pool_bytes(first) == paired_sfa_pool_bytes(second) == 29048832


def test_generic_planner_reproduces_paired_sfa_pool_accounting():
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")

    specs, config = make_specs(), make_config()
    config.model_config.max_model_len = 4096
    config.max_in_flight_tokens = 4096
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    groups = paired_sfa_cache_groups(config, specs)

    # Admission must derive from the same per-group page counts and the same
    # paired-SFA pool divisor the tensors are materialized with.
    request_blocks = sum(
        (group.kv_cache_spec.max_memory_usage_bytes(config) + group.kv_cache_spec.page_size_bytes - 1)
        // group.kv_cache_spec.page_size_bytes
        for group in groups
    )
    assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
        request_blocks * paired_sfa_pool_bytes(groups)
    )


def test_grouping_rejects_obsolete_state_padding():
    specs = {
        n: replace(s, page_size_padded=66502656) if isinstance(s, MambaSpec) else s for n, s in make_specs().items()
    }
    with pytest.raises(ValueError, match="recurrent pages must match"):
        paired_sfa_cache_groups(make_config(), specs)


def test_a3_int8_fp16_pages_preserve_tp16_recurrent_ownership():
    specs = {}
    for name, spec in make_specs().items():
        if isinstance(spec, MambaSpec):
            spec = replace(spec, shapes=((3, 2304), (6, 128, 128)), page_size_padded=768 * 656)
        elif isinstance(spec, AscendSFAIndexerCacheSpec):
            spec = replace(spec, scale_dtype=torch.float16)
        specs[name] = replace(spec, block_size=768)
    config = make_config()
    groups = paired_sfa_cache_groups(config, specs)
    # 24 packed-MLA pages (768*656 bytes) plus 24 INT8/FP16 indexer
    # pages (768*(128+2) bytes); recurrent checkpoints alias main slots.
    assert {spec.page_size_bytes for spec in specs.values()} == {503808, 99840}
    assert {spec.block_size for spec in specs.values()} == {768}
    assert paired_sfa_pool_bytes(groups) == 14487552
    plan = paired_sfa_cache_config(config, groups, num_blocks=8)
    assert plan.num_blocks == 8
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {115900416}
    assert all(
        spec.sfa_dcp_replicated_indexer_size == 1
        for spec in specs.values()
        if isinstance(spec, AscendSFAIndexerCacheSpec)
    )


def test_dspark_c8_draft_uses_dense_fp8_regions_without_changing_target_groups():
    config = make_config()
    config.model_config.max_model_len = 8192
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    target_groups = paired_sfa_cache_groups(config, make_specs())
    draft = {
        f"model.layers.{layer}.attn": AscendMLAAttentionSpec(
            block_size=1536,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.float8_e4m3fn,
            is_draft=True,
            non_causal_multi_token_decode=True,
        )
        for layer in range(93, 98)
    }
    groups = paired_sfa_cache_groups(config, {**make_specs(), **draft})

    assert [len(group.layer_names) for group in groups] == [53, 23, 23, 23]
    assert groups[1:] == target_groups[1:]
    assert all(not spec.uses_packed_sfa_main_cache for spec in draft.values())
    draft_page_bytes = 1536 * 576
    assert {spec.page_size_bytes for spec in draft.values()} == {draft_page_bytes}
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
    specs, config = make_specs(), make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    builder = AscendKVCacheConfigBuilder()
    inputs = specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)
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
    raw_inputs = raw_specs if vllm_version_is("0.34.0") else make_layer_cache_configs(raw_specs)
    raw_keys = list(raw_inputs.keys())
    raw_copy = dict(raw_inputs)

    builder = AscendKVCacheConfigBuilder()
    raw_groups = builder.get_kv_cache_groups(config, raw_inputs)
    assert raw_inputs == raw_copy
    assert list(raw_inputs.keys()) == raw_keys

    reordered = {**target, **draft}
    reordered_inputs = reordered if vllm_version_is("0.34.0") else make_layer_cache_configs(reordered)
    reordered_groups = builder.get_kv_cache_groups(config, reordered_inputs)
    assert raw_groups == reordered_groups

    raw_plan = builder.get_kv_cache_config_from_groups(config, raw_groups, num_blocks=2)
    reordered_plan = builder.get_kv_cache_config_from_groups(config, reordered_groups, num_blocks=2)
    assert raw_plan.kv_cache_tensors == reordered_plan.kv_cache_tensors
