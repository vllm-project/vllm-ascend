# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GLM-Next cache grouping, physical layout, and capacity accounting."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheTensor, MambaSpec, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from tests.kv_cache_utils import create_kv_cache_runtime_views, get_kv_cache_layer_configs
from tests.ut.cache_fixtures import MambaLayout
from tests.ut.kvpp_utils import cache_block_bytes, cache_model_config, make_layer_cache_configs, project_cache_groups
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend
from vllm_ascend.attention.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendMLAAttentionSpec
from vllm_ascend.models.glm5next.cache_config import (
    Glm5NextCacheMixin,
    _get_glm5_next_cache_layout,
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
    is_glm5_next_groups,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers


@pytest.mark.parametrize("pool", [4, 16])
@pytest.mark.parametrize("speculative_blocks", [0, 5])
def test_platform_builder_accounts_for_both_glm_page_classes(pool, speculative_blocks):
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    if not hasattr(planning, "_pool_bytes_per_block_from_builder"):
        pytest.skip("Requires the upstream builder pool-accounting hook")
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_ascend.platform import NPUPlatform

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    specs = {
        name: replace(spec, params=replace(spec.params, num_speculative_blocks=speculative_blocks))
        if isinstance(spec, MambaSpec)
        else spec
        for name, spec in make_specs(pool).items()
    }
    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(specs))
    physical = get_glm5_next_kv_cache_config(config, groups, num_blocks=1)
    expected = groups[0].page_size_bytes
    assert {tensor.size for tensor in physical.kv_cache_tensors} == {expected}
    assert len({tensor.block_stride for tensor in physical.kv_cache_tensors}) == 2
    assert all(
        tensor.layer_stride == physical.num_blocks * tensor.block_stride > 0 for tensor in physical.kv_cache_tensors
    )
    assert (
        max(
            tensor.offset + len(get_kv_cache_tensor_layers(tensor)) * tensor.layer_stride
            for tensor in physical.kv_cache_tensors
        )
        == expected
    )
    builder = resolve_obj_by_qualname(NPUPlatform.get_kv_cache_config_builder_cls(config))()
    config.cache_config.num_gpu_blocks_override = 7
    assert planning._pool_bytes_per_block_from_builder(builder, config, groups) == expected
    assert config.cache_config.num_gpu_blocks_override == 7


def test_platform_builder_preserves_default_non_glm_accounting():
    pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    spec = replace(make_specs()["model.layers.3.attn"], model_version=None)
    groups = [KVCacheGroup.from_layers(make_layer_cache_configs({"attn": spec}))]
    assert AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(make_config(), groups) is None


def make_config(*, retention_interval: int | None = 0):
    return SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=cache_model_config(
            Glm5NextCacheMixin, max_model_len=2048, hf_config=SimpleNamespace(model_type="glm_moe_dsa")
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            max_dcp_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        max_in_flight_tokens=32,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            prefix_cache_retention_interval=retention_interval,
        ),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("retention_interval", [None, 0, 4096])
def test_kv_cache_config_preserves_retention_interval(retention_interval):
    config = make_config(retention_interval=retention_interval)
    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(make_specs()))
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=10)
    assert plan.prefix_cache_retention_interval == retention_interval


def make_specs(pool: int = 16):
    specs = {
        "model.layers.3.attn": MLAAttentionSpec(
            block_size=512,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            model_version="glm5_next",
        ),
        "model.layers.3.indexer.k_cache": MLAAttentionSpec(
            block_size=512,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            tokens_per_state=pool,
        ),
        "model.layers.3.indexer.tail_cache": AscendIndexerKPoolTailSpec(
            block_size=pool,
            ring_capacity=pool,
            sliding_window=pool,
            compress_ratio=pool,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float32,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
    }
    for layer_idx in range(3):
        specs[f"model.layers.{layer_idx}.linear_attn"] = MambaLayout(
            block_size=512,
            shapes=((3, 16), (1, 16, 16)),
            dtypes=(torch.bfloat16, torch.float32),
        )
    return specs


@pytest.mark.parametrize("pool", [4, 16])
def test_groups_share_block_ids_and_pack_two_page_classes(pool):
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    specs = make_specs(pool)
    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(dict(reversed(list(specs.items())))))
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert groups[0].layer_names == [
        "model.layers.3.attn",
        "model.layers.3.indexer.k_cache",
    ]
    assert len(groups) == 5  # full, state, and three interleaved KDA groups
    assert layout.main_slot_count == layout.small_slot_count == 1

    bytes_per_block = layout.main_page_size + layout.small_page_size
    config.cache_config.num_gpu_blocks_override = 99
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=20)
    assert plan.num_blocks == 20
    assert len(plan.kv_cache_tensors) == 6  # MLA, 3 KDA groups, indexer, and tail
    assert all(isinstance(tensor, KVCacheTensor) for tensor in plan.kv_cache_tensors)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {20 * bytes_per_block}
    assert [tensor.block_stride for tensor in plan.kv_cache_tensors] == [
        layout.main_page_size,
        layout.main_page_size,
        layout.main_page_size,
        layout.main_page_size,
        layout.small_page_size,
        layout.small_page_size,
    ]
    assert all(tensor.layer_stride == plan.num_blocks * tensor.block_stride > 0 for tensor in plan.kv_cache_tensors)

    placements = {
        layer_name: tensor for tensor in plan.kv_cache_tensors for layer_name in get_kv_cache_tensor_layers(tensor)
    }
    main = placements[layout.mla_names[0]]
    indexer = placements[layout.indexer_names[0]]
    state = placements[layout.tail_names[0]]
    assert main.offset == 0
    assert all(placements[group.layer_names[0]].offset == 0 for group in layout.mamba_groups)
    assert indexer.offset == state.offset == 20 * layout.main_page_size
    assert state is not indexer
    assert get_kv_cache_tensor_layers(main) == [layout.mla_names[0]]
    assert get_kv_cache_tensor_layers(indexer) == [layout.indexer_names[0]]
    assert get_kv_cache_tensor_layers(state) == [layout.tail_names[0]]

    # Scheduler groups consume disjoint IDs from the shared global BlockPool.
    required_blocks = sum(group.max_allocated_blocks_per_request(config) for group in groups)
    assert cache_block_bytes(config, groups) == bytes_per_block
    assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
        required_blocks * bytes_per_block
    )


def test_standalone_mtp_layout_has_no_mamba_groups():
    specs = {name: spec for name, spec in make_specs().items() if not isinstance(spec, MambaSpec)}
    groups = get_glm5_next_kv_cache_groups(make_config(), make_layer_cache_configs(specs))
    layout = _get_glm5_next_cache_layout(groups)
    assert len(groups) == 2
    assert layout is not None
    assert layout.mamba_groups == ()


def test_fp8_shared_pages_preserve_tail_rows_and_kernel_scale_alignment():
    specs = make_specs(pool=4)
    indexer_name = "model.layers.3.indexer.k_cache"
    tail_name = "model.layers.3.indexer.tail_cache"
    specs["model.layers.3.attn"] = replace(specs["model.layers.3.attn"], block_size=640)
    specs[indexer_name] = AscendMLAAttentionSpec(
        block_size=640,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        model_version="glm5_next",
        tokens_per_state=4,
    )
    original_specs = dict(specs)
    groups = get_glm5_next_kv_cache_groups(make_config(), make_layer_cache_configs(specs))
    assert specs == original_specs
    planned_specs = {name: group.kv_cache_specs[name] for group in groups[:2] for name in group.layer_names}
    plan = get_glm5_next_kv_cache_config(make_config(), groups, num_blocks=3)
    descriptor = next(tensor for tensor in plan.kv_cache_tensors if indexer_name in get_kv_cache_tensor_layers(tensor))
    backing = torch.zeros(plan.kv_cache_tensors[0].size, dtype=torch.int8)
    runtime_views = create_kv_cache_runtime_views(
        plan,
        backing,
        [
            AttentionGroup(AscendIndexerKPoolBackend, [indexer_name], planned_specs[indexer_name], 0),
            AttentionGroup(AscendIndexerKPoolTailBackend, [tail_name], planned_specs[tail_name], 1),
        ],
        [128, 4],
        {},
    )
    (tail,) = runtime_views[tail_name]
    page_rows = planned_specs[tail_name].page_size_bytes // (
        2 * planned_specs[tail_name].head_size * tail.element_size()
    )
    assert page_rows * tail.shape[-1] == tail.stride(0)

    keys, scales = runtime_views[indexer_name]
    page_bytes = descriptor.block_stride
    assert keys.shape == (15, 32, 1, 128)
    assert scales.shape == (15, 32, 1, 1)
    assert keys.stride(0) == scales.stride(0) * scales.element_size() == page_bytes // 5
    assert scales.data_ptr() - keys.data_ptr() == 32 * 128
    assert keys.data_ptr() == tail.data_ptr() == backing.data_ptr() + descriptor.offset
    assert page_bytes == 25600


@pytest.mark.parametrize(
    "block_size,lookahead,bf16_page_bytes,fp8_page_bytes",
    [(128, 0, 8192, 5120), (128, 5, 9216, 9216), (512, 5, 32768, 17408), (640, 5, 40960, 25600)],
)
def test_fp8_cache_budget_accounts_for_scales_tail_and_padding(block_size, lookahead, bf16_page_bytes, fp8_page_bytes):
    config = make_config()
    budget = 64 * 1024 * 1024
    bytes_per_block, capacities = [], []
    for dtype, expected_page_bytes in ((torch.bfloat16, bf16_page_bytes), (torch.float8_e4m3fn, fp8_page_bytes)):
        specs = make_specs(pool=4)
        specs["model.layers.3.attn"] = replace(specs["model.layers.3.attn"], block_size=block_size)
        specs["model.layers.3.indexer.k_cache"] = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=dtype,
            scale_dim=1 if dtype == torch.float8_e4m3fn else 0,
            scale_dtype=torch.float32 if dtype == torch.float8_e4m3fn else torch.int8,
            model_version="glm5_next",
            tokens_per_state=4,
        )
        specs["model.layers.3.indexer.tail_cache"] = replace(
            specs["model.layers.3.indexer.tail_cache"], ring_capacity=4 + lookahead
        )
        groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(specs))
        layout = _get_glm5_next_cache_layout(groups)
        assert layout is not None and layout.small_page_size == expected_page_bytes
        plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=budget // cache_block_bytes(config, groups))
        block_bytes = cache_block_bytes(config, groups)
        assert {tensor.size for tensor in plan.kv_cache_tensors} == {plan.num_blocks * block_bytes}
        assert plan.num_blocks * block_bytes <= budget
        bytes_per_block.append(block_bytes)
        capacities.append(plan.num_blocks)

    assert bytes_per_block[0] - bytes_per_block[1] == bf16_page_bytes - fp8_page_bytes
    if fp8_page_bytes < bf16_page_bytes:
        assert capacities[1] > capacities[0]
    else:
        assert capacities[1] == capacities[0]


def test_pipeline_projection_supports_a_mamba_only_worker():
    config = make_config()
    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(make_specs()))
    local_mamba_name = groups[2].layer_names[0]
    projected_groups = project_cache_groups(groups, [local_mamba_name])

    assert projected_groups[1].manager_cls is CircularBufferManager
    assert is_glm5_next_groups(projected_groups)
    assert not is_glm5_next_groups([replace(projected_groups[1], manager_config=CircularBufferManager.config())])
    layout = _get_glm5_next_cache_layout(projected_groups)
    assert layout is not None
    assert layout.mla_names == layout.indexer_names == layout.tail_names == ()
    assert layout.main_slot_count == 1
    assert layout.small_slot_count == 0

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    plan = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, projected_groups, num_blocks=10)
    assert cache_block_bytes(config, projected_groups) == layout.main_page_size
    assert plan.num_blocks == 10
    assert len(plan.kv_cache_tensors) == 1
    assert get_kv_cache_tensor_layers(plan.kv_cache_tensors[0]) == [local_mamba_name]


def test_pp_worker_preserves_empty_kda_groups_and_only_charges_local_slots():
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(make_specs()))
    local = [name for group in groups[:3] for name in group.layer_names]
    projected = project_cache_groups(groups, local)
    plan = builder.get_kv_cache_config_from_groups(config, projected, 7)
    assert [len(g.layer_names) for g in plan.kv_cache_groups] == [2, 1, 1, 0, 0]
    assert sorted(n for tensor in plan.kv_cache_tensors for n in tensor.layers) == sorted(local)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {7 * groups[0].page_size_bytes}
    assert cache_block_bytes(config, projected) == groups[0].page_size_bytes


def test_missing_paired_cache_is_rejected():
    specs = make_specs()
    del specs["model.layers.3.indexer.tail_cache"]
    with pytest.raises(ValueError, match="requires"):
        get_glm5_next_kv_cache_groups(make_config(), make_layer_cache_configs(specs))


def test_sliding_window_draft_caches_use_independent_physical_tensors():
    config = make_config()
    specs = make_specs()
    draft_names = []
    for layer_idx in range(10, 14):
        name = f"model.layers.{layer_idx}.self_attn.attn"
        draft_names.append(name)
        specs[name] = AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
        )

    layers = make_layer_cache_configs(specs)
    for name in draft_names:
        layers[name] = SlidingWindowManager.layer_config(specs[name], sliding_window=16)
    groups = get_glm5_next_kv_cache_groups(config, layers)
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert layout.draft_groups
    assert {name for group in layout.draft_groups for name in group.layer_names} == set(draft_names)

    budget = 1024 * 1024
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=budget // cache_block_bytes(config, groups))
    expected_backing = plan.num_blocks * cache_block_bytes(config, groups)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {expected_backing}
    assert all(tensor.layer_stride == plan.num_blocks * tensor.block_stride > 0 for tensor in plan.kv_cache_tensors)
    assert (
        max(
            tensor.offset + len(get_kv_cache_tensor_layers(tensor)) * tensor.layer_stride
            for tensor in plan.kv_cache_tensors
        )
        == expected_backing
    )
    draft_tensors = [
        tensor
        for tensor in plan.kv_cache_tensors
        if any(name in draft_names for name in get_kv_cache_tensor_layers(tensor))
    ]
    assert [name for tensor in draft_tensors for name in get_kv_cache_tensor_layers(tensor)] == draft_names
    expected_offset = plan.num_blocks * layout.main_page_size * layout.main_slot_count
    for draft_tensor in draft_tensors:
        assert draft_tensor.offset == expected_offset
        expected_offset += len(get_kv_cache_tensor_layers(draft_tensor)) * draft_tensor.layer_stride


@pytest.mark.parametrize(
    "method,num_speculative_tokens",
    [(None, 0), ("deepseek_mtp", 3), ("dflash", 7)],
    ids=["no-speculation", "mtp", "dflash2"],
)
def test_worker_and_planner_preserve_glm5_next_native_pages(monkeypatch, method, num_speculative_tokens):
    from tests import kv_cache_utils as cache_storage
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.speculative_config = (
        SimpleNamespace(method=method, num_speculative_tokens=num_speculative_tokens) if method is not None else None
    )
    specs = make_specs()
    main_name = "model.layers.3.attn"
    kda_name = "model.layers.0.linear_attn"
    native_kda_page_size = specs[kda_name].page_size_bytes
    expected_main_stride = specs[main_name].page_size_bytes
    draft_specs = {}
    if method == "deepseek_mtp":
        draft_specs = {
            "model.layers.4.attn": specs[main_name],
            "model.layers.4.indexer.k_cache": specs["model.layers.3.indexer.k_cache"],
            "model.layers.4.indexer.tail_cache": specs["model.layers.3.indexer.tail_cache"],
        }
    elif method == "dflash":
        config.parallel_config.prefill_context_parallel_size = 8
        # This draft page exceeds the target MLA page, verifying the collector does not pre-align pages.
        draft_specs["draft.layers.4.attn"] = AttentionSpec(
            block_size=128,
            num_kv_heads=16,
            head_size=128,
            dtype=torch.bfloat16,
        )

    configs = make_layer_cache_configs(specs | draft_specs)
    if method == "dflash":
        name = "draft.layers.4.attn"
        configs[name] = SlidingWindowManager.layer_config(draft_specs[name], sliding_window=2048)
    # The layer fixtures already publish the backend's cache geometry.
    layers = {
        name: SimpleNamespace(
            get_kv_cache_spec=lambda _config, spec=spec: spec,
            get_kv_cache_config=lambda _config, name=name: configs[name],
            get_attn_backend=lambda: None,
            is_draft_layer=name in draft_specs,
        )
        for name, spec in (specs | draft_specs).items()
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr("vllm.v1.worker.gpu.attn_utils.customize_layer_config", lambda _backend, config, _name: config)
    get_layer_caches = get_kv_cache_layer_configs

    worker_caches = get_layer_caches(config)
    kda_cache = worker_caches[kda_name]
    assert getattr(kda_cache, "spec", kda_cache).page_size_bytes == native_kda_page_size
    if method == "dflash":
        # A pipeline stage can own recurrent layers and draft KV without target MLA.
        local_layers = {name: layers[name] for name in (kda_name, *draft_specs)}
        monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: local_layers)
        local_kda_cache = get_layer_caches(config)[kda_name]
        assert getattr(local_kda_cache, "spec", local_kda_cache).page_size_bytes == native_kda_page_size

    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, worker_caches)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    main_tensor = next(tensor for tensor in plan.kv_cache_tensors if main_name in get_kv_cache_tensor_layers(tensor))
    assert main_tensor.block_stride == expected_main_stride
    if method == "dflash":
        draft_name = next(iter(draft_specs))
        draft_tensor = next(
            tensor for tensor in plan.kv_cache_tensors if draft_name in get_kv_cache_tensor_layers(tensor)
        )
        assert get_kv_cache_tensor_layers(draft_tensor) == [draft_name]
        assert draft_tensor.block_stride == draft_specs[draft_name].page_size_bytes


def test_misaligned_logical_block_is_rejected():
    specs = make_specs(pool=16)
    object.__setattr__(
        specs["model.layers.3.indexer.k_cache"],
        "tokens_per_state",
        15,
    )
    with pytest.raises(ValueError, match="divisible"):
        get_glm5_next_kv_cache_groups(make_config(), make_layer_cache_configs(specs))


@pytest.mark.parametrize("packed_main", [False, True])
def test_worker_preserves_glm5_next_physical_pool_budget(packed_main):
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.model_config.max_model_len = 1048576
    config.model_config.hf_text_config = SimpleNamespace(model_type="glm5_next", index_topk=2048, index_kpool=16)
    config.cache_config.get_resolved_kv_cache_layout = lambda: SimpleNamespace(
        is_layer_compact=True, is_block_compact=True
    )
    specs = make_specs()
    if packed_main:
        specs["model.layers.3.attn"] = AscendMLAAttentionSpec(
            block_size=512,
            num_kv_heads=1,
            head_size=528,
            dtype=torch.int8,
            cache_sparse_sfa_c8=True,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(specs))
    required = planning._max_memory_usage_bytes_from_groups(builder, config, groups)
    pool_bytes = cache_block_bytes(config, groups)
    plan = builder.get_kv_cache_config_from_groups(config, groups, required // pool_bytes)
    assert plan.num_blocks * pool_bytes == required
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {required}
    assert all(tensor.layer_stride == plan.num_blocks * tensor.block_stride > 0 for tensor in plan.kv_cache_tensors)
    assert (
        max(
            tensor.offset + len(get_kv_cache_tensor_layers(tensor)) * tensor.layer_stride
            for tensor in plan.kv_cache_tensors
        )
        == required
    )


def test_glm5_next_collector_aligned_planner_characterization():
    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    specs = make_specs()
    main_page = specs["model.layers.3.attn"].page_size_bytes
    aligned = {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in specs.items()
    }
    builder = AscendKVCacheConfigBuilder()
    aligned_inputs = make_layer_cache_configs(aligned)
    groups = builder.get_kv_cache_groups(config, aligned_inputs)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=4)

    assert [g.layer_names for g in groups] == [
        ["model.layers.3.attn", "model.layers.3.indexer.k_cache"],
        ["model.layers.3.indexer.tail_cache"],
        ["model.layers.0.linear_attn"],
        ["model.layers.1.linear_attn"],
        ["model.layers.2.linear_attn"],
    ]
    expected_size = 4 * (main_page + 16384)
    assert [(t.size, t.block_stride, t.layer_stride, t.offset) for t in plan.kv_cache_tensors] == [
        (expected_size, main_page, 4 * main_page, 0),
        (expected_size, main_page, 4 * main_page, 0),
        (expected_size, main_page, 4 * main_page, 0),
        (expected_size, main_page, 4 * main_page, 0),
        (expected_size, 16384, 4 * 16384, 4 * main_page),
        (expected_size, 16384, 4 * 16384, 4 * main_page),
    ]


def test_glm53_flash_small_pool_does_not_pad_main_pool():
    config = make_config()
    raw_specs = make_specs(pool=16)
    small_page = raw_specs["model.layers.3.indexer.k_cache"].page_size_bytes
    main_page = raw_specs["model.layers.3.attn"].page_size_bytes
    assert small_page < main_page

    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(raw_specs))
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert layout.main_page_size == main_page
    assert layout.small_page_size == 16384


def test_glm5_next_planner_is_identical_and_pure_across_raw_and_aligned_specs():
    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    raw_specs = make_specs()
    main_page = raw_specs["model.layers.3.attn"].page_size_bytes
    aligned_specs = {
        name: replace(spec, page_size_padded=main_page) if isinstance(spec, MambaSpec) else spec
        for name, spec in raw_specs.items()
    }
    raw_inputs = make_layer_cache_configs(raw_specs)
    aligned_inputs = make_layer_cache_configs(aligned_specs)
    raw_snapshot = dict(raw_inputs)
    aligned_snapshot = dict(aligned_inputs)

    builder = AscendKVCacheConfigBuilder()
    raw_groups = builder.get_kv_cache_groups(config, raw_inputs)
    aligned_groups = builder.get_kv_cache_groups(config, aligned_inputs)
    assert raw_inputs == raw_snapshot
    assert aligned_inputs == aligned_snapshot
    assert raw_groups == aligned_groups

    raw_plan = builder.get_kv_cache_config_from_groups(config, raw_groups, num_blocks=4)
    aligned_plan = builder.get_kv_cache_config_from_groups(config, aligned_groups, num_blocks=4)
    assert raw_plan.kv_cache_tensors == aligned_plan.kv_cache_tensors


def test_packed_c8_main_page_aligns_to_operator_token_stride_over_larger_kda_page():
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend

    config = make_config()
    specs = make_specs()
    specs["model.layers.3.attn"] = AscendMLAAttentionSpec(
        block_size=512,
        num_kv_heads=1,
        head_size=528,
        dtype=torch.int8,
        cache_sparse_sfa_c8=True,
        model_version="glm5_next",
        indexes_kv_by_block_stride=True,
    )
    # 294912 > 512 * 528 (270336), and (294912 // 4) % 528 != 0 without alignment.
    specs["model.layers.0.linear_attn"] = MambaLayout(
        block_size=512,
        shapes=((8, 4096), (4, 128, 128)),
        dtypes=(torch.float8_e4m3fn, torch.float32),
    )
    assert specs["model.layers.0.linear_attn"].page_size_bytes == 294912

    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(specs))
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert layout.main_page_size == 295680
    assert (layout.main_page_size // 4) % 528 == 0

    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=2)
    backing = torch.zeros(plan.kv_cache_tensors[0].size, dtype=torch.int8)
    main_spec = groups[0].kv_cache_specs["model.layers.3.attn"]
    assert main_spec.indexes_kv_by_block_stride
    assert not main_spec.contiguous_cache_components
    assert specs["model.layers.3.attn"].contiguous_cache_components
    (c8_view,) = create_kv_cache_runtime_views(
        plan,
        backing,
        [AttentionGroup(AscendSFABackend, ["model.layers.3.attn"], main_spec, 0)],
        [128],
        {},
    )["model.layers.3.attn"]
    assert c8_view.shape == (8, 128, 1, 528)
    assert c8_view.stride(0) % 528 == 0
    assert c8_view.stride(0) // 528 >= 128


def test_multi_slot_positive_layer_stride_overlays_disjoint_groups():
    config = make_config()
    base = make_specs(pool=16)
    specs = {}
    for block_idx in range(2):
        base_layer = block_idx * 4
        for offset in range(3):
            specs[f"model.layers.{base_layer + offset}.linear_attn"] = base["model.layers.0.linear_attn"]
        attn_layer = base_layer + 3
        specs[f"model.layers.{attn_layer}.attn"] = base["model.layers.3.attn"]
        specs[f"model.layers.{attn_layer}.indexer.k_cache"] = base["model.layers.3.indexer.k_cache"]
        specs[f"model.layers.{attn_layer}.indexer.tail_cache"] = base["model.layers.3.indexer.tail_cache"]

    groups = get_glm5_next_kv_cache_groups(config, make_layer_cache_configs(specs))
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert layout.main_slot_count == 2
    assert layout.small_slot_count == 2

    num_blocks = 5
    plan = get_glm5_next_kv_cache_config(config, groups, num_blocks=num_blocks)
    main_slot_bytes = num_blocks * layout.main_page_size
    small_slot_bytes = num_blocks * layout.small_page_size
    assert all(t.layer_stride == num_blocks * t.block_stride > t.block_stride for t in plan.kv_cache_tensors)

    starts = {
        name: tensor.offset + idx * tensor.layer_stride
        for tensor in plan.kv_cache_tensors
        for idx, name in enumerate(get_kv_cache_tensor_layers(tensor))
    }
    # Slot 0 overlays MLA layer 3 with the first layer of each KDA group.
    assert starts["model.layers.3.attn"] == 0
    assert starts["model.layers.0.linear_attn"] == 0
    assert starts["model.layers.1.linear_attn"] == 0
    assert starts["model.layers.2.linear_attn"] == 0
    # Slot 1 overlays MLA layer 7 with the second layer of each KDA group.
    assert starts["model.layers.7.attn"] == main_slot_bytes
    assert starts["model.layers.4.linear_attn"] == main_slot_bytes
    assert starts["model.layers.5.linear_attn"] == main_slot_bytes
    assert starts["model.layers.6.linear_attn"] == main_slot_bytes
    # Small slots overlay each indexer with its paired tail ring.
    small_base = 2 * main_slot_bytes
    assert starts["model.layers.3.indexer.k_cache"] == starts["model.layers.3.indexer.tail_cache"] == small_base
    assert (
        starts["model.layers.7.indexer.k_cache"]
        == starts["model.layers.7.indexer.tail_cache"]
        == small_base + small_slot_bytes
    )
