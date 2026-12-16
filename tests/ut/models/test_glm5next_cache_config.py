# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GLM-Next cache grouping, physical layout, and capacity accounting."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.kv_cache_interface import KVCacheTensor, MambaSpec, MLAAttentionSpec

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendMLAAttentionSpec
from vllm_ascend.hisparse.layout import regroup_pooled_hisparse_kda
from vllm_ascend.models.glm5next.cache_config import (
    _get_glm5_next_cache_layout,
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
    get_glm5_next_pool_bytes_per_block,
)
from vllm_ascend.models.glm5next.cache_views import view_compressed_indexer_cache, view_kpool_tail_cache
from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is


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
        name: replace(spec, num_speculative_blocks=speculative_blocks) if isinstance(spec, MambaSpec) else spec
        for name, spec in make_specs(pool).items()
    }
    groups = get_glm5_next_kv_cache_groups(config, specs)
    physical = get_glm5_next_kv_cache_config(config, groups, num_blocks=1)
    assert len({tensor.size for tensor in physical.kv_cache_tensors}) == 2
    expected = sum(tensor.size for tensor in physical.kv_cache_tensors)
    builder = resolve_obj_by_qualname(NPUPlatform.get_kv_cache_config_builder_cls(config))()
    config.cache_config.num_gpu_blocks_override = 7
    assert planning._pool_bytes_per_block_from_builder(builder, config, groups) == expected
    assert config.cache_config.num_gpu_blocks_override == 7


def test_platform_builder_preserves_default_non_glm_accounting():
    pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    groups = [KVCacheGroupSpec(layer_names=["attn"], kv_cache_spec=make_specs()["model.layers.3.attn"])]
    groups[0].kv_cache_spec = replace(groups[0].kv_cache_spec, model_version=None)
    assert AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(make_config(), groups) is None


def _ratio_kwargs(ratio: int) -> dict[str, int]:
    return {"tokens_per_state": ratio}


def make_config(*, retention_interval: int | None = 0):
    return SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(max_model_len=2048, hf_config=SimpleNamespace(model_type="glm_moe_dsa")),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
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
    groups = get_glm5_next_kv_cache_groups(config, make_specs())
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
            **_ratio_kwargs(pool),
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
        specs[f"model.layers.{layer_idx}.linear_attn"] = LegacyMambaSpec(
            block_size=512,
            shapes=((3, 16), (1, 16, 16)),
            dtypes=(torch.bfloat16, torch.float32),
        )
    return specs


def _hisparse_group(specs, **kwargs):
    if vllm_version_is("0.34.0"):
        return KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs.from_specs(specs), **kwargs)

    from vllm.v1.kv_cache_interface import KVCacheGroup

    return KVCacheGroup.from_layers(make_layer_cache_configs(specs), **kwargs)


def test_hisparse_caps_kda_layers_per_physical_group_at_six():
    template = make_specs(pool=4)
    state = template["model.layers.0.linear_attn"]
    attention = template["model.layers.3.attn"]
    kda_names = [f"model.layers.{index}.linear_attn" for index in range(45) if index % 4 != 3]
    regular = {f"model.layers.{index}.attn": attention for index in range(3, 45, 4)}
    specs = {**regular, **dict.fromkeys(kda_names, state)}
    other = [_hisparse_group({name: spec}) for name, spec in regular.items()]
    original_kda = [_hisparse_group({name: state}) for name in kda_names]
    configs = specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)

    groups = regroup_pooled_hisparse_kda(configs, [*other, *original_kda])

    assert all(after is before for after, before in zip(groups, other))
    recurrent = groups[len(other) :]
    assert [len(group.layer_names) for group in recurrent] == [6, 6, 6, 5, 6, 5]
    assert sorted(name for group in recurrent for name in group.layer_names) == sorted(kda_names)
    assert all(spec == state for group in recurrent for spec in get_group_layer_layouts(group).values())


@pytest.mark.parametrize(
    ("padded_page_bytes", "mixed_indexers", "core_supported", "expected_error"),
    [
        (608256, False, True, None),
        (None, False, True, "requires a recurrent page of whole packed KV rows"),
        (608257, False, True, "requires a recurrent page of whole packed KV rows"),
        (608256, True, True, "requires the same packed indexer format in all layers"),
        (608256, False, False, "verified vLLM main pin"),
    ],
)
def test_fp8_hisparse_kpool_validates_native_manager_page(
    monkeypatch, padded_page_bytes, mixed_indexers, core_supported, expected_error
):
    from vllm.v1.kv_cache_interface import KVCacheGroupRole, SparseCacheRole

    from vllm_ascend import hisparse
    from vllm_ascend.core import kv_cache_config_builder as builder
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily

    name = "model.layers.3.indexer.k_cache"
    kpool = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        model_version="glm5_next",
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
        scale_dim=1,
        scale_dtype=torch.float32,
    )
    specs = {name: kpool}
    groups = [_hisparse_group({name: replace(kpool, block_size=1536)}, role=KVCacheGroupRole.HISPARSE_INDEXER)]
    if mixed_indexers:
        native_name = "model.layers.7.indexer.k_cache"
        specs[native_name] = replace(kpool, tokens_per_state=1)
        groups.append(_hisparse_group({native_name: specs[native_name]}, role=KVCacheGroupRole.HISPARSE_INDEXER))
    configs = specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)
    monkeypatch.setattr(hisparse, "supports_hybrid_hisparse_core", lambda: core_supported)
    monkeypatch.setattr(builder, "_upstream_get_kv_cache_groups", lambda *_: groups)
    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=object(), indexer_kv_dtype="fp8")
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.cache_config.block_size = 128
    config.cache_config.cache_dtype = "fp8"
    config.cache_config.mamba_page_size_padded = padded_page_bytes
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="glm5_next_text", index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=0
    )
    monkeypatch.setattr(
        hisparse,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED),
    )

    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            builder.AscendKVCacheConfigBuilder().get_kv_cache_groups(config, configs)
        return

    [planned] = builder.AscendKVCacheConfigBuilder().get_kv_cache_groups(config, configs)

    assert planned.layer_names == [name]
    assert planned.role == KVCacheGroupRole.HISPARSE_INDEXER
    spec = get_group_layer_layouts(planned)[name]
    assert spec.block_size == 1152
    assert spec.real_page_size_bytes == 38016


def test_hisparse_kpool_block_sharing(monkeypatch):
    from vllm_ascend.hisparse import supports_hybrid_hisparse_core

    if not supports_hybrid_hisparse_core():
        pytest.skip("Pooled HiSparse requires the verified vLLM main pin")

    from vllm.config import KVTransferConfig
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.hisparse import runtime
    from vllm.v1.kv_cache_interface import KVCacheGroupRole, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend
    from vllm_ascend.hisparse.binding import view_hisparse_kpool_cache
    from vllm_ascend.models.glm5next import kv_cache

    monkeypatch.setattr(runtime, "get_hisparse_backend", AscendHiSparseBackend)
    config = make_config()
    config.model_config.hf_text_config = SimpleNamespace(index_kpool=4)
    config.parallel_config.tensor_parallel_size = 1
    config.attention_config = SimpleNamespace(hisparse_config=object())
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 1}
    )
    main = MLAAttentionSpec(block_size=1152, num_kv_heads=1, head_size=528, dtype=torch.float8_e4m3fn)
    config.parallel_config.pipeline_parallel_size = 1
    config.compilation_config = SimpleNamespace(static_forward_context={})
    monkeypatch.setattr(kv_cache, "get_current_vllm_config", lambda: config)
    pooled = (
        kv_cache.Glm5NextIndexerCache(
            head_dim=128,
            dtype=torch.float8_e4m3fn,
            cache_role="indexer",
            cache_config=SimpleNamespace(block_size=128),
            prefix="idx",
            compress_ratio=4,
        )
        .get_kv_cache_spec(config)
        .copy_with_new_block_size(1152)
    )
    groups = [
        _hisparse_group({"source": main}, host_resident=True),
        _hisparse_group({"resident": main}),
        _hisparse_group({"idx0": pooled, "idx1": pooled}, role=KVCacheGroupRole.HISPARSE_INDEXER),
    ]
    builder = AscendKVCacheConfigBuilder()
    # Each indexer layer packs 288 rows of 128 FP8 keys and a float scale.
    expected = 1152 * 528
    assert kv_cache_planning._pool_bytes_per_block_from_builder(builder, config, groups) == expected
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    source, resident, indexer = plan.kv_cache_tensors
    assert source.host_resident and source.size == plan.hisparse_host_num_blocks * expected
    assert indexer.size == resident.size == 3 * expected
    assert indexer.layer_stride == 288 * (128 + 4)
    assert indexer.offset == resident.offset == 0
    assert indexer.block_stride == resident.block_stride == expected
    # The first block above 4 GiB must not alias a low page. No large allocation.
    page = (1 << 32) // expected + 1
    large = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=page + 1)
    last = large.kv_cache_tensors[-1]
    raw = torch.empty(last.size, dtype=torch.uint8, device="meta")
    high = create_kv_cache_views(raw, pooled, page + 1, KVCacheLayout.BLHNC, last)
    keys, scales = view_hisparse_kpool_cache(high[0], pooled)
    assert keys[page].storage_offset() == page * expected
    assert scales[page].storage_offset() * 4 == page * expected + 288 * 128

    backing = torch.zeros(indexer.size, dtype=torch.uint8)
    views = create_kv_cache_views(backing, pooled, 3, KVCacheLayout.BLHNC, indexer)
    keys, scales = view_hisparse_kpool_cache(views[1], pooled)
    # Write the second layer in block 1. Blocks 0 and 2 belong to other groups.
    keys[1, -1].view(torch.uint8).fill_(7)
    scales[1, -1].fill_(1.5)
    start = expected + indexer.layer_stride
    assert backing[start + 287 * 128 : start + 288 * 128].eq(7).all()
    end = start + indexer.layer_stride
    assert backing[end - 4 : end].view(torch.float32).item() == 1.5
    assert not backing[:start].any() and not backing[end:].any()


@pytest.fixture(autouse=True)
def register_cache_specs():
    # Match production: vLLM registers built-in specs before the Ascend hook.
    register_all_kvcache_specs(None)


@pytest.mark.parametrize("pool", [4, 16])
def test_groups_share_block_ids_and_pack_two_page_classes(pool):
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    config = make_config()
    config.attention_config = SimpleNamespace(hisparse_config=None)
    specs = make_specs(pool)
    groups = get_glm5_next_kv_cache_groups(config, dict(reversed(list(specs.items()))))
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
    assert len(plan.kv_cache_tensors) == 2
    assert all(isinstance(tensor, KVCacheTensor) for tensor in plan.kv_cache_tensors)
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {
        20 * layout.main_page_size,
        20 * layout.small_page_size,
    }
    assert all(
        tensor.offset == 0 and tensor.layer_stride == 0 and tensor.block_stride == tensor.size // plan.num_blocks
        for tensor in plan.kv_cache_tensors
    )

    placements = {
        layer_name: tensor for tensor in plan.kv_cache_tensors for layer_name in get_kv_cache_tensor_layers(tensor)
    }
    main = placements[layout.mla_names[0]]
    indexer = placements[layout.indexer_names[0]]
    state = placements[layout.tail_names[0]]
    assert main.offset == 0
    assert indexer.offset == 0
    assert state is indexer
    assert set(get_kv_cache_tensor_layers(main)) == {
        layout.mla_names[0],
        *(group.layer_names[0] for group in layout.mamba_groups),
    }
    assert set(get_kv_cache_tensor_layers(indexer)) == {
        layout.indexer_names[0],
        layout.tail_names[0],
    }

    # Scheduler groups consume disjoint IDs from the shared global BlockPool.
    required_blocks = sum(
        (group.kv_cache_spec.max_memory_usage_bytes(config) + group.kv_cache_spec.page_size_bytes - 1)
        // group.kv_cache_spec.page_size_bytes
        for group in groups
    )
    assert get_glm5_next_pool_bytes_per_block(groups) == bytes_per_block
    assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
        required_blocks * bytes_per_block
    )


def test_standalone_mtp_layout_has_no_mamba_groups():
    specs = {name: spec for name, spec in make_specs().items() if not isinstance(spec, MambaSpec)}
    groups = get_glm5_next_kv_cache_groups(make_config(), specs)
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
    groups = get_glm5_next_kv_cache_groups(make_config(), specs)
    assert specs == original_specs
    planned_specs = {
        name: group.kv_cache_spec.kv_cache_specs[name] for group in groups[:2] for name in group.layer_names
    }
    plan = get_glm5_next_kv_cache_config(make_config(), groups, num_blocks=3)
    descriptor = next(tensor for tensor in plan.kv_cache_tensors if indexer_name in get_kv_cache_tensor_layers(tensor))
    raw = torch.zeros(descriptor.size, dtype=torch.uint8)
    (tail,) = view_kpool_tail_cache(tail_name, planned_specs[tail_name], raw, plan.num_blocks)
    page_rows = planned_specs[tail_name].page_size_bytes // (
        2 * planned_specs[tail_name].head_size * tail.element_size()
    )
    assert page_rows * tail.shape[-1] == tail.stride(0)

    backend = SimpleNamespace(get_kv_cache_shape=lambda n, b, h, d: (n, b, h, d))
    keys, scales = view_compressed_indexer_cache(indexer_name, planned_specs[indexer_name], raw, backend, 128)
    page_bytes = descriptor.size // plan.num_blocks
    assert keys.shape == (15, 32, 1, 128)
    assert scales.shape == (15, 32, 1, 1)
    assert keys.stride(0) == scales.stride(0) * scales.element_size() == page_bytes // 5
    assert scales.data_ptr() - keys.data_ptr() == 32 * 128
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
        groups = get_glm5_next_kv_cache_groups(config, specs)
        layout = _get_glm5_next_cache_layout(groups)
        assert layout is not None and layout.small_page_size == expected_page_bytes
        plan = get_glm5_next_kv_cache_config(
            config, groups, num_blocks=budget // get_glm5_next_pool_bytes_per_block(groups)
        )
        block_bytes = get_glm5_next_pool_bytes_per_block(groups)
        assert sum(tensor.size for tensor in plan.kv_cache_tensors) == plan.num_blocks * block_bytes <= budget
        bytes_per_block.append(block_bytes)
        capacities.append(plan.num_blocks)

    assert bytes_per_block[0] - bytes_per_block[1] == bf16_page_bytes - fp8_page_bytes
    if fp8_page_bytes < bf16_page_bytes:
        assert capacities[1] > capacities[0]
    else:
        assert capacities[1] == capacities[0]


def test_pipeline_projection_supports_a_mamba_only_worker():
    config = make_config()
    groups = get_glm5_next_kv_cache_groups(config, make_specs())
    local_mamba_name = groups[2].layer_names[0]
    projected_groups = [
        KVCacheGroupSpec(
            [local_mamba_name] if group is groups[2] else [],
            group.kv_cache_spec,
        )
        for group in groups
    ]

    layout = _get_glm5_next_cache_layout(projected_groups)
    assert layout is not None
    assert layout.mla_names == layout.indexer_names == layout.tail_names == ()
    assert layout.main_slot_count == 1
    assert layout.small_slot_count == 0

    plan = get_glm5_next_kv_cache_config(config, projected_groups, num_blocks=10)
    assert plan.num_blocks == 10
    assert len(plan.kv_cache_tensors) == 1
    assert get_kv_cache_tensor_layers(plan.kv_cache_tensors[0]) == [local_mamba_name]


def test_missing_paired_cache_is_rejected():
    specs = make_specs()
    del specs["model.layers.3.indexer.tail_cache"]
    with pytest.raises(ValueError, match="requires"):
        get_glm5_next_kv_cache_groups(make_config(), specs)


def test_sliding_window_draft_caches_use_independent_physical_tensors():
    config = make_config()
    specs = make_specs()
    draft_names = []
    for layer_idx in range(10, 14):
        name = f"model.layers.{layer_idx}.self_attn.attn"
        draft_names.append(name)
        specs[name] = SlidingWindowSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            sliding_window=16,
        )

    groups = get_glm5_next_kv_cache_groups(config, specs)
    layout = _get_glm5_next_cache_layout(groups)
    assert layout is not None
    assert layout.draft_groups
    assert {name for group in layout.draft_groups for name in group.layer_names} == set(draft_names)

    budget = 1024 * 1024
    plan = get_glm5_next_kv_cache_config(
        config, groups, num_blocks=budget // get_glm5_next_pool_bytes_per_block(groups)
    )
    assert plan.num_blocks * get_glm5_next_pool_bytes_per_block(groups) == sum(
        tensor.size for tensor in plan.kv_cache_tensors
    )
    tensor_layers = {tuple(get_kv_cache_tensor_layers(tensor)) for tensor in plan.kv_cache_tensors}
    assert all((name,) in tensor_layers for name in draft_names)


@pytest.mark.parametrize(
    "method,num_speculative_tokens",
    [(None, 0), ("deepseek_mtp", 3), ("dflash", 7)],
    ids=["no-speculation", "mtp", "dflash2"],
)
def test_worker_defers_glm5_next_page_alignment_to_planner(monkeypatch, method, num_speculative_tokens):
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.worker.v2 import attn_utils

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
        # This draft page exceeds the target MLA page, exposing generic pre-alignment.
        draft_specs["draft.layers.4.attn"] = SlidingWindowSpec(
            block_size=128,
            num_kv_heads=16,
            head_size=128,
            dtype=torch.bfloat16,
            sliding_window=2048,
        )

    # The layer fixtures already publish the backend's cache geometry.
    layers = {
        name: SimpleNamespace(
            get_kv_cache_spec=lambda _config, spec=spec: spec,
            get_kv_cache_config=lambda _config, spec=spec: make_layer_cache_configs({"layer": spec})["layer"],
            get_attn_backend=lambda: None,
            is_draft_layer=name in draft_specs,
            align_kv_cache_with_mamba="indexer" not in name,
            defer_hybrid_cache_alignment=(
                isinstance(spec, MambaSpec) and Glm5NextLinearAttention.defer_hybrid_cache_alignment
            ),
        )
        for name, spec in (specs | draft_specs).items()
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(attn_utils, "customize_attention_spec", lambda _backend, spec: spec)
        get_layer_caches = attn_utils.get_kv_cache_spec
    else:
        monkeypatch.setattr(attn_utils, "customize_layer_config", lambda _backend, config, _name: config)
        get_layer_caches = attn_utils.get_kv_cache_layer_configs

    worker_caches = get_layer_caches(config)
    kda_cache = worker_caches[kda_name]
    assert getattr(kda_cache, "spec", kda_cache).page_size_bytes == native_kda_page_size
    if method == "dflash":
        # A pipeline stage can own recurrent layers and draft KV without target MLA.
        local_layers = {name: layers[name] for name in (kda_name, *draft_specs)}
        monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: local_layers)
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
        get_glm5_next_kv_cache_groups(make_config(), specs)


@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("packed_main", [False, True])
def test_worker_preserves_glm5_next_physical_pool_budget(monkeypatch, use_sparse, packed_main):
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.worker.worker import NPUWorker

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
    if vllm_version_is("0.34.0"):
        groups = get_glm5_next_kv_cache_groups(config, specs)
    else:
        groups = builder.get_kv_cache_groups(config, make_layer_cache_configs(specs))
    # Supply exactly enough physical memory for the configured context. The
    # generic discount incorrectly makes this valid shared pool fail admission.
    required = planning._max_memory_usage_bytes_from_groups(builder, config, groups)
    worker = NPUWorker.__new__(NPUWorker)
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.get_kv_cache_spec = lambda: specs
    worker.get_kv_cache_layer_configs = lambda: make_layer_cache_configs(specs)
    worker.model_runner = SimpleNamespace(
        use_sparse=use_sparse,
        use_compress=False,
        supports_standardized_shared_kv_backing=True,
    )
    monkeypatch.setattr("vllm_ascend.worker.worker.get_kv_cache_groups", lambda *_args: groups)
    budget = worker._scale_kv_cache_memory_for_multi_group(required)

    assert budget == required
    pool_bytes = builder._get_pool_bytes_per_block(config, groups)
    if vllm_version_is("0.34.0"):
        plan = get_glm5_next_kv_cache_config(config, groups, budget // pool_bytes)
    else:
        plan = builder.get_kv_cache_config_from_groups(config, groups, budget // pool_bytes)
    assert plan.num_blocks * pool_bytes == required
    assert sum(tensor.size for tensor in plan.kv_cache_tensors) == required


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
    aligned_inputs = aligned if vllm_version_is("0.34.0") else make_layer_cache_configs(aligned)
    groups = builder.get_kv_cache_groups(config, aligned_inputs)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=4)

    assert [g.layer_names for g in groups] == [
        ["model.layers.3.attn", "model.layers.3.indexer.k_cache"],
        ["model.layers.3.indexer.tail_cache"],
        ["model.layers.0.linear_attn"],
        ["model.layers.1.linear_attn"],
        ["model.layers.2.linear_attn"],
    ]
    assert [(t.size, t.block_stride, t.layer_stride, t.offset) for t in plan.kv_cache_tensors] == [
        (4 * main_page, main_page, 0, 0),
        (4 * 16384, 16384, 0, 0),
    ]


def test_glm53_flash_small_pool_does_not_pad_main_pool():
    config = make_config()
    raw_specs = make_specs(pool=16)
    small_page = raw_specs["model.layers.3.indexer.k_cache"].page_size_bytes
    main_page = raw_specs["model.layers.3.attn"].page_size_bytes
    assert small_page < main_page

    groups = get_glm5_next_kv_cache_groups(config, raw_specs)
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
    raw_inputs = raw_specs if vllm_version_is("0.34.0") else make_layer_cache_configs(raw_specs)
    aligned_inputs = aligned_specs if vllm_version_is("0.34.0") else make_layer_cache_configs(aligned_specs)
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
