# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression tests for the centralized DeepSeek V4 shared-tuple geometry.

The Ascend builder and the byte-budget planner share DeepSeek V4 cache geometry
(RFC #21053). These tests exercise the layout helpers and production
materialization entry points. Expected page sizes follow vLLM's
``page_size_bytes`` formula

    page_size_bytes = num_kv_heads * (block_size // tokens_per_state)
                       * (head_size + head_size_v) * dtype_itemsize

For MLA/SWA-MLA specs, ``head_size_v`` defaults to 0 because MLA stores one
latent vector.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, MLAAttentionSpec

from tests.ut.kvpp_utils import cache_model_config
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.deepseek_v4.cache_config import (
    DeepseekV4CacheMixin,
    _get_kv_cache_groups_uniform_groups,
    deepseek_v4_cache_config,
    deepseek_v4_pool_bytes_per_block,
    get_deepseek_v4_cache_layout,
    group_and_unify_kv_cache_specs,
    is_deepseek_v4_groups,
    place_deepseek_v4_cache,
)

# dtype itemsize used throughout: torch.float16 -> 2 bytes.
_DTYPE = torch.float16
_ITEMSIZE = 2


def _mla_config(*, block_size: int, head_size: int, tokens_per_state: int = 1) -> KVCacheLayerConfig:
    return FullAttentionManager.layer_config(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_size,
            dtype=_DTYPE,
            tokens_per_state=tokens_per_state,
            model_version="deepseek_v4",
        )
    )


def _swa_config(*, block_size: int, head_size: int, sliding_window: int) -> KVCacheLayerConfig:
    return SlidingWindowManager.layer_config(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_size,
            dtype=_DTYPE,
            model_version="deepseek_v4",
        ),
        sliding_window=sliding_window,
    )


def _page_size_bytes(*, block_size: int, head_size: int, tokens_per_state: int = 1) -> int:
    """Hand computation of vLLM's AttentionSpec.page_size_bytes formula."""
    num_states = block_size // tokens_per_state
    return 1 * num_states * head_size * _ITEMSIZE


def _vllm_config_no_override() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=cache_model_config(DeepseekV4CacheMixin, hf_config=SimpleNamespace(model_type="deepseek_v4")),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        kv_transfer_config=None,
        speculative_config=None,
    )


def _uniform_group(layer_configs: dict[str, KVCacheLayerConfig]) -> KVCacheGroup:
    return KVCacheGroup.from_layers(layer_configs)


def _pool_bytes(groups):
    return kv_cache_planning._pool_bytes_per_block_from_builder(
        AscendKVCacheConfigBuilder(), _vllm_config_no_override(), groups
    )


# --- single page-size bucket -------------------------------------------------


def test_single_page_size_bucket_no_mtp():
    lc = _mla_config(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _uniform_group({"attn.0": lc, "attn.1": lc})

    (tensor,) = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == tensor.size == 512
    assert tensor.layers == ["attn.0", "attn.1"]
    assert tensor.layer_stride == tensor.block_stride == 256


# --- multiple page-size buckets ----------------------------------------------


def test_multiple_page_size_buckets_within_one_group():
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=4) == 128
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _uniform_group({"small": small, "large": large})

    tensors = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == 384
    assert [(t.layers, t.block_stride, t.offset) for t in tensors] == [(["small"], 128, 0), (["large"], 256, 128)]


def test_multiple_page_size_buckets_across_two_groups():
    small = _mla_config(block_size=16, head_size=4)  # page 128
    large = _mla_config(block_size=16, head_size=8)  # page 256
    group0 = _uniform_group({"c4.indexer": small, "c4.attn": large})
    group1 = _uniform_group({"c128.attn": large})

    tensors = deepseek_v4_cache_config([group0, group1], 1)
    budget = _pool_bytes([group0, group1])
    assert budget == 384
    assert [(t.layers, t.offset) for t in tensors] == [(["c4.indexer"], 0), (["c4.attn"], 128), (["c128.attn"], 128)]


# --- MTP / draft trailing slots -----------------------------------------------


def test_mtp_trailing_slot_is_placed_after_every_ordinary_bucket():
    small = _mla_config(block_size=16, head_size=4)  # page 128
    large = _mla_config(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"small": small, "large": large, "model.mtp.layers.0.self_attn": large})

    tensors = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == (128 + 256) * 2
    assert tensors[-1].layers == ["model.mtp.layers.0.self_attn"]
    assert tensors[-1].block_stride == 256
    assert tensors[-1].offset == 384 + 128


def test_mtp_trailing_slot_materializes_after_ordinary_descriptors():
    """Cross-check: the layout's bucketing matches what the tensor
    materializer (place_deepseek_v4_cache) actually builds, without
    re-deriving the geometry a second time."""
    small = _mla_config(block_size=16, head_size=4)  # page 128
    large = _mla_config(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"small": small, "large": large, "model.mtp.layers.0.self_attn": large})
    layout = get_deepseek_v4_cache_layout([group])
    assert layout.num_layer_tuples == 2
    expected_num_blocks = 5

    config = place_deepseek_v4_cache(_vllm_config_no_override(), [group], expected_num_blocks)
    tensors = config.kv_cache_tensors

    assert config.num_blocks == expected_num_blocks
    tensors_by_layers = {tuple(t.layers): t for t in tensors}
    assert set(tensors_by_layers) == {("small",), ("large",), ("model.mtp.layers.0.self_attn",)}
    tuple_stride = (128 + 256) * expected_num_blocks
    backing_size = tuple_stride * 2
    assert all(t.size == backing_size for t in tensors)

    small_tensor = tensors_by_layers[("small",)]
    assert small_tensor.offset == 0
    assert small_tensor.layer_stride == tuple_stride
    assert small_tensor.block_stride == 128

    large_tensor = tensors_by_layers[("large",)]
    assert large_tensor.offset == 128 * expected_num_blocks
    assert large_tensor.layer_stride == tuple_stride
    assert large_tensor.block_stride == 256

    mtp_tensor = tensors_by_layers[("model.mtp.layers.0.self_attn",)]
    # Trailing slot 1 (slot 0 is the one ordinary tuple), at the MTP page size's offset.
    assert mtp_tensor.offset == tuple_stride + 128 * expected_num_blocks
    assert mtp_tensor.layer_stride == tuple_stride
    assert mtp_tensor.block_stride == 256


# --- exact and insufficient memory budgets ------------------------------------


def test_exact_memory_budget_yields_requested_num_blocks():
    lc = _mla_config(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"attn.0": lc})
    layout = get_deepseek_v4_cache_layout([group])
    assert layout.pool_bytes_per_block == 256

    num_blocks = (256 * 9) // deepseek_v4_pool_bytes_per_block([group])
    config = place_deepseek_v4_cache(_vllm_config_no_override(), [group], num_blocks)
    assert config.num_blocks == 9


def test_insufficient_memory_budget_floors_to_zero_blocks():
    lc = _mla_config(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"attn.0": lc})

    num_blocks = 255 // deepseek_v4_pool_bytes_per_block([group])
    config = place_deepseek_v4_cache(_vllm_config_no_override(), [group], num_blocks)
    tensors = config.kv_cache_tensors

    assert config.num_blocks == 0
    assert [t.layers for t in tensors] == [["attn.0"]]
    assert all(t.size == 0 for t in tensors)


# --- deterministic ordering and aliasing between cache groups -----------------


def test_layout_is_deterministic_and_bucket_mapping_is_read_only():
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    group = _uniform_group({"small": small, "large": large})

    first = deepseek_v4_cache_config([group], 3)
    second = deepseek_v4_cache_config([group], 3)
    assert first == second
    first[0].layers.append("mutated")
    assert second == deepseek_v4_cache_config([group], 3)
    layout = get_deepseek_v4_cache_layout([group])
    with pytest.raises(TypeError):
        layout.bucketed[0][128] = ("mutated",)  # type: ignore[index]


@pytest.mark.parametrize("entry_point", ["builder", "direct"])
def test_aliased_groups_materialize_the_same_tuple_slot(entry_point):
    """Both entry points preserve aliasing and the trailing MTP slot."""
    small = _mla_config(block_size=16, head_size=4)  # page 128
    large = _mla_config(block_size=16, head_size=8)  # page 256
    mtp_layer = "model.mtp.layers.0.self_attn"
    groups = [
        _uniform_group({"small": small, "large": large, mtp_layer: large}),
        _uniform_group({"large_alias": large}),
    ]
    vllm_config = _vllm_config_no_override()

    if entry_point == "builder":
        config = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=5)
    else:
        config = place_deepseek_v4_cache(vllm_config, groups, num_blocks=5)

    assert config.num_blocks == 5
    assert len(config.kv_cache_tensors) == 4
    assert {tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in config.kv_cache_tensors} == {
        ("small",): (3840, 0, 1920, 128),
        ("large",): (3840, 640, 1920, 256),
        ("large_alias",): (3840, 640, 1920, 256),
        (mtp_layer,): (3840, 2560, 1920, 256),
    }


def test_admission_matches_materialized_bytes_with_smaller_mtp_page(monkeypatch):
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    groups = [_uniform_group({"large.0": large, "large.1": large, "model.mtp.layers.0.self_attn": small})]
    config = _vllm_config_no_override()
    config.kv_transfer_config = SimpleNamespace()
    monkeypatch.setattr(type(groups[0]), "max_allocated_blocks_per_request", lambda self, config: 5)

    builder = AscendKVCacheConfigBuilder()
    admission_bytes = kv_cache_planning._max_memory_usage_bytes_from_groups(builder, config, groups)
    materialized = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=5)

    assert materialized.num_blocks == 5
    assert materialized.kv_transfer_config is config.kv_transfer_config
    assert {tensor.size for tensor in materialized.kv_cache_tensors} == {admission_bytes}
    assert admission_bytes == 5 * 3 * (128 + 256)


def test_layout_rejects_mtp_layers_with_different_physical_page_sizes():
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    groups = [
        _uniform_group({"large": large, "model.mtp.layers.0.self_attn": small, "model.mtp.layers.1.self_attn": large})
    ]

    with pytest.raises(AssertionError):
        deepseek_v4_cache_config(groups, 1)


def test_unequal_rank_budgets_share_admission_and_descriptor_geometry():
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    swa = _swa_config(block_size=16, head_size=3, sliding_window=16)
    swa = replace(swa, spec=replace(swa.spec, page_size_padded=128))
    mtp = "model.layers.0.mtp_block.attn"
    groups = [
        _uniform_group({"small": small, "large": large}),
        _uniform_group({"large_alias": large}),
        _uniform_group({"swa": swa, mtp: swa}),
    ]
    config = _vllm_config_no_override()
    builder = AscendKVCacheConfigBuilder()
    divisor = kv_cache_planning._pool_bytes_per_block_from_builder(builder, config, groups)
    assert divisor == 768
    budgets = [3840, 6143]
    rank_configs = [builder.get_kv_cache_config_from_groups(config, groups, budget // divisor) for budget in budgets]
    assert [rank.num_blocks for rank in rank_configs] == [5, 7]
    assert builder.get_kv_cache_config_from_groups(config, groups, (budgets[0] - 1) // divisor).num_blocks == 4
    for rank in rank_configs:
        assert {tensor.size for tensor in rank.kv_cache_tensors} == {divisor * rank.num_blocks}
    minimum = min(rank.num_blocks for rank in rank_configs)
    for rank in rank_configs:
        normalized = builder.get_kv_cache_config_from_groups(config, rank.kv_cache_groups, minimum)
        assert normalized.num_blocks == 5
        assert {
            tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in normalized.kv_cache_tensors
        } == {
            ("small",): (3840, 0, 1920, 128),
            ("large",): (3840, 640, 1920, 256),
            ("large_alias",): (3840, 640, 1920, 256),
            ("swa",): (3840, 0, 1920, 128),
            (mtp,): (3840, 1920, 1920, 128),
        }


def test_admission_rejects_mtp_page_outside_canonical_buckets():
    small = _mla_config(block_size=16, head_size=4)
    large = _mla_config(block_size=16, head_size=8)
    groups = [_uniform_group({"large": large}), _uniform_group({"model.layers.0.mtp_block.attn": small})]

    with pytest.raises(ValueError, match="outside the full-MLA buckets"):
        _pool_bytes(groups)


# --- padded physical pages ---


def test_padded_physical_pages_align_swa_bucket_to_full_mla_bucket():
    c4_small = _mla_config(block_size=16, head_size=2)  # page 64
    c4_large = _mla_config(block_size=16, head_size=4)  # page 128
    c128_attn = _mla_config(block_size=64, head_size=4, tokens_per_state=4)  # page 128
    assert _page_size_bytes(block_size=16, head_size=2) == 64
    assert _page_size_bytes(block_size=16, head_size=4) == 128
    assert _page_size_bytes(block_size=64, head_size=4, tokens_per_state=4) == 128
    swa = _swa_config(block_size=16, head_size=3, sliding_window=32)  # page 96
    assert _page_size_bytes(block_size=16, head_size=3) == 96

    layer_configs = {
        "c4.indexer": c4_small,
        "c4.attn": c4_large,
        "c128.attn": c128_attn,
        "swa.0": swa,
    }
    grouped_configs = group_and_unify_kv_cache_specs(layer_configs)
    assert grouped_configs is not None
    assert [next(iter(g.values())).spec.block_size for g in grouped_configs[:2]] == [16, 64]

    groups = _get_kv_cache_groups_uniform_groups(grouped_configs)
    assert swa.spec.page_size_padded is None

    swa_group = next(g for g in groups if "swa.0" in g.layer_names)
    swa_spec_out = swa_group.kv_cache_specs["swa.0"]
    assert swa_spec_out.page_size_padded == 128
    assert swa_spec_out.page_size_bytes == 128

    tensors = deepseek_v4_cache_config(groups, 1)
    by_layer = {name: t for t in tensors for name in t.layers}
    assert by_layer["swa.0"].block_stride == 128
    assert by_layer["swa.0"].offset == by_layer["c4.attn"].offset == 64


def test_swa_only_pipeline_stage_plans_and_materializes_offsets():
    """PP stages whose projected C4/C128 groups are empty (e.g. DeepSeek-V4-Flash
    layers 0-1) must keep pool cost and materialized backing descriptors aligned."""
    c4_small = _mla_config(block_size=16, head_size=2)  # 64 B
    c4_large = _mla_config(block_size=16, head_size=4)  # 128 B
    c128_attn = _mla_config(block_size=64, head_size=4, tokens_per_state=4)  # 128 B
    swa = _swa_config(block_size=16, head_size=3, sliding_window=32)  # 96 B -> padded to 128 B

    global_configs = {
        "c4.0.indexer": c4_small,
        "c4.0.attn": c4_large,
        "c4.1.indexer": c4_small,
        "c4.1.attn": c4_large,
        "c128.0.attn": c128_attn,
        "c128.1.attn": c128_attn,
        "swa.0": swa,
        "swa.1": swa,
        "swa.2": swa,
        "swa.3": swa,
    }
    config = _vllm_config_no_override()
    builder = AscendKVCacheConfigBuilder()

    global_groups = builder.get_kv_cache_groups(config, global_configs)
    local_layers = {"swa.0", "swa.1", "swa.2"}
    projected = [group.for_layers(local_layers) for group in global_groups]
    assert not projected[0].layer_names and not projected[1].layer_names
    assert is_deepseek_v4_groups(projected)

    num_blocks = 5
    pool_bytes = kv_cache_planning._pool_bytes_per_block_from_builder(builder, config, projected)
    assert pool_bytes == 256  # 128 B padded SWA page * max 2 layers in one SWA sub-group
    kv_cfg = builder.get_kv_cache_config_from_groups(config, projected, num_blocks)
    assert kv_cfg.num_blocks == num_blocks
    assert {tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in kv_cfg.kv_cache_tensors} == {
        ("swa.0", "swa.2"): (pool_bytes * num_blocks, 0, 128 * num_blocks, 128),
        ("swa.1",): (pool_bytes * num_blocks, 0, 128 * num_blocks, 128),
    }


def test_kimi_k3_like_groups_are_not_classified_as_deepseek_v4():
    """Kimi-K3's mixed-group cache never sets model_version="deepseek_v4";
    this module must not claim it, since Kimi-K3 plans its own geometry in
    ``vllm_ascend.models.kimi_k3`` and never builds a DeepseekV4CacheLayout."""
    spec = MLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=8,
        dtype=_DTYPE,
        tokens_per_state=1,
        model_version=None,
    )
    group = _uniform_group({"model.layers.0.self_attn.attn": FullAttentionManager.layer_config(spec)})

    assert is_deepseek_v4_groups([group]) is False


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        pytest.param([], False, id="empty-groups"),
        pytest.param(
            [
                _uniform_group(
                    {"attn.0": _mla_config(block_size=16, head_size=8)},
                )
            ],
            True,
            id="single-deepseek-v4-group",
        ),
    ],
)
def test_is_deepseek_v4_groups(groups, expected):
    assert is_deepseek_v4_groups(groups) is expected
