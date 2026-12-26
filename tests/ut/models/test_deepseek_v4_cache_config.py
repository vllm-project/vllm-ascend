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
from vllm.v1.kv_cache_interface import KVCacheGroup

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.kv_cache_compat import (
    LegacyMLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    deepseek_v4_cache_config,
    get_deepseek_v4_groups,
    is_deepseek_v4_groups,
)
from vllm_ascend.models.kv_cache_config_builder import (
    AscendKVCacheConfigBuilder,
    _get_kv_cache_config_deepseek_v4_main,
)

# dtype itemsize used throughout: torch.float16 -> 2 bytes.
_DTYPE = torch.float16
_ITEMSIZE = 2


def _mla_spec(*, block_size: int, head_size: int, tokens_per_state: int = 1) -> LegacyMLAAttentionSpec:
    return LegacyMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=_DTYPE,
        tokens_per_state=tokens_per_state,
        model_version="deepseek_v4",
    )


def _swa_spec(*, block_size: int, head_size: int, sliding_window: int) -> SlidingWindowMLASpec:
    return SlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=_DTYPE,
        sliding_window=sliding_window,
    )


def _page_size_bytes(*, block_size: int, head_size: int, tokens_per_state: int = 1) -> int:
    """Hand computation of vLLM's AttentionSpec.page_size_bytes formula.

    head_size_v defaults to 0 for MLA/SWA-MLA specs (a single latent vector,
    no separate V), so the per-state content is just ``head_size`` wide.
    """
    num_states = block_size // tokens_per_state
    return 1 * num_states * head_size * _ITEMSIZE


def _vllm_config_no_override() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
    )


def _group(layer_specs: dict) -> KVCacheGroup:
    return KVCacheGroup.from_layers(make_layer_cache_configs(layer_specs))


def _pool_bytes(groups):
    return kv_cache_planning._pool_bytes_per_block_from_builder(
        AscendKVCacheConfigBuilder(), _vllm_config_no_override(), groups
    )


# --- single page-size bucket -------------------------------------------------


def test_single_page_size_bucket_no_mtp():
    # block_size=16, tokens_per_state=1 -> num_states=16; head_size=8 ->
    # page_size_bytes = 16 * 8 * 2 = 256 (head_size_v defaults to 0).
    spec = _mla_spec(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _group({"attn.0": spec, "attn.1": spec})

    (tensor,) = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == tensor.size == 512
    assert tensor.layers == ["attn.0", "attn.1"]
    assert tensor.layer_stride == tensor.block_stride == 256


# --- multiple page-size buckets ----------------------------------------------


def test_multiple_page_size_buckets_within_one_group():
    # small: num_states=16, head_size=4 -> page = 16*4*2 = 128.
    # large: num_states=16, head_size=8 -> page = 16*8*2 = 256.
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=4) == 128
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _group({"small": small, "large": large})

    tensors = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == 384
    assert [(t.layers, t.block_stride, t.offset) for t in tensors] == [(["small"], 128, 0), (["large"], 256, 128)]


def test_multiple_page_size_buckets_across_two_groups():
    # Group 0 (the "full-MLA" group) defines the canonical bucket set and
    # already contains both page-size buckets (small indexer-like layers and
    # large attention-like layers at the same logical block_size). Group 1
    # (the "C128" group) has one layer per logical position whose page size
    # must already match one of group 0's buckets - this is the real DSV4
    # shape the original duplicated geometry comment describes ("11 C4
    # layers and 10 C128 layers").
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    group0 = _group({"c4.indexer": small, "c4.attn": large})
    group1 = _group({"c128.attn": large})

    tensors = deepseek_v4_cache_config([group0, group1], 1)
    budget = _pool_bytes([group0, group1])
    assert budget == 384
    assert [(t.layers, t.offset) for t in tensors] == [(["c4.indexer"], 0), (["c4.attn"], 128), (["c128.attn"], 128)]


# --- MTP / draft trailing slots -----------------------------------------------


def test_mtp_trailing_slot_is_placed_after_every_ordinary_bucket():
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _group(
        {"small": small, "large": large, "model.mtp.layers.0.self_attn": large},
    )

    tensors = deepseek_v4_cache_config([group], 1)
    budget = _pool_bytes([group])
    assert budget == (128 + 256) * 2
    assert tensors[-1].layers == ["model.mtp.layers.0.self_attn"]
    assert tensors[-1].block_stride == 256
    assert tensors[-1].offset == 384 + 128


def test_mtp_trailing_slot_materializes_after_ordinary_descriptors():
    """Verify byte offsets for a multi-block allocation with a trailing draft slot."""
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _group(
        {"small": small, "large": large, "model.mtp.layers.0.self_attn": large},
    )

    expected_num_blocks = 5

    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], expected_num_blocks)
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
    assert mtp_tensor.layer_stride > 0
    assert mtp_tensor.block_stride == 256


# --- exact and insufficient memory budgets ------------------------------------


def test_exact_memory_budget_yields_requested_num_blocks():
    spec = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _group({"attn.0": spec})
    assert _pool_bytes([group]) == 256

    num_blocks = (256 * 9) // _pool_bytes([group])
    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], num_blocks)
    assert config.num_blocks == 9


def test_insufficient_memory_budget_floors_to_zero_blocks():
    spec = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _group({"attn.0": spec})

    num_blocks = 255 // _pool_bytes([group])
    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], num_blocks)
    tensors = config.kv_cache_tensors

    assert config.num_blocks == 0
    # Geometry is still materialized at num_blocks=0: zero-sized descriptors,
    # not a crash or a silently dropped layer.
    assert [t.layers for t in tensors] == [["attn.0"]]
    assert all(t.size == 0 for t in tensors)


# --- deterministic ordering and aliasing between cache groups -----------------


def test_layout_is_deterministic_and_does_not_share_mutable_layers():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    group = _group({"small": small, "large": large})

    first = deepseek_v4_cache_config([group], 3)
    second = deepseek_v4_cache_config([group], 3)
    assert first == second
    first[0].layers.append("mutated")
    assert second == deepseek_v4_cache_config([group], 3)


@pytest.mark.parametrize("entry_point", ["builder", "direct"])
def test_aliased_groups_materialize_the_same_tuple_slot(entry_point):
    """Both entry points preserve aliasing and the trailing MTP slot."""
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    mtp_layer = "model.mtp.layers.0.self_attn"
    groups = [
        _group({"small": small, "large": large, mtp_layer: large}),
        _group({"large_alias": large}),
    ]
    vllm_config = _vllm_config_no_override()

    if entry_point == "builder":
        config = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=5)
    else:
        config = _get_kv_cache_config_deepseek_v4_main(vllm_config, groups, num_blocks=5)

    assert config.num_blocks == 5
    assert len(config.kv_cache_tensors) == 4
    assert {tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in config.kv_cache_tensors} == {
        ("small",): (3840, 0, 1920, 128),
        ("large",): (3840, 640, 1920, 256),
        ("large_alias",): (3840, 640, 1920, 256),
        (mtp_layer,): (3840, 2560, 1920, 256),
    }


def test_admission_matches_materialized_bytes_with_smaller_mtp_page(monkeypatch):
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    groups = [_group({"large.0": large, "large.1": large, "model.mtp.layers.0.self_attn": small})]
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
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    groups = [_group({"large": large, "model.mtp.layers.0.self_attn": small, "model.mtp.layers.1.self_attn": large})]

    with pytest.raises(AssertionError):
        deepseek_v4_cache_config(groups, 1)


@pytest.mark.parametrize("owner", ["c128", "swa", "model.layers.0.mtp_block.attn"])
def test_pp_without_c4_preserves_canonical_buckets(owner):
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    specs = {
        "c4.index": small,
        "c4.main": large,
        "c128": _mla_spec(block_size=64, head_size=8, tokens_per_state=4),
        "swa": _swa_spec(block_size=16, head_size=6, sliding_window=16),
        "model.layers.0.mtp_block.attn": _swa_spec(block_size=16, head_size=6, sliding_window=16),
    }
    configs = make_layer_cache_configs(specs)
    groups = get_deepseek_v4_groups(configs)
    assert groups is not None
    if hasattr(kv_cache_planning, "_project_kv_cache_groups_to_worker"):
        groups = kv_cache_planning._project_kv_cache_groups_to_worker(groups, {owner: configs[owner]})
    else:
        groups = [group.for_layers({owner}) for group in groups]
    assert not groups[0].kv_cache_specs
    assert _pool_bytes(groups) == 384
    config = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(_vllm_config_no_override(), groups, 5)
    (tensor,) = config.kv_cache_tensors
    assert tensor.layers == [owner]
    assert (tensor.size, tensor.offset, tensor.layer_stride, tensor.block_stride) == (1920, 640, 1920, 256)


def test_unequal_rank_budgets_share_admission_and_descriptor_geometry():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    swa = _swa_spec(block_size=16, head_size=3, sliding_window=16)
    swa = replace(swa, page_size_padded=128)
    mtp = "model.layers.0.mtp_block.attn"
    groups = [
        _group({"small": small, "large": large}),
        _group({"large_alias": large}),
        _group({"swa": swa, mtp: swa}),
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
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    groups = [_group({"large": large}), _group({"model.layers.0.mtp_block.attn": small})]

    with pytest.raises(ValueError, match="outside the full-MLA buckets"):
        _pool_bytes(groups)


# --- padded physical pages ---


def test_padded_physical_pages_align_swa_bucket_to_full_mla_bucket():
    # Full-MLA group ("C4"): block_size=16, two page-size buckets.
    c4_small = _mla_spec(block_size=16, head_size=2)  # page 16*2*2=64
    c4_large = _mla_spec(block_size=16, head_size=4)  # page 16*4*2=128
    # "C128" group: different logical block_size, one layer matching the
    # c4 large bucket exactly (128) - no padding needed for this group.
    c128_attn = _mla_spec(block_size=64, head_size=4, tokens_per_state=4)  # num_states=16 -> page 128
    assert _page_size_bytes(block_size=16, head_size=2) == 64
    assert _page_size_bytes(block_size=16, head_size=4) == 128
    assert _page_size_bytes(block_size=64, head_size=4, tokens_per_state=4) == 128
    # SWA group: a physical page (96 bytes) strictly between the two full-MLA
    # buckets (64, 128), so it must be padded up to 128 - the *nearest
    # larger* bucket - not left at 96 and not rounded down to 64.
    swa = _swa_spec(block_size=16, head_size=3, sliding_window=32)  # page 16*3*2=96
    assert _page_size_bytes(block_size=16, head_size=3) == 96

    specs = {
        "c4.indexer": c4_small,
        "c4.attn": c4_large,
        "c128.attn": c128_attn,
        "swa.0": swa,
    }
    groups = get_deepseek_v4_groups(make_layer_cache_configs(specs))
    assert groups is not None
    assert [g.block_size for g in groups[:2]] == [16, 64]
    assert swa.page_size_padded is None
    swa_group = next(g for g in groups if "swa.0" in g.layer_names)
    swa_spec_out = swa_group.kv_cache_specs["swa.0"]
    assert swa_spec_out.page_size_padded == 128
    assert swa_spec_out.page_size_bytes == 128

    tensors = deepseek_v4_cache_config(groups, 1)
    by_layer = {name: t for t in tensors for name in t.layers}
    assert by_layer["swa.0"].block_stride == 128
    assert by_layer["swa.0"].offset == by_layer["c4.attn"].offset == 64


def test_kimi_k3_like_groups_are_not_classified_as_deepseek_v4():
    """Kimi-K3's mixed-group cache never sets model_version="deepseek_v4";
    this module must not claim it, since Kimi-K3 plans its own geometry in
    ``vllm_ascend.models.kimi_k3``."""
    spec = LegacyMLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=8,
        dtype=_DTYPE,
        tokens_per_state=1,
        model_version=None,
    )
    group = _group({"model.layers.0.self_attn.attn": spec})

    assert is_deepseek_v4_groups([group]) is False


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        pytest.param([], False, id="empty-groups"),
        pytest.param(
            [
                _group(
                    {"attn.0": _mla_spec(block_size=16, head_size=8)},
                )
            ],
            True,
            id="single-deepseek-v4-group",
        ),
    ],
)
def test_is_deepseek_v4_groups(groups, expected):
    assert is_deepseek_v4_groups(groups) is expected
