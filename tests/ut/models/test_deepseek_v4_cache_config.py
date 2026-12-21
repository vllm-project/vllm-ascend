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

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    LegacyMLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import (
    AscendKVCacheConfigBuilder,
    _get_kv_cache_config_deepseek_v4_main,
    get_ascend_kv_cache_config_from_groups,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    DeepseekV4CacheLayout,
    _get_kv_cache_groups_uniform_groups,
    deepseek_v4_pool_bytes_per_block,
    get_deepseek_v4_cache_layout,
    group_and_unify_kv_cache_specs,
    is_deepseek_v4_groups,
)
from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4SWACache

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


def _builder_groups(groups):
    return [KVCacheGroup.from_layers(make_layer_cache_configs(get_group_layer_layouts(group))) for group in groups]


def _vllm_config_no_override() -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
    )


def _uniform_group(layer_specs: dict, layer_names: list[str] | None = None) -> KVCacheGroupSpec:
    spec = UniformTypeKVCacheSpecs.from_specs(layer_specs)
    assert spec is not None
    return KVCacheGroupSpec(layer_names=layer_names or list(layer_specs.keys()), kv_cache_spec=spec)


# --- single page-size bucket -------------------------------------------------


def test_single_page_size_bucket_no_mtp():
    # block_size=16, tokens_per_state=1 -> num_states=16; head_size=8 ->
    # page_size_bytes = 16 * 8 * 2 = 256 (head_size_v defaults to 0).
    spec = _mla_spec(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _uniform_group({"attn.0": spec, "attn.1": spec})

    layout = get_deepseek_v4_cache_layout([group])

    assert layout.page_sizes == (256,)
    assert layout.bucketed == ({256: ("attn.0", "attn.1")},)
    assert layout.mtp_layer_names == ()
    assert layout.mtp_page_size == 0
    assert layout.num_layer_tuples == 2
    assert layout.bytes_per_tuple == 256
    assert layout.pool_bytes_per_block == 512
    assert deepseek_v4_pool_bytes_per_block([group]) == 512


# --- multiple page-size buckets ----------------------------------------------


def test_multiple_page_size_buckets_within_one_group():
    # small: num_states=16, head_size=4 -> page = 16*4*2 = 128.
    # large: num_states=16, head_size=8 -> page = 16*8*2 = 256.
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    assert _page_size_bytes(block_size=16, head_size=4) == 128
    assert _page_size_bytes(block_size=16, head_size=8) == 256
    group = _uniform_group({"small": small, "large": large})

    layout = get_deepseek_v4_cache_layout([group])

    assert layout.page_sizes == (128, 256)
    assert layout.bucketed == ({128: ("small",), 256: ("large",)},)
    assert layout.num_layer_tuples == 1
    assert layout.bytes_per_tuple == 128 + 256 == 384
    assert layout.pool_bytes_per_block == 384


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
    group0 = _uniform_group({"c4.indexer": small, "c4.attn": large})
    group1 = _uniform_group({"c128.attn": large})

    layout = get_deepseek_v4_cache_layout([group0, group1])

    assert layout.page_sizes == (128, 256)
    assert layout.bucketed == (
        {128: ("c4.indexer",), 256: ("c4.attn",)},
        {256: ("c128.attn",)},
    )
    # Longest bucket across both groups is 1 layer; no MTP.
    assert layout.num_layer_tuples == 1
    assert layout.pool_bytes_per_block == 128 + 256


# --- MTP / draft trailing slots -----------------------------------------------


def test_mtp_trailing_slot_is_placed_after_every_ordinary_bucket():
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _uniform_group(
        {"small": small, "large": large, "model.mtp.layers.0.self_attn": large},
        layer_names=["small", "large", "model.mtp.layers.0.self_attn"],
    )

    layout = get_deepseek_v4_cache_layout([group])

    assert layout.page_sizes == (128, 256)
    assert layout.bucketed == ({128: ("small",), 256: ("large",)},)
    assert layout.mtp_layer_names == ("model.mtp.layers.0.self_attn",)
    assert layout.mtp_page_size == 256
    # One ordinary tuple slot (max bucket length 1) plus one trailing MTP slot.
    assert layout.num_layer_tuples == 2
    assert layout.pool_bytes_per_block == (128 + 256) * 2


def test_mtp_trailing_slot_materializes_after_ordinary_descriptors():
    """Cross-check: the layout's bucketing matches what the tensor
    materializer (_get_kv_cache_config_deepseek_v4_main)
    actually builds, without re-deriving the geometry a second time."""
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _uniform_group(
        {"small": small, "large": large, "model.mtp.layers.0.self_attn": large},
        layer_names=["small", "large", "model.mtp.layers.0.self_attn"],
    )
    layout = get_deepseek_v4_cache_layout([group])
    expected_num_blocks = 5

    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], expected_num_blocks)
    tensors = config.kv_cache_tensors

    assert config.num_blocks == expected_num_blocks
    tensors_by_layers = {tuple(t.layers): t for t in tensors}
    assert set(tensors_by_layers) == {("small",), ("large",), ("model.mtp.layers.0.self_attn",)}
    tuple_stride = layout.bytes_per_tuple * expected_num_blocks
    backing_size = tuple_stride * layout.num_layer_tuples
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
    assert mtp_tensor.layer_stride == 0
    assert mtp_tensor.block_stride == 256


# --- exact and insufficient memory budgets ------------------------------------


def test_exact_memory_budget_yields_requested_num_blocks():
    spec = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"attn.0": spec})
    layout = get_deepseek_v4_cache_layout([group])
    assert layout.pool_bytes_per_block == 256

    num_blocks = (256 * 9) // deepseek_v4_pool_bytes_per_block([group])
    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], num_blocks)
    assert config.num_blocks == 9


def test_insufficient_memory_budget_floors_to_zero_blocks():
    spec = _mla_spec(block_size=16, head_size=8)  # page 256
    group = _uniform_group({"attn.0": spec})

    num_blocks = 255 // deepseek_v4_pool_bytes_per_block([group])
    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), [group], num_blocks)
    tensors = config.kv_cache_tensors

    assert config.num_blocks == 0
    # Geometry is still materialized at num_blocks=0: zero-sized descriptors,
    # not a crash or a silently dropped layer.
    assert [t.layers for t in tensors] == [["attn.0"]]
    assert all(t.size == 0 for t in tensors)


# --- deterministic ordering and aliasing between cache groups -----------------


def test_layout_is_deterministic_and_bucket_mapping_is_read_only():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    group = _uniform_group({"small": small, "large": large})

    layout_a = get_deepseek_v4_cache_layout([group])
    layout_b = get_deepseek_v4_cache_layout([group])

    assert layout_a == layout_b
    assert isinstance(layout_a, DeepseekV4CacheLayout)
    with pytest.raises(TypeError):
        layout_a.bucketed[0][256] = ("mutated",)  # type: ignore[index]


@pytest.mark.parametrize("entry_point", ["builder", "direct"])
def test_aliased_groups_materialize_the_same_tuple_slot(entry_point):
    """Both entry points preserve aliasing and the trailing MTP slot."""
    small = _mla_spec(block_size=16, head_size=4)  # page 128
    large = _mla_spec(block_size=16, head_size=8)  # page 256
    mtp_layer = "model.mtp.layers.0.self_attn"
    groups = [
        _uniform_group({"small": small, "large": large, mtp_layer: large}),
        _uniform_group({"large_alias": large}),
    ]
    vllm_config = _vllm_config_no_override()
    vllm_config.cache_config.prefix_cache_retention_interval = None
    vllm_config.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4"))

    if entry_point == "builder":
        config = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, _builder_groups(groups), num_blocks=5
        )
    else:
        config = get_ascend_kv_cache_config_from_groups(vllm_config, groups, num_blocks=5)

    assert config.num_blocks == 5
    assert len(config.kv_cache_tensors) == 4
    assert {tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in config.kv_cache_tensors} == {
        ("small",): (3840, 0, 1920, 128),
        ("large",): (3840, 640, 1920, 256),
        ("large_alias",): (3840, 640, 1920, 256),
        (mtp_layer,): (3840, 2560, 0, 256),
    }


def test_admission_matches_materialized_bytes_with_smaller_mtp_page(monkeypatch):
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    groups = [_uniform_group({"large.0": large, "large.1": large, "model.mtp.layers.0.self_attn": small})]
    config = _vllm_config_no_override()
    config.cache_config.prefix_cache_retention_interval = None
    config.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4"))
    config.kv_transfer_config = SimpleNamespace()
    groups = _builder_groups(groups)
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
    groups = [
        _uniform_group({"large": large, "model.mtp.layers.0.self_attn": small, "model.mtp.layers.1.self_attn": large})
    ]

    with pytest.raises(AssertionError):
        get_deepseek_v4_cache_layout(groups)


def test_mtp_only_worker_preserves_canonical_buckets():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    mtp = "model.layers.0.mtp_block.attn"
    canonical = _uniform_group({"small": small, "large": large}).kv_cache_spec
    groups = [KVCacheGroupSpec([], canonical), _uniform_group({mtp: large})]

    assert deepseek_v4_pool_bytes_per_block(groups) == 384
    num_blocks = 1920 // deepseek_v4_pool_bytes_per_block(groups)
    config = _get_kv_cache_config_deepseek_v4_main(_vllm_config_no_override(), groups, num_blocks)

    assert config.num_blocks == 5
    (tensor,) = config.kv_cache_tensors
    assert tensor.layers == [mtp]
    assert (tensor.size, tensor.offset, tensor.layer_stride, tensor.block_stride) == (1920, 640, 0, 256)


def test_unequal_rank_budgets_share_admission_and_descriptor_geometry():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    swa = _swa_spec(block_size=16, head_size=3, sliding_window=16)
    object.__setattr__(swa, "page_size_padded", 128)
    mtp = "model.layers.0.mtp_block.attn"
    groups = [
        _uniform_group({"small": small, "large": large}),
        _uniform_group({"large_alias": large}),
        _uniform_group({"swa": swa, mtp: swa}),
    ]
    config = _vllm_config_no_override()
    config.cache_config.prefix_cache_retention_interval = None
    config.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4"))
    builder = AscendKVCacheConfigBuilder()
    divisor = builder._get_pool_bytes_per_block(config, _builder_groups(groups))
    assert divisor == 768
    budgets = [3840, 6143]
    rank_configs = [get_ascend_kv_cache_config_from_groups(config, groups, budget // divisor) for budget in budgets]
    assert [rank.num_blocks for rank in rank_configs] == [5, 7]
    assert get_ascend_kv_cache_config_from_groups(config, groups, (budgets[0] - 1) // divisor).num_blocks == 4
    for rank in rank_configs:
        assert {tensor.size for tensor in rank.kv_cache_tensors} == {divisor * rank.num_blocks}
    minimum = min(rank.num_blocks for rank in rank_configs)
    for rank in rank_configs:
        normalized = builder.get_kv_cache_config_from_groups(config, _builder_groups(rank.kv_cache_groups), minimum)
        assert normalized.num_blocks == 5
        assert {
            tuple(t.layers): (t.size, t.offset, t.layer_stride, t.block_stride) for t in normalized.kv_cache_tensors
        } == {
            ("small",): (3840, 0, 1920, 128),
            ("large",): (3840, 640, 1920, 256),
            ("large_alias",): (3840, 640, 1920, 256),
            ("swa",): (3840, 0, 1920, 128),
            (mtp,): (3840, 1920, 0, 128),
        }


def test_admission_rejects_mtp_page_outside_canonical_buckets():
    small = _mla_spec(block_size=16, head_size=4)
    large = _mla_spec(block_size=16, head_size=8)
    groups = [_uniform_group({"large": large}), _uniform_group({"model.layers.0.mtp_block.attn": small})]

    with pytest.raises(ValueError, match="outside the full-MLA buckets"):
        deepseek_v4_pool_bytes_per_block(groups)


# --- padded physical pages (full group_and_unify -> uniform_groups pipeline) --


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
    grouped_specs = group_and_unify_kv_cache_specs(specs)
    assert grouped_specs is not None
    assert [g.block_size for g in grouped_specs[:2]] == [16, 64]

    groups = _get_kv_cache_groups_uniform_groups(grouped_specs)

    # The SWA layer's spec was padded in place to the nearest larger
    # full-MLA bucket (128), not its own unpadded size (96).
    swa_group = next(g for g in groups if "swa.0" in g.layer_names)
    swa_spec_out = swa_group.kv_cache_spec.kv_cache_specs["swa.0"]
    assert swa_spec_out.page_size_padded == 128
    assert swa_spec_out.page_size_bytes == 128

    layout = get_deepseek_v4_cache_layout(groups)
    assert layout.page_sizes == (64, 128)
    # The SWA layer is bucketed under its padded size (128), aliasing the
    # c4.attn bucket, not under its original unpadded size (96) and not
    # under the smaller full-MLA bucket (64).
    swa_bucket = next(b for b in layout.bucketed if "swa.0" in b.get(128, ()))
    assert swa_bucket[128] == ("swa.0",)
    assert 64 not in swa_bucket


def test_kimi_k3_like_groups_are_not_classified_as_deepseek_v4():
    """Kimi-K3's mixed-group cache never sets model_version="deepseek_v4";
    this module must not claim it, since Kimi-K3 plans its own geometry in
    ``vllm_ascend.models.kimi_k3`` and never builds a DeepseekV4CacheLayout."""
    spec = LegacyMLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=8,
        dtype=_DTYPE,
        tokens_per_state=1,
        model_version=None,
    )
    group = _uniform_group({"model.layers.0.self_attn.attn": spec})

    assert is_deepseek_v4_groups([group]) is False


def _make_dsv4_swa_cache(window_size: int = 128, block_size: int = 128) -> AscendDeepseekV4SWACache:
    swa_cache = object.__new__(AscendDeepseekV4SWACache)
    swa_cache.head_dim = 512
    swa_cache.window_size = window_size
    swa_cache.dtype = torch.bfloat16
    swa_cache.block_size = block_size
    swa_cache.cache_config = SimpleNamespace(cache_dtype="auto")
    return swa_cache


def _dsv4_swa_vllm_config(
    *,
    is_mm_prefix_lm: bool,
    vision_n_layers: int,
    vision_max_n_token: int,
    has_mm_config: bool,
    image_limit: int = 2,
    language_model_only: bool = False,
) -> SimpleNamespace:
    mm_config = (
        SimpleNamespace(
            language_model_only=language_model_only,
            get_limit_per_prompt=lambda modality: image_limit if modality == "image" else 0,
        )
        if has_mm_config
        else None
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            is_mm_prefix_lm=is_mm_prefix_lm,
            hf_config=SimpleNamespace(
                vision_n_layers=vision_n_layers,
                vision_max_n_token=vision_max_n_token,
            ),
            multimodal_config=mm_config,
        )
    )


@pytest.mark.parametrize(
    ("is_mm_prefix_lm", "vision_n_layers", "vision_max_n_token", "has_mm", "image_limit", "lm_only", "expected"),
    [
        pytest.param(True, 2, 384, True, 2, False, 384, id="vision-enabled"),
        pytest.param(True, 2, 64, True, 2, False, 128, id="vision-span-smaller-than-window"),
        pytest.param(False, 2, 384, False, 2, False, 128, id="text-only-causal-lm"),
        pytest.param(True, 2, 384, False, 2, False, 128, id="missing-multimodal-config"),
        pytest.param(False, 2, 384, True, 2, False, 128, id="non-mm-prefix-lm"),
        pytest.param(True, 0, 384, True, 2, False, 128, id="zero-vision-layers"),
        pytest.param(True, 2, 384, True, 0, False, 128, id="image-limit-zero"),
        pytest.param(True, 2, 384, True, 2, True, 128, id="language-model-only"),
    ],
)
def test_deepseek_v4_swa_cache_retention_window_gating(
    is_mm_prefix_lm, vision_n_layers, vision_max_n_token, has_mm, image_limit, lm_only, expected
):
    swa_cache = _make_dsv4_swa_cache(window_size=128, block_size=128)
    cfg = _dsv4_swa_vllm_config(
        is_mm_prefix_lm=is_mm_prefix_lm,
        vision_n_layers=vision_n_layers,
        vision_max_n_token=vision_max_n_token,
        has_mm_config=has_mm,
        image_limit=image_limit,
        language_model_only=lm_only,
    )
    layer_cfg = swa_cache.get_kv_cache_config(cfg)

    assert layer_cfg.manager_cls is SlidingWindowManager
    assert layer_cfg.spec.sliding_window == expected
    assert layer_cfg.manager_config.params.sliding_window == expected


@pytest.mark.parametrize(
    ("vision_enabled", "hit_length", "expected_null_mask"),
    [
        # Text-only (window=128): hit=384 skips blocks 0..1 as null blocks.
        pytest.param(False, 384, [True, True, False], id="text-only-hit-384-skips-2-blocks"),
        # Vision (window=384): hit=384 inside image [115, 460] retains blocks 0..2.
        pytest.param(True, 384, [False, False, False], id="vision-hit-384-retains-image-start"),
        # Vision (window=384): hit=512 inside image [243, 588] retains blocks 1..3.
        pytest.param(True, 512, [True, False, False, False], id="vision-hit-512-retains-3-blocks"),
    ],
)
def test_deepseek_v4_vision_swa_manager_retains_image_blocks_on_interior_apc_hit(
    vision_enabled, hit_length, expected_null_mask
):
    swa_cache = _make_dsv4_swa_cache(window_size=128, block_size=128)
    layer_cfg = swa_cache.get_kv_cache_config(
        _dsv4_swa_vllm_config(
            is_mm_prefix_lm=vision_enabled,
            vision_n_layers=2 if vision_enabled else 0,
            vision_max_n_token=384,
            has_mm_config=vision_enabled,
        )
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=128)
    group = KVCacheGroup.from_layers({"layer.0.swa_cache": layer_cfg})
    manager = SlidingWindowManager(
        group,
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=128,
    )
    hashes = [BlockHash(f"blk-{i}".encode()) for i in range(4)]
    cached = pool.get_new_blocks(4)
    pool.cache_full_blocks(
        request=SimpleNamespace(block_hashes=hashes),  # type: ignore[arg-type]
        blocks=cached,
        num_cached_blocks=0,
        num_full_blocks=4,
        block_size=128,
        kv_cache_group_id=0,
    )
    pool.free_blocks(cached)

    computed_blocks, matched_tokens = SlidingWindowManager.find_longest_cache_hit(
        hashes,
        max_length=hit_length,
        kv_cache_group_ids=[0],
        block_pool=pool,
        block_size=128,
        manager_config=layer_cfg.manager_config,
        alignment_tokens=128,
    )
    expected_blocks = [pool.null_block if is_null else cached[i] for i, is_null in enumerate(expected_null_mask)]
    assert matched_tokens == hit_length
    assert computed_blocks[0] == expected_blocks

    manager.add_local_computed_blocks("req-0", computed_blocks[0], hit_length, 0)
    assert manager.req_to_blocks["req-0"] == expected_blocks


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        pytest.param([], False, id="empty-groups"),
        pytest.param(
            [
                _uniform_group(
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
