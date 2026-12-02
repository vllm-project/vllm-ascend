# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, compute_layout_strides
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.utils import (
    FP4_KV_QUANT_GROUP_SIZE,
    get_sfa_fp4_packed_head_dim,
)

# Registers the FP4 handler and installs the packed-page-size patch.
from vllm_ascend.core import kv_cache_dtype_handlers as _kv_cache_dtype_handlers  # noqa: F401
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    KVCacheGroupSpec,
    KVCacheSpecRegistry,
    LegacyMLAAttentionSpec,
    UniformTypeKVCacheSpecs,
    is_kv_cache_spec_uniform,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendCircularBufferSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
    declared_kwarg,
    get_kv_cache_compression_ratio,
    may_override_num_blocks,
    register_ascend_kv_cache_specs,
    resolve_bounded_replay,
    supports_bounded_replay,
    supports_component_major_mla_pd,
)
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize("override,expected", [(None, 128), (32, 32)])
def test_may_override_num_blocks(override, expected):
    config = SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=override))
    assert may_override_num_blocks(config, 128) == expected


def _mla_spec():
    return AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )


def make_packed_fp4_spec(block_size: int = 16) -> AscendMLAAttentionSpec:
    """A GLM-5.3-Flash packed FP4 main cache: 512-wide latent, 320-byte rows."""
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=get_sfa_fp4_packed_head_dim(512),
        dtype=torch.uint8,
        cache_sparse_sfa_fp4=True,
    )


@pytest.mark.parametrize("indexer_first", [False, True])
def test_mixed_mla_indexer_specs_are_not_uniform(indexer_first):
    main_spec = _mla_spec()
    indexer_spec = AscendSFAIndexerCacheSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    specs = [("main", main_spec), ("indexer", indexer_spec)]
    if indexer_first:
        specs.reverse()
    assert not is_kv_cache_spec_uniform(dict(specs))


@pytest.mark.parametrize("replicas", [1, 2, 8])
@pytest.mark.parametrize("block_size", [128, 768])
@pytest.mark.parametrize(
    "dtype,head_size,scale_dim,scale_dtype",
    [
        (torch.bfloat16, 128, 0, torch.int8),
        (torch.int8, 128, 1, torch.float16),
        (torch.uint8, 64, 4, torch.float8_e8m0fnu),
    ],
)
def test_indexer_layout_strides_cover_replicated_keys_and_scales(
    replicas, block_size, dtype, head_size, scale_dim, scale_dtype
):
    spec = AscendSFAIndexerCacheSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
        sfa_dcp_replicated_indexer_size=replicas,
    )
    num_blocks = 3
    layer_stride, block_stride, *_ = compute_layout_strides(spec, num_blocks, 2, KVCacheLayout.LBNHC)
    assert block_stride == spec.page_size_bytes
    assert layer_stride == num_blocks * spec.page_size_bytes
    assert spec.unpadded_page_size_bytes == spec.page_size_bytes


def test_matching_ascend_mla_specs_merge():
    spec = _mla_spec()
    assert AscendMLAAttentionSpec.merge([spec, spec]) == spec
    assert is_kv_cache_spec_uniform({"layer0": spec, "layer1": spec})


@pytest.mark.parametrize("draft_flags", [(False, False), (True, True), (False, True), (True, False)])
def test_mla_merge_preserves_draft_only_ownership_without_changing_grouping(draft_flags):
    specs = [replace(_mla_spec(), is_draft=is_draft) for is_draft in draft_flags]

    merged = AscendMLAAttentionSpec.merge(specs)

    assert merged.is_draft is all(draft_flags)
    assert specs[0] == specs[1]
    assert is_kv_cache_spec_uniform(dict(zip(("layer0", "layer1"), specs)))


@pytest.mark.parametrize("dcp_sharded", [True, False])
@pytest.mark.parametrize("spec_type", [AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec, AscendSlidingWindowMLASpec])
def test_ascend_spec_merge_preserves_dcp_layout(spec_type, dcp_sharded):
    kwargs = {"sliding_window": 128} if spec_type is AscendSlidingWindowMLASpec else {}
    spec = spec_type(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
        **kwargs,
    )
    assert spec_type.merge([spec, spec]).dcp_sharded is dcp_sharded
    with pytest.raises(AssertionError):
        spec_type.merge([spec, replace(spec, dcp_sharded=not dcp_sharded)])


@pytest.mark.parametrize("dcp_sharded,expected_blocks", [(True, 3), (False, 9)])
def test_ascend_mla_memory_uses_spec_dcp_layout(dcp_sharded, expected_blocks):
    spec = replace(_mla_spec(), dcp_sharded=dcp_sharded)
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=129),
        parallel_config=SimpleNamespace(decode_context_parallel_size=4),
    )
    assert spec.max_memory_usage_bytes(config) == expected_blocks * spec.page_size_bytes


def test_num_states_and_dcp_memory():
    spec = _mla_spec()
    expected = spec.block_size // get_kv_cache_compression_ratio(spec)
    assert spec.num_states == expected

    uniform = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"layer": spec})
    assert uniform.first_spec.num_states == expected

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
    )
    assert spec.max_memory_usage_bytes(vllm_config) > 0


def test_num_states_for_plain_mla_subclass():
    spec = HiddenStateCacheSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    assert spec.num_states == spec.block_size


def test_sliding_window_mla_storage_and_page_size():
    spec = AscendSlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=64,
    )
    assert spec.num_states == 16
    assert spec.real_page_size_bytes == 16 * 128 * 2


@pytest.mark.parametrize("ascend", [False, True])
@pytest.mark.parametrize("zeroing", [False, True])
def test_circular_registry_preserves_spec_and_reports_recycled_pages(ascend, zeroing):
    from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager

    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    spec_type = AscendCircularBufferSpec if ascend else CircularBufferSpec
    spec = spec_type(block_size=32, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32)
    merged = spec_type.merge([spec, spec])
    assert type(merged) is spec_type
    assert KVCacheSpecRegistry.get_uniform_type_base_spec(merged) is spec_type
    manager_type = KVCacheSpecRegistry.get_manager_class(merged)
    assert manager_type is (AscendCircularBufferManager if ascend else CircularBufferManager)
    pool = BlockPool(4, False, 32)
    # Reuse physical IDs released by another cache group.
    old_blocks = pool.get_new_blocks(pool.get_num_free_blocks())
    old_ids = {block.block_id for block in old_blocks}
    pool.free_blocks(old_blocks)
    layout = merged if vllm_version_is("0.34.0") else KVCacheGroupSpec(["state"], merged)
    manager = manager_type(layout, pool, False, 0, scheduler_block_size=32, needs_kv_cache_zeroing=zeroing)
    blocks = manager.allocate_new_blocks("request", 1, 1)
    assert len(blocks) == 1 and blocks[0].block_id in old_ids
    assert manager.new_block_ids == ([blocks[0].block_id] if ascend and zeroing else [])
    assert manager.allocate_new_blocks("request", 2, 2) == []
    assert not spec.prefix_cacheable and not spec.uses_slot_mapping
    manager.free("request")
    assert pool.get_num_free_blocks() == len(old_ids)


def test_component_major_mla_pd_gate():
    assert supports_component_major_mla_pd(SimpleNamespace(kv_transfer_config=None))

    for connector in ("MooncakeConnectorV2", "MooncakePullConnector"):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector=connector,
                kv_connector_module_path=None,
            )
        )
        assert supports_component_major_mla_pd(config)

    for connector in ("MooncakeConnectorV1", "AscendStoreConnector", "MultiConnector"):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector=connector,
                kv_connector_module_path=None,
            )
        )
        assert not supports_component_major_mla_pd(config)

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2",
            kv_connector_module_path="custom.connector",
        )
    )
    assert not supports_component_major_mla_pd(config)


# --- the fields a hand-rebuilt spec has to carry -----------------------------


def _swa_spec(**overrides):
    return AscendSlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=64,
        **overrides,
    )


def test_sliding_window_mla_merge_carries_bounded_replay():
    """The Ascend override rebuilds the merged spec instead of calling the
    parent's ``merge``, so upstream's field has to be carried across by hand:
    dropping it would leave a multi-layer group replaying nothing while its
    layers asked to, and nothing would report it -- ``prefix_cacheable`` and
    ``prefix_replay_tokens`` are derived from the field, so the group would
    simply look like an ordinary sliding-window one."""
    merged = AscendSlidingWindowMLASpec.merge([_swa_spec(bounded_replay=True), _swa_spec(bounded_replay=True)])
    assert merged.bounded_replay
    assert not merged.prefix_cacheable
    assert merged.prefix_replay_tokens == merged.sliding_window == 64

    ordinary = AscendSlidingWindowMLASpec.merge([_swa_spec(), _swa_spec()])
    assert not ordinary.bounded_replay
    assert ordinary.prefix_replay_tokens == 0

    with pytest.raises(AssertionError, match="replay policy"):
        AscendSlidingWindowMLASpec.merge([_swa_spec(bounded_replay=True), _swa_spec(bounded_replay=False)])


def test_sliding_window_mla_merge_carries_the_retained_token_count():
    """The same failure mode as the replay flag, one field over: this override
    rebuilds the merged spec by hand, so anything it forgets is silently reset
    to its default -- here the window would come out narrower than the layers
    asked for, and the blocks of the extra trailing tokens would be dropped
    even though they are what the next request's hit resumes from."""
    if not declared_kwarg(AscendSlidingWindowMLASpec, "extra_retained_tokens", 8):
        pytest.skip("extra_retained_tokens is absent from this baseline's SlidingWindowSpec.")

    merged = AscendSlidingWindowMLASpec.merge([_swa_spec(extra_retained_tokens=8), _swa_spec(extra_retained_tokens=8)])

    assert merged.extra_retained_tokens == 8

    with pytest.raises(AssertionError, match="retained token count"):
        AscendSlidingWindowMLASpec.merge([_swa_spec(extra_retained_tokens=8), _swa_spec(extra_retained_tokens=4)])


# --- the field a pinned baseline may not have yet ----------------------------


class _WithoutTheField:
    def __init__(self, head_dim: int = 1):
        self.head_dim = head_dim


class _WithTheField:
    def __init__(self, head_dim: int = 1, bounded_replay: bool = False):
        self.head_dim = head_dim
        self.bounded_replay = bounded_replay


def test_the_kwarg_is_spelled_out_only_for_a_constructor_that_takes_it():
    """Naming it unconditionally is a ``TypeError`` on a baseline pinned before
    #56227, not a harmless extra, so the probe has to be the constructor's
    parameters rather than the caller's intent."""
    assert declared_kwarg(_WithoutTheField, "bounded_replay", True) == {}
    assert declared_kwarg(_WithTheField, "bounded_replay", True) == {"bounded_replay": True}
    assert declared_kwarg(_WithTheField, "bounded_replay", False) == {"bounded_replay": False}


def test_the_swa_spec_accepts_whatever_the_probe_returns():
    """Whatever the pinned vLLM takes, this is the call the merge path makes."""
    replaying = _swa_spec(**declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", True))
    plain = _swa_spec(**declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", False))

    assert replaying.bounded_replay
    assert not plain.bounded_replay


# --- which layers may declare a replay window --------------------------------


def _vllm_config(*, pcp_size: int = 1, dp_size: int = 1, architectures=("DeepseekV41ForCausalLM",)):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size, data_parallel_size=dp_size),
        model_config=SimpleNamespace(architectures=list(architectures)),
    )


def _cache_config(**overrides) -> SimpleNamespace:
    return SimpleNamespace(**{"swa_bounded_replay": True, "enable_prefix_caching": True, **overrides})


def test_only_the_v4_1_target_may_replay():
    """The feature is a V4.1 one: upstream wires it into the V4.1 tree and that
    tree alone, picking it by architecture name. A V4 model has to come out off
    however the switch is set -- Ascend serves both from one model class."""
    assert not supports_bounded_replay(SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]))
    assert supports_bounded_replay(SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]))
    assert supports_bounded_replay(SimpleNamespace(architectures=["DeepseekV41ForConditionalGeneration"]))


def test_the_v4_1_draft_is_not_recognised():
    """The DSpark draft is V4.1 too, but its SWA cache is a different class --
    ``DeepseekV41DSparkSWACache`` -- and that class does not carry the field yet,
    so a draft name here would open a gate onto nothing: the switch reads as on
    and no block replays. Left out until that class is wired as well."""
    assert not supports_bounded_replay(SimpleNamespace(architectures=["DeepseekV41DSparkModel"]))
    assert not supports_bounded_replay(SimpleNamespace(architectures=["DSparkV41DraftModel"]))
    assert not supports_bounded_replay(SimpleNamespace(architectures=["DeepseekV41DSparkModel", "DSparkV41DraftModel"]))


def test_a_model_without_architectures_may_not_replay():
    """Absent, empty or a non-list: none of them is the V4.1 name, and the
    feature must not be inherited by accident."""
    assert not supports_bounded_replay(SimpleNamespace())
    assert not supports_bounded_replay(SimpleNamespace(architectures=None))
    assert not supports_bounded_replay(SimpleNamespace(architectures=[]))
    assert not supports_bounded_replay(None)


def test_a_v4_layer_never_replays_however_the_switch_is_set():
    with patch("vllm.logger.logger.warning_once") as warning:
        assert not resolve_bounded_replay(_vllm_config(architectures=["DeepseekV4ForCausalLM"]), _cache_config())

    # Silent, like upstream: the V4 tree does not read the switch at all, so
    # there is nothing to explain to the user.
    warning.assert_not_called()


def test_a_baseline_without_the_switch_replays_nothing():
    """The switch arrives with #56227. Where it does not exist the feature is
    unreachable rather than off -- there is no flag to have turned on."""
    assert not resolve_bounded_replay(_vllm_config(), SimpleNamespace())
    assert not resolve_bounded_replay(_vllm_config(), None)
    assert not resolve_bounded_replay(_vllm_config(), _cache_config(swa_bounded_replay=False))


def test_the_upstream_switch_is_all_that_is_left():
    """A V4.1 layer on the V1 runner replays without being asked twice: the
    scheduler conditions above have already had their say, and there is no
    capability left for this side to withhold."""
    with patch("vllm.logger.logger.warning_once") as warning:
        assert resolve_bounded_replay(_vllm_config(), _cache_config())

    warning.assert_not_called()


def test_the_v2_runner_keeps_supported_replay_enabled():
    """Ascend V2 pads replayed writes in its model-state attention setup."""
    assert resolve_bounded_replay(_vllm_config(), _cache_config())


def test_the_v2_runner_does_not_warn():
    """V2 has its own slot-padding implementation for supported replay."""
    with patch("vllm.logger.logger.warning_once") as warning:
        resolve_bounded_replay(_vllm_config(), _cache_config())

    warning.assert_not_called()


def test_prefill_context_parallelism_with_prefix_caching_keeps_replay_on():
    assert resolve_bounded_replay(_vllm_config(pcp_size=2), _cache_config())


def test_pcp_without_prefix_caching_keeps_replay_on():
    with patch("vllm.logger.logger.warning_once") as warning:
        assert resolve_bounded_replay(_vllm_config(pcp_size=4), _cache_config(enable_prefix_caching=False))
    warning.assert_not_called()


def test_pcp_with_dp_keeps_replay_on():
    with patch("vllm.logger.logger.warning_once") as warning:
        assert resolve_bounded_replay(_vllm_config(pcp_size=4, dp_size=2), _cache_config())

    warning.assert_not_called()


def test_a_layer_that_may_replay_warns_about_nothing():
    """A layer that is allowed to replay is the quiet case: whatever is said here
    is said about a run that will not replay. Only the conditions that turn the
    switch off speak."""
    with patch("vllm.logger.logger.warning_once") as warning:
        resolve_bounded_replay(_vllm_config(), _cache_config())

    warning.assert_not_called()


# --- HIF8 C8 spec behavior -------------------------------------------------
#
# The hif8 flag changes the main cache's payload dtype (bf16 latents become
# raw uint8 HIF8 bytes) without repacking the pages, so it must participate in
# every group-geometry decision: a merged group must not alias HIF8 pages with
# plain bf16 latent pages.


def test_hif8_flag_disqualifies_single_raw_backing():
    plain = _mla_spec()
    assert plain.supports_single_raw_backing

    hif8 = replace(_mla_spec(), cache_sparse_sfa_hif8=True)
    assert not hif8.supports_single_raw_backing


def test_hif8_and_plain_mla_specs_cannot_share_a_group():
    plain = _mla_spec()
    hif8 = replace(_mla_spec(), cache_sparse_sfa_hif8=True)
    with pytest.raises(AssertionError, match="same Ascend KV cache layout"):
        AscendMLAAttentionSpec.merge([plain, hif8])


def test_uniform_hif8_group_merges_with_flag_preserved():
    specs = [replace(_mla_spec(), cache_sparse_sfa_hif8=True) for _ in range(2)]
    merged = AscendMLAAttentionSpec.merge(specs)
    assert merged.cache_sparse_sfa_hif8


def test_packed_fp4_row_is_a_half_width_payload_plus_group_scales():
    # 512 / 2 = 256 payload bytes + 32 groups * 2 bytes = 320.
    assert get_sfa_fp4_packed_head_dim(512) == 320
    assert get_sfa_fp4_packed_head_dim(512, FP4_KV_QUANT_GROUP_SIZE) == 320
    # 1024 / 2 = 512 payload + 64 groups * 2 = 640.
    assert get_sfa_fp4_packed_head_dim(1024) == 640


@pytest.mark.parametrize("latent", [500, 511, 513])
def test_packed_fp4_row_requires_a_whole_number_of_groups(latent):
    with pytest.raises(ValueError, match="must be divisible by the FP4 group size"):
        get_sfa_fp4_packed_head_dim(latent)


def test_fp4_probe_spec_reports_the_packed_row_not_the_latent_width():
    # A probe carries the logical 512 latent with uint8 storage; the patch has
    # to rescale one page from 512 to the 320-byte packed row.
    spec = LegacyMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str="fp4",
    )
    assert spec.page_size_bytes == 16 * 320


def test_fp4_spec_from_this_backend_keeps_its_packed_geometry():
    spec = make_packed_fp4_spec(block_size=128)
    assert spec.page_size_bytes == 128 * 320
    assert spec.uses_packed_sfa_main_cache


def test_fp4_flag_selects_the_packed_main_cache():
    assert make_packed_fp4_spec().cache_sparse_sfa_fp4
    assert make_packed_fp4_spec().uses_packed_sfa_main_cache


def test_a_plain_mla_cache_is_not_packed():
    assert not _mla_spec().uses_packed_sfa_main_cache
