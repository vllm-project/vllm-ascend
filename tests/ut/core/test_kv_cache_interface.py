# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheGroup,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    resolve_bounded_replay,
    supports_bounded_replay,
    supports_component_major_mla_pd,
)


def _mla_spec():
    return AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )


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


@pytest.mark.parametrize("dcp_sharded", [True, False])
@pytest.mark.parametrize("spec_type", [AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec])
def test_ascend_spec_grouping_preserves_dcp_layout(spec_type, dcp_sharded):
    spec = spec_type(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
    )
    matching = {
        "l0": FullAttentionManager.layer_config(spec),
        "l1": FullAttentionManager.layer_config(spec),
    }
    assert can_share_block_table(matching)
    assert KVCacheGroup.from_layers(matching).dcp_sharded is dcp_sharded

    mismatched = {
        "l0": FullAttentionManager.layer_config(spec),
        "l1": FullAttentionManager.layer_config(replace(spec, dcp_sharded=not dcp_sharded)),
    }
    assert not can_share_block_table(mismatched)


@pytest.mark.parametrize("dcp_sharded,expected_blocks", [(True, 3), (False, 9)])
def test_ascend_mla_memory_uses_spec_dcp_layout(dcp_sharded, expected_blocks):
    spec = replace(_mla_spec(), dcp_sharded=dcp_sharded)
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=129),
        parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        max_in_flight_tokens=129,
    )
    assert FullAttentionManager.layer_config(spec).max_memory_usage_bytes(config) == (
        expected_blocks * spec.page_size_bytes
    )


def test_num_states_and_dcp_memory():
    spec = _mla_spec()
    expected = spec.block_size // spec.tokens_per_state
    assert spec.num_states == expected

    layer_config = FullAttentionManager.layer_config(spec)
    group = KVCacheGroup.from_layers({"layer": layer_config})
    assert group.distinct_specs[0].num_states == expected

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
        max_in_flight_tokens=128,
    )
    assert layer_config.max_memory_usage_bytes(vllm_config) > 0


def test_num_states_for_plain_mla_subclass():
    spec = HiddenStateCacheSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    assert spec.num_states == spec.block_size


def test_sliding_window_mla_storage_and_page_size():
    spec = AscendMLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    group = KVCacheGroup.from_layers({"layer": SlidingWindowManager.layer_config(spec, sliding_window=64)})
    assert spec.num_states == 16
    assert spec.real_page_size_bytes == 16 * 128 * 2
    assert group.sliding_window_reach == 64


@pytest.mark.parametrize("ascend", [False, True])
@pytest.mark.parametrize("zeroing", [False, True])
def test_circular_manager_reports_recycled_pages(ascend, zeroing):
    from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager

    manager_type = AscendCircularBufferManager if ascend else CircularBufferManager
    spec = AttentionSpec(
        block_size=32, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32, dcp_sharded=False
    )
    pool = BlockPool(4, False, 32)
    # Reuse physical IDs released by another cache group.
    old_blocks = pool.get_new_blocks(pool.get_num_free_blocks())
    old_ids = {block.block_id for block in old_blocks}
    pool.free_blocks(old_blocks)
    group = KVCacheGroup.from_layers({"state": manager_type.layer_config(spec)})
    manager = manager_type(group, pool, False, 0, scheduler_block_size=32, needs_kv_cache_zeroing=zeroing)
    blocks = manager.allocate_new_blocks("request", 1, 1)
    assert len(blocks) == 1 and blocks[0].block_id in old_ids
    assert manager.new_block_ids == ([blocks[0].block_id] if ascend and zeroing else [])
    assert manager.allocate_new_blocks("request", 2, 2) == []
    assert not group.prefix_cacheable and not group.uses_slot_mapping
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


def test_disabled_or_missing_cache_config_replays_nothing():
    assert not resolve_bounded_replay(_vllm_config(), None)
    assert not resolve_bounded_replay(_vllm_config(), _cache_config(swa_bounded_replay=False))


@pytest.mark.parametrize(
    ("vllm_kwargs", "cache_kwargs"),
    [
        # A V4.1 layer on the V1 runner replays without being asked twice: the
        # scheduler conditions above have already had their say, and there is no
        # capability left for this side to withhold. V2 pads replayed writes in
        # its model-state attention setup.
        ({}, {}),
        # Prefill-context parallelism never turns a supported replay off.
        ({"pcp_size": 2}, {}),
        ({"pcp_size": 4}, {"enable_prefix_caching": False}),
        ({"pcp_size": 4, "dp_size": 2}, {}),
    ],
    ids=["default", "pcp", "pcp-no-prefix-caching", "pcp-dp"],
)
def test_allowed_replay_configurations_stay_enabled_and_silent(vllm_kwargs, cache_kwargs):
    """A layer that is allowed to replay is the quiet case: whatever is said here
    is said about a run that will not replay. Only the conditions that turn the
    switch off speak."""
    with patch("vllm.logger.logger.warning_once") as warning:
        assert resolve_bounded_replay(_vllm_config(**vllm_kwargs), _cache_config(**cache_kwargs))

    warning.assert_not_called()


# --- HIF8 C8 spec behavior -------------------------------------------------
#
# The hif8 flag changes the main cache's payload dtype (bf16 latents become
# raw uint8 HIF8 bytes) without repacking the pages, so it must stay distinct
# in group specs and disqualify single-raw-backing views.


def test_hif8_flag_disqualifies_single_raw_backing():
    plain = _mla_spec()
    assert plain.supports_single_raw_backing

    hif8 = replace(_mla_spec(), cache_sparse_sfa_hif8=True)
    assert not hif8.supports_single_raw_backing


def test_hif8_and_plain_mla_specs_stay_distinct_in_group():
    plain = _mla_spec()
    hif8 = replace(_mla_spec(), dtype=torch.uint8, cache_sparse_sfa_hif8=True)
    assert replace(_mla_spec(), cache_sparse_sfa_hif8=True) != plain
    group = KVCacheGroup.from_layers(
        {
            "plain": FullAttentionManager.layer_config(plain),
            "hif8": FullAttentionManager.layer_config(hif8),
        }
    )
    assert group.distinct_specs == (plain, hif8)
    assert not group.kv_cache_specs["plain"].cache_sparse_sfa_hif8
    assert group.kv_cache_specs["hif8"].cache_sparse_sfa_hif8


def test_uniform_hif8_group_preserves_flag():
    hif8 = replace(_mla_spec(), dtype=torch.uint8, cache_sparse_sfa_hif8=True)
    group = KVCacheGroup.from_layers(
        {
            "layer0": FullAttentionManager.layer_config(hif8),
            "layer1": FullAttentionManager.layer_config(hif8),
        }
    )
    assert group.distinct_specs == (hif8,)
    assert group.distinct_specs[0].cache_sparse_sfa_hif8
