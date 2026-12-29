# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the Step5 KV cache planner (vllm_ascend.models.step5.cache_config).

The planner mirrors upstream's block-outermost Step5 layout on Ascend's
layer-outer LBNHC layout: one envelope-sized aliased backing whose per-id
cost is the widest group, the sparse summary sharing its DSA parent's group
and block-id chain, and the CSA tail ring keeping its own
``CircularBufferSpec`` group on the main page class, stacked from byte 0
like every other group so per-id spans of different groups can only
intersect at identical block ids.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheLayerConfig

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.step5.cache_config import (
    _padded_page,
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_max_memory_usage,
    get_step5_pool_bytes_per_block,
    is_step5_groups,
    is_step5_kv_cache_spec,
)

BLOCK = 128
# 96 KiB main DSA page: 2 (k+v) x 4 kv heads x 48 head_size x bf16 x 128 tok.
MAIN_PAGE = 98304
# 4 KiB FP8 sparse summary page: 2 x 1 head x 16 head_size x fp8 x 128 tok.
SUMMARY_PAGE = 4096
# The CSA tail ring mirrors the main page class (96 KiB, capacity 96 rows):
# 1 head x 384 head_size x bf16 x 128 tok.
RING_PAGE = MAIN_PAGE
RING_ALIGNMENT = 1024

L0 = "model.layers.0.self_attn"
L1 = "model.layers.1.self_attn"
L2 = "model.layers.2.self_attn"
RING = f"{L0}.csa_tail_ring"
SUMMARY0 = f"{L0}.sparse_summary_cache"
SUMMARY2 = f"{L2}.sparse_summary_cache"


def _main_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=4,
        head_size=48,
        head_size_v=48,
        dtype=torch.bfloat16,
    )


def _summary_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float8_e4m3fn,
    )


def _ring_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=384,
        head_size_v=0,
        dtype=torch.bfloat16,
        dcp_sharded=False,
        block_stride_alignment=RING_ALIGNMENT,
    )


def _step5_layer_configs() -> dict[str, KVCacheLayerConfig]:
    """Two DSA layers with summaries, one sliding-window layer, one ring."""
    return {
        L0: FullAttentionManager.layer_config(_main_spec()),
        L2: FullAttentionManager.layer_config(_main_spec()),
        L1: SlidingWindowManager.layer_config(_main_spec(), sliding_window=4096),
        SUMMARY0: FullAttentionManager.layer_config(_summary_spec()),
        SUMMARY2: FullAttentionManager.layer_config(_summary_spec()),
        RING: CircularBufferManager.layer_config(_ring_spec()),
    }


def _fake_orig_get_kv_cache_groups(vllm_config, kv_cache_spec: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """Upstream-style grouping: full layers together, one SW group."""
    assert all(not name.endswith((".csa_tail_ring", ".sparse_summary_cache")) for name in kv_cache_spec)
    full = {name: cfg for name, cfg in kv_cache_spec.items() if cfg.manager_cls is FullAttentionManager}
    sliding = {name: cfg for name, cfg in kv_cache_spec.items() if cfg.manager_cls is SlidingWindowManager}
    groups: list[KVCacheGroup] = []
    if full:
        groups.append(KVCacheGroup.from_layers(full))
    if sliding:
        groups.append(KVCacheGroup.from_layers(sliding))
    return groups


def _planned_groups() -> list[KVCacheGroup]:
    groups = get_step5_kv_cache_groups(None, _step5_layer_configs(), _fake_orig_get_kv_cache_groups)
    assert groups is not None
    return groups


def _vllm_config(max_model_len: int = 8192, num_gpu_blocks_override: int | None = None):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=8192,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=num_gpu_blocks_override,
            prefix_cache_retention_interval=None,
        ),
    )


def _planner_vllm_config():
    """Config for builder/planner dispatch: they read hf_config.model_type."""
    config = _vllm_config()
    config.model_config.hf_config = SimpleNamespace(model_type="step5")
    config.model_config.hf_text_config = config.model_config.hf_config
    # The generic planner probes vllm_config.attention_config.hisparse_config
    # before consulting the builder's pool-bytes hook.
    config.attention_config = SimpleNamespace(hisparse_config=None)
    return config


def test_is_step5_detection_matches_aux_suffixes() -> None:
    configs = _step5_layer_configs()
    assert is_step5_kv_cache_spec(configs)
    assert is_step5_kv_cache_spec({RING: configs[RING]})
    assert is_step5_kv_cache_spec({SUMMARY0: configs[SUMMARY0]})
    assert not is_step5_kv_cache_spec({L0: configs[L0], L1: configs[L1]})

    assert is_step5_groups(_planned_groups())
    assert not is_step5_groups([KVCacheGroup.from_layers({L0: configs[L0]})])


def test_grouping_merges_summary_into_parent_group_and_keeps_ring_separate() -> None:
    groups = _planned_groups()

    assert [group.layer_names for group in groups] == [
        # Parents lead the merged group so representative-spec lookups land on
        # the DSA layer, not the 4 KiB summary.
        [L0, L2, SUMMARY0, SUMMARY2],
        [L1],
        [RING],
    ]
    assert groups[0].manager_cls is FullAttentionManager
    assert groups[0].kv_cache_specs[L0].page_size_bytes == MAIN_PAGE
    assert groups[0].kv_cache_specs[SUMMARY0].page_size_bytes == SUMMARY_PAGE
    # The ring keeps its own circular-buffer group.
    assert groups[2].manager_cls is CircularBufferManager
    assert groups[2].kv_cache_specs[RING].page_size_bytes == RING_PAGE


def test_grouping_returns_none_without_step5_aux_layers() -> None:
    calls = []

    def tracking_orig(vllm_config, kv_cache_spec):
        calls.append(kv_cache_spec)
        return []

    configs = _step5_layer_configs()
    plain = {L0: configs[L0], L1: configs[L1]}
    assert get_step5_kv_cache_groups(None, plain, tracking_orig) is None
    assert calls == []


def test_grouping_isolates_orphan_summary_layers() -> None:
    orphan = "model.layers.9.self_attn.sparse_summary_cache"
    configs = _step5_layer_configs()
    subset = {
        L0: configs[L0],
        SUMMARY0: configs[SUMMARY0],
        RING: configs[RING],
        orphan: FullAttentionManager.layer_config(_summary_spec()),
    }
    groups = get_step5_kv_cache_groups(None, subset, _fake_orig_get_kv_cache_groups)
    assert groups is not None
    assert [group.layer_names for group in groups] == [
        [L0, SUMMARY0],
        [orphan],
        [RING],
    ]


def test_grouping_splits_aux_layers_with_mixed_geometry() -> None:
    """Aux layers that cannot share a block table fall back to one group each."""
    small = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float8_e4m3fn,
    )
    orphan_a = "model.layers.8.self_attn.sparse_summary_cache"
    orphan_b = "model.layers.9.self_attn.sparse_summary_cache"
    configs = _step5_layer_configs()
    subset = {
        L0: configs[L0],
        SUMMARY0: configs[SUMMARY0],
        orphan_a: FullAttentionManager.layer_config(_summary_spec()),
        orphan_b: FullAttentionManager.layer_config(small),
    }
    groups = get_step5_kv_cache_groups(None, subset, _fake_orig_get_kv_cache_groups)
    assert groups is not None
    assert [group.layer_names for group in groups] == [
        [L0, SUMMARY0],
        [orphan_a],
        [orphan_b],
    ]


def test_padded_page_pads_to_block_stride_alignment() -> None:
    odd = AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=63,
        dtype=torch.bfloat16,
        block_stride_alignment=RING_ALIGNMENT,
    )
    # 2 x 1 x 63 x 2 x 128 = 32256 bytes; next 1024 multiple is 32768.
    assert odd.page_size_bytes == 32256
    assert _padded_page(odd) == 32768
    assert _padded_page(_main_spec()) == MAIN_PAGE


def test_pool_bytes_per_block_is_widest_group_width() -> None:
    groups = _planned_groups()
    # Merged DSA group: 2 x 96 KiB + 2 x 4 KiB; SW and ring are narrower.
    assert get_step5_pool_bytes_per_block(groups) == 2 * MAIN_PAGE + 2 * SUMMARY_PAGE


def test_max_memory_usage_sums_group_demands_times_envelope() -> None:
    vllm_config = _vllm_config(max_model_len=8192)
    # DSA/summary group: 64 ids at 8192 tokens; SW saturates at its admission
    # cap cdiv(min(4095 + 8192, 8192), 128) + 1 = 65; ring holds 1 bucket.
    expected = (64 + 65 + 1) * (2 * MAIN_PAGE + 2 * SUMMARY_PAGE)
    assert get_step5_max_memory_usage(vllm_config, _planned_groups()) == expected


def test_max_memory_usage_skips_host_resident_groups() -> None:
    vllm_config = _vllm_config(max_model_len=8192)
    groups = _planned_groups()
    groups[1] = replace(groups[1], host_resident=True)
    expected = (64 + 1) * (2 * MAIN_PAGE + 2 * SUMMARY_PAGE)
    assert get_step5_max_memory_usage(vllm_config, groups) == expected


def test_config_from_groups_aliases_one_envelope_backing() -> None:
    vllm_config = _vllm_config(num_gpu_blocks_override=99)
    groups = _planned_groups()
    envelope = 2 * MAIN_PAGE + 2 * SUMMARY_PAGE
    config = get_step5_kv_cache_config_from_groups(vllm_config, groups, num_blocks=3)

    assert config.num_blocks == 3
    assert config.kv_cache_groups == groups
    assert config.prefix_cache_retention_interval is None
    backing_size = envelope * 3
    by_layer = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
    assert set(by_layer) == {L0, L2, SUMMARY0, SUMMARY2, L1, RING}
    assert all(tensor.size == backing_size for tensor in config.kv_cache_tensors)

    # Main/summary layers stack from byte 0 in planner order.
    assert by_layer[L0].offset == 0
    assert by_layer[L2].offset == MAIN_PAGE * 3
    assert by_layer[SUMMARY0].offset == 2 * MAIN_PAGE * 3
    assert by_layer[SUMMARY2].offset == (2 * MAIN_PAGE + SUMMARY_PAGE) * 3
    assert by_layer[L1].offset == 0
    # The ring stack starts at byte 0 like every other group: it shares the
    # main page class, so the same-class start dedups instead of colliding.
    assert by_layer[RING].offset == 0

    assert by_layer[L0].layer_stride == MAIN_PAGE * 3
    assert by_layer[L0].block_stride == MAIN_PAGE
    assert by_layer[SUMMARY0].layer_stride == SUMMARY_PAGE * 3
    assert by_layer[RING].layer_stride == RING_PAGE * 3
    assert by_layer[RING].block_stride == RING_PAGE


def test_config_from_groups_ring_only_layout_stacks_from_byte_zero() -> None:
    # A ring-only layout: the ring IS the envelope, and its stack starts at
    # byte 0 like every other group -- no per-class start shift remains now
    # that the ring shares the attention stride class.
    ring_group = KVCacheGroup.from_layers({RING: CircularBufferManager.layer_config(_ring_spec())})
    vllm_config = _vllm_config()
    config = get_step5_kv_cache_config_from_groups(vllm_config, [ring_group], num_blocks=3)

    assert config.num_blocks == 3
    (tensor,) = config.kv_cache_tensors
    assert tensor.size == RING_PAGE * 3
    assert tensor.offset == 0
    assert tensor.layer_stride == RING_PAGE * 3
    assert tensor.block_stride == RING_PAGE


def test_builder_and_generic_planner_dispatch_step5_groups_to_step5_planner() -> None:
    planning = pytest.importorskip("vllm.v1.core.kv_cache_planning")
    vllm_config = _planner_vllm_config()
    groups = _planned_groups()
    envelope = 2 * MAIN_PAGE + 2 * SUMMARY_PAGE

    builder = AscendKVCacheConfigBuilder.__new__(AscendKVCacheConfigBuilder)
    assert builder._get_pool_bytes_per_block(vllm_config, groups) == envelope
    planned = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=7)
    assert planned.num_blocks == 7
    expected_usage = (64 + 65 + 1) * envelope
    assert planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups) == expected_usage


def test_builder_pool_bytes_keeps_default_layout_without_step5_aux_layers() -> None:
    """Groups without Step5 auxiliary layers must not hit the step5 divisor:
    the builder leaves the layout to the upstream default (no custom
    per-block bytes)."""
    builder = AscendKVCacheConfigBuilder.__new__(AscendKVCacheConfigBuilder)
    vllm_config = _planner_vllm_config()
    configs = _step5_layer_configs()

    plain_groups = [KVCacheGroup.from_layers({L0: configs[L0]}), KVCacheGroup.from_layers({L1: configs[L1]})]
    assert builder._get_pool_bytes_per_block(vllm_config, plain_groups) is None

    # Adding one summary layer flips the same groups onto the step5 envelope.
    step_groups = [
        KVCacheGroup.from_layers({L0: configs[L0], SUMMARY0: configs[SUMMARY0]}),
        KVCacheGroup.from_layers({L1: configs[L1]}),
    ]
    assert builder._get_pool_bytes_per_block(vllm_config, step_groups) == MAIN_PAGE + SUMMARY_PAGE


def test_step5_builder_characterization() -> None:
    vllm_config = _planner_vllm_config()
    vllm_config.model_config.supports_kv_cache_grouping = False
    vllm_config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    vllm_config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    vllm_config.cache_config.get_resolved_kv_cache_layout = lambda: SimpleNamespace(
        is_layer_compact=True, is_block_compact=True, is_block_outermost=False
    )

    builder = AscendKVCacheConfigBuilder()
    inputs = _step5_layer_configs()
    groups = builder.get_kv_cache_groups(vllm_config, inputs)
    plan = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=3)

    assert [g.layer_names for g in groups] == [[L0, SUMMARY0], [L2, SUMMARY2], [L1], [RING]]
    packed_envelope = MAIN_PAGE + SUMMARY_PAGE
    assert [(t.layers, t.size, t.block_stride, t.layer_stride, t.offset) for t in plan.kv_cache_tensors] == [
        ([L0], 3 * packed_envelope, MAIN_PAGE, 3 * MAIN_PAGE, 0),
        ([SUMMARY0], 3 * packed_envelope, SUMMARY_PAGE, 3 * SUMMARY_PAGE, 3 * MAIN_PAGE),
        ([L2], 3 * packed_envelope, MAIN_PAGE, 3 * MAIN_PAGE, 0),
        ([SUMMARY2], 3 * packed_envelope, SUMMARY_PAGE, 3 * SUMMARY_PAGE, 3 * MAIN_PAGE),
        ([L1], 3 * packed_envelope, MAIN_PAGE, 3 * MAIN_PAGE, 0),
        ([RING], 3 * packed_envelope, RING_PAGE, 3 * RING_PAGE, 0),
    ]
