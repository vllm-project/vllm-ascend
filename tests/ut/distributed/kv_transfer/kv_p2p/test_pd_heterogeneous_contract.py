# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the model-neutral PD heterogeneous transfer layering.

Covers route/registry resolution, cache-layout plugin selection, worker layout
geometry, peer-plan negotiation and the DeepSeek V4 strategy's plan building.
All cases are CPU-only; no NPU kernel is executed.
"""

from __future__ import annotations

from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schema import (
    CacheLayoutProviderConflictError,
    generic_physical_encoding,
    resolve_cache_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas import CACHE_LAYOUT_PLUGINS
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16,
    DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
    LEGACY_DSA_INT8_BF16,
    DeepSeekV4LayoutPlugin,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.execution import TransferPlanExecutor
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.layout_compatibility import (
    LAYOUT_METADATA_VERSION,
    CacheLayoutRegistry,
    build_layout_kind,
    resolve_metadata_route,
    resolve_transfer_route,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.planning import TransferPlanner
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.strategies.deepseek_v4 import (
    DeepSeekV4TransferPlan,
    DeepSeekV4TransferStrategy,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import (
    KVCacheTensorLayout,
    LayoutOffer,
    PeerLayout,
    WorkerLayout,
)


def _vllm_config(model_type: str = "deepseek_v4_flash", **hf_fields) -> SimpleNamespace:
    hf_config = SimpleNamespace(model_type=model_type, **hf_fields)
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config, hf_text_config=None))


def _one_view_layout(kind: str, tensor: torch.Tensor, name: str = "layer.k_cache") -> WorkerLayout:
    view = KVCacheTensorLayout(
        name=name,
        region_index=0,
        offset=0,
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        group_ids=[0],
        tensor_index=0,
    )
    return WorkerLayout(LAYOUT_METADATA_VERSION, kind, [tensor.shape[1]], {name: [view]})


# --------------------------------------------------------------------------- #
# Route and registry resolution
# --------------------------------------------------------------------------- #


def test_transfer_route_matrix():
    registry = CacheLayoutRegistry()
    registry.register_converter_route(DEEPSEEK_V4_FLASH_INT8_BF16, DEEPSEEK_V4_FLASH_FP8_PACKED, "conv")
    registry.freeze()

    legacy = resolve_transfer_route(
        "",
        "",
        source_heterogeneous_enabled=False,
        target_heterogeneous_enabled=False,
        registry=registry,
    )
    assert legacy.mode == "homogeneous"
    assert legacy.reason == "legacy peer metadata"

    missing_metadata = resolve_transfer_route(
        "",
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=False,
        target_heterogeneous_enabled=True,
        registry=registry,
    )
    assert missing_metadata.mode == "unsupported"

    same = resolve_transfer_route(
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=True,
        target_heterogeneous_enabled=True,
        registry=registry,
    )
    assert same.mode == "homogeneous"

    disabled = resolve_transfer_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=False,
        target_heterogeneous_enabled=True,
        registry=registry,
    )
    assert disabled.mode == "unsupported"
    assert "disabled" in disabled.reason

    unregistered = resolve_transfer_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=True,
        target_heterogeneous_enabled=True,
        registry=CacheLayoutRegistry().freeze(),
    )
    assert unregistered.mode == "unsupported"
    assert "no registered" in unregistered.reason

    converted = resolve_transfer_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=True,
        target_heterogeneous_enabled=True,
        registry=registry,
    )
    assert converted.mode == "heterogeneous"
    assert converted.converter_key == "conv"


def test_legacy_layout_alias_requires_matching_target_family():
    registry = CacheLayoutRegistry()
    registry.register_converter_route(DEEPSEEK_V4_FLASH_INT8_BF16, DEEPSEEK_V4_FLASH_FP8_PACKED, "conv")
    registry.register_legacy_layout_alias(
        LEGACY_DSA_INT8_BF16,
        target_prefix="deepseek_v4_flash.dsa",
        physical_encoding="int8_bf16",
    )
    registry.freeze()

    resolved = registry.normalize_legacy_layout(LEGACY_DSA_INT8_BF16, DEEPSEEK_V4_FLASH_FP8_PACKED)
    assert resolved == DEEPSEEK_V4_FLASH_INT8_BF16
    # A legacy label must not be rewritten for another model family.
    assert registry.normalize_legacy_layout(LEGACY_DSA_INT8_BF16, "other_model.dsa.fp8_packed.v1") == LEGACY_DSA_INT8_BF16
    assert registry.normalize_legacy_layout(DEEPSEEK_V4_FLASH_INT8_BF16, "") == DEEPSEEK_V4_FLASH_INT8_BF16


def test_registry_rejects_duplicate_and_post_freeze_mutation():
    registry = CacheLayoutRegistry()
    registry.register_converter_route("a", "b", "conv")
    with pytest.raises(ValueError, match="Duplicate cache layout converter route"):
        registry.register_converter_route("a", "b", "conv")
    registry.register_legacy_layout_alias("legacy", target_prefix="a", physical_encoding="b")
    with pytest.raises(ValueError, match="Duplicate legacy cache layout alias"):
        registry.register_legacy_layout_alias("legacy", target_prefix="a", physical_encoding="b")

    registry.freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        registry.register_converter_route("b", "c", "conv")
    with pytest.raises(RuntimeError, match="frozen"):
        registry.register_legacy_layout_alias("legacy2", target_prefix="a", physical_encoding="b")


def test_metadata_route_requires_latest_metadata_version_for_conversion():
    registry = CacheLayoutRegistry()
    registry.register_converter_route(DEEPSEEK_V4_FLASH_INT8_BF16, DEEPSEEK_V4_FLASH_FP8_PACKED, "conv")
    registry.freeze()

    stale = resolve_metadata_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=True,
        target_heterogeneous_enabled=True,
        source_metadata_version=LAYOUT_METADATA_VERSION - 1,
        target_metadata_version=LAYOUT_METADATA_VERSION,
        registry=registry,
    )
    assert stale.mode == "unsupported"
    assert "metadata version" in stale.reason

    current = resolve_metadata_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        source_heterogeneous_enabled=True,
        target_heterogeneous_enabled=True,
        source_metadata_version=LAYOUT_METADATA_VERSION,
        target_metadata_version=LAYOUT_METADATA_VERSION,
        registry=registry,
    )
    assert current.mode == "heterogeneous"


# --------------------------------------------------------------------------- #
# Cache layout plugins
# --------------------------------------------------------------------------- #


def test_builtin_plugin_selection_uses_single_model_provider():
    config = _vllm_config()
    plugin = DeepSeekV4LayoutPlugin()
    assert plugin.matches(config)
    assert plugin.model_family(config) == "deepseek_v4_flash"
    assert plugin.cache_schema(config, "deepseek_v4_flash") == "dsa"

    alias_config = _vllm_config(model_type="deepseek_v41")
    assert DeepSeekV4LayoutPlugin().matches(alias_config)
    assert DeepSeekV4LayoutPlugin().model_family(alias_config) == "deepseek_v41"


def test_resolve_cache_layout_prefers_model_provider_and_reports_conflicts():
    layouts = [
        SimpleNamespace(name="a", dtype="torch.int8", shape=(1, 2), stride=(2, 1), group_ids=[0]),
        SimpleNamespace(name="b", dtype="torch.bfloat16", shape=(1, 2), stride=(2, 1), group_ids=[0, 1]),
    ]
    generic = [plugin for plugin in CACHE_LAYOUT_PLUGINS if plugin.is_fallback]
    descriptor = CACHE_LAYOUT_PLUGINS[0].describe(_vllm_config(), layouts)
    assert build_layout_kind(descriptor) == DEEPSEEK_V4_FLASH_INT8_BF16
    assert generic_physical_encoding(layouts) == "bf16_int8"

    groups = descriptor.groups
    assert [group.group_id for group in groups] == ["0", "1"]
    assert groups[0].compatibility_signature  # deterministic per-group signature

    class _Claim(DeepSeekV4LayoutPlugin):
        pass

    with pytest.raises(CacheLayoutProviderConflictError, match="Multiple cache layout providers match"):
        resolve_cache_layout(_vllm_config(), layouts, (DeepSeekV4LayoutPlugin(), _Claim(), generic[0]))

    class _Fallback(DeepSeekV4LayoutPlugin):
        is_fallback = True

    with pytest.raises(RuntimeError, match="exactly one fallback"):
        resolve_cache_layout(_vllm_config(model_type="unknown_model"), layouts, (_Fallback(), _Fallback()))


def test_describe_groups_only_keeps_the_group_members():
    plugin = DeepSeekV4LayoutPlugin()
    layouts = [
        SimpleNamespace(name="a", dtype="torch.bfloat16", shape=(1, 2), stride=(2, 1), group_ids=[0]),
        SimpleNamespace(name="b", dtype="torch.bfloat16", shape=(1, 2), stride=(2, 1), group_ids=[1]),
    ]
    groups = plugin.describe_groups(layouts, "deepseek_v4_flash", "dsa")
    by_id = {group.group_id: group for group in groups}
    assert set(by_id) == {"0", "1"}
    assert ("name", "a") in by_id["0"].compatibility_signature
    assert ("name", "b") not in by_id["0"].compatibility_signature


# --------------------------------------------------------------------------- #
# Worker layout geometry
# --------------------------------------------------------------------------- #


def test_worker_layout_describe_round_trips_per_component_regions():
    main = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    key = torch.empty(2, 4, 128, dtype=torch.int8)
    scale = torch.empty(2, 4, 1, dtype=torch.float16)
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(num_states=4))])
    names = ["main.k_cache", "indexer.k_cache"]
    groups = [0, 0]
    addresses = [[main.data_ptr()], [key.data_ptr(), scale.data_ptr()]]
    caches = {"main.k_cache": main, "indexer.k_cache": (key, scale)}

    layout = WorkerLayout.describe(_vllm_config(), cache_config, caches, names, groups, addresses)

    assert layout.kind == DEEPSEEK_V4_FLASH_INT8_BF16
    assert layout.group_sizes == [4]
    assert [view.region_index for view in layout.layers["indexer.k_cache"]] == [0, 1]
    assert [view.offset for view in layout.layers["indexer.k_cache"]] == [0, 0]

    metadata = SimpleNamespace(
        layer_names=names,
        group_indices=[0, 0],
        num_blocks=2,
        block_size_scales=[[1], [1, 1]],
        block_strides=[[main.stride(0) * main.element_size()], [key.stride(0), scale.stride(0) * scale.element_size()]],
    )
    layout.validate(metadata, [0, 1], addresses)

    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(layout), type=WorkerLayout)
    assert decoded == layout


def test_worker_layout_describe_and_validate_share_single_registered_page():
    buffer = torch.empty(2, 576, dtype=torch.uint8)
    key = buffer[:, :512].view(torch.int8)
    scale = buffer[:, 512:520].view(torch.float16)
    base = min(key.data_ptr(), scale.data_ptr())
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(num_states=4))])

    layout = WorkerLayout.describe(
        _vllm_config(),
        cache_config,
        {"indexer.k_cache": (key, scale)},
        ["indexer.k_cache"],
        [0],
        [[base]],
    )

    views = layout.layers["indexer.k_cache"]
    assert [view.region_index for view in views] == [0, 0]
    assert [view.offset for view in views] == [0, 512]

    metadata = SimpleNamespace(
        layer_names=["indexer.k_cache"],
        group_indices=[0],
        num_blocks=2,
        block_size_scales=[[1]],
        block_strides=[[buffer.stride(0)]],
    )
    layout.validate(metadata, [0], [[base]])


def test_worker_layout_validate_rejects_ownership_and_geometry_mismatch():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    layout = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    metadata = SimpleNamespace(
        layer_names=["layer.k_cache"],
        group_indices=[0],
        num_blocks=2,
        block_size_scales=[[1]],
        block_strides=[[tensor.stride(0)]],
    )
    with pytest.raises(ValueError, match="ownership"):
        layout.validate(metadata, [], [])

    metadata.block_strides = [[tensor.stride(0) + 1]]
    with pytest.raises(ValueError, match="Invalid page stride or extent"):
        layout.validate(metadata, [0], [[tensor.data_ptr()]])


# --------------------------------------------------------------------------- #
# Peer planning
# --------------------------------------------------------------------------- #


def _local_metadata(tensor: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        layer_names=["layer.k_cache"],
        group_indices=[0],
        num_blocks=2,
        block_size_scales=[[1]],
        block_strides=[[tensor.stride(0) * tensor.element_size()]],
        kv_caches_base_addr=[[tensor.data_ptr()]],
        layer_block_sizes=[tensor.shape[1]],
        layer_dcp_sizes=[1],
        block_lens=[[tensor.shape[1] * tensor.shape[2] * tensor.element_size()]],
    )


def _remote_groups(layout: WorkerLayout, stage_block_size: int = 4) -> SimpleNamespace:
    worker = SimpleNamespace(
        transfer_layout=msgspec.msgpack.encode(layout),
        layer_indices=[0],
        kv_caches_base_addr=[[0x1000]],
        te_rpc_port=1234,
        local_ip="127.0.0.1",
    )
    stage = SimpleNamespace(
        num_blocks=2,
        layer_names=["layer.k_cache"],
        group_indices=[0],
        layer_block_sizes=[stage_block_size],
        block_lens=[[4 * 128]],
        block_strides=[[512]],
        block_size_scales=[[1]],
        layer_dcp_sizes=[1],
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: worker})},
    )
    return SimpleNamespace(metadata_by_pp_rank={0: stage})


class _RecordingStrategy:
    converter_key = DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8

    def __init__(self) -> None:
        self.calls = 0
        self.plan = object()

    def build_plan(self, peer: PeerLayout, converter) -> object:
        self.calls += 1
        assert peer.pairs == {0: [(0, 0)]}
        return self.plan


def test_planner_returns_no_plan_for_identical_layouts():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    layout = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    planner = TransferPlanner()

    assert (
        planner.resolve_peer_plan(
            layout,
            LayoutOffer(LAYOUT_METADATA_VERSION, layout.kind),
            None,
            None,
            _local_metadata(tensor),
            _remote_groups(layout),
            {0: [(0, 0)]},
            {0: {(0, 0): [[0]]}},
        )
        is None
    )


def test_planner_rejects_direct_transfer_with_mismatched_page_geometry():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    target = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    source = msgspec.structs.replace(target, group_sizes=[8])
    planner = TransferPlanner()

    with pytest.raises(ValueError, match="Incompatible direct KV page geometry"):
        planner.resolve_peer_plan(
            target,
            LayoutOffer(LAYOUT_METADATA_VERSION, target.kind),
            None,
            None,
            _local_metadata(tensor),
            _remote_groups(source),
            {0: [(0, 0)]},
            {0: {(0, 0): [[0]]}},
        )


def test_planner_rebuilds_and_revalidates_heterogeneous_plan():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, tensor)
    source = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    remote = _remote_groups(source)
    strategy = _RecordingStrategy()
    planner = TransferPlanner()

    plan = planner.resolve_peer_plan(
        target,
        LayoutOffer(LAYOUT_METADATA_VERSION, target.kind),
        strategy,
        object(),
        _local_metadata(tensor),
        remote,
        {0: [(0, 0)]},
        {0: {(0, 0): [[0]]}},
    )
    assert plan is strategy.plan
    assert strategy.calls == 1

    # The planner keeps no snapshot cache: every request re-validates and rebuilds.
    rebuilt = planner.resolve_peer_plan(
        target,
        LayoutOffer(LAYOUT_METADATA_VERSION, target.kind),
        strategy,
        object(),
        _local_metadata(tensor),
        remote,
        {0: [(0, 0)]},
        {0: {(0, 0): [[0]]}},
    )
    assert rebuilt is strategy.plan
    assert strategy.calls == 2


def test_planner_rejects_missing_layout_mismatched_offer_and_missing_materializer():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, tensor)
    source = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    offer = LayoutOffer(LAYOUT_METADATA_VERSION, target.kind)

    remote = _remote_groups(source)
    remote.metadata_by_pp_rank[0].metadata_by_pcp_rank[0].metadata_by_tp_rank[0].transfer_layout = None
    with pytest.raises(ValueError, match="requires a versioned layout"):
        TransferPlanner().resolve_peer_plan(
            target, offer, _RecordingStrategy(), object(), _local_metadata(tensor), remote, {0: [(0, 0)]}, {}
        )

    with pytest.raises(ValueError, match="differs from the negotiated offer"):
        TransferPlanner().resolve_peer_plan(
            target,
            offer,
            _RecordingStrategy(),
            object(),
            _local_metadata(tensor),
            _remote_groups(source),
            {0: [(0, 0)]},
            {0: {(0, 0): [[0]]}},
            negotiated_offer=LayoutOffer(LAYOUT_METADATA_VERSION, "deepseek_v4_flash.dsa.bf16.v1"),
        )

    with pytest.raises(ValueError, match="No materializer"):
        TransferPlanner().resolve_peer_plan(
            target,
            offer,
            None,
            None,
            _local_metadata(tensor),
            _remote_groups(source),
            {0: [(0, 0)]},
            {0: {(0, 0): [[0]]}},
        )


def test_planner_rejects_inconsistent_routes_across_producer_workers():
    tensor = torch.empty(2, 4, 128, dtype=torch.int8)
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, tensor)
    source = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, tensor)
    remote = _remote_groups(source)
    stage = remote.metadata_by_pp_rank[0]
    stage.metadata_by_pcp_rank[0].metadata_by_tp_rank[1] = SimpleNamespace(
        transfer_layout=msgspec.msgpack.encode(msgspec.structs.replace(source, kind=target.kind)),
        layer_indices=[0],
        kv_caches_base_addr=[[0x2000]],
        te_rpc_port=1234,
        local_ip="127.0.0.1",
    )

    with pytest.raises(ValueError, match="inconsistent KV transfer routes"):
        TransferPlanner().resolve_peer_plan(
            target,
            LayoutOffer(LAYOUT_METADATA_VERSION, target.kind),
            _RecordingStrategy(),
            object(),
            _local_metadata(tensor),
            remote,
            {0: [(0, 0)]},
            {0: {(0, 0): [[0]]}},
        )


# --------------------------------------------------------------------------- #
# DeepSeek V4 strategy
# --------------------------------------------------------------------------- #


class _KernelOps:
    @staticmethod
    def indexer_compress_epilog_v2(**kwargs) -> None:
        return None

    @staticmethod
    def kv_compress_epilog(**kwargs) -> None:
        return None


def _peer_for_build_plan(source: WorkerLayout, target: WorkerLayout) -> PeerLayout:
    local = SimpleNamespace(
        layer_names=["layer.k_cache"],
        group_indices=[0],
        num_blocks=2,
        block_size_scales=[[1]],
        block_strides=[[512]],
        kv_caches_base_addr=[[0x3000]],
        layer_block_sizes=[16],
        layer_dcp_sizes=[1],
        block_lens=[[512]],
    )
    worker = SimpleNamespace(
        kv_caches_base_addr=[[0x4000]],
        te_rpc_port=9999,
        local_ip="10.0.0.1",
    )
    stage = SimpleNamespace(
        num_blocks=2,
        layer_names=["layer.k_cache"],
        group_indices=[0],
        layer_block_sizes=[16],
        layer_dcp_sizes=[1],
        block_size_scales=[[1]],
        block_strides=[[4096]],
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: worker})},
    )
    return PeerLayout(
        local=local,
        remote=SimpleNamespace(metadata_by_pp_rank={0: stage}),
        target=target,
        sources={(0, 0, 0): source},
        pairs={0: [(0, 0)]},
        candidates={0: {(0, 0): [[0]]}},
    )


def test_deepseek_strategy_builds_payload_for_bf16_direct_target(monkeypatch):
    monkeypatch.setattr(
        torch,
        "ops",
        SimpleNamespace(cann_ops_transformer=SimpleNamespace(kv_compress_epilog=_KernelOps.kv_compress_epilog)),
        raising=False,
    )
    source_tensor = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    target_tensor = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    source = WorkerLayout(
        LAYOUT_METADATA_VERSION,
        DEEPSEEK_V4_FLASH_INT8_BF16,
        [4],
        {
            "layer.k_cache": [
                KVCacheTensorLayout(
                    "layer.k_cache", 0, 0, [2, 4, 512], [2048, 512, 1], "torch.bfloat16", [0], 0
                )
            ]
        },
    )
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, target_tensor)

    plan = DeepSeekV4TransferStrategy().build_plan(_peer_for_build_plan(source, target), converter=object())

    payload = plan.payloads[(0, 0, 0)][(0, 0)]
    assert payload.base_addrs == [0x4000]
    assert payload.block_strides == [4096]
    assert payload.group_block_sizes == [4]
    assert payload.transfer_port == 9999
    assert payload.tensor_layouts[0].group_ids == [0]
    assert payload.tensor_layouts[0].region_index == 0
    assert payload.tensor_layouts[0].shape == [2, 4, 512]


def test_deepseek_strategy_builds_indexer_payload_with_packed_target(monkeypatch):
    monkeypatch.setattr(
        torch,
        "ops",
        SimpleNamespace(_C_ascend=SimpleNamespace(indexer_compress_epilog_v2=_KernelOps.indexer_compress_epilog_v2)),
        raising=False,
    )
    source = WorkerLayout(
        LAYOUT_METADATA_VERSION,
        DEEPSEEK_V4_FLASH_INT8_BF16,
        [4],
        {
            "indexer.k_cache": [
                KVCacheTensorLayout("indexer.k_cache", 0, 0, [2, 4, 128], [512, 128, 1], "torch.int8", [0], 0),
                KVCacheTensorLayout("indexer.k_cache", 1, 0, [2, 4, 1], [4, 1, 1], "torch.float16", [0], 1),
            ]
        },
    )
    target = WorkerLayout(
        LAYOUT_METADATA_VERSION,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        [4],
        {
            "indexer.k_cache": [
                KVCacheTensorLayout("indexer.k_cache", 0, 0, [2, 4, 128], [512, 128, 1], "torch.uint8", [0], 0),
                KVCacheTensorLayout("indexer.k_cache", 1, 0, [2, 4, 1], [4, 1, 1], "torch.float32", [0], 1),
                KVCacheTensorLayout("indexer.k_cache", 2, 0, [2, 4, 136], [544, 136, 1], "torch.uint8", [0], 2),
            ]
        },
    )
    peer = _peer_for_build_plan(source, target)
    peer.pairs[0] = [(0, 0)]
    stage = peer.remote.metadata_by_pp_rank[0]
    stage.layer_names = ["indexer.k_cache"]
    stage.metadata_by_pcp_rank[0].metadata_by_tp_rank[0].layer_indices = [0]
    local = peer.local
    local.layer_names = ["indexer.k_cache"]
    local.block_strides = [[544]]
    local.block_size_scales = [[1]]

    plan = DeepSeekV4TransferStrategy().build_plan(peer, converter=object())

    payload = plan.payloads[(0, 0, 0)][(0, 0)]
    assert [view.dtype for view in payload.tensor_layouts] == ["torch.int8", "torch.float16"]
    assert [view.tensor_index for view in payload.tensor_layouts] == [0, 1]


def test_deepseek_strategy_rejects_sharded_or_multicandidate_layers():
    source_tensor = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    target_tensor = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    source = _one_view_layout(DEEPSEEK_V4_FLASH_INT8_BF16, source_tensor)
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, target_tensor)
    peer = _peer_for_build_plan(source, target)

    peer.candidates[0][(0, 0)] = [[0], [1]]
    with pytest.raises(ValueError, match="complete unsharded page"):
        DeepSeekV4TransferStrategy().build_plan(peer, converter=object())

    peer.candidates[0][(0, 0)] = [[0]]
    peer.remote.metadata_by_pp_rank[0].layer_dcp_sizes = [2]
    with pytest.raises(ValueError, match="complete unsharded page"):
        DeepSeekV4TransferStrategy().build_plan(peer, converter=object())


# --------------------------------------------------------------------------- #
# Block mapping and execution boundary
# --------------------------------------------------------------------------- #


def _plan_for_mapping(local_block_size: int = 16, remote_block_size: int = 16):
    source = WorkerLayout(
        LAYOUT_METADATA_VERSION,
        DEEPSEEK_V4_FLASH_INT8_BF16,
        [4],
        {"layer.k_cache": [KVCacheTensorLayout("layer.k_cache", 0, 0, [2, 4, 128], [512, 128, 1], "torch.int8", [0], 0)]},
    )
    target = _one_view_layout(DEEPSEEK_V4_FLASH_FP8_PACKED, torch.empty(2, 4, 128, dtype=torch.int8))
    peer = _peer_for_build_plan(source, target)
    peer.local.layer_block_sizes = [local_block_size]
    peer.local.num_blocks = 64
    peer.remote.metadata_by_pp_rank[0].layer_block_sizes = [remote_block_size]
    peer.remote.metadata_by_pp_rank[0].num_blocks = 64
    return DeepSeekV4TransferPlan(peer, converter=object(), payloads={})


def _request(local_ids, remote_ids, full_ids, prompt_tokens: int):
    return SimpleNamespace(
        local_block_ids=[local_ids],
        remote_block_ids=[remote_ids],
        local_full_block_ids=[full_ids],
        remote_num_prompt_tokens=prompt_tokens,
    )


def test_map_blocks_aligns_head_of_prefix_when_block_sizes_differ():
    plan = _plan_for_mapping(local_block_size=16, remote_block_size=32)
    stage = plan.peer.remote.metadata_by_pp_rank[0]

    local, remote = plan.map_blocks(
        stage,
        (0, 0),
        _request([20, 21, 22, 23], [10, 11], [20, 21, 22, 23], prompt_tokens=64),
    )

    assert local == [20, 21, 22, 23]
    assert remote == [10, 11]


def test_map_blocks_returns_none_without_local_pages_and_rejects_bad_pages():
    plan = _plan_for_mapping()
    stage = plan.peer.remote.metadata_by_pp_rank[0]

    assert plan.map_blocks(stage, (0, 0), _request([], [10], [], prompt_tokens=16)) is None
    with pytest.raises(ValueError, match="Missing source pages"):
        plan.map_blocks(stage, (0, 0), _request([20], [], [20], prompt_tokens=16))
    with pytest.raises(ValueError, match="out of bounds"):
        plan.map_blocks(stage, (0, 0), _request([99], [10], [99], prompt_tokens=16))


def test_map_blocks_rejects_unaligned_prefix_boundary():
    plan = _plan_for_mapping(local_block_size=16, remote_block_size=20)
    stage = plan.peer.remote.metadata_by_pp_rank[0]

    with pytest.raises(ValueError, match="Unaligned DSA prefix"):
        plan.map_blocks(stage, (0, 0), _request([20, 21], [10], [20, 21], prompt_tokens=40))


def test_transfer_plan_executor_delegates_to_plan():
    class _Plan:
        def __init__(self) -> None:
            self.args = None

        def execute(self, *args) -> None:
            self.args = args

    plan = _Plan()
    entries = {}
    TransferPlanExecutor.execute(plan, 0, 1, 2, entries)

    assert plan.args == (0, 1, 2, entries)
