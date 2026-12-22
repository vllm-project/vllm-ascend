# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb import eplb_state as upstream_eplb_state
from vllm.distributed.eplb.policy import DefaultEplbPolicy
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.ascend_forward_context import current_loop_pass, loop_pass
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.eplb_communicator import (
    AscendHcclEplbCommunicator,
    AscendHixlEplbCommunicator,
    _HixlSession,
)
from vllm_ascend.distributed.eplb.eplb_state import (
    AscendEplbLayerState,
    AscendEplbState,
)
from vllm_ascend.distributed.eplb.placement import PlacementExporter
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy


def test_update_mapping_refreshes_ascend_routing_without_replacing_state():
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    model_config = MagicMock()
    model_config.compute_hash.return_value = "target"
    model_config.compile_factors.return_value = {"identity": "target"}
    model_state = object()
    state.model_states = {"target": model_state}
    key = hash_config_cached(model_config)
    state.model_states[key] = model_state
    mapping = torch.tensor([[1, 0]], dtype=torch.int32)
    events = []
    with (
        patch.object(
            upstream_eplb_state.EplbState, "update_mapping", side_effect=lambda *_: events.append("update")
        ) as update,
        patch.object(
            eplb_state, "refresh_model_routing_tables", side_effect=lambda *_: events.append("refresh")
        ) as refresh,
    ):
        state.update_mapping(model_config, mapping)
    update.assert_called_once_with(model_config, mapping)
    refresh.assert_called_once_with(model_state)
    assert events == ["update", "refresh"]
    assert state.model_states["target"] is model_state


def test_result_readiness_defers_incomplete_transfer(monkeypatch):
    group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_state.get_ep_group",
        lambda: SimpleNamespace(cpu_group=group),
    )
    works = []

    def all_reduce(flag, *, group, async_op):
        assert group.size() == 2
        assert async_op
        if flag.item():
            flag.fill_(2)
        work = SimpleNamespace(wait=MagicMock())
        works.append(work)
        return work

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state.async_worker = None
    model_state = SimpleNamespace(pending_result=None)

    assert not state._all_ranks_result_ready(model_state)
    model_state.pending_result = object()
    assert not state._all_ranks_result_ready(model_state)
    assert state._all_ranks_result_ready(model_state)
    assert len(works) == 2
    for work in works:
        work.wait.assert_called_once_with()
    assert not hasattr(model_state, "_eplb_ready_work")
    assert not hasattr(model_state, "_eplb_ready_flag")
    assert model_state._eplb_foreground_wait_ms >= 0
    assert model_state._eplb_migration_span_steps == 3
    assert model_state._eplb_migration_deferred_steps == 2


def test_configured_policy_keeps_upstream_registry_unchanged():
    policy = StairEplbPolicy(StairConfig())
    state = AscendEplbState.__new__(AscendEplbState)
    state._configured_policy = policy
    assert state.create_policy() is policy
    assert "stair" not in upstream_eplb_state.EPLB_POLICIES


def test_drain_async_accepts_last_changed_layer_before_model_end():
    consumed_event = MagicMock()
    model_state = SimpleNamespace(
        rebalanced=True,
        model=SimpleNamespace(num_moe_layers=3),
        pending_result=SimpleNamespace(
            layer_idx=0,
            is_last_result=True,
            consumed_event=consumed_event,
        ),
    )
    state = SimpleNamespace(
        is_async=True,
        model_states={"model": model_state},
    )

    AscendEplbState.drain_async(state)

    assert not model_state.rebalanced
    assert model_state.pending_result is None
    consumed_event.record.assert_called_once_with()


def test_drain_async_fails_when_worker_stops():
    state = SimpleNamespace(
        is_async=True,
        async_worker=SimpleNamespace(is_alive=lambda: False),
        model_states={"model": SimpleNamespace(rebalanced=True, pending_result=None)},
    )

    with pytest.raises(RuntimeError, match="background worker terminated"):
        AscendEplbState.drain_async(state)


def test_layer_state_builds_routing_table_and_preserves_captured_tensor(
    monkeypatch,
):
    old_routing_table = torch.full((2, 2), -1, dtype=torch.int32)
    new_routing_table = torch.tensor([[0, 3], [2, 1]], dtype=torch.int32)
    build_routing_table = MagicMock(side_effect=[old_routing_table, new_routing_table])
    monkeypatch.setattr(
        eplb_state,
        "get_ep_group",
        lambda: SimpleNamespace(rank_in_group=1, world_size=2),
    )
    monkeypatch.setattr(
        eplb_state,
        "build_expert_replica_routing_table",
        build_routing_table,
    )
    layer_state = AscendEplbLayerState()

    layer_state.set_layer_state(
        0,
        torch.zeros((1, 4), dtype=torch.int32),
        torch.tensor([[[0, 2], [1, 3]]], dtype=torch.int32),
        torch.tensor([[2, 2]], dtype=torch.int32),
    )
    captured_routing_table = layer_state.expert_replica_routing_table
    layer_state.refresh_expert_replica_routing_table()

    assert captured_routing_table is old_routing_table
    assert layer_state.expert_replica_routing_table is captured_routing_table
    torch.testing.assert_close(captured_routing_table, new_routing_table)


def test_a5_common_table_refreshes_in_place_and_invalidates_only_changed_layout(monkeypatch):
    monkeypatch.setattr(eplb_state, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=1, world_size=2))
    layer_state = AscendEplbLayerState()
    layer_state.set_layer_state(
        0, torch.zeros((1, 4), dtype=torch.int32), torch.tensor([[[0, 2], [1, 3]]]), torch.tensor([[2, 2]])
    )
    common = layer_state.allgather_expert_replica_routing_table
    ranked = layer_state.expert_replica_routing_table
    assert common is not None and ranked is not None
    assert common[0].tolist() == [0, 3] and ranked[0].tolist() == [2, 1]
    physical = torch.tensor([[0, 1, 0, 1]])
    model_state = SimpleNamespace(
        model=SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=layer_state)]),
        physical_to_logical_map=physical,
        _allgather_physical_map=physical.clone(),
        expert_load_pass=torch.ones(1, 4),
        expert_load_window=torch.ones(2, 1, 4),
        _load_mapping_generation=0,
    )
    eplb_state.refresh_model_routing_tables(model_state)
    assert model_state.expert_load_window.sum() == 8
    physical.copy_(torch.tensor([[1, 0, 0, 1]]))
    layer_state.logical_to_physical_map.copy_(torch.tensor([[1, 2], [0, 3]]))
    eplb_state.refresh_model_routing_tables(model_state)
    assert layer_state.allgather_expert_replica_routing_table is common
    assert common[0].tolist() == [1, 3]
    assert model_state.expert_load_pass.sum() == model_state.expert_load_window.sum() == 0
    assert model_state._load_mapping_generation == 1


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_add_model_snapshots_the_placement_on_every_profile(monkeypatch, device):
    """Every profile needs the snapshot, not only the AllGather one.

    `refresh_model_routing_tables` compares against it to notice a committed
    rearrangement, and the first refresh already runs after the first commit, so
    seeding it there instead would leave that commit's stale load in place.
    """
    monkeypatch.setattr(eplb_state, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(upstream_eplb_state.EplbState, "add_model", lambda *_, **__: None)
    model_config = MagicMock()
    model_config.compute_hash.return_value = "target"
    model_config.compile_factors.return_value = {"identity": "target"}
    physical = torch.tensor([[0, 1, 0, 1]])

    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._configured_policy = None
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(policy="default"))
    state.model_states = {"target": SimpleNamespace(physical_to_logical_map=physical)}
    key = hash_config_cached(model_config)
    state.model_states[key] = state.model_states["target"]
    monkeypatch.setattr(AscendEplbState, "uses_custom_load_stats", property(lambda _: False))

    state.add_model(object(), model_config)

    snapshot = state.model_states["target"]._allgather_physical_map
    torch.testing.assert_close(snapshot, physical)
    assert snapshot is not physical


def test_first_commit_discards_load_history_on_a_non_allgather_profile():
    """The first commit must clear the history too, with no earlier refresh.

    On a profile that does not use AllGather the tables are refreshed for the
    first time only after a rearrangement has already been committed, so the
    snapshot has to predate it.
    """
    physical = torch.tensor([[1, 0, 0, 1]])
    model_state = SimpleNamespace(
        model=SimpleNamespace(moe_layers=[]),
        physical_to_logical_map=physical,
        # What add_model left behind: the placement before the commit.
        _allgather_physical_map=torch.tensor([[0, 1, 0, 1]]),
        expert_load_pass=torch.ones(1, 4),
        expert_load_window=torch.ones(2, 1, 4),
        _load_mapping_generation=0,
    )

    eplb_state.refresh_model_routing_tables(model_state)

    assert model_state.expert_load_pass.sum() == model_state.expert_load_window.sum() == 0
    assert model_state._load_mapping_generation == 1

    # An unchanged placement must not throw the window away again.
    model_state.expert_load_window.fill_(1)
    eplb_state.refresh_model_routing_tables(model_state)
    assert model_state.expert_load_window.sum() == 8
    assert model_state._load_mapping_generation == 1


@pytest.mark.parametrize("old_width,new_width", [(4, 6), (6, 4)])
def test_allgather_history_snapshot_tracks_elastic_active_width(old_width, new_width):
    model_state = SimpleNamespace(
        model=SimpleNamespace(moe_layers=[]),
        physical_to_logical_map=torch.zeros(1, new_width, dtype=torch.long),
        _allgather_physical_map=torch.zeros(1, old_width, dtype=torch.long),
        expert_load_pass=torch.ones(1, new_width),
        expert_load_window=torch.ones(2, 1, new_width),
        _load_mapping_generation=0,
    )
    eplb_state.refresh_model_routing_tables(model_state)
    torch.testing.assert_close(model_state._allgather_physical_map, model_state.physical_to_logical_map)
    assert not model_state.expert_load_pass.any() and not model_state.expert_load_window.any()
    assert model_state._load_mapping_generation == 1
    eplb_state.refresh_model_routing_tables(model_state)
    assert model_state._load_mapping_generation == 1


def test_async_allgather_refresh_invalidates_history_without_comparing_device_maps(monkeypatch):
    physical = torch.tensor([[1, 0], [0, 1]])
    snapshot = torch.tensor([[0, 1], [0, 1]])
    layer_states = [AscendEplbLayerState(), AscendEplbLayerState()]
    refreshes = [MagicMock(), MagicMock()]
    for layer_state, refresh in zip(layer_states, refreshes):
        monkeypatch.setattr(layer_state, "refresh_expert_replica_routing_table", refresh)
    model_state = SimpleNamespace(
        model=SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=layer) for layer in layer_states]),
        physical_to_logical_map=physical,
        _allgather_physical_map=snapshot,
        expert_load_pass=torch.ones(2, 2),
        expert_load_window=torch.ones(2, 2, 2),
        _load_mapping_generation=0,
    )
    with patch.object(torch, "equal", side_effect=AssertionError("device map comparison synchronizes")):
        eplb_state.refresh_model_routing_tables(model_state, layer_idx=0)

    refreshes[0].assert_called_once_with()
    refreshes[1].assert_not_called()
    assert model_state._allgather_physical_map is snapshot
    torch.testing.assert_close(snapshot, physical)
    assert not model_state.expert_load_pass.any()
    assert not model_state.expert_load_window.any()
    assert model_state._load_mapping_generation == 1


def test_sync_rearrange_refreshes_all_model_routing_tables(monkeypatch):
    sentinel = object()
    model_states = {"model": object()}

    def upstream_rearrange(self, is_profile=False, rank_mapping=None):
        assert not is_profile
        assert rank_mapping == {0: 0}
        return sentinel

    refresh = MagicMock()
    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "rearrange",
        upstream_rearrange,
    )
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", refresh)
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state.is_async = False
    state.model_states = model_states

    result = state.rearrange(rank_mapping={0: 0})

    assert result is sentinel
    refresh.assert_called_once_with(model_states["model"])


@pytest.fixture
def sync_eplb_state(monkeypatch):
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    coordinator = SimpleNamespace(device_group=group, cpu_group=group)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: coordinator)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: coordinator)
    monkeypatch.setattr(upstream_eplb_state, "get_ep_group", lambda: coordinator)
    monkeypatch.setattr(eplb_state, "all_reduce", MagicMock())
    monkeypatch.setattr(eplb_state, "_pin_host_map", lambda tensor: tensor.clone())
    monkeypatch.setattr(torch.distributed, "all_reduce", MagicMock())

    def exchange(output, input, **kwargs):
        assert input.view(torch.int32).tolist() == [0, 0]
        output.view(torch.int32).fill_(2)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    state = AscendEplbState.__new__(AscendEplbState)
    state._suspended = False
    state._hixl_session = None
    state._close_error = None
    state.async_worker = None
    state.is_async = False
    state._has_fresh_recorded_load = True
    state.parallel_config = SimpleNamespace(
        enable_elastic_ep=False,
        eplb_config=SimpleNamespace(rebalance=True),
    )
    state.expert_load_window_size = 2
    state.step_has_prefill = False
    state.expert_load_window_has_prefill = torch.zeros(state.expert_load_window_size, dtype=torch.bool)
    state._rank_node_ids = np.array([0, 1])
    return state


def _sync_model_state(name, mapping, weights, replica_padding=1):
    group = eplb_state.get_eplb_group().device_group
    num_layers, num_experts = mapping.shape
    buffer = [torch.empty_like(weights[0][0])]
    communicator = AscendHcclEplbCommunicator(group, group, buffer, weights)
    communicator.set_stream(object())
    logical_map, counts = upstream_eplb_state.compute_logical_maps(mapping, num_experts)
    return SimpleNamespace(
        model=SimpleNamespace(
            num_logical_experts=num_experts,
            num_physical_experts=num_experts,
            num_moe_layers=num_layers,
            num_expert_groups=1,
            expert_weights=weights,
            moe_layers=[SimpleNamespace(eplb_state=None) for _ in weights],
        ),
        model_name=name,
        communicator=communicator,
        expert_buffer=buffer,
        physical_to_logical_map=mapping,
        logical_to_physical_map=torch.nn.functional.pad(logical_map, (0, replica_padding), value=-1),
        logical_replica_count=counts,
        expert_load_window=torch.ones(2, num_layers, num_experts, dtype=mapping.dtype),
        expert_load_pass=torch.zeros_like(mapping),
        _allgather_physical_map=mapping.clone(),
        _xlite_eplb_refresh=MagicMock(),
    )


@pytest.fixture
def sync_eplb(sync_eplb_state):
    mapping = torch.tensor([[0, 1, 2, 3], [1, 0, 2, 3]])
    weights = [[torch.tensor([[0], [1]], dtype=torch.int32)], [torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)]]
    model_state = _sync_model_state("model", mapping, weights)
    model_state.expert_load_window[:] = torch.tensor([[10, 1, 9, 8], [10, 9, 1, 8]])
    sync_eplb_state.model_states = {"model": model_state}
    return sync_eplb_state, model_state


@pytest.fixture
def sync_commits(monkeypatch):
    messages = []

    def capture(message, *args, **kwargs):
        if args and args[0] == eplb_state.SYNC_EPLB_CYCLE_COMMITTED_LOG:
            messages.append(message % args)

    monkeypatch.setattr(eplb_state.logger, "info", capture)
    return messages


def test_sync_stair_commits_only_changed_layer_with_explicit_sources(sync_eplb, sync_commits, monkeypatch):
    state, model_state = sync_eplb
    state.policy = StairEplbPolicy(StairConfig())
    state._initialize_load_stats_state(model_state)
    state._physical_load_sample_slots[0] = 1
    included = torch.tensor([0])
    state._resolve_included_load_steps = lambda: included
    state._exporter = object()
    state._maybe_evaluate_and_export_placement = MagicMock()
    model_state._placement_export_map = model_state.physical_to_logical_map.clone()
    model_state._on_placement_layer_committed = MagicMock()
    target = torch.tensor([[0, 1, 2, 3], [1, 2, 0, 3]])
    target.source_rank_ids = np.array([[[0, 0], [1, 1]], [[0, 1], [0, 1]]])
    target.source_slot_ids = np.array([[[0, 1], [0, 1]], [[0, 0], [1, 1]]])
    target.predicted_mean_ratios = np.array([1.9, 1.1])
    target.predicted_imbalance_summary = (1.7, 1.9, 1.1, 1.2)
    state.policy.rebalance_experts = MagicMock(return_value=target)
    stage = MagicMock(wraps=eplb_state.stage_explicit_layer_transfer)
    monkeypatch.setattr(eplb_state, "stage_explicit_layer_transfer", stage)
    commit = MagicMock(wraps=upstream_eplb_state.move_from_buffer)
    monkeypatch.setattr(upstream_eplb_state, "move_from_buffer", commit)

    assert state.rearrange() is None

    stats = state.policy.rebalance_experts.call_args.args[0]
    assert stats.values.tolist() == [[[10, 1, 9, 8], [9, 10, 1, 8]]]
    assert stats.sample_counts.tolist() == [1]
    state._maybe_evaluate_and_export_placement.assert_called_once_with(included_steps=included)
    assert stage.call_count == 1 and stage.call_args.kwargs["layer_idx"] == 1
    commit.assert_called_once()
    assert model_state.communicator._stream is None
    assert model_state.model.expert_weights[1][0].tolist() == [[1, 1], [2, 2]]
    assert torch.equal(model_state.physical_to_logical_map, target)
    assert model_state.logical_to_physical_map[1].tolist() == [[2, -1], [0, -1], [1, -1], [3, -1]]
    assert torch.equal(model_state._placement_export_map, target)
    model_state._on_placement_layer_committed.assert_called_once_with()
    model_state._xlite_eplb_refresh.assert_called_once_with(1)
    np.testing.assert_equal(model_state._last_committed_mean_ratios, [np.nan, 1.1])
    assert not state._has_fresh_recorded_load
    (message,) = sync_commits
    assert "changed_layers=1" in message
    assert "mean=1.7000->1.1000 p95=1.9000->1.2000" in message
    assert "rank_transfers=2" in message
    assert "cross_node_transfers=2" in message
    assert "max_step_ms=" in message and "span_steps=1" in message


def test_sync_hccl_default_policy_preserves_load_on_unchanged_cycle(sync_eplb):
    state, model_state = sync_eplb
    state.policy = DefaultEplbPolicy()
    state._allreduce_list = lambda loads: [load * 2 for load in loads]
    assert state.rearrange() is None
    assert model_state.last_expert_load.tolist() == [[40, 4, 36, 32], [36, 40, 4, 32]]
    assert model_state.physical_to_logical_map.tolist() == [[0, 1, 2, 3], [1, 2, 0, 3]]
    assert model_state.model.expert_weights[1][0].tolist() == [[1, 1], [2, 2]]
    assert not model_state.expert_load_window.any()
    model_state._xlite_eplb_refresh.assert_called_once_with(1)

    model_state.expert_load_window[:] = torch.tensor([10, 1, 9, 8])
    state._has_fresh_recorded_load = True
    state.policy.rebalance_experts = MagicMock(return_value=model_state.physical_to_logical_map.clone())
    snapshot = model_state.expert_load_window.clone()
    assert state.rearrange() is None
    assert torch.equal(model_state.expert_load_window, snapshot)
    model_state._xlite_eplb_refresh.assert_called_once_with(1)
    assert not state._has_fresh_recorded_load


@pytest.mark.parametrize("modern_sig", [False, True])
def test_sync_rearrange_supports_both_policy_signatures_multi_model_and_uneven_nodes(sync_eplb_state, modern_sig):
    state = sync_eplb_state
    state._rank_node_ids = np.array([0, 0, 1])
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 3)
    coordinator = eplb_state.get_eplb_group()
    coordinator.device_group = coordinator.cpu_group = group
    mapping_main = torch.arange(3).unsqueeze(0).repeat(2, 1)
    weights_main = [[torch.tensor([[0, 0]], dtype=torch.int32)] for _ in range(2)]
    model_state = _sync_model_state("main", mapping_main, weights_main, replica_padding=0)
    state.model_states = {"main": model_state}
    original = mapping_main.clone()
    mapping = torch.arange(6).unsqueeze(0)
    target = torch.tensor([[2, 1, 0, 3, 4, 5]])
    weights = [[torch.tensor([[0, 0], [1, 1]], dtype=torch.int32)]]
    draft = _sync_model_state("draft", mapping, weights, replica_padding=0)
    state.model_states["draft"] = draft
    reductions = []

    def allreduce(loads):
        reductions.append([tuple(load.shape) for load in loads])
        return loads

    def plan(num_nodes, old):
        assert num_nodes == 1
        return target.clone() if old.shape[-1] == 6 else old.clone()

    class ModernPolicy:
        def rebalance_experts(self, stats, old_global_expert_indices):
            return plan(stats.num_nodes, old_global_expert_indices)

    class LegacyPolicy:
        def rebalance_experts(self, weight, num_replicas, num_groups, num_nodes, num_gpus, old_global_expert_indices):
            return plan(num_nodes, old_global_expert_indices)

    state._allreduce_list = allreduce
    state.policy = ModernPolicy() if modern_sig else LegacyPolicy()
    assert state.rearrange() is None
    assert reductions == [[(2, 3)], [(1, 6)]]
    assert torch.equal(model_state.physical_to_logical_map, original)
    model_state._xlite_eplb_refresh.assert_not_called()
    assert torch.equal(draft.physical_to_logical_map, target)
    draft._xlite_eplb_refresh.assert_called_once_with(0)


def test_sync_rearrange_handles_empty_stats_and_validation_guards(sync_eplb):
    state, model_state = sync_eplb
    state.policy = StairEplbPolicy(StairConfig())
    state.policy.rebalance_experts = MagicMock()
    state.collect_global_load_stats = lambda: None
    assert state.uses_custom_load_stats
    assert state.rearrange() is None
    state.policy.rebalance_experts.assert_not_called()

    state.policy = DefaultEplbPolicy()
    state._allreduce_list = lambda loads: loads
    p2l = model_state.physical_to_logical_map
    for plan, error, match in (
        (torch.empty_like(p2l, device="meta"), RuntimeError, "non-CPU expert mapping"),
        (p2l[:1], ValueError, "mapping shape"),
    ):
        state._has_fresh_recorded_load = True
        state.policy.rebalance_experts = MagicMock(return_value=plan)
        with pytest.raises(error, match=match):
            state.rearrange()
        state.policy.rebalance_experts.assert_called_once()

    phys, log, cnt = eplb_state.prepare_commit_maps(model_state, torch.tensor([[0, 1, 2, 3], [1, 2, 0, 3]]))
    orig_p2l = model_state.physical_to_logical_map.clone()
    orig_l2p = model_state.logical_to_physical_map.clone()
    orig_cnt = model_state.logical_replica_count.clone()
    for phys_layer, log_layer, cnt_layer in (
        (phys[1, :-1], log[1], cnt[1]),
        (phys[1], log[1, :, :-1], cnt[1]),
        (phys[1], log[1], cnt[1, :-1]),
    ):
        with pytest.raises(ValueError):
            eplb_state.commit_ascend_maps_for_layer(model_state, phys_layer, log_layer, cnt_layer, 1)
        assert torch.equal(model_state.physical_to_logical_map, orig_p2l)
        assert torch.equal(model_state.logical_to_physical_map, orig_l2p)
        assert torch.equal(model_state.logical_replica_count, orig_cnt)


def _paced_model(name):
    mapping = torch.tensor([[1, 0, 2, 3]] * 3)
    weights = [[torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)] for _ in range(3)]
    model_state = _sync_model_state(name, mapping, weights)
    model_state._placement_export_map = mapping.clone()
    model_state._on_placement_layer_committed = MagicMock()
    return model_state


@pytest.fixture
def paced_sync(sync_eplb_state):
    state = sync_eplb_state
    state.model_states = {"target": _paced_model("target")}
    state.expert_rearrangement_step_interval = 8
    state.expert_rearrangement_step = 7
    state.expert_load_window_step = 0
    state.should_record_tensor = torch.tensor(True)
    state._should_record_value = True
    state.policy = DefaultEplbPolicy()
    state.policy.rebalance_experts = MagicMock(return_value=torch.tensor([[1, 2, 0, 3]] * 3))
    state._allreduce_list = lambda loads: loads
    return state


def test_sync_step_commits_one_layer_at_a_time_and_logs_transfer_time(paced_sync, sync_commits, monkeypatch):
    state = paced_sync
    target = state.model_states["target"]
    original = target.physical_to_logical_map.clone()
    plan = torch.tensor([[1, 2, 0, 3], [0, 0, 2, 3], [0, 1, 2, 3]])
    orig_l2p = target.logical_to_physical_map.new_tensor([[[1, -1], [0, -1], [2, -1], [3, -1]]] * 3)
    plan_l2p = target.logical_to_physical_map.new_tensor(
        [
            [[2, -1], [0, -1], [1, -1], [3, -1]],
            [[0, 1], [-1, -1], [2, -1], [3, -1]],
            [[0, -1], [1, -1], [2, -1], [3, -1]],
        ]
    )
    orig_rep = target.logical_replica_count.new_tensor([[1, 1, 1, 1]] * 3)
    plan_rep = target.logical_replica_count.new_tensor([[1, 1, 1, 1], [2, 0, 1, 1], [1, 1, 1, 1]])
    state.policy.rebalance_experts.return_value = plan
    clock = MagicMock(side_effect=[1.0, 1.002, 4.0, 4.005, 9.0, 9.001])
    monkeypatch.setattr(eplb_state, "time", SimpleNamespace(perf_counter=clock))

    for count in range(4):
        target.communicator.set_stream(object())
        state.step()
        expected_p2l = torch.cat((plan[:count], original[count:]))
        expected_l2p = torch.cat((plan_l2p[:count], orig_l2p[count:]))
        expected_rep = torch.cat((plan_rep[:count], orig_rep[count:]))
        assert torch.equal(target.physical_to_logical_map, expected_p2l)
        assert torch.equal(target.logical_to_physical_map, expected_l2p)
        assert torch.equal(target.logical_replica_count, expected_rep)
        assert torch.equal(target._placement_export_map, expected_p2l)
        assert [layer[0][:, 0].tolist() for layer in target.model.expert_weights] == expected_p2l[:, :2].tolist()
        assert target._xlite_eplb_refresh.call_args_list == [call(idx) for idx in range(count)]
        assert target._on_placement_layer_committed.call_count == count
        assert (target.communicator._stream is None) == (count > 0)
        assert state._has_pending_sync_cycles() == (count < 3)
        if count < 3:
            assert not sync_commits

    (message,) = sync_commits
    assert "model=target changed_layers=3" in message
    assert "elapsed_ms=8.000 max_step_ms=5.000 span_steps=3" in message
    state.policy.rebalance_experts.assert_called_once()


def test_sync_step_advances_dummy_but_skips_profile_suspended_and_static(paced_sync):
    state = paced_sync
    target = state.model_states["target"]
    state.step()
    with patch.object(upstream_eplb_state.EplbState, "rearrange") as upstream:
        state._has_fresh_recorded_load = True
        state.step(is_profile=True)
        assert state._has_fresh_recorded_load is True
        upstream.assert_called_once_with(is_profile=True, rank_mapping=None)
    state._suspended = True
    state.step()
    state._suspended = False
    state.static_mode = True
    state.step()
    state.static_mode = False
    target._xlite_eplb_refresh.assert_not_called()

    state.step(is_dummy=True)
    target._xlite_eplb_refresh.assert_called_once_with(0)
    assert target.physical_to_logical_map[:, 1].tolist() == [2, 0, 0]


@pytest.mark.parametrize("log_stats", [False, True])
@pytest.mark.parametrize("interval", [2, 4])
def test_sync_step_restarts_interval_after_last_commit(paced_sync, log_stats, interval, monkeypatch):
    state = paced_sync
    target = state.model_states["target"]
    state.expert_rearrangement_step_interval = interval
    state.expert_rearrangement_step = interval - 1
    state.parallel_config.eplb_config = SimpleNamespace(rebalance=True, log_balancedness_interval=4)
    monkeypatch.setattr(torch, "Event", MagicMock(return_value=MagicMock(query=lambda: False)))
    state._pending_balancedness = deque()
    state._sync_load_pass = MagicMock(return_value=[target.expert_load_pass])
    for count, in_log_window in enumerate((True, False, True)):
        state.step(log_stats=log_stats)
        assert state.expert_rearrangement_step == count
        assert state._has_pending_sync_cycles()
        assert not state._should_record_current_step(log_stats=False)
        assert state._should_record_current_step(log_stats=True) == in_log_window
        assert state._should_record_value == state.should_record_tensor.item() == (log_stats and in_log_window)
        assert target._on_placement_layer_committed.call_count == count
        state._has_fresh_recorded_load = True

    state.step(log_stats=log_stats)
    assert state._sync_load_pass.call_count == (1 if log_stats else 0)
    assert state.expert_rearrangement_step == 0
    assert state._should_record_current_step(log_stats=False) == (interval == 2)
    assert state._should_record_value == state.should_record_tensor.item() == (interval == 2 or log_stats)
    assert not state._has_fresh_recorded_load
    assert not state._has_pending_sync_cycles()
    assert target._on_placement_layer_committed.call_count == 3

    state.policy.rebalance_experts.return_value = torch.tensor([[2, 1, 0, 3]] * 3)
    for step in range(1, interval):
        state.step()
        assert state.expert_rearrangement_step == step
        state.policy.rebalance_experts.assert_called_once()
    state._has_fresh_recorded_load = True
    state.step()
    assert state.policy.rebalance_experts.call_count == 2
    assert state.expert_rearrangement_step == 0
    assert not state.should_record_tensor.item()
    assert state._has_pending_sync_cycles()
    assert target.physical_to_logical_map[:, 0].tolist() == [1, 1, 1]


def test_sync_step_paces_multiple_models_one_layer_at_a_time(paced_sync, sync_commits):
    state = paced_sync
    state.model_states["draft"] = _paced_model("draft")
    progress = [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)]
    for step, expected in enumerate([(0, 0), *progress]):
        state.step()
        assert state.expert_rearrangement_step == (0 if step == len(progress) else step)
        committed = tuple(model._on_placement_layer_committed.call_count for model in state.model_states.values())
        assert committed == expected
        assert len(sync_commits) == expected.count(3)
    assert not state._has_pending_sync_cycles()
    for message, name in zip(sync_commits, ("target", "draft")):
        assert f"model={name} changed_layers=3" in message
        assert "span_steps=3" in message


def test_sync_step_validates_all_models_before_publishing_any_layers(paced_sync):
    state = paced_sync
    target = state.model_states["target"]
    draft = _paced_model("draft")
    draft.logical_to_physical_map = draft.logical_to_physical_map[..., :0]
    state.model_states["draft"] = draft
    with pytest.raises(ValueError, match="more replicas than the configured capacity"):
        state.step()
    assert state.policy.rebalance_experts.call_count == 2
    assert not state._has_pending_sync_cycles()
    assert target.physical_to_logical_map[:, 1].tolist() == [0, 0, 0]
    target._on_placement_layer_committed.assert_not_called()


@pytest.fixture
def full_window_sync(paced_sync):
    state = paced_sync
    state.expert_rearrangement_step_interval = state.expert_load_window_size
    state.expert_rearrangement_step = state.expert_rearrangement_step_interval - 1
    return state


@pytest.mark.parametrize("entry", ["close", "update_mapping", "reconfigure_physical_expert_slots", "rearrange"])
def test_sync_cycle_cleared_on_close_or_mapping_change(full_window_sync, monkeypatch, entry):
    state = full_window_sync
    state.step()
    state.step()
    assert state._has_pending_sync_cycles()
    assert not state.should_record_tensor.item()
    if entry == "close":
        state.close()
    else:
        monkeypatch.setattr(eplb_state, "hash_config_cached", lambda config: "target")

        def check_cleared(*args, **kwargs):
            assert not state._has_pending_sync_cycles()

        with patch.object(upstream_eplb_state.EplbState, entry, side_effect=check_cleared) as upstream:
            if entry == "update_mapping":
                state.update_mapping(object(), torch.tensor([[0, 1, 2, 3]] * 3))
            elif entry == "reconfigure_physical_expert_slots":
                state.reconfigure_physical_expert_slots(object(), 2)
            else:
                state.rearrange(rank_mapping={0: 0, 1: 1})
            upstream.assert_called_once()
        if entry != "rearrange":
            assert state._should_record_value and state.should_record_tensor.item()
    assert not state._has_pending_sync_cycles()
    assert state.model_states["target"].physical_to_logical_map[:, 1].tolist() == [2, 0, 0]


@pytest.mark.parametrize("failure", ["transfer", "buffer_commit", "commit", "routing_refresh"])
def test_sync_step_failure_keeps_committed_prefix_and_discards_all_pending_work(
    full_window_sync, sync_commits, failure
):
    state = full_window_sync
    target = state.model_states["target"]
    state.model_states["draft"] = _paced_model("draft")
    state.step()
    state.step()
    assert target.physical_to_logical_map[:, 1].tolist() == [2, 0, 0]
    maps = (target.physical_to_logical_map, target.logical_to_physical_map, target.logical_replica_count)
    snapshots = [mapping.clone() for mapping in maps]
    if failure == "transfer":
        owner, method = torch.distributed, "all_to_all_single"
    elif failure == "buffer_commit":
        owner, method = upstream_eplb_state, "move_from_buffer"
    elif failure == "routing_refresh":
        owner, method = eplb_state, "refresh_model_routing_tables"
    else:
        owner, method = eplb_state, "commit_ascend_maps_for_layer"
    weight_snapshots = [layer[0].clone() for layer in target.model.expert_weights]
    with patch.object(owner, method, side_effect=RuntimeError(failure)), pytest.raises(RuntimeError, match=failure):
        state.step()
    assert not state._has_pending_sync_cycles()
    if failure == "transfer":
        assert state._should_record_value and state.should_record_tensor.item()
        assert not state._has_fresh_recorded_load
        state.step()
        assert not state._has_pending_sync_cycles()
    else:
        with pytest.raises(RuntimeError, match="worker must restart"):
            state.step()
        with pytest.raises(RuntimeError, match="worker must restart"):
            state.rearrange()
        state.close()
    if failure == "routing_refresh":
        for mapping, snapshot in zip(maps, snapshots):
            assert torch.equal(mapping[0], snapshot[0])
            assert torch.equal(mapping[2], snapshot[2])
        assert torch.equal(target.physical_to_logical_map[1], state.policy.rebalance_experts.return_value[1])
    else:
        for mapping, snapshot in zip(maps, snapshots):
            assert torch.equal(mapping, snapshot)
    assert torch.equal(target._placement_export_map, snapshots[0])
    target._xlite_eplb_refresh.assert_called_once_with(0)
    target._on_placement_layer_committed.assert_called_once_with()
    if failure in ("transfer", "buffer_commit"):
        for i, snapshot in enumerate(weight_snapshots):
            assert torch.equal(target.model.expert_weights[i][0], snapshot)
    state.model_states["draft"]._on_placement_layer_committed.assert_not_called()
    assert not sync_commits


def test_direct_sync_rearrange_finishes_all_remaining_layers(full_window_sync, sync_commits):
    state = full_window_sync
    target = state.model_states["target"]
    state.step()
    state.step()
    assert state._has_pending_sync_cycles()
    assert not state._has_fresh_recorded_load
    assert state.expert_rearrangement_step == 1
    assert not state.should_record_tensor.item()
    with patch.object(state, "_has_global_fresh_recorded_load") as fresh_gate:
        assert state.rearrange() is None
    fresh_gate.assert_not_called()
    assert state.expert_rearrangement_step == 0
    assert not state._has_fresh_recorded_load
    assert state._should_record_value and state.should_record_tensor.item()
    assert torch.equal(target.physical_to_logical_map, state.policy.rebalance_experts.return_value)
    assert target._xlite_eplb_refresh.call_args_list == [call(0), call(1), call(2)]
    assert not state._has_pending_sync_cycles()
    state.policy.rebalance_experts.assert_called_once()
    (message,) = sync_commits
    assert "span_steps=2" in message


def test_async_rearrange_defers_routing_refresh_to_workspace_hook(monkeypatch):
    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "rearrange",
        lambda self, is_profile=False, rank_mapping=None: None,
    )
    refresh = MagicMock()
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", refresh)
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state.is_async = True
    state.model_states = {"model": object()}

    state.rearrange(rank_mapping={0: 0})

    refresh.assert_not_called()


def test_from_mapping_refreshes_final_mapping(monkeypatch):
    # from_mapping also snapshots the placement, so the stand-in needs the map.
    model_state = SimpleNamespace(physical_to_logical_map=torch.zeros(1, 4, dtype=torch.int32))

    def upstream_from_mapping(cls, **kwargs):
        state = cls.__new__(cls)
        state.model_states = {"model": model_state}
        return state

    refresh = MagicMock()
    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "from_mapping",
        classmethod(upstream_from_mapping),
    )
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", refresh)

    state = AscendEplbState.from_mapping(
        model=object(),
        model_config=object(),
        device=torch.device("cpu"),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(policy="default"),
        ),
        expanded_physical_to_logical=torch.zeros(1),
    )

    assert isinstance(state, AscendEplbState)
    refresh.assert_called_once_with(model_state)


def test_from_mapping_forwards_release_valid_expert_count(monkeypatch):
    received_count = None

    def upstream_from_mapping(
        cls,
        model,
        model_config,
        device,
        parallel_config,
        expanded_physical_to_logical,
        num_valid_physical_experts,
    ):
        del model, model_config, device, parallel_config
        del expanded_physical_to_logical
        nonlocal received_count
        received_count = num_valid_physical_experts
        state = cls.__new__(cls)
        state.model_states = {}
        return state

    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "from_mapping",
        classmethod(upstream_from_mapping),
    )

    AscendEplbState.from_mapping(
        model=object(),
        model_config=object(),
        device=torch.device("cpu"),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(policy="default"),
        ),
        expanded_physical_to_logical=torch.zeros((1, 2)),
        num_valid_physical_experts=1,
    )

    assert received_count == 1


def test_from_mapping_requires_release_valid_expert_count(monkeypatch):
    def upstream_from_mapping(
        cls,
        model,
        model_config,
        device,
        parallel_config,
        expanded_physical_to_logical,
        num_valid_physical_experts,
    ):
        raise AssertionError("release mapping must receive a valid count")

    monkeypatch.setattr(
        upstream_eplb_state.EplbState,
        "from_mapping",
        classmethod(upstream_from_mapping),
    )

    with pytest.raises(TypeError, match="required by the selected vLLM release"):
        AscendEplbState.from_mapping(
            model=object(),
            model_config=object(),
            device=torch.device("cpu"),
            parallel_config=object(),
            expanded_physical_to_logical=torch.zeros((1, 2)),
        )


def test_init_sets_cuda_device_index_for_npu(monkeypatch):
    parallel_config = MagicMock()
    parallel_config.eplb_config.policy = None
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 5)
    monkeypatch.setattr(upstream_eplb_state, "CpuGpuEvent", MagicMock)

    state = AscendEplbState(parallel_config, torch.device("cpu"))

    assert state.device_index == 5
    assert isinstance(state.policy, StairEplbPolicy)
    assert state._stop_async is state.async_worker_stop


def _shutdown_state():
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state._stop_async = threading.Event()
    state._close_error = None
    state.is_async = True
    state.async_worker = None
    state.model_states = {}
    return state


@pytest.mark.parametrize("entry", ["stop_async_loop", "close"])
def test_close_wakes_idle_worker_without_fake_device_event(entry):
    state = _shutdown_state()
    recorded = threading.Event()
    event_wait = MagicMock()
    state.rearrange_event = SimpleNamespace(_recorded=recorded, wait=event_wait)
    state.async_worker = threading.Thread(target=state.wait_for_rearrangement, args=(None,))
    state.async_worker.start()
    getattr(state, entry)()
    assert state.async_worker is None
    assert state._suspended == (entry == "close")
    assert not recorded.is_set()
    recorded.set()
    assert not state.wait_for_rearrangement(None)
    event_wait.assert_not_called()


def test_close_failure_keeps_communicator_owner():
    state = _shutdown_state()
    communicator = MagicMock(spec=AscendHixlEplbCommunicator)
    session = MagicMock(spec=_HixlSession)
    session._error = None
    session.close.side_effect = RuntimeError("still bound")
    state._hixl_session = session
    state.model_states = {"model": SimpleNamespace(communicator=communicator)}
    with pytest.raises(SystemExit, match="worker must terminate"):
        state.close()
    assert state.model_states["model"].communicator is communicator
    assert state._suspended


def test_failed_close_is_fatal_without_retrying_cleanup():
    state = _shutdown_state()
    error = RuntimeError("still bound")
    state._close_error = error
    communicator = MagicMock(spec=AscendHixlEplbCommunicator)
    state.model_states = {"model": SimpleNamespace(communicator=communicator)}
    with pytest.raises(SystemExit, match="worker must terminate") as exc:
        state.close()
    assert exc.value.__cause__ is error
    assert state._hixl_session is None


def test_hixl_initializes_all_models_before_starting_the_async_worker(monkeypatch):
    state = _shutdown_state()
    group = object()
    draft = AscendHixlEplbCommunicator.__new__(AscendHixlEplbCommunicator)
    main = AscendHixlEplbCommunicator.__new__(AscendHixlEplbCommunicator)
    draft._cpu_group = main._cpu_group = group
    state.model_states = {"draft": SimpleNamespace(communicator=draft), "main": SimpleNamespace(communicator=main)}
    session = MagicMock(spec=_HixlSession)
    session._error = None
    factory = MagicMock(return_value=session)
    monkeypatch.setattr(eplb_state, "_HixlSession", factory)
    calls: list[tuple[str, list[str] | None]] = []
    session.initialize.side_effect = lambda models: calls.append(("initialize", list(models)))
    monkeypatch.setattr(upstream_eplb_state.EplbState, "start_async_loop", lambda *_args: calls.append(("start", None)))
    state.start_async_loop()
    state.start_async_loop()
    assert calls == [("initialize", ["draft", "main"]), ("start", None), ("start", None)]
    factory.assert_called_once_with(group)
    assert state._hixl_session is session
    with (
        patch.object(upstream_eplb_state.EplbState, "add_model") as add,
        pytest.raises(RuntimeError, match="Cannot add"),
    ):
        state.add_model(object(), object())
    add.assert_not_called()
    state.close()
    state.close()
    # Actual sessions perform teardown only once, even on repeated state close.
    assert session.close.call_count == 2


def test_hixl_initialization_failure_never_starts_the_async_worker(monkeypatch):
    state = _shutdown_state()
    main = AscendHixlEplbCommunicator.__new__(AscendHixlEplbCommunicator)
    main._cpu_group = object()
    state.model_states = {"main": SimpleNamespace(communicator=main)}
    session = MagicMock(spec=_HixlSession)
    session.initialize.side_effect = RuntimeError("registration failed")
    monkeypatch.setattr(eplb_state, "_HixlSession", MagicMock(return_value=session))
    with (
        patch.object(upstream_eplb_state.EplbState, "start_async_loop") as start,
        pytest.raises(RuntimeError, match="registration failed"),
    ):
        state.start_async_loop()
    start.assert_not_called()
    assert state._hixl_session is session


@pytest.mark.parametrize("entry", ["step", "ready", "close"])
def test_hixl_worker_setup_failure_exits_before_releasing_storage(entry):
    state = _shutdown_state()
    session = MagicMock(spec=_HixlSession)
    session._error = None
    session._usable = True
    state._hixl_session = session
    state.async_worker = SimpleNamespace(is_alive=lambda: False)
    state.model_states = {"main": SimpleNamespace(rebalanced=False, pending_result=None)}
    with pytest.raises(SystemExit, match="worker must terminate") as fatal:
        if entry == "step":
            state.step()
        elif entry == "ready":
            state._all_ranks_result_ready(object())
        else:
            state.close()
    assert "background worker terminated" in str(fatal.value.__cause__)
    assert session._error is fatal.value.__cause__
    assert not session._usable
    session.close.assert_not_called()


@pytest.mark.parametrize("entry", ["step", "ready", "close"])
def test_failed_shared_session_exits_from_foreground_before_reusing_resources(entry):
    state = _shutdown_state()
    error = RuntimeError("HIXL transfer failed")
    session = MagicMock(spec=_HixlSession)
    session._error = error
    state._hixl_session = session
    with pytest.raises(SystemExit, match="worker must terminate") as fatal:
        if entry == "step":
            state.step()
        elif entry == "ready":
            state._all_ranks_result_ready(object())
        else:
            state.close()
    assert fatal.value.__cause__ is error
    assert state._hixl_session is session
    session.close.assert_not_called()


def test_placement_export_setup_and_pp_stitching(monkeypatch, tmp_path: Path):
    rank0_path = tmp_path / "rank0" / "placement.json"
    rank2_path = tmp_path / "rank2" / "placement.json"
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    s0 = AscendEplbState.__new__(AscendEplbState)
    s0.model_states = {}
    with pytest.raises(RuntimeError, match="initialized distributed"):
        s0.enable_placement_export(str(rank0_path))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    monkeypatch.setattr(eplb_state, "_get_pp_topology", lambda: (0, 1, None))
    with pytest.raises(ValueError, match="one EP group per PP stage"):
        s0.enable_placement_export(str(rank0_path))

    monkeypatch.setattr(eplb_state, "get_ip", lambda: "127.0.0.1")
    stages: list[AscendEplbState] = []
    for pp_rank, local_path in ((0, rank0_path), (1, rank2_path)):
        monkeypatch.setattr(eplb_state, "_get_pp_topology", lambda r=pp_rank: (r, 2, object()))
        st = AscendEplbState.__new__(AscendEplbState)
        st.model_states = {}
        st.enable_placement_export(str(local_path))
        st.model_states["t"] = SimpleNamespace(
            model=SimpleNamespace(num_logical_experts=2, num_physical_experts=2),
            _placement_export_map=torch.tensor([[0, 1]] if pp_rank == 0 else [[1, 0]]),
        )
        st._placement_model_roles = {"t": "target"}
        if pp_rank == 1:
            st.model_states["d"] = SimpleNamespace(
                model=SimpleNamespace(num_logical_experts=2, num_physical_experts=2),
                _placement_export_map=torch.tensor([[1, 0]]),
            )
            st._placement_model_roles["d"] = "draft"
        stages.append(st)

    gathered: list = [
        None,
        {
            "pp_rank": 1,
            "target": stages[1]._build_local_role_entry("target"),
            "draft": stages[1]._build_local_role_entry("draft"),
            "endpoint": None,
        },
    ]
    monkeypatch.setattr(
        eplb_state,
        "all_gather_object",
        lambda out, val, group=None: (
            gathered.__setitem__(val["pp_rank"], val),
            out.__setitem__(slice(None), gathered),
        ),
    )
    try:
        for pp_rank, st in enumerate(stages):
            monkeypatch.setattr(eplb_state, "_get_pp_topology", lambda r=pp_rank: (r, 2, object()))
            st.setup_pp_placement_export()
        assert stages[0]._exporter is not None and stages[1]._exporter is not None
        # The same-node probe was removed: the listener binds the concrete
        # peer address, so a follower connects to the writer's endpoint as-is.
        writer_endpoint = gathered[0]["endpoint"]
        assert stages[0]._exporter._listener.getsockname()[:2] == (writer_endpoint[0], writer_endpoint[1])
        # A non-loopback endpoint is kept as-is instead of being rewritten to
        # loopback, which pins the removal of the same-node shortcut. Use a
        # detached exporter so the live stage-1 exporter still reports to the
        # stage-0 listener in the assertions below.
        probe = PlacementExporter(ep_size=1, pp_rank=1, pp_size=2, is_stage_leader=True, path=None)
        probe.configure_pp_stages(
            [
                {
                    "pp_rank": 0,
                    "target": None,
                    "draft": None,
                    "endpoint": ("10.0.0.5", writer_endpoint[1], writer_endpoint[2]),
                }
            ]
        )
        assert probe._endpoint == ("10.0.0.5", writer_endpoint[1])

        def eval_stage(idx: int, target_ratio: float, draft_ratio: float | None = None) -> None:
            def fake_stats(ms, _steps=None):
                if ms is stages[idx].model_states.get("t"):
                    return (target_ratio, 1)
                if ms is stages[idx].model_states.get("d") and draft_ratio is not None:
                    return (draft_ratio, 1)
                return None

            monkeypatch.setattr(stages[idx], "_compute_model_window_ratio_stats", fake_stats)
            stages[idx]._maybe_evaluate_and_export_placement()

        # 1. Baseline requires all active PP stages (1.4 and 1.8 -> global 1.6); no file written.
        eval_stage(1, 1.8, 1.5)
        assert stages[0]._exporter.min_peak_to_mean_ratio is None
        eval_stage(0, 1.4)
        assert stages[0]._exporter.min_peak_to_mean_ratio == pytest.approx(1.6)
        assert not rank0_path.exists()

        # 2. Local Stage 1 gain (1.5) + Stage 0 regression (1.9 -> global 1.7 > 1.6) does not export.
        stages[0].model_states["t"]._placement_export_map.copy_(torch.tensor([[1, 0]]))
        stages[0]._exporter.mark_committed("target")
        stages[1].model_states["t"]._placement_export_map.copy_(torch.tensor([[0, 1]]))
        stages[1]._exporter.mark_committed("target")
        eval_stage(1, 1.5, 1.6)
        assert not rank0_path.exists()
        eval_stage(0, 1.9)
        assert not rank0_path.exists()

        # 3. Whole-model improvement waits for both stages, then stitches on rank 0 only.
        stages[0].model_states["t"]._placement_export_map.copy_(torch.tensor([[0, 1]]))
        eval_stage(1, 1.1, 1.6)
        assert not rank0_path.exists()
        eval_stage(0, 1.2)
        assert rank0_path.exists() and not rank2_path.exists()
        assert json.loads(rank0_path.read_text(encoding="utf-8")) == {
            "version": 1,
            "ep_size": 2,
            "target": {
                "num_logical_experts": 2,
                "num_redundant_experts": 0,
                "physical_to_logical_map": [[0, 1], [0, 1]],
            },
            "draft": {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]},
        }

        # 4. Draft-only commit exports only when draft's own ratio improves.
        stages[1].model_states["d"]._placement_export_map.copy_(torch.tensor([[0, 1]]))
        stages[1]._exporter.mark_committed("draft")
        eval_stage(1, 1.3, 1.7)
        assert json.loads(rank0_path.read_text(encoding="utf-8"))["draft"]["physical_to_logical_map"] == [[1, 0]]
        stages[1]._exporter.mark_committed("draft")
        eval_stage(1, 1.3, 1.1)
        assert json.loads(rank0_path.read_text(encoding="utf-8"))["draft"]["physical_to_logical_map"] == [[0, 1]]
    finally:
        for st in stages:
            if st._exporter is not None:
                st._exporter.close()


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_ratio_gated_export_lifecycle_and_rank0_only_write(monkeypatch, tmp_path: Path, ep_rank: int):
    path = tmp_path / "placement.json"
    improved_map = torch.tensor([[0, 2, 1, 0]])
    loads = [90.0, 10.0]

    def fake_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None):
        if tensor.dtype == torch.int32:
            tensor.fill_(1)
        else:
            tensor.fill_(max(loads) if op == torch.distributed.ReduceOp.MAX else sum(loads))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=ep_rank, world_size=2))
    monkeypatch.setattr(
        eplb_state, "get_eplb_group", lambda: SimpleNamespace(cpu_group=object(), device_group=object())
    )
    monkeypatch.setattr(eplb_state, "all_reduce", fake_reduce)
    monkeypatch.setattr(
        upstream_eplb_state.EplbState, "rearrange", lambda self, is_profile=False, rank_mapping=None: None
    )
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", MagicMock())

    ms = SimpleNamespace(
        model=SimpleNamespace(num_logical_experts=3, num_physical_experts=4, num_moe_layers=1),
        physical_to_logical_map=torch.tensor([[0, 1, 0, 2]]),
        expert_load_window=torch.tensor([[[1, 1, 1, 1]], [[0, 0, 0, 0]]], dtype=torch.int64),
        _placement_export_map=torch.tensor([[0, 1, 0, 2]]),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._suspended, state.is_async, state.policy = False, False, None
    state.expert_load_window_size = 2
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    monkeypatch.setattr(state, "_has_global_fresh_recorded_load", lambda: True)
    state.model_states = {}
    state.enable_placement_export(str(path))
    assert state._exporter is not None
    exporter = state._exporter
    state.model_states["t"] = ms
    state._placement_model_roles = {"t": "target"}
    state._initialize_load_stats_state(ms)
    state._num_recorded_load_steps = 1
    state._local_load_collection_mask[0] = int(ep_rank == 0)
    state._physical_load_sample_slots[0] = 0 if ep_rank == 0 else -1

    # 1st rearrange: baseline recorded (1.8), initial layout is not written.
    state.rearrange()
    assert exporter.min_peak_to_mean_ratio == pytest.approx(1.8)
    assert not path.exists()

    # 2nd rearrange after commit with lower ratio (1.1): only rank 0 writes.
    ms._placement_export_map.copy_(improved_map)
    exporter.mark_committed()
    loads[:] = [55.0, 45.0]
    state.rearrange()
    assert path.exists() == (ep_rank == 0)
    expected = {
        "version": 1,
        "ep_size": 2,
        "target": {"num_logical_experts": 3, "num_redundant_experts": 1, "physical_to_logical_map": [[0, 2, 1, 0]]},
    }
    if ep_rank == 0:
        assert json.loads(path.read_text(encoding="utf-8")) == expected

    # Unchanged cycle with lower ratio (1.04) updates min without rewriting; worse ratio (1.5) keeps file.
    loads[:] = [52.0, 48.0]
    with patch("vllm_ascend.distributed.eplb.placement.write_placement_snapshot") as write_mock:
        state.rearrange()
        write_mock.assert_not_called()
    assert exporter.min_peak_to_mean_ratio == pytest.approx(1.04)

    ms._placement_export_map.copy_(torch.tensor([[1, 2, 0, 1]]))
    exporter.mark_committed()
    loads[:] = [75.0, 25.0]
    state.rearrange()
    if ep_rank == 0:
        assert json.loads(path.read_text(encoding="utf-8")) == expected


def _loop_context() -> ForwardContext:
    return ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, additional_kwargs={})


def test_loop_pass_nests_and_restores():
    with override_forward_context(_loop_context()):
        assert current_loop_pass() is None
        with loop_pass(0):
            assert current_loop_pass() == 0
            with loop_pass(1):
                assert current_loop_pass() == 1
            assert current_loop_pass() == 0
        assert current_loop_pass() is None


def test_loop_pass_resets_on_exception():
    with override_forward_context(_loop_context()):
        with pytest.raises(ValueError, match="boom"), loop_pass(0):
            raise ValueError("boom")
        assert current_loop_pass() is None


def test_loop_pass_is_inert_without_a_forward_context():
    assert current_loop_pass() is None
    with loop_pass(0):
        assert current_loop_pass() is None


def test_loop_pass_is_scoped_to_the_forward_context():
    outer = _loop_context()
    inner = _loop_context()
    with override_forward_context(outer):
        with loop_pass(0):
            assert current_loop_pass() == 0
            # The runner creates one forward context per forward, so a nested
            # forward never observes another forward's pass.
            with override_forward_context(inner):
                assert current_loop_pass() is None
                with loop_pass(2):
                    assert current_loop_pass() == 2
            assert current_loop_pass() == 0
        assert current_loop_pass() is None
    # The tag is reset on the context object, not merely hidden.
    assert outer.additional_kwargs["loop_pass"] is None


def _dummy_batch_state(*, recording: bool | None):
    """A state at ``execute_dummy_batch`` time.

    Dummy forwards never pass through the controller, so the per-step gates
    hold the values the last ``step`` cleared, and the host record mirror
    holds the gate the last ``step`` left on ``should_record_tensor`` — the
    very gate the idle dummy forward's kernels recorded under.
    """
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state.parallel_config = SimpleNamespace(
        enable_elastic_ep=False,
        eplb_config=SimpleNamespace(log_balancedness=False, log_balancedness_interval=1),
    )
    state.device = torch.device("cpu")
    state.is_async = False
    state.policy = StairEplbPolicy(StairConfig())
    state.expert_rearrangement_step = 1
    state.expert_rearrangement_step_interval = 2
    state.expert_load_window_step = 1
    state.expert_load_window_size = 2
    state.should_record_tensor = None
    state.allgather_record_tensor = None
    model_state = SimpleNamespace(
        model=SimpleNamespace(num_moe_layers=1),
        _load_mapping_generation=0,
        _observed_load_mapping_generation=0,
    )
    state.model_states = {"model": model_state}
    state._should_record_value = recording
    state._has_fresh_recorded_load = False
    state._initialize_load_stats_state(model_state)
    return state


def test_idle_dummy_step_keeps_the_dispatched_counts():
    # An idle DP rank executes the tokens the other ranks dispatched; the
    # execute_dummy_batch forward kept the record gate alive, so the counts
    # sit in expert_load_pass. Upstream would zero them for a dummy step.
    state = _dummy_batch_state(recording=True)
    with patch.object(upstream_eplb_state.EplbState, "step") as upstream_step:
        state.step(is_dummy=True)

    # The step reaches upstream as a real one, so the counts are not zeroed.
    assert upstream_step.call_args.kwargs["is_dummy"] is False
    # The window slot holds the sample and maps to the upstream row.
    assert int(state._local_load_collection_mask[0]) == 1
    assert int(state._physical_load_sample_slots[0]) == 1
    assert state._load_stats_window_write_index == 1
    # Real steps set the fresh-load flag; a dummy step must not, or an
    # all-idle group would rearrange on its own padding counts.
    assert state._has_fresh_recorded_load is False


def test_suppressed_dummy_step_zeroes_the_counts():
    # Warmup and graph-capture forwards are suppressed: the controller
    # cleared the host mirror alongside the device gate, their dummy routing
    # counts are synthetic, and nothing was recorded anyway.
    state = _dummy_batch_state(recording=False)
    with patch.object(upstream_eplb_state.EplbState, "step") as upstream_step:
        state.step(is_dummy=True)

    assert upstream_step.call_args.kwargs["is_dummy"] is True
    assert int(state._local_load_collection_mask[0]) == 0
    assert int(state._physical_load_sample_slots[0]) == -1


def test_unrecorded_dummy_step_is_passed_through():
    # Before the first recording window opens the mirror holds None: the
    # dummy step stays a dummy step, exactly like upstream.
    state = _dummy_batch_state(recording=None)
    with patch.object(upstream_eplb_state.EplbState, "step") as upstream_step:
        state.step(is_dummy=True)

    assert upstream_step.call_args.kwargs["is_dummy"] is True
    assert int(state._local_load_collection_mask[0]) == 0


def test_allgather_dummy_step_still_follows_the_gathered_contract():
    # The gathered decision owns the AllGather path; the operator-counted
    # branch must not touch it.
    state = _dummy_batch_state(recording=True)
    state.allgather_record_tensor = torch.tensor(0)
    with patch.object(upstream_eplb_state.EplbState, "step") as upstream_step:
        state.step(is_dummy=True)

    assert upstream_step.call_args.kwargs["is_dummy"] is True
    assert int(state._local_load_collection_mask[0]) == 0
