# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb import eplb_state as upstream_eplb_state
from vllm.distributed.eplb.policy import DefaultEplbPolicy

from tests.ut.worker.v2.test_eplb_load_collection_phase import _LoadRecordingMoE, _registered_default_policy_model
from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator, _HixlSession
from vllm_ascend.distributed.eplb.eplb_state import (
    AscendEplbLayerState,
    AscendEplbState,
)
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy
from vllm_ascend.patch.platform import patch_eplb
from vllm_ascend.utils import vllm_version_is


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


def test_uses_upstream_policy_and_async_worker_lifecycle():
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state.model_states = {}
    with patch.object(upstream_eplb_state.EplbState, "start_async_loop") as start:
        state.start_async_loop()
    start.assert_called_once_with()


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


def test_configured_upstream_policy_registration_is_scoped():
    policy = StairEplbPolicy(StairConfig())
    assert "stair" not in upstream_eplb_state.EPLB_POLICIES

    with eplb_state._configured_upstream_policy("stair", policy):
        if vllm_version_is("0.34.0"):
            assert upstream_eplb_state.EPLB_POLICIES["stair"] is policy
        else:
            assert "stair" not in upstream_eplb_state.EPLB_POLICIES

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


@pytest.mark.parametrize(
    "device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P]
)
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
    assert hasattr(state.model_states[key], "_load_mapping_generation") == (
        device in (AscendDeviceType.A2, AscendDeviceType.A3)
    )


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


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_async_mapping_commit_invalidates_default_policy_fresh_load(monkeypatch, device_type):
    with _registered_default_policy_model(device_type, is_async=True) as registered:
        controller, model, model_config, upstream_rearrange = registered
        state = controller.state
        assert state is not None and state.is_async
        assert state.policy is DefaultEplbPolicy or isinstance(state.policy, DefaultEplbPolicy)
        state.expert_rearrangement_step = 0
        key = hash_config_cached(model_config)
        model_state = state.model_states[key]
        assert model_state._load_mapping_generation == 0

        def commit_layer(model_state, ep_rank):
            assert ep_rank == 0
            assert model_state.expert_load_window.tolist() == [[[6, 2]], [[5, 3]]]
            model_state.physical_to_logical_map.copy_(torch.tensor([[1, 0]]))
            eplb_state.refresh_model_routing_tables(model_state, layer_idx=0)
            model_state.rebalanced = False

        move_to_workspace = MagicMock(side_effect=commit_layer)
        ready = MagicMock(return_value=True)
        monkeypatch.setattr(upstream_eplb_state, "_move_to_workspace", move_to_workspace)
        monkeypatch.setattr(state, "_all_ranks_result_ready", ready)
        captured_windows: list[torch.Tensor] = []
        upstream_rearrange.side_effect = lambda **_: captured_windows.append(model_state.expert_load_window.clone())

        for _ in range(3):
            controller.prepare_forward(model_config, 8)
            model(torch.tensor([6, 2]))
            controller.step(is_dummy=False)

        controller.prepare_forward(model_config, 8)
        assert state._has_fresh_recorded_load is True
        assert state._fresh_load_records == {key: (0, 0, 1)}
        model(torch.tensor([5, 3]))
        model_state.rebalanced = True
        controller.step(is_dummy=False)

        move_to_workspace.assert_called_once_with(model_state=model_state, ep_rank=0)
        ready.assert_called_once_with(model_state)
        assert model_state._load_mapping_generation == 1
        assert model_state.expert_load_window.sum().item() == 0
        assert model_state.rebalanced is False
        upstream_rearrange.assert_not_called()
        assert state._has_fresh_recorded_load is False
        assert state._fresh_load_records is None

        for counts in ([7, 1], [7, 1], [7, 1], [3, 5]):
            controller.prepare_forward(model_config, 8)
            model(torch.tensor(counts))
            controller.step(is_dummy=False)

        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert len(captured_windows) == 1
        assert captured_windows[0].tolist() == [[[7, 1]], [[3, 5]]]
        assert captured_windows[0].sum().item() == 16
        assert state._has_fresh_recorded_load is False
        assert state._fresh_load_records is None


@pytest.fixture
def draft_model_config(monkeypatch):
    monkeypatch.setattr("vllm.config.utils._config_hash_cache", {}, raising=False)
    return SimpleNamespace(model="draft", compute_hash=lambda: "draft", compile_factors=lambda: {"identity": "draft"})


def test_unregistered_model_forward_does_not_open_fresh_load_gate(draft_model_config):
    with _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as registered:
        controller, _, target_config, upstream_rearrange = registered
        controller.prepare_load()
        assert controller.maybe_register_model(_LoadRecordingMoE(), draft_model_config)
        state = controller.state
        assert list(state.model_states) == [hash_config_cached(draft_model_config)]
        state.expert_rearrangement_step = 2

        for _ in range(2):
            controller.prepare_forward(target_config, 8)
            assert state._has_fresh_recorded_load is False
            assert state._fresh_load_records is None
            controller.step(is_dummy=False)

        assert state.expert_rearrangement_step == 0
        assert state._has_fresh_recorded_load is False
        assert state._fresh_load_records is None
        upstream_rearrange.assert_not_called()


@contextmanager
def _log_balancedness_every_step(controller):
    config = controller.parallel_config.eplb_config
    config.log_balancedness = True
    config.log_balancedness_interval = 1
    with patch.object(controller.state, "_sync_load_pass", return_value=[]), patch.object(torch, "Event"):
        yield


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("draft_step", [0, 2], ids=["overwritten", "oldest-slot"])
def test_sliding_window_overwrite_invalidates_stale_model_sample(is_async, draft_step, draft_model_config):
    with _registered_default_policy_model(AscendDeviceType.A2, is_async) as registered:
        controller, target_model, target_config, upstream_rearrange = registered
        state = controller.state
        draft_model = _LoadRecordingMoE()
        state.add_model(draft_model, draft_model_config, model_name="draft")
        target_key = hash_config_cached(target_config)
        draft_key = hash_config_cached(draft_model_config)
        target, draft = state.model_states[target_key], state.model_states[draft_key]
        state.expert_rearrangement_step = 0
        draft_is_fresh = draft_step == 2

        def rearrange(**_):
            assert state._window_write_seq == 4
            assert state._fresh_load_records == {target_key: (0, 0, 3), draft_key: (0, 0, draft_step)}
            assert target.expert_load_window.sum().item() == 16
            assert draft.expert_load_window.tolist() == (
                [[[3, 1]], [[0, 0]]] if draft_is_fresh else [[[0, 0]], [[0, 0]]]
            )
            if is_async:
                assert list(state.model_states) == [target_key, draft_key]
                assert target._skip_next_rebalance_cycle is False
                assert draft._skip_next_rebalance_cycle is not draft_is_fresh
            else:
                assert list(state.model_states) == ([target_key, draft_key] if draft_is_fresh else [target_key])

        upstream_rearrange.side_effect = rearrange
        with _log_balancedness_every_step(controller):
            for step in range(4):
                controller.prepare_forward(target_config, 8)
                target_model(torch.tensor([6, 2]))
                if step == draft_step:
                    state.prepare_forward(draft_model_config, 4)
                    draft_model(torch.tensor([3, 1]))
                controller.step(is_dummy=False)

        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert state._fresh_load_records is None


def _idle_dummy_eplb_step(controller, model_config):
    with controller.idle_dummy_recording(), controller.suppress():
        controller.prepare_forward(model_config, 8)
    controller.step(is_dummy=True)


def test_idle_dummy_window_overwrite_invalidates_single_model_sample():
    with _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as registered:
        controller, model, model_config, upstream_rearrange = registered
        state = controller.state
        key = hash_config_cached(model_config)
        state.expert_rearrangement_step = 0
        with _log_balancedness_every_step(controller):
            controller.prepare_forward(model_config, 8)
            assert state._fresh_load_records == {key: (0, 0, 0)}
            model(torch.tensor([6, 2]))
            controller.step(is_dummy=False)
            assert state.model_states[key].expert_load_window.sum().item() == 8

            for _ in range(3):
                _idle_dummy_eplb_step(controller, model_config)

        assert state._window_write_seq == 4
        assert state.model_states[key].expert_load_window.sum().item() == 0
        assert state._fresh_load_records is None
        upstream_rearrange.assert_not_called()


@pytest.mark.parametrize("first_post_reset_is_dummy", [True, False], ids=["idle-after-reset", "real-after-reset"])
def test_fault_recovery_reset_invalidates_default_policy_fresh_load(first_post_reset_is_dummy):
    with _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as registered:
        controller, model, model_config, upstream_rearrange = registered
        state = controller.state
        key = hash_config_cached(model_config)
        model_state = state.model_states[key]
        state.expert_rearrangement_step = 2
        controller.prepare_forward(model_config, 8)
        model(torch.tensor([6, 2]))
        controller.step(is_dummy=False)
        assert state._fresh_load_records == {key: (0, 0, 0)}
        assert state._has_local_fresh_recorded_load()
        assert model_state.expert_load_window.sum().item() == 8

        state.ft_reset_epoch += 1
        model_state.expert_load_pass.zero_()
        model_state.expert_load_window.zero_()
        state.expert_rearrangement_step = state.expert_load_window_step = 0
        model_state.rebalanced = False
        assert state._window_write_seq == 1
        assert not state._has_local_fresh_recorded_load()
        assert state._should_record_value is True
        assert state.should_record_tensor.item() is True

        if first_post_reset_is_dummy:
            for _ in range(4):
                _idle_dummy_eplb_step(controller, model_config)
            outside_window_loads = ([0, 0], [0, 0])
        else:
            controller.prepare_forward(model_config, 40)
            assert state._should_record_value is False
            assert state.should_record_tensor.item() is False
            model(torch.tensor([40, 0]))
            assert model_state.expert_load_pass.tolist() == [[0, 0]]
            controller.step(is_dummy=False)
            outside_window_loads = ([0, 0],)
        upstream_rearrange.assert_not_called()

        def rearrange(**_):
            assert state._fresh_load_records == {key: (0, 1, 4 if first_post_reset_is_dummy else 2)}
            assert model_state.expert_load_window.tolist() == [[[3, 5]], [[1, 7]]]
            assert model_state.expert_load_window.sum().item() == 16

        upstream_rearrange.side_effect = rearrange
        for counts in (*outside_window_loads, [3, 5], [1, 7]):
            controller.prepare_forward(model_config, 8)
            model(torch.tensor(counts))
            controller.step(is_dummy=False)
        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)


def test_interrupted_cycle_skip_flag_is_cleared_on_next_async_cycle(draft_model_config):
    with _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as registered:
        controller, target_model, target_config, upstream_rearrange = registered
        state = controller.state
        draft_model = _LoadRecordingMoE()
        state.add_model(draft_model, draft_model_config, model_name="draft")
        target, draft = state.model_states.values()
        draft._skip_next_rebalance_cycle = True
        state.expert_rearrangement_step = 3
        controller.prepare_forward(target_config, 8)
        target_model(torch.tensor([6, 2]))
        state.prepare_forward(draft_model_config, 4)
        draft_model(torch.tensor([3, 1]))

        def rearrange(**_):
            assert target._skip_next_rebalance_cycle is False
            assert draft._skip_next_rebalance_cycle is False
            assert target.expert_load_window.sum().item() == 8
            assert draft.expert_load_window.sum().item() == 4

        upstream_rearrange.side_effect = rearrange
        controller.step(is_dummy=False)
        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert target._skip_next_rebalance_cycle is False
        assert draft._skip_next_rebalance_cycle is False


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
@pytest.mark.parametrize("is_async", [True, False])
def test_multi_model_default_policy_commit_rebalances_only_surviving_model(device_type, is_async, draft_model_config):
    with _registered_default_policy_model(device_type, is_async) as registered:
        controller, _, target_config, upstream_rearrange = registered
        state = controller.state
        assert state is not None
        target_key = hash_config_cached(target_config)
        state.add_model(_LoadRecordingMoE(), draft_model_config, model_name="draft")
        draft_key = hash_config_cached(draft_model_config)
        assert target_key != draft_key
        target, draft = state.model_states[target_key], state.model_states[draft_key]
        saved_states = state.model_states
        saved_draft_load = torch.tensor([[9, 9]])
        draft.last_expert_load = saved_draft_load

        controller.prepare_forward(target_config, 8)
        assert state._fresh_load_records == {target_key: (0, 0, 0)}
        state.prepare_forward(draft_model_config, 4)
        assert state._fresh_load_records == {target_key: (0, 0, 0), draft_key: (0, 0, 0)}
        target.expert_load_window[0, 0] = torch.tensor([6, 2])
        draft.expert_load_window[0, 0] = torch.tensor([3, 1])
        draft.physical_to_logical_map.copy_(torch.tensor([[1, 0]]))
        eplb_state.refresh_model_routing_tables(draft, layer_idx=0)
        assert draft._load_mapping_generation == 1
        assert draft.expert_load_window.sum().item() == 0
        assert target._load_mapping_generation == 0
        assert target.expert_load_window[0, 0].tolist() == [6, 2]

        def rearrange(**_):
            if is_async:
                assert state.model_states is saved_states
                assert draft._skip_next_rebalance_cycle is True
                draft.last_expert_load = torch.zeros_like(saved_draft_load)
            else:
                assert list(state.model_states) == [target_key]

        upstream_rearrange.side_effect = rearrange
        with patch.object(
            eplb_state, "refresh_model_routing_tables", wraps=eplb_state.refresh_model_routing_tables
        ) as refresh:
            state.rearrange()

        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert state.model_states is saved_states
        assert set(state.model_states) == {target_key, draft_key}
        if is_async:
            assert draft._skip_next_rebalance_cycle is True
            assert getattr(target, "_skip_next_rebalance_cycle", False) is False
            assert draft.last_expert_load is saved_draft_load
            assert draft.last_expert_load.tolist() == [[9, 9]]
            refresh.assert_not_called()
        else:
            refresh.assert_called_once_with(target)


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
@pytest.mark.parametrize("is_async", [True, False])
def test_multi_model_default_policy_target_forward_does_not_mark_skipped_draft_fresh(
    device_type, is_async, draft_model_config
):
    with _registered_default_policy_model(device_type, is_async) as registered:
        controller, _, target_config, upstream_rearrange = registered
        state = controller.state
        assert state is not None
        target_key = hash_config_cached(target_config)
        state.add_model(_LoadRecordingMoE(), draft_model_config, model_name="draft")
        draft_key = hash_config_cached(draft_model_config)
        target, draft = state.model_states[target_key], state.model_states[draft_key]

        controller.prepare_forward(target_config, 8)
        assert state._fresh_load_records == {target_key: (0, 0, 0)}
        target.expert_load_window[0, 0] = torch.tensor([6, 2])
        target.physical_to_logical_map.copy_(torch.tensor([[1, 0]]))
        eplb_state.refresh_model_routing_tables(target, layer_idx=0)
        assert target._load_mapping_generation == 1
        assert target.expert_load_window.sum().item() == draft.expert_load_window.sum().item() == 0
        state.rearrange()
        upstream_rearrange.assert_not_called()

        controller.prepare_forward(target_config, 8)
        assert state._fresh_load_records == {target_key: (1, 0, 0)}
        state.prepare_forward(draft_model_config, 0)
        assert state._fresh_load_records == {target_key: (1, 0, 0)}
        with controller.suppress():
            state.prepare_forward(draft_model_config, 4)
        assert state._fresh_load_records == {target_key: (1, 0, 0)}
        with controller.idle_dummy_recording(), controller.suppress():
            state.prepare_forward(draft_model_config, 4)
        assert state._fresh_load_records == {target_key: (1, 0, 0)}
        assert state._suppressed is False
        target.expert_load_window[0, 0] = torch.tensor([7, 1])

        def rearrange(**_):
            if is_async:
                assert draft._skip_next_rebalance_cycle is True
                assert not getattr(target, "_skip_next_rebalance_cycle", False)
            else:
                assert list(state.model_states) == [target_key]

        upstream_rearrange.side_effect = rearrange
        state.rearrange()
        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert list(state.model_states) == [target_key, draft_key]


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_async_rearrange_exception_rolls_back_rebalanced_and_skip_flags(device_type, draft_model_config):
    with _registered_default_policy_model(device_type, is_async=True) as registered:
        controller, _, target_config, upstream_rearrange = registered
        state = controller.state
        assert state is not None
        target = state.model_states[hash_config_cached(target_config)]
        state.add_model(_LoadRecordingMoE(), draft_model_config, model_name="draft")
        draft = state.model_states[hash_config_cached(draft_model_config)]
        saved_load = torch.tensor([[9, 9]])
        draft.last_expert_load = saved_load
        controller.prepare_forward(target_config, 8)
        target.expert_load_window[0, 0] = torch.tensor([6, 2])

        def fail_rearrange(**_):
            assert draft._skip_next_rebalance_cycle is True
            target.rebalanced = draft.rebalanced = True
            draft.last_expert_load = torch.zeros_like(saved_load)
            raise RuntimeError("boom")

        upstream_rearrange.side_effect = fail_rearrange
        with pytest.raises(RuntimeError, match="boom"):
            state.rearrange()

        assert target.rebalanced is False
        assert draft.rebalanced is False
        assert draft._skip_next_rebalance_cycle is False
        assert draft.last_expert_load is saved_load


@pytest.mark.parametrize("is_busy", [True, False])
def test_multi_model_stale_keys_agree_across_busy_and_idle_ep_ranks(monkeypatch, is_busy):
    target_key, draft_key = "target", "draft"
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {
        target_key: SimpleNamespace(_load_mapping_generation=0),
        draft_key: SimpleNamespace(_load_mapping_generation=1),
    }
    state._has_fresh_recorded_load = is_busy
    state._fresh_load_records = {target_key: (0, 0, 0), draft_key: (0, 0, 0)} if is_busy else None
    cpu_group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(cpu_group=cpu_group))

    def reduce_counts(counts, *, group):
        assert group is cpu_group
        assert counts.dtype == torch.int32
        assert counts.device.type == "cpu"
        assert counts.tolist() == ([1, 0] if is_busy else [0, 0])
        if not is_busy:
            counts.add_(torch.tensor([1, 0], dtype=torch.int32))

    all_reduce = MagicMock(side_effect=reduce_counts)
    monkeypatch.setattr(eplb_state, "all_reduce", all_reduce)

    assert state._stale_model_keys_across_ep() == {draft_key}
    all_reduce.assert_called_once()


class _CpuEplbEvent:
    def __init__(self):
        self._recorded = threading.Event()

    def record(self, stream=None):
        self._recorded.set()

    def wait(self, stream=None):
        if not self._recorded.wait(timeout=5):
            raise TimeoutError("EPLB event was not recorded")
        self._recorded.clear()


class _TwoRankReduction:
    def __init__(self):
        self._lock = threading.Lock()
        self._pending = None
        self.inputs: list[list[tuple[bool, list]]] = [[], []]

    def size(self):
        return 2

    def reduce(self, rank, value, async_op):
        work = _CpuEplbEvent()
        with self._lock:
            self.inputs[rank].append((async_op, value.tolist()))
            if self._pending is None:
                self._pending = (rank, value, async_op, work)
            else:
                peer_rank, peer, peer_async_op, peer_work = self._pending
                assert peer_rank != rank and peer_async_op == async_op
                assert peer.shape == value.shape and peer.dtype == value.dtype
                total = peer + value
                peer.copy_(total)
                value.copy_(total)
                self._pending = None
                peer_work.record()
                work.record()
        if async_op:
            return work
        work.wait()
        return None


class _TwoRankEplbGroup:
    def __init__(self):
        self.ep_cpu_group = _TwoRankReduction()
        self.eplb_cpu_group = _TwoRankReduction()
        self._ep_device_reduction = _TwoRankReduction()
        self._ep_groups = self._make_rank_groups(self.ep_cpu_group)
        self._eplb_groups = self._make_rank_groups(self.eplb_cpu_group)
        self._rank = threading.local()

    @staticmethod
    def _make_rank_groups(cpu_group):
        return [
            SimpleNamespace(
                cpu_group=cpu_group,
                device_group=SimpleNamespace(size=lambda: 2, rank=lambda rank=rank: rank),
                world_size=2,
                rank_in_group=rank,
            )
            for rank in range(2)
        ]

    def set_rank(self, rank):
        self._rank.value = rank

    def get_ep_group(self):
        return self._ep_groups[self._rank.value]

    def get_eplb_group(self):
        return self._eplb_groups[self._rank.value]

    def all_reduce(self, value, *, group, async_op=False):
        assert value.device.type == "cpu"
        if group is self.ep_cpu_group or group is self.eplb_cpu_group:
            assert value.dtype == torch.int32
            reduction = group
        else:
            assert group is self.get_ep_group().device_group
            reduction = self._ep_device_reduction
        return reduction.reduce(self._rank.value, value, async_op)

    def run_on_ranks(self, states, operation):
        def run(rank, state):
            self.set_rank(rank)
            operation(rank, state)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = [executor.submit(run, rank, state) for rank, state in enumerate(states)]
            for result in results:
                result.result(timeout=15)

    @contextmanager
    def install(self, upstream_rearrange):
        with (
            patch.object(upstream_eplb_state.EplbState, "rearrange", upstream_rearrange),
            patch.object(upstream_eplb_state, "get_ep_group", self.get_ep_group),
            patch.object(upstream_eplb_state, "get_node_count", return_value=1),
            patch.object(upstream_eplb_state, "all_reduce", self.all_reduce),
            patch.object(eplb_state, "get_ep_group", self.get_ep_group),
            patch.object(eplb_state, "all_reduce", self.all_reduce),
            patch.object(patch_eplb._async_worker, "get_eplb_group", self.get_eplb_group),
            patch.object(torch.distributed, "all_reduce", self.all_reduce),
        ):
            yield


@pytest.mark.parametrize("stale_wait_raises", [False, True], ids=["resolved", "failed-collective"])
def test_pipelined_readiness_ignores_stale_work_and_stale_result_after_fault_reset(stale_wait_raises):
    group = _TwoRankEplbGroup()
    states = []
    for _ in range(2):
        state = AscendEplbState.__new__(AscendEplbState)
        state._hixl_session = None
        state._close_error = None
        state.async_worker = None
        state.ft_reset_epoch = 0
        state.model_states = {"draft": SimpleNamespace(pending_result=_pending_noop_result(0))}
        states.append(state)

    def poll_not_ready(rank, state):
        assert not state._all_ranks_result_ready(state.model_states["draft"])

    with (
        patch.object(eplb_state, "get_ep_group", group.get_ep_group),
        patch.object(torch.distributed, "all_reduce", group.all_reduce),
    ):
        group.run_on_ranks(states, poll_not_ready)
        stale_waits = []
        for rank, state in enumerate(states):
            model_state = state.model_states["draft"]
            assert model_state._eplb_ready_epoch == 0
            assert model_state._eplb_ready_flag.item() == 2
            wait = MagicMock(side_effect=RuntimeError("stale collective") if stale_wait_raises else None)
            model_state._eplb_ready_work.wait = wait
            stale_waits.append(wait)
            state.ft_reset_epoch = 1
            model_state.pending_result = None
            if rank == 1:
                model_state.pending_result = _pending_noop_result(0)

        group.run_on_ranks(states, poll_not_ready)
        for state, wait in zip(states, stale_waits):
            model_state = state.model_states["draft"]
            wait.assert_not_called()
            assert model_state._eplb_ready_epoch == 1
            assert model_state._eplb_ready_flag.item() == 0
            model_state.pending_result = _pending_noop_result(1)

        group.run_on_ranks(states, poll_not_ready)

        def poll_ready(rank, state):
            model_state = state.model_states["draft"]
            assert state._all_ranks_result_ready(model_state)
            assert model_state.pending_result.reset_epoch == 1
            assert not hasattr(model_state, "_eplb_ready_epoch")

        group.run_on_ranks(states, poll_ready)

    assert group.ep_cpu_group.inputs == [[(True, [1]), (True, [0]), (True, [1])]] * 2


def _pending_noop_result(reset_epoch):
    return patch_eplb._AscendAsyncLayerResult(
        layer_idx=None,
        new_physical_to_logical_map=None,
        new_logical_to_physical_map=None,
        new_logical_replica_count=None,
        transfer_metadata=None,
        consumed_event=MagicMock(),
        is_last_result=True,
        reset_epoch=reset_epoch,
    )


def test_drain_async_acknowledges_stale_result_without_finishing_current_cycle():
    state = AscendEplbState.__new__(AscendEplbState)
    state.is_async = True
    state.ft_reset_epoch = 1
    state.async_worker = None
    stale_result = _pending_noop_result(0)
    live_result = _pending_noop_result(1)
    work = MagicMock(wait=MagicMock(side_effect=RuntimeError("stale collective")))
    model_state = SimpleNamespace(
        rebalanced=True,
        model=SimpleNamespace(num_moe_layers=1),
        pending_result=stale_result,
        _eplb_ready_work=work,
        _eplb_ready_flag=torch.tensor([2]),
        _eplb_ready_epoch=0,
    )
    state.model_states = {"draft": model_state}

    def publish_current_cycle():
        assert model_state.rebalanced
        assert model_state.pending_result is None
        model_state.pending_result = live_result

    stale_result.consumed_event.record.side_effect = publish_current_cycle
    state.drain_async()

    assert not model_state.rebalanced
    assert model_state.pending_result is None
    assert not hasattr(model_state, "_eplb_ready_work")
    assert not hasattr(model_state, "_eplb_ready_flag")
    assert not hasattr(model_state, "_eplb_ready_epoch")
    work.wait.assert_not_called()
    stale_result.consumed_event.record.assert_called_once_with()
    live_result.consumed_event.record.assert_called_once_with()


@contextmanager
def _run_cpu_eplb_workers(group, states):
    worker = patch_eplb._wrap_async_worker(patch_eplb._async_worker.transfer_run_periodically)
    errors: list[BaseException | None] = [None, None]

    def run(rank, state):
        group.set_rank(rank)
        try:
            worker(state, MagicMock())
        except BaseException as error:
            errors[rank] = error

    workers = [threading.Thread(target=run, args=(rank, state), daemon=True) for rank, state in enumerate(states)]
    for state, thread in zip(states, workers):
        state.async_worker = thread
        thread.start()
    try:
        yield
    finally:
        for state in states:
            state._stop_async.set()
        for thread in workers:
            thread.join(timeout=6)
        assert not any(thread.is_alive() for thread in workers)
    for error in errors:
        if error is not None:
            raise error


def _record_cpu_rank_load(group, ranks, states, drafts, draft_config):
    for rank, (controller, target_model, target_config, _) in enumerate(ranks):
        group.set_rank(rank)
        state = states[rank]
        state.expert_rearrangement_step = 2
        if rank == 0:
            controller.prepare_forward(target_config, 8)
            state.prepare_forward(draft_config, 4)
            target_model(torch.tensor([6, 2]))
            drafts[rank](torch.tensor([3, 1]))
        else:
            with controller.idle_dummy_recording(), controller.suppress():
                controller.prepare_forward(target_config, 8)
                state.prepare_forward(draft_config, 4)
        controller.step(is_dummy=rank != 0)
        assert state._has_fresh_recorded_load is (rank == 0)


def _consume_cpu_eplb_results(rank, state, move_to_workspace, draft_is_stale):
    for model_state in state.model_states.values():
        deadline = time.monotonic() + 5
        while not state._all_ranks_result_ready(model_state):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Rank {rank} did not receive {model_state.model_name} EPLB result")
            time.sleep(0.001)
        result = model_state.pending_result
        assert isinstance(result, patch_eplb._AscendAsyncLayerResult)
        assert result.is_last_result
        assert result.layer_idx == (None if model_state.model_name == "draft" and draft_is_stale else 0)
        move_to_workspace(model_state, rank)
        assert model_state.rebalanced is False
        assert model_state.pending_result is None
        assert not model_state._skip_next_rebalance_cycle


def test_two_rank_multi_model_async_rebalance_handshake_and_next_cycle(monkeypatch, draft_model_config):
    upstream_rearrange = upstream_eplb_state.EplbState.rearrange
    group = _TwoRankEplbGroup()
    policy_calls: list[list[str]] = [[], []]
    transfers: list[list[str]] = [[], []]

    def original_rebalance(model_state, eplb_state, physical_to_logical_map_cpu, stream):
        policy_calls[group.get_eplb_group().rank_in_group].append(model_state.model_name)
        return physical_to_logical_map_cpu.flip(-1)

    def transfer_layer(*, communicator, ep_group, stream=None, **kwargs):
        transfers[ep_group.rank()].append(communicator.model_name)

    def original_move(model_state, ep_rank):
        raise AssertionError("Expected a pending Ascend result")

    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", _CpuEplbEvent)
    monkeypatch.setattr(
        patch_eplb._async_worker, "run_rebalance_experts", patch_eplb._wrap_async_rebalance(original_rebalance)
    )
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", transfer_layer)
    monkeypatch.setattr(patch_eplb, "PIN_MEMORY", False)
    move_from_buffer = MagicMock()
    monkeypatch.setattr(upstream_eplb_state, "move_from_buffer", move_from_buffer)
    move_to_workspace = patch_eplb._wrap_move_to_workspace(original_move)

    with (
        _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as busy,
        _registered_default_policy_model(AscendDeviceType.A2, is_async=True) as idle,
        patch.object(
            upstream_eplb_state,
            "create_eplb_communicator",
            side_effect=lambda **_: SimpleNamespace(owned_expert_buffer=None, set_stream=MagicMock()),
        ),
    ):
        ranks = (busy, idle)
        states, drafts = [], []
        draft_key = hash_config_cached(draft_model_config)
        for controller, target_model, target_config, _ in ranks:
            controller.prepare_load()
            state = controller.state
            draft_model = _LoadRecordingMoE()
            state.add_model(draft_model, draft_model_config, model_name="draft")
            assert controller.maybe_register_model(target_model, target_config)
            assert list(state.model_states) == [draft_key, hash_config_cached(target_config)]
            state.rearrange_event = _CpuEplbEvent()
            for model_state in state.model_states.values():
                model_state.communicator.model_name = model_state.model_name
            states.append(state)
            drafts.append(draft_model)

        with group.install(upstream_rearrange), _run_cpu_eplb_workers(group, states):
            for cycle in (1, 2):
                _record_cpu_rank_load(group, ranks, states, drafts, draft_model_config)
                if cycle == 1:
                    for rank, state in enumerate(states):
                        group.set_rank(rank)
                        draft = state.model_states[draft_key]
                        draft.physical_to_logical_map.copy_(torch.tensor([[1, 0]]))
                        eplb_state.refresh_model_routing_tables(draft, layer_idx=0)
                        assert draft._load_mapping_generation == 1
                        assert draft.expert_load_window.sum().item() == 0

                group.run_on_ranks(states, lambda rank, state: state.rearrange())
                for state in states:
                    draft, target = state.model_states.values()
                    assert draft.rebalanced and target.rebalanced
                    assert target.eplb_stats.global_expert_load_window.sum().item() == 8
                    assert draft.eplb_stats.global_expert_load_window.sum().item() == (0 if cycle == 1 else 4)
                    assert target._skip_next_rebalance_cycle is False

                group.run_on_ranks(
                    states,
                    lambda rank, state, draft_is_stale=cycle == 1: _consume_cpu_eplb_results(
                        rank, state, move_to_workspace, draft_is_stale
                    ),
                )
                for state in states:
                    draft, target = state.model_states.values()
                    assert draft._load_mapping_generation == target._load_mapping_generation == cycle
                    expected_map = [[1, 0]] if cycle == 1 else [[0, 1]]
                    assert (
                        draft.physical_to_logical_map.tolist()
                        == target.physical_to_logical_map.tolist()
                        == expected_map
                    )
                expected_models = ["target"] if cycle == 1 else ["target", "draft", "target"]
                assert policy_calls == transfers == [expected_models, expected_models]

    assert [[value for async_op, value in inputs if not async_op] for inputs in group.ep_cpu_group.inputs] == [
        [[1], [0, 1], [1], [1, 1]],
        [[0], [0, 0], [0], [0, 0]],
    ]
    assert all(sum(async_op for async_op, _ in inputs) >= 4 for inputs in group.ep_cpu_group.inputs)
    assert group.eplb_cpu_group.inputs == [[(False, [1])] * 4] * 2
    assert move_from_buffer.call_count == 6


def test_a5_default_policy_multi_model_commit_preserves_baseline_rearrange(draft_model_config):
    with _registered_default_policy_model(AscendDeviceType.A5, is_async=True) as registered:
        controller, _, target_config, upstream_rearrange = registered
        state = controller.state
        assert state is not None
        target = state.model_states[hash_config_cached(target_config)]
        state.add_model(_LoadRecordingMoE(), draft_model_config, model_name="draft")
        draft = state.model_states[hash_config_cached(draft_model_config)]
        state.expert_rearrangement_step = 2
        controller.prepare_forward(target_config, 8)
        assert state.allgather_record_tensor is not None
        state.allgather_record_tensor.fill_(1)
        state.step()
        assert state._has_fresh_recorded_load is True
        assert state._fresh_load_records is None

        draft.physical_to_logical_map.copy_(torch.tensor([[1, 0]]))
        eplb_state.refresh_model_routing_tables(draft, layer_idx=0)
        assert not hasattr(draft, "_load_mapping_generation")
        state.rearrange()

        upstream_rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
        assert state._fresh_load_records is None
        assert getattr(target, "_skip_next_rebalance_cycle", False) is False
        assert getattr(draft, "_skip_next_rebalance_cycle", False) is False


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
    state.model_states = {"model": SimpleNamespace(rebalanced=False)}

    state.rearrange(rank_mapping={0: 0})

    refresh.assert_not_called()


@pytest.mark.parametrize(
    "device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P]
)
def test_from_mapping_refreshes_final_mapping(monkeypatch, device):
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
    monkeypatch.setattr(eplb_state, "get_current_hardware_profile", lambda: get_hardware_profile(device))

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
    assert getattr(model_state, "_load_mapping_generation", None) == (
        0 if device in (AscendDeviceType.A2, AscendDeviceType.A3) else None
    )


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
    if not vllm_version_is("0.34.0"):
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
    same_node_calls: list[int] = []

    def _same_node(_g, src):
        same_node_calls.append(src)
        return [True, True]

    monkeypatch.setattr(eplb_state, "in_the_same_node_as", _same_node)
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
        assert same_node_calls == [0, 0]
        assert stages[0]._exporter is not None and stages[1]._exporter is not None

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
