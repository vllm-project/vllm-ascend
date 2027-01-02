# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import sys
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb import eplb_state as upstream_eplb_state
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.ascend_forward_context import current_loop_pass, loop_pass
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.eplb import async_transfer, eplb_state
from vllm_ascend.distributed.eplb.async_transfer import transfer_cycle
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator, _HixlSession
from vllm_ascend.distributed.eplb.eplb_state import (
    AscendEplbLayerState,
    AscendEplbModelState,
    AscendEplbState,
)
from vllm_ascend.distributed.eplb.placement import PlacementExporter
from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy, StairPlan


def test_update_mapping_refreshes_ascend_routing_without_replacing_state():
    state = _shutdown_state()
    model_config = MagicMock()
    model_config.compute_hash.return_value = "target"
    model_config.compile_factors.return_value = {"identity": "target"}
    model_state = object()
    state.model_states = {"target": model_state, hash_config_cached(model_config): model_state}
    mapping, events = torch.tensor([[1, 0]], dtype=torch.int32), []
    with (
        patch.object(
            upstream_eplb_state.EplbState, "update_mapping", side_effect=lambda *_: events.append("update")
        ) as u,
        patch.object(eplb_state, "refresh_model_routing_tables", side_effect=lambda *_: events.append("refresh")) as r,
    ):
        state.update_mapping(model_config, mapping)
    u.assert_called_once_with(model_config, mapping)
    r.assert_called_once_with(model_state)
    assert events == ["update", "refresh"] and state.model_states["target"] is model_state


def test_result_readiness_defers_incomplete_transfer(monkeypatch):
    group, works = SimpleNamespace(size=lambda: 2), []
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_state.get_ep_group", lambda: SimpleNamespace(cpu_group=group)
    )

    def all_reduce(flag, *, group, async_op):
        assert group.size() == 2 and async_op
        if flag.item():
            flag.fill_(2)
        work = SimpleNamespace(wait=MagicMock())
        works.append(work)
        return work

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    state, ms = _shutdown_state(), SimpleNamespace(pending_result=None)
    assert not state._all_ranks_result_ready(ms)
    ms.pending_result = object()
    assert not state._all_ranks_result_ready(ms)
    assert state._all_ranks_result_ready(ms)
    assert len(works) == 2 and all(w.wait.call_count == 1 for w in works)
    assert not hasattr(ms, "_eplb_ready_work") and not hasattr(ms, "_eplb_ready_flag")
    assert ms._eplb_foreground_wait_ms >= 0 and (ms._eplb_migration_span_steps, ms._eplb_migration_deferred_steps) == (
        3,
        2,
    )


def test_configured_policy_and_drain_async_basics(monkeypatch):
    policy = StairEplbPolicy(StairConfig())
    state = _shutdown_state()
    state._configured_policy = policy
    assert state.create_policy() is policy and "stair" not in upstream_eplb_state.EPLB_POLICIES

    consumed = MagicMock()
    ms = SimpleNamespace(
        rebalanced=True,
        model=SimpleNamespace(num_moe_layers=3),
        communicator=SimpleNamespace(),
        pending_result=SimpleNamespace(layer_idx=0, is_last_result=True, consumed_event=consumed),
    )
    state.async_worker = SimpleNamespace(is_alive=lambda: True)
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=False)
    state.ft_reset_epoch, state.model_states = 0, {"model": ms}
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(cpu_group=SimpleNamespace(size=lambda: 1)))
    AscendEplbState.drain_async(state)
    assert not ms.rebalanced and ms.pending_result is None
    consumed.record.assert_called_once_with()

    dead = SimpleNamespace(
        is_async=True,
        async_worker=SimpleNamespace(is_alive=lambda: False),
        model_states={"model": SimpleNamespace(rebalanced=True, pending_result=None)},
    )
    with pytest.raises(RuntimeError, match="background worker terminated"):
        AscendEplbState.drain_async(dead)


def test_layer_state_builds_routing_table_and_preserves_captured_tensor(monkeypatch):
    old_rt, new_rt = torch.full((2, 2), -1, dtype=torch.int32), torch.tensor([[0, 3], [2, 1]], dtype=torch.int32)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=1, world_size=2))
    monkeypatch.setattr(eplb_state, "build_expert_replica_routing_table", MagicMock(side_effect=[old_rt, new_rt]))
    layer_state = AscendEplbLayerState()
    layer_state.set_layer_state(
        0,
        torch.zeros((1, 4), dtype=torch.int32),
        torch.tensor([[[0, 2], [1, 3]]], dtype=torch.int32),
        torch.tensor([[2, 2]], dtype=torch.int32),
    )
    captured = layer_state.expert_replica_routing_table
    layer_state.refresh_expert_replica_routing_table()
    assert captured is old_rt and layer_state.expert_replica_routing_table is captured
    torch.testing.assert_close(captured, new_rt)


def _refresh_model_state(physical, snapshot, *, moe_layers=None):
    return SimpleNamespace(
        model=SimpleNamespace(moe_layers=moe_layers if moe_layers is not None else []),
        physical_to_logical_map=physical,
        _allgather_physical_map=snapshot,
        expert_load_pass=torch.ones_like(physical, dtype=torch.float32),
        expert_load_window=torch.ones((2, *physical.shape), dtype=torch.float32),
        _load_mapping_generation=0,
    )


def test_a5_common_table_refreshes_in_place_and_invalidates_only_changed_layout(monkeypatch):
    monkeypatch.setattr(eplb_state, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=1, world_size=2))
    layer_state = AscendEplbLayerState()
    layer_state.set_layer_state(
        0, torch.zeros((1, 4), dtype=torch.int32), torch.tensor([[[0, 2], [1, 3]]]), torch.tensor([[2, 2]])
    )
    common, ranked = layer_state.allgather_expert_replica_routing_table, layer_state.expert_replica_routing_table
    assert common is not None and ranked is not None and common[0].tolist() == [0, 3] and ranked[0].tolist() == [2, 1]
    physical = torch.tensor([[0, 1, 0, 1]])
    ms = _refresh_model_state(physical, physical.clone(), moe_layers=[SimpleNamespace(eplb_state=layer_state)])
    eplb_state.refresh_model_routing_tables(ms)
    assert ms.expert_load_window.sum() == 8
    physical.copy_(torch.tensor([[1, 0, 0, 1]]))
    layer_state.logical_to_physical_map.copy_(torch.tensor([[1, 2], [0, 3]]))
    eplb_state.refresh_model_routing_tables(ms)
    assert layer_state.allgather_expert_replica_routing_table is common and common[0].tolist() == [1, 3]
    assert ms.expert_load_pass.sum() == ms.expert_load_window.sum() == 0 and ms._load_mapping_generation == 1


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_add_model_snapshots_the_placement_on_every_profile(monkeypatch, device):
    monkeypatch.setattr(eplb_state, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(upstream_eplb_state.EplbState, "add_model", lambda *_, **__: None)
    model_config = MagicMock()
    model_config.compute_hash.return_value = "target"
    model_config.compile_factors.return_value = {"identity": "target"}
    physical = torch.tensor([[0, 1, 0, 1]])
    state = _shutdown_state()
    state._configured_policy = None
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(policy="default"))
    ms = SimpleNamespace(physical_to_logical_map=physical)
    state.model_states = {"target": ms, hash_config_cached(model_config): ms}
    monkeypatch.setattr(AscendEplbState, "uses_custom_load_stats", property(lambda _: False))
    state.add_model(object(), model_config)
    snapshot = ms._allgather_physical_map
    torch.testing.assert_close(snapshot, physical)
    assert snapshot is not physical


@pytest.mark.parametrize("old_w,new_w,changed", [(4, 4, True), (4, 6, True), (6, 4, True)])
def test_refresh_invalidates_history_on_change_or_elastic_width(old_w, new_w, changed):
    physical = torch.tensor([[1, 0, 0, 1]]) if old_w == new_w else torch.zeros(1, new_w, dtype=torch.long)
    snapshot = torch.tensor([[0, 1, 0, 1]]) if old_w == new_w else torch.zeros(1, old_w, dtype=torch.long)
    ms = _refresh_model_state(physical, snapshot)
    eplb_state.refresh_model_routing_tables(ms)
    torch.testing.assert_close(ms._allgather_physical_map, physical)
    assert not ms.expert_load_pass.any() and not ms.expert_load_window.any() and ms._load_mapping_generation == 1
    ms.expert_load_window.fill_(1)
    eplb_state.refresh_model_routing_tables(ms)
    assert ms.expert_load_window.sum() == ms.expert_load_window.numel() and ms._load_mapping_generation == 1


def test_async_allgather_refresh_invalidates_history_without_comparing_device_maps(monkeypatch):
    physical, snapshot = torch.tensor([[1, 0], [0, 1]]), torch.tensor([[0, 1], [0, 1]])
    layers = [AscendEplbLayerState(), AscendEplbLayerState()]
    refreshes = [MagicMock(), MagicMock()]
    for layer, refresh in zip(layers, refreshes):
        monkeypatch.setattr(layer, "refresh_expert_replica_routing_table", refresh)
    ms = _refresh_model_state(physical, snapshot, moe_layers=[SimpleNamespace(eplb_state=layer) for layer in layers])
    with patch.object(torch, "equal", side_effect=AssertionError("device map comparison synchronizes")):
        eplb_state.refresh_model_routing_tables(ms, layer_idx=0)
    refreshes[0].assert_called_once_with()
    refreshes[1].assert_not_called()
    assert ms._allgather_physical_map is snapshot
    torch.testing.assert_close(snapshot, physical)
    assert not ms.expert_load_pass.any() and not ms.expert_load_window.any() and ms._load_mapping_generation == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_rearrange_refreshes_routing_only_in_sync_mode(monkeypatch, is_async):
    sentinel, model_states = object(), {"model": object()}

    def upstream_rearrange(self, is_profile=False, rank_mapping=None, use_last_expert_load=False):
        assert not is_profile and rank_mapping == {0: 0} and not use_last_expert_load
        return sentinel

    refresh = MagicMock()
    monkeypatch.setattr(upstream_eplb_state.EplbState, "rearrange", upstream_rearrange)
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", refresh)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: SimpleNamespace(cpu_group=object()))
    state = _shutdown_state()
    state.is_async, state.ft_reset_epoch, state.model_states = is_async, 0, model_states
    assert state.rearrange(rank_mapping={0: 0}) is sentinel
    if is_async:
        refresh.assert_not_called()
    else:
        refresh.assert_called_once_with(model_states["model"])


def test_elastic_from_mapping_uses_ascend_model_state(monkeypatch):
    monkeypatch.setattr(torch, "Event", MagicMock)
    group = SimpleNamespace(world_size=2)
    for mod in (eplb_state, upstream_eplb_state):
        monkeypatch.setattr(mod, "get_ep_group", lambda: group)
    monkeypatch.setattr(upstream_eplb_state, "get_eplb_group", lambda: group)
    monkeypatch.setattr(upstream_eplb_state, "copy_rows", MagicMock())
    monkeypatch.setattr(
        AscendEplbState, "create_model_communicator", lambda *a, **kw: SimpleNamespace(owned_expert_buffer=None)
    )
    monkeypatch.setattr(AscendEplbState, "create_policy", lambda _: object())
    model_config = MagicMock(model="target")
    model_config.compute_hash.return_value = "target"
    model_config.compile_factors.return_value = {"identity": "target"}
    model = SimpleNamespace(
        num_logical_experts=2,
        num_routed_experts=2,
        num_redundant_experts=0,
        num_physical_experts=2,
        num_local_physical_experts=1,
        num_moe_layers=1,
        moe_layers=[],
        set_eplb_state=MagicMock(),
        expert_weights=[[torch.ones(1, 2)]],
    )
    config = SimpleNamespace(
        enable_elastic_ep=True,
        elastic_ep_max_dp_size=2,
        data_parallel_size=2,
        num_ubatches=1,
        eplb_config=SimpleNamespace(
            policy="default",
            use_async=True,
            rebalance=True,
            window_size=2,
            initial_placement=None,
            step_interval=8,
            communicator="torch_gloo",
        ),
    )
    mapping = torch.tensor([[1, 0]])
    state = AscendEplbState.from_mapping(model, model_config, torch.device("cpu"), config, mapping)
    restored = state.model_states[hash_config_cached(model_config)]
    assert isinstance(restored, AscendEplbModelState)
    torch.testing.assert_close(restored.physical_to_logical_map, mapping)
    torch.testing.assert_close(restored._allgather_physical_map, mapping)


def test_from_mapping_refreshes_and_validates_release_count(monkeypatch):
    model_state = SimpleNamespace(physical_to_logical_map=torch.zeros(1, 4, dtype=torch.int32))
    refresh = MagicMock()
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", refresh)
    cfg = SimpleNamespace(eplb_config=SimpleNamespace(policy="default"))

    def main_from_mapping(cls, **kwargs):
        state = cls.__new__(cls)
        state.model_states = {"model": model_state}
        return state

    monkeypatch.setattr(upstream_eplb_state.EplbState, "from_mapping", classmethod(main_from_mapping))
    state = AscendEplbState.from_mapping(
        model=object(),
        model_config=object(),
        device=torch.device("cpu"),
        parallel_config=cfg,
        expanded_physical_to_logical=torch.zeros(1),
    )
    assert isinstance(state, AscendEplbState)
    refresh.assert_called_once_with(model_state)

    seen = []

    def release_from_mapping(
        cls, model, model_config, device, parallel_config, expanded_physical_to_logical, num_valid_physical_experts
    ):
        seen.append(num_valid_physical_experts)
        st = cls.__new__(cls)
        st.model_states = {}
        return st

    monkeypatch.setattr(upstream_eplb_state.EplbState, "from_mapping", classmethod(release_from_mapping))
    AscendEplbState.from_mapping(
        model=object(),
        model_config=object(),
        device=torch.device("cpu"),
        parallel_config=cfg,
        expanded_physical_to_logical=torch.zeros((1, 2)),
        num_valid_physical_experts=1,
    )
    assert seen == [1]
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


def _shutdown_state():
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state._suspended = False
    state.async_worker_stop = threading.Event()
    state.is_async = True
    state.async_worker = None
    state.model_states = {}
    return state


@pytest.mark.parametrize("entry", ["stop_async_loop", "close"])
def test_close_wakes_idle_worker_without_fake_device_event(entry, monkeypatch):
    state = _shutdown_state()
    monkeypatch.setattr(async_worker, "get_eplb_group", MagicMock())
    waiting = threading.Event()

    def idle_wait(*args, **kwargs):
        waiting.set()
        state.async_worker_stop.wait(timeout=0.1)
        return False

    state.rearrange_event = MagicMock(wait_for_record=idle_wait, wait=idle_wait)
    state.async_worker = threading.Thread(
        target=async_worker.transfer_run_periodically, args=(state, None), daemon=True
    )
    state.async_worker.start()
    assert waiting.wait(timeout=5)
    getattr(state, entry)()
    assert state.async_worker is None
    assert state._suspended == (entry == "close")
    state.rearrange_event.record.assert_not_called()
    state.rearrange_event.wait_on_device.assert_not_called()


def test_close_failure_and_repeat_close_are_fatal():
    state = _shutdown_state()
    comm = MagicMock(spec=AscendHixlEplbCommunicator)
    session = MagicMock(spec=_HixlSession)
    session._error = None
    session.close.side_effect = RuntimeError("still bound")
    state._hixl_session, state.model_states = session, {"model": SimpleNamespace(communicator=comm)}
    with pytest.raises(SystemExit, match="worker must terminate"):
        state.close()
    assert state.model_states["model"].communicator is comm and state._suspended

    state2, err = _shutdown_state(), RuntimeError("still bound")
    state2._close_error, state2.model_states = err, {"model": SimpleNamespace(communicator=comm)}
    with pytest.raises(SystemExit, match="worker must terminate") as exc:
        state2.close()
    assert exc.value.__cause__ is err and state2._hixl_session is None


def test_hixl_initializes_all_models_before_starting_the_async_worker(monkeypatch):
    state, group = _shutdown_state(), object()
    draft, main = (AscendHixlEplbCommunicator.__new__(AscendHixlEplbCommunicator) for _ in range(2))
    draft._cpu_group = main._cpu_group = group
    state.model_states = {"draft": SimpleNamespace(communicator=draft), "main": SimpleNamespace(communicator=main)}
    session = MagicMock(spec=_HixlSession)
    session._error = None
    factory = MagicMock(return_value=session)
    monkeypatch.setattr(eplb_state, "_HixlSession", factory)
    calls: list[tuple[str, list[str] | None]] = []
    session.initialize.side_effect = lambda models: calls.append(("initialize", list(models)))
    monkeypatch.setattr(upstream_eplb_state.EplbState, "start_async_loop", lambda *_: calls.append(("start", None)))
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
    assert session.close.call_count == 2

    # Initialization failure must never start the async worker.
    fail_state = _shutdown_state()
    fail_comm = AscendHixlEplbCommunicator.__new__(AscendHixlEplbCommunicator)
    fail_comm._cpu_group = object()
    fail_state.model_states = {"main": SimpleNamespace(communicator=fail_comm)}
    fail_session = MagicMock(spec=_HixlSession)
    fail_session.initialize.side_effect = RuntimeError("registration failed")
    monkeypatch.setattr(eplb_state, "_HixlSession", MagicMock(return_value=fail_session))
    with (
        patch.object(upstream_eplb_state.EplbState, "start_async_loop") as start,
        pytest.raises(RuntimeError, match="registration failed"),
    ):
        fail_state.start_async_loop()
    start.assert_not_called()
    assert fail_state._hixl_session is fail_session


@pytest.mark.parametrize("mode", ["worker_dead", "session_failed"])
@pytest.mark.parametrize("entry", ["step", "ready", "close"])
def test_hixl_fatal_foreground_exits_before_releasing_or_reusing_storage(mode, entry):
    state = _shutdown_state()
    session = MagicMock(spec=_HixlSession)
    preset_err = RuntimeError("HIXL transfer failed") if mode == "session_failed" else None
    session._error, session._usable = preset_err, True
    state._hixl_session = session
    if mode == "worker_dead":
        state.async_worker = SimpleNamespace(is_alive=lambda: False)
        state.model_states = {"main": SimpleNamespace(rebalanced=False, pending_result=None)}
    with pytest.raises(SystemExit, match="worker must terminate") as fatal:
        if entry == "step":
            state.step()
        elif entry == "ready":
            state._all_ranks_result_ready(object())
        else:
            state.close()
    if mode == "worker_dead":
        assert "background worker terminated" in str(fatal.value.__cause__)
        assert session._error is fatal.value.__cause__ and not session._usable
    else:
        assert fatal.value.__cause__ is preset_err and state._hixl_session is session
    session.close.assert_not_called()


def test_placement_export_setup_and_pp_stitching(monkeypatch, tmp_path: Path):
    """Verify placement export setup validation, PP endpoint stitching, and ratio-gated target/draft writes."""
    rank0_path, rank2_path = tmp_path / "rank0" / "placement.json", tmp_path / "rank2" / "placement.json"
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    s0 = _shutdown_state()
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
        st = _shutdown_state()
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
        ep = gathered[0]["endpoint"]
        assert stages[0]._exporter._listener.getsockname()[:2] == (ep[0], ep[1])
        probe = PlacementExporter(ep_size=1, pp_rank=1, pp_size=2, is_stage_leader=True, path=None)
        probe.configure_pp_stages(
            [{"pp_rank": 0, "target": None, "draft": None, "endpoint": ("10.0.0.5", ep[1], ep[2])}]
        )
        assert probe._endpoint == ("10.0.0.5", ep[1])

        def eval_stage(idx: int, target_ratio: float, draft_ratio: float | None = None) -> None:
            def fake_stats(ms, _steps=None):
                if ms is stages[idx].model_states.get("t"):
                    return (target_ratio, 1)
                return (draft_ratio, 1) if ms is stages[idx].model_states.get("d") and draft_ratio is not None else None

            monkeypatch.setattr(stages[idx], "_compute_model_window_ratio_stats", fake_stats)
            stages[idx]._maybe_evaluate_and_export_placement()

        eval_stage(1, 1.8, 1.5)
        assert stages[0]._exporter.min_peak_to_mean_ratio is None
        eval_stage(0, 1.4)
        assert stages[0]._exporter.min_peak_to_mean_ratio == pytest.approx(1.6) and not rank0_path.exists()

        stages[0].model_states["t"]._placement_export_map.copy_(torch.tensor([[1, 0]]))
        stages[0]._exporter.mark_committed("target")
        stages[1].model_states["t"]._placement_export_map.copy_(torch.tensor([[0, 1]]))
        stages[1]._exporter.mark_committed("target")
        eval_stage(1, 1.5, 1.6)
        eval_stage(0, 1.9)
        assert not rank0_path.exists()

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
    path, improved_map, loads = tmp_path / "placement.json", torch.tensor([[0, 2, 1, 0]]), [90.0, 10.0]

    def fake_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None):
        if tensor.dtype == torch.int32:
            tensor.fill_(1)
        elif op == torch.distributed.ReduceOp.MAX:
            tensor.fill_(max(loads))
        else:
            tensor.fill_(sum(loads))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: SimpleNamespace(rank_in_group=ep_rank, world_size=2))
    monkeypatch.setattr(
        eplb_state, "get_eplb_group", lambda: SimpleNamespace(cpu_group=object(), device_group=object())
    )
    monkeypatch.setattr(eplb_state, "all_reduce", fake_reduce)
    monkeypatch.setattr(upstream_eplb_state.EplbState, "rearrange", lambda *a, **kw: None)
    monkeypatch.setattr(eplb_state, "refresh_model_routing_tables", MagicMock())

    ms = SimpleNamespace(
        model=SimpleNamespace(num_logical_experts=3, num_physical_experts=4, num_moe_layers=1),
        physical_to_logical_map=torch.tensor([[0, 1, 0, 2]]),
        expert_load_window=torch.tensor([[[1, 1, 1, 1]], [[0, 0, 0, 0]]], dtype=torch.int64),
        _placement_export_map=torch.tensor([[0, 1, 0, 2]]),
    )
    state = _shutdown_state()
    state.ft_reset_epoch = state._load_stats_epoch = 0
    state.is_async, state.policy, state.expert_load_window_size = False, None, 2
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    monkeypatch.setattr(state, "_has_global_fresh_recorded_load", lambda: True)
    state.enable_placement_export(str(path))
    exporter = state._exporter
    assert exporter is not None
    state.model_states["t"], state._placement_model_roles = ms, {"t": "target"}
    state._initialize_load_stats_state(ms)
    state._num_recorded_load_steps = 1
    state._local_load_collection_mask[0] = int(ep_rank == 0)
    state._physical_load_sample_slots[0] = 0 if ep_rank == 0 else -1

    state.rearrange()
    assert exporter.min_peak_to_mean_ratio == pytest.approx(1.8) and not path.exists()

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


def test_loop_pass_nesting_scoping_and_exception_cleanup():
    assert current_loop_pass() is None
    with loop_pass(0):
        assert current_loop_pass() is None

    outer, inner = _loop_context(), _loop_context()
    with override_forward_context(outer):
        assert current_loop_pass() is None
        with loop_pass(0):
            assert current_loop_pass() == 0
            with loop_pass(1):
                assert current_loop_pass() == 1
            with override_forward_context(inner):
                assert current_loop_pass() is None
                with loop_pass(2):
                    assert current_loop_pass() == 2
            assert current_loop_pass() == 0
        assert current_loop_pass() is None
        with pytest.raises(ValueError, match="boom"), loop_pass(0):
            raise ValueError("boom")
        assert current_loop_pass() is None
    assert outer.additional_kwargs["loop_pass"] is None


def _dummy_batch_state(*, recording: bool | None):
    state = _shutdown_state()
    state.parallel_config = SimpleNamespace(
        enable_elastic_ep=False,
        eplb_config=SimpleNamespace(log_balancedness=False, log_balancedness_interval=1),
    )
    state.device, state.is_async = torch.device("cpu"), False
    state.policy = StairEplbPolicy(StairConfig())
    state.expert_rearrangement_step, state.expert_rearrangement_step_interval = 1, 2
    state.expert_load_window_step, state.expert_load_window_size = 1, 2
    state.should_record_tensor = state.allgather_record_tensor = None
    model_state = SimpleNamespace(
        model=SimpleNamespace(num_moe_layers=1), _load_mapping_generation=0, _observed_load_mapping_generation=0
    )
    state.model_states = {"model": model_state}
    state.ft_reset_epoch = state._load_stats_epoch = 0
    state._should_record_value, state._has_fresh_recorded_load = recording, False
    state._initialize_load_stats_state(model_state)
    return state


@pytest.mark.parametrize(
    ("recording", "allgather", "expected_dummy", "expected_mask", "expected_slot"),
    [
        (True, False, False, 1, 1),
        (False, False, True, 0, -1),
        (None, False, True, 0, -1),
        (True, True, True, 0, -1),
    ],
)
def test_dummy_step_record_gate_and_allgather_contract(
    recording, allgather, expected_dummy, expected_mask, expected_slot
):
    state = _dummy_batch_state(recording=recording)
    if allgather:
        state.allgather_record_tensor = torch.tensor(0)
    with patch.object(upstream_eplb_state.EplbState, "step") as upstream_step:
        state.step(is_dummy=True)
    assert upstream_step.call_args.kwargs["is_dummy"] is expected_dummy
    assert int(state._local_load_collection_mask[0]) == expected_mask
    assert int(state._physical_load_sample_slots[0]) == expected_slot
    assert state._has_fresh_recorded_load is False
    if not expected_dummy:
        assert state._load_stats_window_write_index == 1


def test_drain_async_keeps_unfinished_readiness_work():
    state = _shutdown_state()
    state.async_worker = SimpleNamespace(is_alive=lambda: True)
    state.ft_reset_epoch = 0
    state.async_worker_fatal_error = state.async_worker_error = state.async_worker_recoverable_error = None
    work, flag = SimpleNamespace(wait=MagicMock(return_value=False)), object()
    ms = SimpleNamespace(rebalanced=True, pending_result=None, _eplb_ready_work=work, _eplb_ready_flag=flag)
    state.model_states = {"model": ms}
    with pytest.raises(TimeoutError, match="readiness vote"):
        AscendEplbState.drain_async(state)
    assert ms._eplb_ready_work is work and ms._eplb_ready_flag is flag


@pytest.mark.parametrize(
    ("close_error", "worker_stays_alive", "expected_error", "match"),
    [
        (None, False, None, None),
        (RuntimeError("process close failed"), False, RuntimeError, "process close failed"),
        (None, True, TimeoutError, "could not be stopped"),
    ],
)
def test_stop_async_loop(close_error, worker_stays_alive, expected_error, match):
    state = _shutdown_state()
    policy_process, policy = MagicMock(), MagicMock()
    if close_error is not None:
        policy_process.close.side_effect = close_error
    observed_pp, alive = [], {"value": True}

    def join(timeout=None):
        observed_pp.append(state.policy_process)
        if not worker_stays_alive:
            alive["value"] = False

    worker = SimpleNamespace(is_alive=lambda: alive["value"], join=MagicMock(side_effect=join))
    state.async_worker, state.policy_process, state.policy = worker, policy_process, policy
    ms = SimpleNamespace(rebalanced=True, pending_result=object())
    state.model_states = {"model": ms}

    if expected_error is None:
        AscendEplbState.stop_async_loop(state, timeout=0.25)
    else:
        with pytest.raises(expected_error, match=match):
            AscendEplbState.stop_async_loop(state, timeout=0.25)

    worker.join.assert_called_once_with(timeout=0.25)
    policy_process.close.assert_called_once_with()
    policy.close.assert_called_once_with()
    assert observed_pp == [policy_process] and state.policy_process is None
    if worker_stays_alive:
        assert state.async_worker is worker and ms.rebalanced
    else:
        assert state.async_worker is None and not ms.rebalanced and ms.pending_result is None


def test_rearrange_saved_load_profile_and_startup_guards(monkeypatch):
    sentinel, calls = object(), []

    def fake_rearrange(self, is_profile=False, rank_mapping=None, use_last_expert_load=False):
        calls.append((is_profile, rank_mapping, use_last_expert_load))
        return sentinel

    monkeypatch.setattr(upstream_eplb_state.EplbState, "rearrange", fake_rearrange)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: SimpleNamespace(cpu_group=object()))
    state = _shutdown_state()
    state.static_mode, state.ft_reset_epoch, state._load_stats_epoch, state._has_fresh_recorded_load = False, 2, 2, True
    state.parallel_config = SimpleNamespace(enable_elastic_ep=True)
    state.policy = SimpleNamespace(prepare_local_load_stats=lambda *_: None)
    state.collect_global_load_stats = MagicMock()
    assert state.rearrange(use_last_expert_load=True) is sentinel
    assert calls == [(False, None, True)]
    state.collect_global_load_stats.assert_not_called()
    if eplb_state.vllm_version_is("0.36.0"):
        assert state.rearrange_epoch == 2

    # Profile rearrange must not read the EPLB group or touch async publication.
    monkeypatch.setattr(eplb_state, "get_eplb_group", MagicMock(side_effect=AssertionError("must not read EPLB group")))
    prof = _shutdown_state()
    prof.static_mode = False
    prof.rearrange(is_profile=True)
    assert calls[-1] == (True, None, False) and not hasattr(prof, "rearrange_epoch")

    # Stale load sampling epoch clears freshness; fail-closed wait error marks HIXL session.
    state.ft_reset_epoch = 3
    state._sync_load_sampling_epoch()
    assert state._load_stats_epoch == 3 and state._has_fresh_recorded_load is False

    err = RuntimeError("device wait failed")
    session = SimpleNamespace(_error=None, _usable=True)
    recorded = threading.Event()
    adapter = eplb_state._FailClosedRearrangeEvent(
        SimpleNamespace(wait_on_device=MagicMock(side_effect=err), _recorded=recorded),
        SimpleNamespace(_hixl_session=session),
    )
    adapter.ensure_unrecorded()
    recorded.set()
    with pytest.raises(RuntimeError, match="consumed by wait"):
        adapter.ensure_unrecorded()
    with pytest.raises(RuntimeError, match="device wait failed"):
        adapter.wait_on_device(None)
    assert session._error is err and session._usable is False

    with pytest.raises(ValueError, match="enable_migration_batching"):
        AscendEplbState(
            SimpleNamespace(eplb_config=SimpleNamespace(enable_migration_batching=True)), torch.device("cpu")
        )


_requires_gloo = pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")


def _run_two_ranks(entrypoint, *args) -> None:
    start_method = "spawn" if sys.platform == "win32" else "fork"
    torch.multiprocessing.start_processes(entrypoint, args=args, nprocs=2, start_method=start_method)


def _init_two_rank_group(rank: int, path: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )


def _two_rank_cycle_state(*, num_layers: int = 1, ft: bool = True):
    model = AscendEplbModelState.__new__(AscendEplbModelState)
    model.model_name = "target"
    model.model = SimpleNamespace(
        num_physical_experts=2, num_expert_groups=1, expert_weights=[[] for _ in range(num_layers)]
    )
    model.communicator = SimpleNamespace(set_stream=lambda stream: None)
    model.physical_to_logical_map = torch.tensor([[0, 1]] * num_layers)
    model.logical_to_physical_map = torch.empty((num_layers, 2, 1), dtype=torch.long)
    model.logical_replica_count = torch.ones((num_layers, 2), dtype=torch.long)
    model.expert_buffer, model.pending_result, model.rebalanced = [], None, True
    model._load_mapping_generation, model.eplb_stats = 0, object()
    state = _shutdown_state()
    state.model_states = {"target": model}
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=ft)
    state._rank_node_ids = np.array([0, 0])
    state.rearrange_event = MagicMock()
    state.ft_reset_epoch = state._load_stats_epoch = 0
    state.async_worker_recoverable_error = None
    return state, model


def _stair_stats(model):
    return AscendEplbStats(
        torch.ones(1, 1, 2), 2, 1, 1, 2, np.ones(1), model._load_mapping_generation, np.array([1.2]), np.array([0, 0])
    )


def _gloo_ack(model, rank: int, *, reset_state=None):
    class _Ack:
        def wait(self, stream=None, timeout=None):
            if reset_state is not None:
                if rank == 1:
                    reset_state.ft_reset_epoch += 1
                    model.rebalanced = False
                model.pending_result = None
            else:
                model._move_to_workspace(rank)
            return True

        def record(self):
            if reset_state is None:
                assert model.pending_result is None

    return _Ack


def _run_ft_readiness_rank(rank: int, path: str) -> None:
    _init_two_rank_group(rank, path)
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD, cpu_all_reduce_=dist.all_reduce)

        def fresh():
            st = _shutdown_state()
            st.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
            st.ft_reset_epoch = 1
            st.async_worker_fatal_error = st.async_worker_recoverable_error = st.async_worker_error = None
            return st, SimpleNamespace(pending_result=object(), rebalanced=True)

        with (
            patch.object(eplb_state, "get_ep_group", return_value=group),
            patch.object(eplb_state._eplb_state, "get_ep_group", return_value=group),
        ):
            # 1. Recoverable error, fatal worker exit, and drain_async error propagation.
            for mode in ("one_rank_error", "fatal_exit", "drain_recoverable_error"):
                state, model = fresh()
                if rank == 0:
                    model.pending_result = None
                    err: RuntimeError | None = RuntimeError("transfer failed")
                    if mode == "fatal_exit":
                        state.async_worker = SimpleNamespace(is_alive=lambda: False)
                        state.async_worker_fatal_error = err
                    else:
                        state.async_worker_recoverable_error = (err, state.ft_reset_epoch)
                    state.async_worker_error = err
                if mode == "drain_recoverable_error":
                    model.pending_result = None
                    state.model_states = {"model": model}
                    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                        state.drain_async()
                else:
                    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                        state._all_ranks_result_ready(model)

            # 2. Reset between pipelined readiness votes discards stale result cleanly.
            state, model = fresh()
            state._all_ranks_result_ready(model)
            state.ft_reset_epoch += 1
            model.pending_result = None
            assert not state._all_ranks_result_ready(model)
            model.pending_result = object()
            assert state._all_ranks_result_ready(model)

            # 3. Release 0.36.0 recoverable error recovery + device-wait failure propagation.
            with patch.object(eplb_state, "vllm_version_is", lambda v: v == "0.36.0"):
                state, model = fresh()
                if rank == 0:
                    model.pending_result = None
                    state.async_worker_recoverable_error = (RuntimeError("transfer failed"), state.ft_reset_epoch)
                with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                    state._all_ranks_result_ready(model)
                state.ft_reset_epoch += 1
                model.pending_result = object()
                assert state._all_ranks_result_ready(model)

                state, model = fresh()
                state.rearrange_epoch, state.rearrange_cpu_group = state.ft_reset_epoch, None
                err = RuntimeError("device wait failed") if rank == 0 else None
                wait_ev = SimpleNamespace(
                    _recorded=SimpleNamespace(is_set=lambda: False, wait=lambda timeout=None: True),
                    record=lambda: None,
                    wait=lambda stream=None, timeout=None: (_ for _ in ()).throw(err) if err is not None else True,
                )
                adapter = eplb_state._ReleaseRearrangeEvent(wait_ev, state)
                adapter.record()
                if rank == 0:
                    model.pending_result = None
                    with pytest.raises(RuntimeError, match="device wait failed"):
                        adapter.wait(stream=None, timeout=0.1)
                    assert state.async_worker_recoverable_error == (err, state.ft_reset_epoch)
                else:
                    assert adapter.wait(stream=None, timeout=0.1) is True
                with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                    state._all_ranks_result_ready(model)
    finally:
        dist.destroy_process_group()


def _check_gloo_reset_and_stop(group, rank: int) -> None:
    state, model = _two_rank_cycle_state()
    stats, stage = PreparedLoadStats(torch.ones(1, 1, 2), np.ones(1)), async_transfer._stage_inputs

    def reset():
        state.ft_reset_epoch += 1
        model.rebalanced = False

    def copy_inputs(*args):
        res = stage(*args)
        if rank == 0 and phase == "staging":
            reset()
        return res

    def plan(snapshot, mapping):
        assert snapshot.cpu_group is group.cpu_group
        if rank == 0 and phase == "planning":
            reset()
        return mapping.flip(1)

    state.policy = SimpleNamespace(rebalance_experts=plan)
    with (
        patch.object(async_transfer, "_stage_inputs", copy_inputs),
        patch.object(async_worker, "CpuGpuEvent", _gloo_ack(model, rank)),
        patch.object(async_worker, "transfer_layer", return_value=None) as transfer,
        patch.object(eplb_state._eplb_state, "move_from_buffer"),
        patch.object(eplb_state, "refresh_model_routing_tables"),
    ):
        for phase in ("readiness", "staging", "planning", "recover"):
            state._load_stats_epoch = state.ft_reset_epoch
            state.publish_async_load_stats({"target": stats})
            if rank == 0 and phase == "readiness":
                reset()
            transfer_cycle(state, MagicMock(), state.rearrange_epoch, state.rearrange_cpu_group)
            assert model.pending_result is None and not model.rebalanced
            if phase != "recover":
                transfer.assert_not_called()
                if rank == 1:
                    reset()
            else:
                transfer.assert_called_once()
                assert model.num_committed_layers == 1
                torch.testing.assert_close(model.physical_to_logical_map, torch.tensor([[1, 0]]))

    stop_state, stop_model = _two_rank_cycle_state()
    stop_state.async_worker_stop.set()
    with patch.object(async_worker, "transfer_layer") as transfer:
        transfer_cycle(stop_state, MagicMock(), 0, group.cpu_group)
        transfer.assert_not_called()
    assert not stop_model.rebalanced


def _check_gloo_planning_failures(group, rank: int) -> None:
    def fail_on_rank0(call, msg):
        def wrapped(*args, **kwargs):
            if rank == 0:
                raise RuntimeError(msg)
            return call(*args, **kwargs)

        return wrapped

    for unchanged in (True, False):
        state, model = _two_rank_cycle_state()
        model.eplb_stats = object()
        target = model.physical_to_logical_map if unchanged else model.physical_to_logical_map.flip(1)

        def planner(*_a, target=target):
            if rank == 0:
                raise EplbPolicyProcessError("planner exited")
            return target.clone()

        with (
            patch.object(async_worker, "run_rebalance_experts", planner),
            pytest.raises(EplbPolicyProcessError, match="at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), 0, group.cpu_group)

    for ft in (False, True):
        state, model = _two_rank_cycle_state(ft=ft)
        policy = StairEplbPolicy(StairConfig())
        state.policy, model.eplb_stats = policy, _stair_stats(model)
        with (
            patch.object(policy, "_plan_in_subprocess", fail_on_rank0(policy._plan_in_subprocess, "planner failed")),
            pytest.raises(RuntimeError, match="planning failed on at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), 0, group.cpu_group)
        assert model.pending_result is None

        for stage_name in ("staging", "prepare", "set_stream"):
            state, model = _two_rank_cycle_state(ft=ft)
            policy = StairEplbPolicy(StairConfig())
            state.policy, model.eplb_stats = policy, _stair_stats(model)
            obj, attr = {
                "staging": (async_transfer, "_stage_inputs"),
                "prepare": (policy, "prepare_worker_rebalance"),
                "set_stream": (model.communicator, "set_stream"),
            }[stage_name]
            expected = (
                "set_stream failed"
                if stage_name == "set_stream" and rank == 0
                else "planning failed on at least one rank"
            )
            with (
                patch.object(obj, attr, fail_on_rank0(getattr(obj, attr), f"{stage_name} failed")),
                patch.object(
                    policy, "plan_sharded_rebalance", side_effect=AssertionError("entered collective")
                ) as coll,
                pytest.raises(RuntimeError, match=expected),
            ):
                transfer_cycle(state, MagicMock(), 0, group.cpu_group)
            coll.assert_not_called()
            assert model.pending_result is None

    state, model = _two_rank_cycle_state()
    model.eplb_stats = object()
    with (
        patch.object(async_worker, "run_rebalance_experts", lambda *_a: model.physical_to_logical_map.flip(1)),
        patch.object(
            async_transfer,
            "_prepare_commit_maps",
            fail_on_rank0(async_transfer._prepare_commit_maps, "mapping preparation failed"),
        ),
        pytest.raises(RuntimeError, match="planning failed on at least one rank"),
    ):
        transfer_cycle(state, MagicMock(), 0, group.cpu_group)
    assert model.pending_result is None


def _check_gloo_stair_order_and_transfer_failure(group, rank: int) -> None:
    state, model = _two_rank_cycle_state(ft=False)
    policy = StairEplbPolicy(StairConfig())
    state.policy, model.eplb_stats = policy, _stair_stats(model)
    calls: list[tuple[object, ...]] = []
    orig_ar, orig_ag = dist.all_reduce, dist.all_gather

    def log_ar(tensor, *args, **kwargs):
        calls.append(("all_reduce", tuple(tensor.shape), kwargs.get("op", dist.ReduceOp.SUM)))
        return orig_ar(tensor, *args, **kwargs)

    def log_ag(tlist, tensor, *args, **kwargs):
        calls.append(("all_gather", len(tlist), tuple(tensor.shape)))
        return orig_ag(tlist, tensor, *args, **kwargs)

    def local_plan(_load, current_ids, *_rest, **_kw):
        cur = np.asarray(current_ids)
        _, nr, ns = cur.shape
        return StairPlan(
            cur.copy(),
            np.broadcast_to(np.arange(nr)[None, :, None], cur.shape).copy(),
            np.broadcast_to(np.arange(ns)[None, None, :], cur.shape).copy(),
            np.full(cur.shape[0], np.nan),
            np.ones((cur.shape[0], 4)),
        )

    with (
        patch.object(dist, "all_reduce", log_ar),
        patch.object(dist, "all_gather", log_ag),
        patch.object(policy, "_plan_in_subprocess", local_plan),
        patch.object(async_worker, "CpuGpuEvent", _gloo_ack(model, rank)),
    ):
        transfer_cycle(state, MagicMock(), 0, group.cpu_group)
    assert [c[0] for c in calls] == ["all_reduce", "all_reduce", "all_reduce", "all_gather", "all_gather", "all_reduce"]
    assert calls[0][1] == (3,) and calls[1][1] == (4,) and calls[2][2] == dist.ReduceOp.MIN and calls[-1][1] == (4,)
    assert model.pending_result is None and not model.rebalanced

    for fail_mode in ("transfer", "publish", "post_publish"):
        state, model = _two_rank_cycle_state(num_layers=2, ft=True)
        error, orig_publish = RuntimeError(f"{fail_mode} failed"), async_transfer._publish_layer_result

        def transfer_layer(*_a, fail_mode=fail_mode, error=error, **kw):
            if fail_mode == "transfer" and rank == 0 and kw.get("layer_idx") == 0:
                raise error

        def publish_layer(ms_arg, m_arg, res, epoch, stream, fail_mode=fail_mode, error=error, orig=orig_publish):
            if fail_mode == "publish" and rank == 0 and res.layer_idx == 0:
                raise error
            out = orig(ms_arg, m_arg, res, epoch, stream)
            if fail_mode == "post_publish" and rank == 0 and res.layer_idx == 0:
                raise error
            return out

        transfer = MagicMock(side_effect=transfer_layer)
        with (
            patch.object(async_worker, "run_rebalance_experts", lambda *_a, m=model: m.physical_to_logical_map.flip(1)),
            patch.object(async_worker, "transfer_layer", transfer),
            patch.object(async_worker, "CpuGpuEvent", _gloo_ack(model, rank, reset_state=state)),
            patch.object(async_transfer, "_publish_layer_result", publish_layer),
            patch.object(eplb_state._eplb_state, "move_from_buffer"),
            patch.object(eplb_state, "refresh_model_routing_tables"),
        ):
            if rank == 0:
                with pytest.raises(RuntimeError, match=f"{fail_mode} failed"):
                    transfer_cycle(state, MagicMock(), 0, group.cpu_group)
                assert state.async_worker_recoverable_error == (error, 0)
            else:
                transfer_cycle(state, MagicMock(), 0, group.cpu_group)
            assert transfer.call_count == 1 and model.pending_result is None and not model.rebalanced


def _run_owner_collectives_rank(rank: int, path: str) -> None:
    _init_two_rank_group(rank, path)
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
        with (
            patch.object(async_worker, "get_eplb_group", return_value=group),
            patch.object(eplb_state, "get_eplb_group", return_value=group),
        ):
            _check_gloo_reset_and_stop(group, rank)
            _check_gloo_planning_failures(group, rank)
            _check_gloo_stair_order_and_transfer_failure(group, rank)
    finally:
        dist.destroy_process_group()


@_requires_gloo
def test_two_rank_ft_readiness(tmp_path):
    _run_two_ranks(_run_ft_readiness_rank, str(tmp_path / "readiness_store"))


@_requires_gloo
def test_two_rank_owner_collectives(tmp_path):
    _run_two_ranks(_run_owner_collectives_rank, str(tmp_path / "collectives_store"))
