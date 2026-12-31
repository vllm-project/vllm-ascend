# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import EPLBConfig, ParallelConfig, VllmConfig
from vllm.config import parallel as parallel_module
from vllm.distributed.eplb.eplb_communicator import EplbCommunicator
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.v1.executor.multiproc_executor import WorkerProc

from tests.ut.distributed.eplb.test_hixl_communicator import _shared_models
from vllm_ascend.ascend_config import EplbConfig, StairConfig
from vllm_ascend.distributed.eplb import async_transfer
from vllm_ascend.distributed.eplb import eplb_state as state_module
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbModelState, AscendEplbState
from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy, StairPlan, StairTarget
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.patch.platform import patch_eplb
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is


@contextmanager
def _npu_parallel_config_platform():
    with patch.object(parallel_module, "current_platform", NPUPlatform()):
        yield
    return


@contextmanager
def _without_any_hixl_binding():
    """Make the official hixl package unavailable."""
    with patch.dict("sys.modules", {"hixl": None}):
        yield


def test_parallel_and_vllm_config_keep_upstream_validation():
    with (
        _npu_parallel_config_platform(),
        patch("vllm_ascend.logger.configure_ascend_file_logging"),
        patch("vllm_ascend.logger.configure_ascend_logging"),
        patch("vllm.distributed.nixl_utils.is_nixl_available", return_value=False),
        # Stub the local probe: whether this container happens to ship a
        # usable hixl binding must not change the assertion.
        patch.object(patch_eplb, "_probe_local_hixl_binding", return_value=("none", "stubbed")),
    ):
        parallel_config = ParallelConfig(
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=True,
            eplb_config=EPLBConfig(use_async=True),
        )
        vllm_config = VllmConfig(parallel_config=parallel_config)

    assert vllm_config.parallel_config.enable_eplb
    # Provisional auto-selection happens at config stage (no HIXL here);
    # the worker-stage consensus may still correct it group-wide.
    assert vllm_config.parallel_config.eplb_config.communicator == "torch_gloo"
    assert getattr(
        vllm_config.parallel_config.eplb_config,
        patch_eplb._AUTO_SELECTED_ATTRIBUTE,
        False,
    )


def test_eplb_policy_config_supports_stair_and_default():
    for name, expected in ((None, "stair"), ("stair", "stair"), ("default", "default")):
        config = EPLBConfig(policy=name, communicator="hixl")
        assert config.policy == name
        NPUPlatform.check_and_update_eplb_config(SimpleNamespace(eplb_config=config))
        assert config.policy == expected
    with pytest.raises(ValueError, match="Unknown Ascend EPLB policy"):
        NPUPlatform.check_and_update_eplb_config(SimpleNamespace(eplb_config=EPLBConfig(policy="other")))
    return


def test_eplb_communicator_config_supports_hixl():
    assert EPLBConfig().communicator is None
    assert EPLBConfig(communicator="hixl").communicator == "hixl"
    assert EPLBConfig(communicator="torch_gloo").communicator == "torch_gloo"

    for name in ("torch_nccl", "torch_xccl", "symm_mem"):
        config = EPLBConfig(communicator=name)
        with pytest.raises(ValueError, match="requires the torch_gloo or hixl communicator"):
            NPUPlatform.check_and_update_eplb_config(SimpleNamespace(eplb_config=config))
    return


def _resolver_fixtures(communicator=None, auto_selected=False, additional_config=None):
    parallel_config = MagicMock()
    parallel_config.eplb_config.communicator = communicator
    vllm_config = MagicMock(additional_config=additional_config or {})
    raw = vllm_config.additional_config.get("eplb_config", {})
    ascend_eplb_config = EplbConfig(**raw) if raw else EplbConfig()
    if auto_selected:
        patch_eplb._mark_auto_selected(parallel_config.eplb_config)
    else:
        setattr(parallel_config.eplb_config, patch_eplb._AUTO_SELECTED_ATTRIBUTE, False)
    return parallel_config, ascend_eplb_config, vllm_config


@pytest.mark.parametrize(
    ("provisional", "auto_selected", "consensus", "extra_cfg", "expected_comm", "expected_limits", "expect_warn"),
    [
        (None, True, "official", {}, "hixl", None, False),
        ("torch_gloo", True, "official", {}, "hixl", None, False),
        ("hixl", True, "official", {}, "hixl", None, False),
        (
            "hixl",
            True,
            "none",
            {"eplb_config": {"stair_config": {"load_window_bins": 32}}},
            "torch_gloo",
            (1, 1),
            False,
        ),
        (
            "hixl",
            True,
            "none",
            {"eplb_config": {"stair_config": {"rank_transfer_limit": -1, "cross_node_transfer_limit": 0}}},
            "torch_gloo",
            (-1, 0),
            True,
        ),
        ("hixl", False, None, {}, "hixl", None, False),
    ],
)
def test_resolve_ascend_communicator(
    provisional, auto_selected, consensus, extra_cfg, expected_comm, expected_limits, expect_warn
):
    parallel_config, ascend_eplb_config, vllm_config = _resolver_fixtures(
        communicator=provisional, auto_selected=auto_selected, additional_config=extra_cfg
    )
    consensus_patch = (
        patch.object(patch_eplb, "_group_hixl_binding_consensus", return_value=consensus)
        if auto_selected
        else patch.object(
            patch_eplb, "_group_hixl_binding_consensus", side_effect=AssertionError("unexpected consensus")
        )
    )
    with (
        consensus_patch,
        patch("vllm_ascend.patch.platform.patch_eplb.get_current_vllm_config", return_value=vllm_config),
        patch.object(patch_eplb.logger, "warning") as warning,
    ):
        stair_config = patch_eplb.resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)

    assert parallel_config.eplb_config.communicator == expected_comm
    if expected_limits is None:
        assert stair_config is ascend_eplb_config.stair_config
    else:
        assert (stair_config.rank_transfer_limit, stair_config.cross_node_transfer_limit) == expected_limits
    if expect_warn:
        assert any("keeping the explicitly configured" in call.args[0] for call in warning.call_args_list)


def test_group_hixl_binding_consensus(monkeypatch):
    monkeypatch.setattr(patch_eplb, "get_eplb_group", lambda: SimpleNamespace(cpu_group=MagicMock()))
    for bindings, expected in ((["official", "official", "official"], "official"), (["official", "none"], "none")):
        monkeypatch.setattr(
            patch_eplb,
            "_probe_local_hixl_binding",
            lambda b=bindings[0]: (b, None if b != "none" else "no hixl here"),
        )
        ranks = [patch_eplb._BINDING_CONSENSUS_RANK[b] for b in bindings]

        def fake_all_reduce(flag, *, group, op, ranks=ranks):
            flag[0] = min(ranks) if op == torch.distributed.ReduceOp.MIN else max(ranks)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        assert patch_eplb._group_hixl_binding_consensus() == expected

    with _without_any_hixl_binding():
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, *, group, op: flag.fill_(0))
        assert patch_eplb._group_hixl_binding_consensus() == "none"


def test_parallel_config_platform_patch_is_idempotent():
    proxy = parallel_module.current_platform
    assert NPUPlatform.supports_eplb()
    config = SimpleNamespace(eplb_config=EPLBConfig(policy=None))
    with patch.object(patch_eplb, "_probe_local_hixl_binding", return_value=("official", None)) as probe:
        NPUPlatform.check_and_update_eplb_config(config)
        NPUPlatform.check_and_update_eplb_config(config)
    probe.assert_called_once_with()
    assert config.eplb_config.communicator == "hixl"
    assert not isinstance(proxy, patch_eplb._CudaAlikeEplbPlatformProxy)
    assert parallel_module.current_platform is proxy


@pytest.mark.parametrize(
    ("backend", "cls"), [("torch_gloo", "AscendGlooEplbCommunicator"), ("hixl", "AscendHixlEplbCommunicator")]
)
def test_ascend_communicator_factory_is_local_to_state(monkeypatch, backend, cls):
    factory = MagicMock()
    monkeypatch.setattr(state_module, cls, factory)
    coordinator, model, buffer = MagicMock(), SimpleNamespace(expert_weights=[[object()]]), [object()]
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(communicator=backend))
    assert state.create_model_communicator(model, buffer, coordinator) is factory.return_value
    factory.assert_called_once_with(
        cpu_group=coordinator.cpu_group, expert_buffer=buffer, all_expert_weights=model.expert_weights
    )
    assert state.model_state_cls is AscendEplbModelState
    assert patch_eplb._eplb_state.EplbState.model_state_cls is patch_eplb._eplb_state.EplbModelState
    if backend == "hixl":
        factory.reset_mock()
        with pytest.raises(RuntimeError, match="HIXL EPLB communicator does not support"):
            state.create_model_communicator(model, buffer, coordinator, prev_communicator=object())
        factory.assert_not_called()


@pytest.mark.parametrize("prev_communicator", [None, object()])
def test_ascend_communicator_factory_forwards_prev_communicator_to_super(monkeypatch, prev_communicator):
    sentinel, calls = object(), []

    def fake_create(*args, prev_communicator=None):
        calls.append((*args, prev_communicator))
        return sentinel

    monkeypatch.setattr(state_module._eplb_state.EplbState, "create_model_communicator", fake_create)
    coordinator, model, buffer = MagicMock(), SimpleNamespace(expert_weights=[[object()]]), [object()]
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(communicator="torch_nccl"))
    assert state.create_model_communicator(model, buffer, coordinator, prev_communicator=prev_communicator) is sentinel
    assert calls == [(state, model, buffer, coordinator, prev_communicator)]


def _snapshot(stats):
    return AscendEplbStats(
        stats.values,
        2,
        1,
        1,
        2,
        stats.sample_counts,
        1,
        np.array([1.2]),
        np.array([0, 1]),
    )


def _run_cycles(state, stream):
    """Drive the cycle hook with the same publications as the upstream loop."""
    group = patch_eplb._async_worker.get_eplb_group().cpu_group
    for model in state.model_states.values():
        if not hasattr(model, "eplb_stats"):
            model.eplb_stats = object()
    while (epoch := state.wait_for_rearrangement(stream)) is not None:
        if vllm_version_is("0.36.0"):
            state.rearrange_event = SimpleNamespace(take_waited_publication=lambda e=epoch, g=group: (e, g))
            patch_eplb._async_worker._transfer_cycle(state, stream, False)
        else:
            patch_eplb._async_worker._transfer_cycle(state, stream, False, epoch, group)


def _patch_async_worker(
    monkeypatch,
    *,
    group=None,
    rebalance=None,
    event=None,
    transfer=None,
    all_reduce=None,
):
    """Install the async-worker stubs shared by single-rank cycle tests."""
    worker = patch_eplb._async_worker
    monkeypatch.setattr(
        worker,
        "get_eplb_group",
        group or (lambda: SimpleNamespace(device_group=MagicMock(), cpu_group=MagicMock(size=lambda: 1))),
    )
    for name, value in (
        ("run_rebalance_experts", rebalance),
        ("CpuGpuEvent", event),
        ("transfer_layer", transfer),
    ):
        if value is not None:
            monkeypatch.setattr(worker, name, value)
    if all_reduce is not None:
        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)


def _model(**kwargs):
    model = AscendEplbModelState.__new__(AscendEplbModelState)
    model.model_name = "target"
    for name, value in kwargs.items():
        setattr(model, name, value)
    return model


def _cycle_model(old_mapping, communicator, *, expert_weights=None, expert_buffer=None, **extra):
    layers = expert_weights or [[object()] for _ in range(old_mapping.shape[0])]
    buf = expert_buffer if expert_buffer is not None else [object()]
    return SimpleNamespace(
        communicator=communicator,
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=torch.empty((*old_mapping.shape, 1), dtype=torch.int32),
        model=SimpleNamespace(expert_weights=layers),
        expert_buffer=buf,
        rebalanced=True,
        pending_result=None,
        **extra,
    )


def _cycle_state(model_states, cycles=(0, None), *, session=None, **extra):
    state = AscendEplbState.__new__(AscendEplbState)
    it = iter(cycles)
    vars(state).update(
        {
            "ft_reset_epoch": 0,
            "wait_for_rearrangement": lambda _stream: next(it),
            "model_states": model_states,
            "_hixl_session": session,
            **extra,
        }
    )
    return state


def test_explicit_sources_pass_directly_to_layer(monkeypatch):
    sources = StairPlan(np.array([[[1], [0]]]), np.array([[[1], [0]]]), np.zeros((1, 2, 1), dtype=np.int64), np.ones(1))
    target = torch.tensor([[1, 0]])
    plan = async_transfer._MigrationPlan(target, [0], sources, None)
    stage = MagicMock()
    monkeypatch.setattr(async_transfer, "stage_explicit_layer_transfer", stage)
    model = SimpleNamespace(communicator=MagicMock(), model=SimpleNamespace(expert_weights=[[object()]]))
    metadata = async_transfer._transfer_layer(
        model, target.flip(1), target.clone(), plan, 0, MagicMock(), MagicMock(), None
    )
    assert metadata is stage.return_value
    np.testing.assert_array_equal(stage.call_args.kwargs["source_rank_ids"], sources.source_rank_ids[0])
    np.testing.assert_array_equal(stage.call_args.kwargs["source_slot_ids"], sources.source_slot_ids[0])


@pytest.mark.parametrize("changed_layer,reset_at", [(None, None), (1, None), (1, "vote"), (1, "transfer")])
def test_async_worker_only_publishes_changed_layers(monkeypatch, changed_layer, reset_at):
    old_mapping = torch.tensor([[0, 1], [0, 1], [0, 1]])
    new_mapping = old_mapping.clone()
    if changed_layer is not None:
        new_mapping[changed_layer] = torch.tensor([1, 0])
    published: list[SimpleNamespace] = []
    model_state = _cycle_model(old_mapping, MagicMock(spec=EplbCommunicator))
    state = _cycle_state({"model": model_state})

    def reset_epoch(*args, **_kwargs):
        if args:
            args[0].zero_()
        state.ft_reset_epoch += 1
        model_state.rebalanced = False

    def consume_result(*, stream, timeout=None):
        if changed_layer is not None:
            assert model_state.worker_progress == 2 * changed_layer + 1
        published.append(model_state.pending_result)
        model_state.rebalanced, model_state.pending_result = False, None
        return True

    _patch_async_worker(
        monkeypatch,
        rebalance=lambda *_args: new_mapping,
        event=lambda: SimpleNamespace(wait=consume_result),
        transfer=MagicMock(side_effect=reset_epoch if reset_at == "transfer" else None),
        all_reduce=MagicMock(side_effect=reset_epoch if reset_at == "vote" else None),
    )
    _run_cycles(state, MagicMock())
    if reset_at:
        assert not published and model_state.pending_result is None
        assert patch_eplb._async_worker.transfer_layer.call_count == int(reset_at == "transfer")
        return
    assert len(published) == 1 and published[0].layer_idx == changed_layer and published[0].is_last_result
    assert patch_eplb._async_worker.transfer_layer.call_count == int(changed_layer is not None)


def _mixed_layout_communicator():
    layers = [
        [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])],
        [EplbExpertTensorList([torch.ones(2, 2, dtype=torch.int8) for _ in range(2)])],
        [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])],
    ]
    shared = [torch.empty_like(view) for view in layers[0]]
    comm = state_module.AscendGlooEplbCommunicator(
        cpu_group=MagicMock(), expert_buffer=shared, all_expert_weights=layers
    )
    return comm, layers, shared


def test_async_worker_stages_each_layer_into_the_buffer_of_its_layout(monkeypatch):
    old_mapping = torch.tensor([[0, 1], [0, 1], [0, 1]])
    communicator, layers, shared = _mixed_layout_communicator()
    model_state = _cycle_model(old_mapping, communicator, expert_weights=layers, expert_buffer=shared)

    def consume(*, stream, timeout=None):
        if model_state.pending_result.is_last_result:
            model_state.rebalanced = False
        model_state.pending_result = None
        return True

    _patch_async_worker(
        monkeypatch,
        rebalance=lambda *_args: old_mapping.flip(1),
        event=lambda: SimpleNamespace(wait=consume),
        transfer=MagicMock(return_value=object()),
        all_reduce=MagicMock(),
    )
    stream = MagicMock()
    _run_cycles(_cycle_state({"model": model_state}), stream)

    staged = patch_eplb._async_worker.transfer_layer.call_args_list
    assert [call.kwargs["expert_weights_buffer"] is shared for call in staged] == [True, False, True]
    assert staged[1].kwargs["expert_weights_buffer"] is communicator.expert_buffer_for_layer(1)
    assert stream.record_event.call_count == stream.record_event.return_value.synchronize.call_count == len(layers)
    stream.synchronize.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("scenario", ["complete", "counts", "missing_topology", "plain", "noop", "canceled", "failed"])
def test_async_worker_logs_cycle_statistics_after_consumption(monkeypatch, rank, scenario):
    old_mapping = torch.tensor([[0, 1], [0, 1], [0, 1]])
    buf = [object()]
    comm = SimpleNamespace(set_stream=MagicMock(), expert_buffer_for_layer=lambda _i: buf)
    model_state = _cycle_model(old_mapping, comm, expert_buffer=buf, model_name="model", _load_mapping_generation=1)
    policy = StairEplbPolicy(StairConfig())
    cycles = (0, 0, None) if scenario in ("complete", "counts", "missing_topology", "plain") else (0, None)
    state = _cycle_state({"model": model_state}, cycles=cycles, policy=policy)
    if scenario != "plain":
        model_state.eplb_stats = _snapshot(PreparedLoadStats(torch.ones(3, 1, 2), np.ones(1)))
    call_order: list[int | str | None] = []
    log_info = MagicMock(side_effect=lambda *_args: call_order.append("log"))
    monkeypatch.setattr(patch_eplb.logger, "info", log_info)

    def target_for(cur):
        target = cur.clone()
        if scenario != "noop":
            target[:2] = target[:2].flip(1)
        return target

    def execute_worker_rebalance(cur):
        target = target_for(cur)
        sources = StairPlan(
            target.numpy().reshape(3, 2, 1),
            np.array([[[1], [0]], [[1], [0]], [[0], [1]]]),
            np.zeros((3, 2, 1), dtype=np.int64),
            np.ones(3),
            None if scenario in ("counts", "noop", "canceled", "failed") else np.array([[1.4, 1.6, 1.1, 1.2]]),
        )
        model_state.rebalanced = scenario != "canceled"
        model_state.eplb_stats = object()
        return StairTarget(target, sources)

    monkeypatch.setattr(policy, "prepare_worker_rebalance", lambda _stats, cur: cur)
    monkeypatch.setattr(policy, "execute_worker_rebalance", execute_worker_rebalance)

    def consume(*, stream, timeout=None):
        res = model_state.pending_result
        call_order.append(res.layer_idx)
        if res.layer_idx is not None:
            model_state.physical_to_logical_map[res.layer_idx].copy_(res.new_physical_to_logical_map)
        if res.is_last_result:
            model_state.rebalanced = True
        model_state.pending_result = None
        return True

    def transfer_layer(**kwargs):
        if scenario == "failed" and kwargs["layer_idx"] == 1:
            raise RuntimeError("layer transfer failed")
        return object()

    def fake_rebalance(_m, _s, cur, _st):
        model_state.rebalanced = scenario != "canceled"
        return target_for(cur)

    _patch_async_worker(
        monkeypatch,
        group=lambda: SimpleNamespace(
            device_group=SimpleNamespace(rank=lambda: rank), cpu_group=SimpleNamespace(size=lambda: 2)
        ),
        rebalance=fake_rebalance,
        event=lambda: SimpleNamespace(wait=consume),
        transfer=transfer_layer,
        all_reduce=lambda flag, **_kwargs: flag.mul_(2),
    )
    monkeypatch.setattr(async_transfer, "stage_explicit_layer_transfer", transfer_layer)
    orig_plan = async_transfer._plan
    if scenario == "missing_topology":
        monkeypatch.setattr(
            async_transfer, "_plan", lambda *a: (o := orig_plan(*a), replace(o, plan=replace(o.plan, node_ids=None)))[1]
        )
    monkeypatch.setattr(async_transfer, "_pin_host_map", lambda tensor: tensor.clone())

    if scenario == "failed":
        with pytest.raises(RuntimeError, match="layer transfer failed"):
            _run_cycles(state, MagicMock())
    else:
        _run_cycles(state, MagicMock())

    messages = [args[0] % args[1:] for args, _kwargs in log_info.call_args_list]
    if rank != 0 or scenario in ("noop", "canceled", "failed"):
        assert messages == []
    else:
        prefix = "Ascend async EPLB cycle committed: model=model"
        first = prefix + (
            " mean=1.4000->1.1000 p95=1.6000->1.2000 changed_layers=2 rank_transfers=4 cross_node_transfers=4"
            if scenario == "complete"
            else " rank_transfers=4"
            if scenario in ("counts", "missing_topology")
            else ""
        )
        assert messages == [first, prefix] and call_order == [0, 1, "log", 0, 1, "log"]


@pytest.mark.parametrize("fail_transfer", [False, True])
def test_hixl_worker_consumption_events_are_scoped_to_model_cycle_and_layer(monkeypatch, fail_transfer):
    session, communicators, _engine = _shared_models(monkeypatch)
    session.initialize(communicators)
    old_mapping = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    model_states = {name: _cycle_model(old_mapping, comm) for name, comm in communicators.items()}
    cycles, previous_events, transfers, active_model = iter(range(2)), {}, [], ""
    failure = RuntimeError("layer transfer failed")
    monkeypatch.setattr(torch, "Event", MagicMock(side_effect=lambda: MagicMock()))

    class ConsumedEvent(CpuGpuEvent):
        def wait(self, stream=None, timeout=None):
            ms = model_states[active_model]
            assert ms.pending_result.consumed_event is self
            self.record()
            super().wait(stream=stream)
            previous_events[active_model] = self._event
            ms.pending_result = None
            return True

    def wait_for_rearrangement(_stream):
        if next(cycles, None) is None:
            return None
        previous_events.clear()
        return 0

    def transfer_layer(**kwargs):
        nonlocal active_model
        comm = kwargs["communicator"]
        active_model = next(name for name, cand in communicators.items() if cand is comm)
        layer = kwargs["layer_idx"]
        assert model_states[active_model].worker_progress == 2 * layer
        dep = comm._consumed_event
        assert dep is (previous_events[active_model] if layer else None)
        transfers.append((active_model, layer))
        if fail_transfer and layer == 1:
            raise failure
        comm.set_transfer_context(kwargs["old_layer_indices"].numpy(), layer)
        comm.execute()
        if dep is not None:
            dep.synchronize.assert_called_once_with()
        return object()

    _patch_async_worker(
        monkeypatch,
        rebalance=lambda *_args: old_mapping.flip(1),
        event=ConsumedEvent,
        transfer=transfer_layer,
        all_reduce=MagicMock(),
    )
    state = _cycle_state(model_states, session=session, wait_for_rearrangement=wait_for_rearrangement)
    stream = MagicMock()
    if fail_transfer:
        with pytest.raises(RuntimeError, match="layer transfer failed") as error:
            _run_cycles(state, stream)
        assert session._error is error.value is failure and not session._usable
        assert transfers == [("draft", 0), ("draft", 1)]
    else:
        _run_cycles(state, stream)
        assert transfers == [(name, layer) for _ in range(2) for name in communicators for layer in range(2)]
        session.close()
    stream.synchronize.assert_not_called()
    assert all(c._consumed_event is None for c in communicators.values())
    assert all(ms.pending_result is None for ms in model_states.values())


@pytest.mark.parametrize("failure_stage", ["context", "record", "synchronize"])
def test_hixl_async_failure_outside_execute_exits_rpc_and_retains_shared_storage(monkeypatch, failure_stage):
    session, communicators, engine = _shared_models(monkeypatch)
    session.initialize(communicators)
    storage_refs, handles = list(session._storage_refs), list(session._registered_handles)
    stream = MagicMock()
    if failure_stage == "context":
        session._acl_context = object()
        monkeypatch.setattr(sys.modules["acl"].rt, "set_context", lambda _context: 1)
    elif failure_stage == "record":
        stream.record_event.side_effect = RuntimeError("NPU synchronization failed")
    else:
        stream.record_event.return_value.synchronize.side_effect = RuntimeError("NPU synchronization failed")
    model_state = _cycle_model(torch.tensor([[0, 1], [0, 1]]), communicators["main"])
    state = _cycle_state({"main": model_state}, session=session, _close_error=None, wait_for_rearrangement=lambda _: 0)
    transfer = MagicMock(return_value=object())
    _patch_async_worker(
        monkeypatch,
        rebalance=lambda *_args: torch.tensor([[1, 0], [0, 1]]),
        event=None if failure_stage == "context" else MagicMock(side_effect=AssertionError),
        transfer=transfer,
        all_reduce=MagicMock(),
    )
    msg = "restore ACL context" if failure_stage == "context" else "NPU synchronization failed"
    with pytest.raises(RuntimeError, match=msg) as failure:
        _run_cycles(state, stream)
    assert session._error is failure.value and not session._usable and model_state.pending_result is None
    assert transfer.call_count == int(failure_stage != "context")
    if failure_stage != "context":
        stream.record_event.assert_called_once_with()
    stream.synchronize.assert_not_called()
    for comm in communicators.values():
        with pytest.raises(RuntimeError, match="HIXL EPLB session is closed or failed"):
            comm.set_stream(stream)
    rpc = SimpleNamespace(rank=0, worker=SimpleNamespace(step=state.step), handle_output=MagicMock())
    with pytest.raises(SystemExit, match="worker must terminate") as fatal:
        WorkerProc._execute_worker_rpc(rpc, (1, "step", (), {}, None))
    assert fatal.value.__cause__ is failure.value
    rpc.handle_output.assert_not_called()
    assert session._storage_refs == storage_refs and session._registered_handles == handles
    assert not engine.deregistered and not engine.finalized


def _workspace_model(
    pending_result,
    *,
    communicator=None,
    layers=None,
    expert_buffer=None,
    num_layers=3,
    num_experts=2,
    **extra,
):
    return _model(
        num_committed_layers=0,
        pending_result=pending_result,
        rebalanced=True,
        communicator=communicator if communicator is not None else SimpleNamespace(),
        model=SimpleNamespace(num_moe_layers=num_layers, expert_weights=layers or [[] for _ in range(num_layers)]),
        expert_buffer=expert_buffer if expert_buffer is not None else [object()],
        physical_to_logical_map=torch.zeros((num_layers, num_experts), dtype=torch.int32),
        logical_to_physical_map=torch.zeros((num_layers, num_experts, 1), dtype=torch.int32),
        logical_replica_count=torch.zeros((num_layers, num_experts), dtype=torch.int32),
        **extra,
    )


def test_async_noop_result_finishes_without_moving_weights(monkeypatch):
    move_from_buffer = MagicMock()
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", move_from_buffer)
    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    consumed = MagicMock()
    ms = _workspace_model(state_module._AscendAsyncLayerResult(None, None, None, None, None, consumed, True))
    ms._move_to_workspace(0)
    assert not ms.rebalanced and ms.pending_result is None and ms.num_committed_layers == 0
    move_from_buffer.assert_not_called()
    consumed.record.assert_called_once_with()


def test_async_workspace_buffer_selection_and_packed_copy(monkeypatch):
    from vllm_ascend.distributed.eplb.eplb_communicator import AscendGlooEplbCommunicator

    comm, layers, shared = _mixed_layout_communicator()
    expected_packed = comm.expert_buffer_for_layer(1)
    assert (
        state_module._receive_buffer_for_layer(SimpleNamespace(communicator=comm, expert_buffer=shared), 1)
        is expected_packed
    )
    upstream_comm = MagicMock(spec=EplbCommunicator)
    assert (
        state_module._receive_buffer_for_layer(SimpleNamespace(communicator=upstream_comm, expert_buffer=shared), 0)
        is shared
    )
    bad = MagicMock(spec=[])
    bad.__class__ = AscendGlooEplbCommunicator
    with pytest.raises(RuntimeError, match="must implement expert_buffer_for_layer"):
        state_module._receive_buffer_for_layer(SimpleNamespace(communicator=bad, expert_buffer=shared), 0)

    # Upstream communicator uses shared buffer; Ascend communicator uses per-layout buffer.
    pending = state_module._AscendAsyncLayerResult(
        1, torch.tensor([1, 0]), torch.tensor([[1], [0]]), torch.tensor([1, 1]), object(), MagicMock(), True
    )
    move = MagicMock()
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", move)
    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    for c, exp in ((comm, expected_packed), (upstream_comm, shared)):
        ms = _workspace_model(pending, communicator=c, layers=layers, expert_buffer=shared)
        ms._move_to_workspace(0)
        assert ms.num_committed_layers == 2
        assert move.call_args.kwargs["expert_weights"] is layers[1]
        assert move.call_args.kwargs["expert_weights_buffers"] is exp

    # Real move_from_buffer copies packed layer out of its own layout buffer without touching layer 0.
    monkeypatch.undo()
    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    for view in expected_packed:
        for tensor in view:
            tensor.fill_(7)
    meta = SimpleNamespace(
        is_unchanged=np.array([False, False]),
        is_received_locally=np.array([True, True]),
        recv_primary_mask=np.array([True, True]),
        recv_count=2,
        recv_expert_ids=np.array([0, 1]),
        recv_dst_rows=np.array([0, 1]),
    )
    ms = _workspace_model(
        state_module._AscendAsyncLayerResult(
            1, torch.tensor([1, 0]), torch.tensor([[1], [0]]), torch.tensor([1, 1]), meta, MagicMock(), True
        ),
        communicator=comm,
        layers=layers,
        expert_buffer=shared,
    )
    ms._move_to_workspace(0)
    assert all(torch.equal(t, torch.full_like(t, 7)) for view in layers[1] for t in view)
    assert all(torch.equal(t, torch.ones_like(t)) for view in layers[0] for t in view)


@pytest.mark.parametrize("fail_refresh", [True, False])
def test_sparse_commit_updates_routing_before_ack(monkeypatch, fail_refresh):
    order, ack, layer = [], MagicMock(), 2
    ack.record.side_effect = lambda: order.append("ack")
    pending = state_module._AscendAsyncLayerResult(
        layer, torch.tensor([1, 0]), torch.tensor([[1], [0]]), torch.ones(2), object(), ack, True, 1.2
    )
    model = _workspace_model(
        pending,
        communicator=MagicMock(),
        _placement_export_map=torch.zeros(3, 2),
        _last_committed_mean_ratios=np.full(3, np.nan),
        _on_placement_layer_committed=lambda: order.append("export"),
    )
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", lambda **kw: order.append("move"))

    def refresh(state, idx):
        assert idx == layer and state.physical_to_logical_map[idx].tolist() == [1, 0]
        if fail_refresh:
            raise RuntimeError("refresh failed")
        order.append("refresh")

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", refresh)
    if fail_refresh:
        with pytest.raises(RuntimeError, match="refresh failed"):
            model._move_to_workspace(0)
        ack.record.assert_not_called()
        assert model.pending_result is not None
    else:
        model._move_to_workspace(0)
        assert order == ["move", "refresh", "export", "ack"]
        assert model._last_committed_mean_ratios[layer] == 1.2
        assert model._placement_export_map[layer].tolist() == [1, 0]


def test_hixl_workspace_logs_background_transfer_span(monkeypatch):
    comm = object.__new__(state_module.AscendHixlEplbCommunicator)
    comm._eplb_hixl_phase_timings = [
        SimpleNamespace(launch_ms=1.0, transfer_ms=2.0, confirmation_ms=3.0, request_count=5, transfer_bytes=6)
    ]
    buf, consumed = [object()], MagicMock()
    comm._expert_buffers_by_layer = [buf]
    pending = state_module._AscendAsyncLayerResult(
        0, torch.tensor([0]), torch.tensor([[0]]), torch.tensor([1]), object(), consumed, True
    )
    ms = _workspace_model(
        pending,
        communicator=comm,
        layers=[[object()]],
        expert_buffer=buf,
        num_layers=1,
        num_experts=1,
        model_name="model",
        _eplb_migration_span_steps=7,
        _eplb_migration_deferred_steps=2,
        _eplb_foreground_wait_ms=0.25,
    )
    call_order: list[str] = []
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", lambda **_kw: call_order.append("move"))
    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    log_info = MagicMock()
    monkeypatch.setattr(patch_eplb.logger, "info", log_info)
    ms._move_to_workspace(0)
    assert call_order == ["move"] and ms.physical_to_logical_map.tolist() == [[0]]
    assert ms.logical_to_physical_map.tolist() == [[[0]]] and ms.logical_replica_count.tolist() == [[1]]
    consumed.record.assert_called_once_with()
    assert "_eplb_hixl_phase_timings" not in comm.__dict__
    assert not any(
        hasattr(ms, a)
        for a in ("_eplb_migration_span_steps", "_eplb_migration_deferred_steps", "_eplb_foreground_wait_ms")
    )
    hixl_log = next(call for call in log_info.call_args_list if call.args[0].startswith("HIXL EPLB transfer:"))
    assert hixl_log.args[6] == 0.25 and hixl_log.args[-2:] == (7, 2)


def test_static_weight_loading_patches_filter_mapping_and_loader():
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.model_loader import base_loader, default_loader
    from vllm.model_executor.model_loader import utils as loader_utils

    from vllm_ascend.distributed.eplb.placement import ACTIVE_STATIC_CONTROLLER

    patch_eplb._patch_initial_expert_layout()
    patch_eplb._patch_static_weight_loading()

    routed = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(routed)
    routed.moe_config = SimpleNamespace(ep_size=2, num_experts=6, num_logical_experts=4, is_act_and_mul=True)
    routed.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
    routed.ckpt_gate_proj_name, routed.ckpt_down_proj_name, routed.ckpt_up_proj_name = (
        "gate_proj",
        "down_proj",
        "up_proj",
    )
    routed.lora_base_layer_prefix, routed.shared_expert_online_loader = "", None
    wrapper = torch.nn.Module()
    wrapper.experts, wrapper.num_logical_experts, wrapper.num_physical_experts = routed, 4, 6

    assert default_loader.compute_eplb_local_expert_ids(5, 3, 2, 1) == {0, 2, 3, 4}
    routed._static_logical_to_local_slot = {0: 0, 1: 1, 3: 2}
    assert [eid for _, _, eid, shard in routed.get_expert_mapping() if shard == "w1"] == [0, 1, 2, 3]
    assert [
        eid
        for _, _, eid, shard in RoutedExperts.make_expert_params_mapping(
            wrapper, "gate_proj", "down_proj", "up_proj", num_experts=4, num_redundant_experts=2
        )
        if shard == "w1"
    ] == [0, 1, 2, 3]

    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_ep_weight_filter=True,
            enable_eplb=True,
            enable_elastic_ep=False,
            data_parallel_size=1,
            tensor_parallel_size=2,
            prefill_context_parallel_size=1,
            eplb_config=SimpleNamespace(num_redundant_experts=2),
        )
    )
    dummy_self, moe_model_cfg = (
        SimpleNamespace(local_expert_ids=None),
        SimpleNamespace(is_moe=True, get_num_experts=lambda: 4),
    )
    with (
        patch("vllm.config.get_current_vllm_config", return_value=vllm_cfg),
        patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=1),
        patch("vllm.model_executor.models.interfaces.get_mixture_of_experts_model", return_value=wrapper),
    ):
        default_loader.DefaultModelLoader._init_ep_weight_filter(dummy_self, wrapper, moe_model_cfg)
    assert dummy_self.local_expert_ids == {0, 1, 3}

    controller, saved_utils, saved_base = MagicMock(), loader_utils.initialize_model, base_loader.initialize_model
    built, inner_built = torch.nn.Linear(2, 2), torch.nn.Linear(1, 1)
    inner_cfg = SimpleNamespace(quant_config=None, model_config=SimpleNamespace(is_moe=True))

    def _fake_init(vllm_config, *, prefix="", model_class=None, model_config=None):
        if not prefix:
            assert loader_utils.initialize_model(inner_cfg, prefix="language_model") is inner_built
            return built
        return inner_built

    token = ACTIVE_STATIC_CONTROLLER.set(controller)
    try:
        loader_utils.initialize_model = _fake_init
        patch_eplb._patch_static_weight_loading()
        assert base_loader.initialize_model is loader_utils.initialize_model
        vllm_init_cfg = SimpleNamespace(quant_config=None, model_config=moe_model_cfg)
        assert loader_utils.initialize_model(vllm_init_cfg) is built
        controller.bind_model_for_static_load.assert_called_once_with(built, vllm_init_cfg, moe_model_cfg)
        assert ACTIVE_STATIC_CONTROLLER.get() is controller
    finally:
        loader_utils.initialize_model, base_loader.initialize_model = saved_utils, saved_base
        ACTIVE_STATIC_CONTROLLER.reset(token)


@pytest.mark.parametrize("scenario", ["local_stale", "remote_stale", "inactive", "mismatch", "reset"])
def test_vote_only_acknowledges_active_models(monkeypatch, scenario):
    model = SimpleNamespace(
        eplb_stats=_snapshot(PreparedLoadStats(torch.ones(1, 1, 2))),
        _load_mapping_generation=2 if scenario == "local_stale" else 1,
        rebalanced=True,
        pending_result=None,
    )
    inactive = SimpleNamespace(rebalanced=False, pending_result=None)
    models = {"model": model}
    if scenario in ("inactive", "mismatch", "reset"):
        models["draft"] = inactive
    state = _cycle_state(
        models,
        cycles=(1, None),
        ft_reset_epoch=1,
        parallel_config=SimpleNamespace(enable_elastic_ep=False),
    )
    group = SimpleNamespace(device_group=SimpleNamespace(rank=lambda: 0), cpu_group=SimpleNamespace(size=lambda: 2))
    monkeypatch.setattr(patch_eplb._async_worker, "get_eplb_group", lambda: group)
    votes = []

    def vote(flag, *, group):
        votes.append(flag.tolist())
        flag[0], flag[1], flag[2] = (1 if scenario == "reset" else 2), int(scenario.endswith("stale")), 2
        if scenario in ("mismatch", "reset"):
            flag[3] = 1
        if scenario == "reset":
            state.ft_reset_epoch += 1
            model.rebalanced = False

    def consume(*, stream, timeout=None):
        assert model.pending_result.layer_idx is None and model.pending_result.is_last_result
        model.pending_result, model.rebalanced = None, False
        return True

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=consume))
    _run_cycles(state, None)
    assert not model.rebalanced and model.pending_result is None and inactive.pending_result is None
    assert votes == ([[1, int(scenario == "remote_stale"), 1]] if scenario.endswith("stale") else [[1, 0, 1, 0]])


@pytest.mark.parametrize(
    ("epoch", "rebalanced", "has_stats", "vote_result", "expected"),
    [
        (0, True, True, None, state_module.PublicationOutcome.CANCEL),
        (1, True, True, [1, 2, 2], state_module.PublicationOutcome.CANCEL),
        (1, True, True, [2, 1, 2], state_module.PublicationOutcome.ACK_NOOP),
        (1, True, False, [2, 0, 2], state_module.PublicationOutcome.ACK_NOOP),
        (1, False, True, [2, 0, 0], state_module.PublicationOutcome.ACK_NOOP),
        (1, True, True, [2, 2, 2], state_module.PublicationOutcome.PLAN),
    ],
)
def test_owner_stats_ready_returns_named_outcomes(monkeypatch, epoch, rebalanced, has_stats, vote_result, expected):
    state = _cycle_state(
        {"model": SimpleNamespace(rebalanced=rebalanced, eplb_stats=object() if has_stats else None)},
        ft_reset_epoch=1,
    )
    current_group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(
        state_module, "get_eplb_group", lambda: SimpleNamespace(cpu_group=current_group if epoch == 1 else object())
    )
    reduce_mock = MagicMock()
    if vote_result is not None:
        reduce_mock.side_effect = lambda votes, *, group: votes.copy_(torch.tensor(vote_result, dtype=torch.int32))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_mock)
    assert state.owner_stats_ready(epoch, current_group) is expected
    if vote_result is None:
        reduce_mock.assert_not_called()


@pytest.mark.parametrize(("ft", "reset_epoch", "records_error"), [(True, 3, True), (True, 4, False), (False, 3, False)])
def test_release_transfer_cycle_error_and_forwarding(monkeypatch, ft, reset_epoch, records_error):
    expected_group, stream = object(), MagicMock()
    state = _release_state(epoch=reset_epoch, ft=ft)
    state._hixl_session = None
    state.rearrange_event = SimpleNamespace(take_waited_publication=lambda: (3, expected_group))
    error = RuntimeError("transfer failed")
    transfer_mock = MagicMock(side_effect=error)
    monkeypatch.setattr(patch_eplb, "vllm_version_is", lambda target: target == "0.36.0")
    monkeypatch.setattr(patch_eplb, "transfer_cycle", transfer_mock)

    with pytest.raises(RuntimeError, match="transfer failed"):
        patch_eplb._async_worker._transfer_cycle(state, stream, False)
    transfer_mock.assert_called_once_with(state, stream, 3, expected_group)
    assert state.async_worker_recoverable_error == ((error, 3) if records_error else None)

    stopping = _release_state()
    stopping.async_worker_stop = SimpleNamespace(is_set=lambda: True)
    stopping._record_release_cycle_error(RuntimeError("shutdown failed"), stopping.ft_reset_epoch)
    assert stopping.async_worker_recoverable_error is None


class _FakeReleaseEvent:
    def __init__(self, *, wait_error=None, wait_result=True):
        self._recorded, self.wait_error, self.wait_result = threading.Event(), wait_error, wait_result

    def record(self, *_args, **_kwargs):
        self._recorded.set()

    def wait(self, stream=None, timeout=None):
        if self.wait_error is not None:
            self._recorded.clear()
            raise self.wait_error
        if not self.wait_result:
            return False
        self._recorded.clear()
        return True


def _release_state(epoch=3, ft=True):
    return _cycle_state(
        {},
        ft_reset_epoch=epoch,
        rearrange_epoch=epoch,
        rearrange_cpu_group=object(),
        parallel_config=SimpleNamespace(enable_fault_tolerance=ft),
        async_worker_recoverable_error=None,
        async_worker_fatal_error=None,
        async_worker_error=None,
    )


def test_release_event_publication_snapshot_and_guards():
    # Snapshot is captured on record() before a later epoch/group update.
    state = _release_state()
    first_group = state.rearrange_cpu_group
    adapter = state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(), state)
    adapter.record()
    state.rearrange_epoch, state.rearrange_cpu_group = 4, object()
    assert adapter.wait(stream=None, timeout=0.1) is True
    assert adapter.take_waited_publication() == (3, first_group) and adapter.take_waited_publication() is None

    # A blocked waiter observes the publication recorded after it entered wait().
    state2 = _release_state(epoch=3)
    adapter2 = state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(), state2)
    result = {}
    thread = threading.Thread(target=lambda: result.__setitem__("ready", adapter2.wait(stream=None, timeout=2)))
    thread.start()
    new_group = object()
    state2.rearrange_epoch, state2.rearrange_cpu_group = 4, new_group
    adapter2.record()
    thread.join(timeout=2)
    assert not thread.is_alive() and result["ready"] is True
    assert adapter2.take_waited_publication() == (4, new_group)

    # Timeout, unrecorded wait, double-record guard, and stale-epoch wait failure.
    assert state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(wait_result=False), state).wait(timeout=0.1) is False
    assert state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(), state).wait(timeout=0.01) is False
    state3 = _release_state()
    adapter3 = state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(), state3)
    adapter3.record()
    state3.rearrange_epoch = 4
    with pytest.raises(RuntimeError, match="previous event"):
        adapter3.record()
    assert adapter3.wait(timeout=0.1) is True and adapter3.take_waited_publication() == (3, state3.rearrange_cpu_group)

    stale_state = _release_state(epoch=3)
    session = SimpleNamespace(_error=None, _usable=True)
    stale_state._hixl_session = session
    err = RuntimeError("device wait failed")
    stale_adapter = state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(wait_error=err), stale_state)
    stale_adapter.record()
    stale_state.ft_reset_epoch = 4
    with pytest.raises(RuntimeError, match="device wait failed"):
        stale_adapter.wait(stream=None, timeout=0.1)
    assert session._error is err and session._usable is False and stale_state.async_worker_recoverable_error is None


def test_transfer_cycle_cancellation_stop_and_hixl_guards(monkeypatch):
    cpu_group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(
        async_transfer._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group, device_group=object()),
    )

    # 1. Multi-model noop returns early once stop is set after the first model.
    models = {"first": SimpleNamespace(rebalanced=True), "second": SimpleNamespace(rebalanced=True)}
    state = _cycle_state(
        models,
        async_worker_stop=threading.Event(),
        owner_stats_ready=MagicMock(return_value=state_module.PublicationOutcome.ACK_NOOP),
    )
    published = []

    def fake_publish_noop(_s, m, *_a):
        published.append(m)
        state.async_worker_stop.set()
        return True

    monkeypatch.setattr(async_transfer, "_publish_noop", fake_publish_noop)
    reduce_mock = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_mock)
    async_transfer.transfer_cycle(state, MagicMock(), 0, cpu_group)
    assert published == [models["first"]] and reduce_mock.call_count == 0

    # 2. Empty plan whose noop publication fails still joins the next model's cancel vote.
    mapping = torch.zeros((1, 2))
    empty = async_transfer._PlanOutcome(mapping, async_transfer._MigrationPlan(mapping, [], None, None))
    noop_models = {"first": SimpleNamespace(rebalanced=True), "second": SimpleNamespace(rebalanced=True)}
    noop_state = _cycle_state(
        noop_models,
        async_worker_stop=threading.Event(),
        owner_stats_ready=MagicMock(return_value=state_module.PublicationOutcome.PLAN),
    )
    plan_once = MagicMock(return_value=empty)
    vote_mock = MagicMock(side_effect=[True, False])
    with (
        patch.object(async_transfer, "_plan", plan_once),
        patch.object(
            async_transfer,
            "_publish_noop",
            lambda *_a: (
                setattr(noop_state, "ft_reset_epoch", 1),
                setattr(noop_models["first"], "rebalanced", False),
                False,
            )[2],
        ),
        patch.object(async_transfer, "_vote", vote_mock),
    ):
        async_transfer.transfer_cycle(noop_state, MagicMock(), 0, cpu_group)
    assert plan_once.call_count == 1 and vote_mock.call_count == 2 and vote_mock.call_args_list[1].args[3] is False

    # 3. set_stream failure on cancel marks HIXL session; _cancel_old_cycle skips replaced groups.
    err, session = RuntimeError("set_stream failed"), SimpleNamespace(_error=None, _usable=True)
    guard_state = _cycle_state(
        {},
        session=session,
        parallel_config=SimpleNamespace(enable_fault_tolerance=True),
        async_worker_stop=threading.Event(),
        cancel_publication=MagicMock(),
    )
    bad_model = SimpleNamespace(eplb_stats=None, communicator=SimpleNamespace(set_stream=MagicMock(side_effect=err)))
    vote = MagicMock(return_value=False)
    monkeypatch.setattr(async_transfer, "_vote", vote)
    with pytest.raises(RuntimeError, match="set_stream failed"):
        async_transfer._plan(guard_state, bad_model, MagicMock(), 0, cpu_group)
    assert session._error is err and session._usable is False

    vote.reset_mock()
    async_transfer._cancel_old_cycle(guard_state, 0, object(), has_more_work=True)
    vote.assert_not_called()
    guard_state.cancel_publication.assert_called_once_with(0)
    async_transfer._cancel_old_cycle(guard_state, 0, cpu_group, has_more_work=True)
    vote.assert_called_once_with(guard_state, 0, cpu_group, False)
