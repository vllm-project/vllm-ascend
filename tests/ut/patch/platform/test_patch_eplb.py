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
from vllm.platforms import current_platform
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


class _FakeNpuPlatform:
    device_type = "npu"

    def __getattr__(self, name):
        return getattr(current_platform, name)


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
    """Build configs for the resolver: provisional decision + parsed ascend config.

    Mirrors production: ``ascend_eplb_config`` is parsed from the raw
    ``additional_config`` dict, and the provisional communicator (if any) is
    marked auto-selected so the consensus may correct it.
    """
    parallel_config = MagicMock()
    parallel_config.eplb_config.communicator = communicator
    vllm_config = MagicMock()
    vllm_config.additional_config = additional_config or {}
    raw_eplb_config = vllm_config.additional_config.get("eplb_config", {})
    ascend_eplb_config = EplbConfig(**raw_eplb_config) if raw_eplb_config else EplbConfig()
    if auto_selected:
        patch_eplb._mark_auto_selected(parallel_config.eplb_config)
    else:
        # MagicMock auto-creates truthy attributes on getattr; the marker
        # must be explicitly False to simulate "not auto-selected".
        setattr(parallel_config.eplb_config, patch_eplb._AUTO_SELECTED_ATTRIBUTE, False)
    return parallel_config, ascend_eplb_config, vllm_config


def test_resolve_ascend_communicator_selects_hixl_when_group_agrees():
    for provisional in (None, "torch_gloo", "hixl"):
        parallel_config, ascend_eplb_config, vllm_config = _resolver_fixtures(
            communicator=provisional, auto_selected=True
        )
        with (
            patch.object(patch_eplb, "_group_hixl_binding_consensus", return_value="official"),
            patch("vllm_ascend.patch.platform.patch_eplb.get_current_vllm_config", return_value=vllm_config),
        ):
            stair_config = patch_eplb.resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)

        assert parallel_config.eplb_config.communicator == "hixl"
        assert stair_config is ascend_eplb_config.stair_config
        assert vllm_config.additional_config == {}


def test_resolve_ascend_communicator_falls_back_to_gloo_and_clamps_unset_limits():
    parallel_config, ascend_eplb_config, vllm_config = _resolver_fixtures(
        communicator="hixl",
        auto_selected=True,
        additional_config={"eplb_config": {"stair_config": {"load_window_bins": 32}}},
    )
    with (
        patch.object(patch_eplb, "_group_hixl_binding_consensus", return_value="none"),
        patch("vllm_ascend.patch.platform.patch_eplb.get_current_vllm_config", return_value=vllm_config),
    ):
        stair_config = patch_eplb.resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)

    assert parallel_config.eplb_config.communicator == "torch_gloo"
    assert vllm_config.additional_config["eplb_config"]["stair_config"] == {
        "load_window_bins": 32,
        "rank_transfer_limit": 1,
        "cross_node_transfer_limit": 1,
    }
    assert (stair_config.rank_transfer_limit, stair_config.cross_node_transfer_limit) == (1, 1)
    assert stair_config.load_window_bins == 32


def test_resolve_ascend_communicator_keeps_explicit_limits_on_gloo_fallback():
    parallel_config, ascend_eplb_config, vllm_config = _resolver_fixtures(
        communicator="hixl",
        auto_selected=True,
        additional_config={
            "eplb_config": {"stair_config": {"rank_transfer_limit": -1, "cross_node_transfer_limit": 0}}
        },
    )
    with (
        patch.object(patch_eplb, "_group_hixl_binding_consensus", return_value="none"),
        patch("vllm_ascend.patch.platform.patch_eplb.get_current_vllm_config", return_value=vllm_config),
        patch.object(patch_eplb.logger, "warning") as warning,
    ):
        stair_config = patch_eplb.resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)

    assert parallel_config.eplb_config.communicator == "torch_gloo"
    assert vllm_config.additional_config["eplb_config"]["stair_config"] == {
        "rank_transfer_limit": -1,
        "cross_node_transfer_limit": 0,
    }
    assert (stair_config.rank_transfer_limit, stair_config.cross_node_transfer_limit) == (-1, 0)
    assert any("keeping the explicitly configured" in call.args[0] for call in warning.call_args_list)


def test_resolve_ascend_communicator_skips_consensus_for_explicit_communicator():
    parallel_config, ascend_eplb_config, _ = _resolver_fixtures(communicator="hixl")
    with patch.object(
        patch_eplb,
        "_group_hixl_binding_consensus",
        side_effect=AssertionError("consensus must not run for an explicit communicator"),
    ):
        stair_config = patch_eplb.resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)

    assert parallel_config.eplb_config.communicator == "hixl"
    assert stair_config is ascend_eplb_config.stair_config


def test_group_hixl_binding_consensus_combines_rank_bindings(monkeypatch):
    def consensus_with_rank_bindings(bindings):
        monkeypatch.setattr(
            patch_eplb,
            "_probe_local_hixl_binding",
            lambda: (bindings[0], None if bindings[0] != "none" else "no hixl here"),
        )
        ranks = [patch_eplb._BINDING_CONSENSUS_RANK[binding] for binding in bindings]

        def fake_all_reduce(flag, *, group, op):
            if op == torch.distributed.ReduceOp.MIN:
                flag[0] = min(ranks)
            else:
                flag[0] = max(ranks)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(patch_eplb, "get_eplb_group", lambda: SimpleNamespace(cpu_group=MagicMock()))
        return patch_eplb._group_hixl_binding_consensus()

    assert consensus_with_rank_bindings(["official", "official", "official"]) == "official"
    assert consensus_with_rank_bindings(["official", "none"]) == "none"


def test_group_hixl_binding_consensus_degrades_when_probe_fails(monkeypatch):
    with _without_any_hixl_binding():
        monkeypatch.setattr(patch_eplb, "get_eplb_group", lambda: SimpleNamespace(cpu_group=MagicMock()))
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
    coordinator = MagicMock()
    model = SimpleNamespace(expert_weights=[[object()]])
    buffer = [object()]
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(communicator=backend))
    assert state.create_model_communicator(model, buffer, coordinator) is factory.return_value
    factory.assert_called_once_with(
        cpu_group=coordinator.cpu_group, expert_buffer=buffer, all_expert_weights=model.expert_weights
    )
    assert state.model_state_cls is AscendEplbModelState
    assert patch_eplb._eplb_state.EplbState.model_state_cls is patch_eplb._eplb_state.EplbModelState


def test_ascend_communicator_rejects_hixl_reconfiguration(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(state_module, "AscendHixlEplbCommunicator", factory)
    coordinator = MagicMock()
    model = SimpleNamespace(expert_weights=[[object()]])
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(eplb_config=SimpleNamespace(communicator="hixl"))

    with pytest.raises(RuntimeError, match="HIXL EPLB communicator does not support"):
        state.create_model_communicator(model, [object()], coordinator, prev_communicator=object())

    factory.assert_not_called()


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
            state.rearrange_epoch, state.rearrange_cpu_group = epoch, group
            patch_eplb._async_worker._transfer_cycle(state, stream, False)
        else:
            patch_eplb._async_worker._transfer_cycle(state, stream, False, epoch, group)


def _model(**kwargs):
    model = AscendEplbModelState.__new__(AscendEplbModelState)
    model.model_name = "target"
    for name, value in kwargs.items():
        setattr(model, name, value)
    return model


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
    model_state = SimpleNamespace(
        communicator=MagicMock(spec=EplbCommunicator),
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=torch.empty((3, 2, 1), dtype=torch.int32),
        model=SimpleNamespace(expert_weights=[[object()] for _ in range(3)]),
        expert_buffer=[object()],
        rebalanced=True,
        pending_result=None,
    )

    def reset_epoch(*args, **kwargs):
        if args:
            args[0].zero_()  # peer has already voted to cancel
        state.ft_reset_epoch += 1
        state.model_states["model"].rebalanced = False

    def consume_result(*, stream, timeout=None):
        if changed_layer is not None:
            assert model_state.worker_progress == 2 * changed_layer + 1
        published.append(model_state.pending_result)
        model_state.rebalanced = False
        model_state.pending_result = None
        return True

    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=MagicMock(), cpu_group=MagicMock(size=lambda: 1)),
    )
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", lambda *_args: new_mapping)
    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=consume_result))
    monkeypatch.setattr(
        patch_eplb._async_worker,
        "transfer_layer",
        MagicMock(side_effect=reset_epoch if reset_at == "transfer" else None),
    )
    monkeypatch.setattr(
        patch_eplb.torch.distributed, "all_reduce", MagicMock(side_effect=reset_epoch if reset_at == "vote" else None)
    )
    state = AscendEplbState.__new__(AscendEplbState)
    vars(state).update(
        ft_reset_epoch=0,
        wait_for_rearrangement=MagicMock(side_effect=[0, None]),
        model_states={"model": model_state},
        _hixl_session=None,
    )

    worker = _run_cycles

    worker(state, MagicMock())
    if reset_at:
        assert not published
        assert model_state.pending_result is None
        assert patch_eplb._async_worker.transfer_layer.call_count == int(reset_at == "transfer")
        return
    assert len(published) == 1
    assert published[0].layer_idx == changed_layer
    assert published[0].is_last_result
    assert patch_eplb._async_worker.transfer_layer.call_count == int(changed_layer is not None)


def _mixed_layout_communicator():
    """A Gloo communicator over three MoE layers that export two expert layouts."""
    layers = [
        [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])],
        [EplbExpertTensorList([torch.ones(2, 2, dtype=torch.int8) for _ in range(2)])],
        [EplbExpertTensorList([torch.ones(2, 4, dtype=torch.int8) for _ in range(2)])],
    ]
    shared = [torch.empty_like(view) for view in layers[0]]
    communicator = state_module.AscendGlooEplbCommunicator(
        cpu_group=MagicMock(),
        expert_buffer=shared,
        all_expert_weights=layers,
    )
    return communicator, layers, shared


def test_async_worker_stages_each_layer_into_the_buffer_of_its_layout(monkeypatch):
    """A model mixing quantization formats exports a different expert layout per group of layers."""
    old_mapping = torch.tensor([[0, 1], [0, 1], [0, 1]])
    communicator, layers, shared = _mixed_layout_communicator()
    packed = communicator.expert_buffer_for_layer(1)
    model_state = SimpleNamespace(
        communicator=communicator,
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=torch.empty((3, 2, 1), dtype=torch.int32),
        model=SimpleNamespace(expert_weights=layers),
        expert_buffer=shared,
        rebalanced=True,
        pending_result=None,
    )

    def consume_result(*, stream, timeout=None):
        result = model_state.pending_result
        if result.is_last_result:
            model_state.rebalanced = False
        model_state.pending_result = None
        return True

    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=MagicMock(), cpu_group=MagicMock(size=lambda: 1)),
    )
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", lambda *_args: old_mapping.flip(1))
    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=consume_result))
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", MagicMock(return_value=object()))
    monkeypatch.setattr(patch_eplb.torch.distributed, "all_reduce", MagicMock())
    cycles = iter([0, None])
    state = AscendEplbState.__new__(AscendEplbState)
    vars(state).update(
        ft_reset_epoch=0,
        wait_for_rearrangement=lambda stream: next(cycles),
        model_states={"model": model_state},
        _hixl_session=None,
    )

    stream = MagicMock()
    _run_cycles(state, stream)

    staged = patch_eplb._async_worker.transfer_layer.call_args_list
    assert [call.kwargs["expert_weights_buffer"] is shared for call in staged] == [True, False, True]
    assert staged[1].kwargs["expert_weights_buffer"] is packed
    assert stream.record_event.call_count == len(layers)
    assert stream.record_event.return_value.synchronize.call_count == len(layers)
    stream.synchronize.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("scenario", ["complete", "counts", "missing_topology", "plain", "noop", "canceled", "failed"])
def test_async_worker_logs_cycle_statistics_after_consumption(monkeypatch, rank, scenario):
    old_mapping = torch.tensor([[0, 1], [0, 1], [0, 1]])
    expert_buffer = [object()]
    communicator = SimpleNamespace(set_stream=MagicMock(), expert_buffer_for_layer=lambda _layer_idx: expert_buffer)
    model_state = SimpleNamespace(
        communicator=communicator,
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=torch.empty((3, 2, 1), dtype=torch.int32),
        model=SimpleNamespace(expert_weights=[[object()] for _ in range(3)]),
        model_name="model",
        expert_buffer=expert_buffer,
        rebalanced=True,
        pending_result=None,
        _load_mapping_generation=1,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state.model_states = {"model": model_state}
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    if scenario != "plain":
        model_state.eplb_stats = _snapshot(PreparedLoadStats(torch.ones(3, 1, 2), np.ones(1)))
    cycles = iter([0, 0, None] if scenario in ("complete", "counts", "missing_topology", "plain") else [0, None])
    state.ft_reset_epoch = 0
    state.wait_for_rearrangement = lambda _stream: next(cycles)
    call_order: list[int | str | None] = []
    log_info = MagicMock(side_effect=lambda *_args: call_order.append("log"))
    monkeypatch.setattr(patch_eplb.logger, "info", log_info)
    planned: list[torch.Tensor] = []

    def target_for(current_mapping):
        target = current_mapping.clone()
        if scenario != "noop":
            target[:2] = target[:2].flip(1)
        return target

    def rebalance(_model_state, _state, current_mapping, _stream):
        target = target_for(current_mapping)
        planned.append(target)
        model_state.rebalanced = scenario != "canceled"
        return target

    def prepare_worker_plan(_stats, current_mapping):
        return current_mapping

    def execute_worker_plan(current_mapping):
        target = target_for(current_mapping)
        sources = StairPlan(
            target.numpy().reshape(3, 2, 1),
            np.array([[[1], [0]], [[1], [0]], [[0], [1]]]),
            np.zeros((3, 2, 1), dtype=np.int64),
            np.ones(3),
            None if scenario in ("counts", "noop", "canceled", "failed") else np.array([[1.4, 1.6, 1.1, 1.2]]),
        )
        planned.append(target)
        model_state.rebalanced = scenario != "canceled"
        # The next cycle uses the generic upstream policy; it must not reuse
        # this cycle's plan or metrics.
        model_state.eplb_stats = object()
        return StairTarget(target, sources)

    monkeypatch.setattr(policy, "prepare_worker_plan", prepare_worker_plan)
    monkeypatch.setattr(policy, "execute_worker_plan", execute_worker_plan)

    def consume_result(*, stream, timeout=None):
        result = model_state.pending_result
        call_order.append(result.layer_idx)
        if result.layer_idx is not None:
            model_state.physical_to_logical_map[result.layer_idx].copy_(result.new_physical_to_logical_map)
        if result.is_last_result:
            model_state.rebalanced = False
            # Emulate the foreground cleanup before the worker resumes.
            model_state.rebalanced = True
        model_state.pending_result = None
        return True

    def transfer_layer(**kwargs):
        if scenario == "failed" and kwargs["layer_idx"] == 1:
            raise RuntimeError("layer transfer failed")
        return object()

    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(
            device_group=SimpleNamespace(rank=lambda: rank),
            cpu_group=SimpleNamespace(size=lambda: 2),
        ),
    )
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", rebalance)
    monkeypatch.setattr(async_transfer, "stage_explicit_layer_transfer", transfer_layer)
    original_plan = async_transfer._plan

    def plan(*args):
        outcome = original_plan(*args)
        if scenario == "missing_topology":
            outcome = replace(outcome, plan=replace(outcome.plan, node_ids=None))
        return outcome

    monkeypatch.setattr(async_transfer, "_plan", plan)
    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=consume_result))
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", transfer_layer)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, **_kwargs: flag.mul_(2))
    # Exercise replacement of all host maps without requiring pinned-memory support.
    monkeypatch.setattr(async_transfer, "_pin_host_map", lambda tensor: tensor.clone())

    worker = _run_cycles
    if scenario == "failed":
        with pytest.raises(RuntimeError, match="layer transfer failed"):
            worker(state, MagicMock())
    else:
        worker(state, MagicMock())

    messages = [args[0] % args[1:] for args, _kwargs in log_info.call_args_list]
    if rank != 0 or scenario in ("noop", "canceled", "failed"):
        assert messages == []
    else:
        prefix = "Ascend async EPLB cycle committed: model=model"
        first_message = prefix
        if scenario == "complete":
            first_message += (
                " mean=1.4000->1.1000 p95=1.6000->1.2000 changed_layers=2 rank_transfers=4 cross_node_transfers=4"
            )
        elif scenario in ("counts", "missing_topology"):
            first_message += " rank_transfers=4"
        assert messages == [first_message, prefix]
        assert call_order == [0, 1, "log", 0, 1, "log"]


@pytest.mark.parametrize("fail_transfer", [False, True])
def test_hixl_worker_consumption_events_are_scoped_to_model_cycle_and_layer(monkeypatch, fail_transfer):
    session, communicators, _engine = _shared_models(monkeypatch)
    session.initialize(communicators)
    old_mapping = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    new_mapping = old_mapping.flip(1)
    model_states = {
        name: SimpleNamespace(
            communicator=communicator,
            physical_to_logical_map=old_mapping,
            logical_to_physical_map=torch.empty((2, 4, 1), dtype=torch.int32),
            model=SimpleNamespace(expert_weights=[[object()], [object()]]),
            expert_buffer=[object()],
            rebalanced=True,
            pending_result=None,
        )
        for name, communicator in communicators.items()
    }
    cycles = iter(range(2))
    previous_events = {}
    transfers = []
    active_model = ""
    failure = RuntimeError("layer transfer failed")
    monkeypatch.setattr(torch, "Event", MagicMock(side_effect=lambda: MagicMock()))

    class ConsumedEvent(CpuGpuEvent):
        def wait(self, stream=None, timeout=None):
            # Emulate the foreground acknowledgement after publication, including
            # the real CpuGpuEvent.record() replacement of the device event.
            model_state = model_states[active_model]
            assert model_state.pending_result.consumed_event is self
            self.record()
            super().wait(stream=stream)
            previous_events[active_model] = self._event
            model_state.pending_result = None
            return True

    def wait_for_rearrangement(_stream):
        if next(cycles, None) is None:
            return None
        previous_events.clear()
        return 0

    def transfer_layer(**kwargs):
        nonlocal active_model
        communicator = kwargs["communicator"]
        active_model = next(name for name, candidate in communicators.items() if candidate is communicator)
        layer = kwargs["layer_idx"]
        assert model_states[active_model].worker_progress == 2 * layer
        dependency = communicator._consumed_event
        assert dependency is (previous_events[active_model] if layer else None)
        transfers.append((active_model, layer))
        if fail_transfer and layer == 1:
            raise failure
        communicator.set_transfer_context(kwargs["old_layer_indices"].numpy(), layer)
        communicator.execute()
        if dependency is not None:
            dependency.synchronize.assert_called_once_with()
        return object()

    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", ConsumedEvent)
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", lambda *_args: new_mapping)
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", transfer_layer)
    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=MagicMock(), cpu_group=MagicMock(size=lambda: 1)),
    )
    monkeypatch.setattr(patch_eplb.torch.distributed, "all_reduce", MagicMock())
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = model_states
    state._hixl_session = session
    state.ft_reset_epoch = 0
    state.wait_for_rearrangement = wait_for_rearrangement

    worker = _run_cycles
    stream = MagicMock()
    if fail_transfer:
        with pytest.raises(RuntimeError, match="layer transfer failed") as error:
            worker(state, stream)
        assert session._error is error.value is failure
        assert not session._usable
        assert transfers == [("draft", 0), ("draft", 1)]
    else:
        worker(state, stream)
        assert transfers == [(name, layer) for _ in range(2) for name in communicators for layer in range(2)]
        session.close()
    stream.synchronize.assert_not_called()
    assert all(communicator._consumed_event is None for communicator in communicators.values())
    assert all(model_state.pending_result is None for model_state in model_states.values())


@pytest.mark.parametrize("failure_stage", ["context", "record", "synchronize"])
def test_hixl_async_failure_outside_execute_exits_rpc_and_retains_shared_storage(monkeypatch, failure_stage):
    session, communicators, engine = _shared_models(monkeypatch)
    session.initialize(communicators)
    storage_refs = list(session._storage_refs)
    handles = list(session._registered_handles)
    stream = MagicMock()
    if failure_stage == "context":
        session._acl_context = object()
        monkeypatch.setattr(sys.modules["acl"].rt, "set_context", lambda _context: 1)
    else:
        if failure_stage == "record":
            stream.record_event.side_effect = RuntimeError("NPU synchronization failed")
        else:
            stream.record_event.return_value.synchronize.side_effect = RuntimeError("NPU synchronization failed")
        monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", MagicMock(side_effect=AssertionError))
    old_mapping = torch.tensor([[0, 1], [0, 1]])
    new_mapping = torch.tensor([[1, 0], [0, 1]])
    model_state = SimpleNamespace(
        communicator=communicators["main"],
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=torch.empty((2, 2, 1), dtype=torch.int32),
        model=SimpleNamespace(expert_weights=[[object()], [object()]]),
        expert_buffer=[object()],
        rebalanced=True,
        pending_result=None,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = session
    state._close_error = None
    state.model_states = {"main": model_state}
    state.ft_reset_epoch = 0
    state.wait_for_rearrangement = lambda _stream: 0
    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=MagicMock(), cpu_group=MagicMock(size=lambda: 1)),
    )
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", lambda *_args: new_mapping)
    transfer = MagicMock(return_value=object())
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", transfer)
    monkeypatch.setattr(torch.distributed, "all_reduce", MagicMock())

    worker = _run_cycles
    message = "restore ACL context" if failure_stage == "context" else "NPU synchronization failed"
    with pytest.raises(RuntimeError, match=message) as failure:
        worker(state, stream)
    assert session._error is failure.value
    assert not session._usable
    assert model_state.pending_result is None
    assert transfer.call_count == int(failure_stage != "context")
    if failure_stage != "context":
        stream.record_event.assert_called_once_with()
    stream.synchronize.assert_not_called()
    for communicator in communicators.values():
        with pytest.raises(RuntimeError, match="HIXL EPLB session is closed or failed"):
            communicator.set_stream(stream)
    rpc = SimpleNamespace(rank=0, worker=SimpleNamespace(step=state.step), handle_output=MagicMock())
    payload: tuple[str, tuple[()], dict[str, object], None] = ("step", (), {}, None)
    with pytest.raises(SystemExit, match="worker must terminate") as fatal:
        WorkerProc._execute_worker_rpc(rpc, (1, *payload))
    assert fatal.value.__cause__ is failure.value
    rpc.handle_output.assert_not_called()
    assert session._storage_refs == storage_refs
    assert session._registered_handles == handles
    assert not engine.deregistered and not engine.finalized


def test_async_noop_result_finishes_without_moving_weights(monkeypatch):
    move_from_buffer = MagicMock()
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", move_from_buffer)
    consumed_event = MagicMock()
    model_state = _model(
        communicator=SimpleNamespace(),
        num_committed_layers=0,
        pending_result=state_module._AscendAsyncLayerResult(
            layer_idx=None,
            new_physical_to_logical_map=None,
            new_logical_to_physical_map=None,
            new_logical_replica_count=None,
            transfer_metadata=None,
            consumed_event=consumed_event,
            is_last_result=True,
        ),
        rebalanced=True,
    )

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    model_state._move_to_workspace(0)

    assert not model_state.rebalanced
    assert model_state.pending_result is None
    assert model_state.num_committed_layers == 0
    move_from_buffer.assert_not_called()
    consumed_event.record.assert_called_once_with()


def test_async_workspace_moves_a_layer_out_of_the_buffer_of_its_layout(monkeypatch):
    """The staged experts are copied back out of the buffer they were received into."""
    communicator, layers, shared = _mixed_layout_communicator()
    model_state = _model(
        num_committed_layers=0,
        pending_result=state_module._AscendAsyncLayerResult(
            layer_idx=1,
            new_physical_to_logical_map=torch.tensor([1, 0]),
            new_logical_to_physical_map=torch.tensor([[1], [0]]),
            new_logical_replica_count=torch.tensor([1, 1]),
            transfer_metadata=object(),
            consumed_event=MagicMock(),
            is_last_result=True,
        ),
        rebalanced=True,
        communicator=communicator,
        model=SimpleNamespace(expert_weights=layers),
        expert_buffer=shared,
        physical_to_logical_map=torch.zeros((3, 2), dtype=torch.int32),
        logical_to_physical_map=torch.zeros((3, 2, 1), dtype=torch.int32),
        logical_replica_count=torch.zeros((3, 2), dtype=torch.int32),
    )
    move_from_buffer = MagicMock()
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", move_from_buffer)

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    model_state._move_to_workspace(0)

    assert model_state.num_committed_layers == 2  # Layer 1 implies layers 0-1 are current.
    assert move_from_buffer.call_args.kwargs["expert_weights"] is layers[1]
    assert move_from_buffer.call_args.kwargs["expert_weights_buffers"] is communicator.expert_buffer_for_layer(1)


def test_async_workspace_copies_a_packed_layer_out_of_its_own_buffer(monkeypatch):
    """The experts of a packed layer end up equal to the buffer that has their layout."""
    communicator, layers, shared = _mixed_layout_communicator()
    for view in communicator.expert_buffer_for_layer(1):
        for tensor in view:
            tensor.fill_(7)
    model_state = _model(
        num_committed_layers=0,
        pending_result=state_module._AscendAsyncLayerResult(
            layer_idx=1,
            new_physical_to_logical_map=torch.tensor([1, 0]),
            new_logical_to_physical_map=torch.tensor([[1], [0]]),
            new_logical_replica_count=torch.tensor([1, 1]),
            transfer_metadata=SimpleNamespace(
                is_unchanged=np.array([False, False]),
                is_received_locally=np.array([True, True]),
                recv_primary_mask=np.array([True, True]),
                recv_count=2,
                recv_expert_ids=np.array([0, 1]),
                recv_dst_rows=np.array([0, 1]),
            ),
            consumed_event=MagicMock(),
            is_last_result=True,
        ),
        rebalanced=True,
        communicator=communicator,
        model=SimpleNamespace(expert_weights=layers),
        expert_buffer=shared,
        physical_to_logical_map=torch.zeros((3, 2), dtype=torch.int32),
        logical_to_physical_map=torch.zeros((3, 2, 1), dtype=torch.int32),
        logical_replica_count=torch.zeros((3, 2), dtype=torch.int32),
    )

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    model_state._move_to_workspace(0)

    assert all(torch.equal(tensor, torch.full_like(tensor, 7)) for view in layers[1] for tensor in view)
    assert all(torch.equal(tensor, torch.ones_like(tensor)) for view in layers[0] for tensor in view)


def test_async_workspace_keeps_the_shared_buffer_for_upstream_communicators(monkeypatch):
    """A communicator without per-layout buffers keeps using the shared one, as upstream does."""
    shared = [object()]
    layers = [[object()] for _ in range(3)]
    model_state = _model(
        num_committed_layers=0,
        pending_result=state_module._AscendAsyncLayerResult(
            layer_idx=1,
            new_physical_to_logical_map=torch.tensor([1, 0]),
            new_logical_to_physical_map=torch.tensor([[1], [0]]),
            new_logical_replica_count=torch.tensor([1, 1]),
            transfer_metadata=object(),
            consumed_event=MagicMock(),
            is_last_result=True,
        ),
        rebalanced=True,
        communicator=MagicMock(spec=EplbCommunicator),
        model=SimpleNamespace(expert_weights=layers),
        expert_buffer=shared,
        physical_to_logical_map=torch.zeros((3, 2), dtype=torch.int32),
        logical_to_physical_map=torch.zeros((3, 2, 1), dtype=torch.int32),
        logical_replica_count=torch.zeros((3, 2), dtype=torch.int32),
    )
    move_from_buffer = MagicMock()
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", move_from_buffer)

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    model_state._move_to_workspace(0)

    assert move_from_buffer.call_args.kwargs["expert_weights_buffers"] is shared


def test_receive_buffer_for_layer_falls_back_to_the_shared_buffer():
    shared = [object()]
    upstream_state = SimpleNamespace(communicator=MagicMock(spec=EplbCommunicator), expert_buffer=shared)
    assert state_module._receive_buffer_for_layer(upstream_state, 0) is shared

    per_layer = [object()]
    ascend_state = SimpleNamespace(communicator=SimpleNamespace(expert_buffer_for_layer=lambda _layer_idx: per_layer))
    assert state_module._receive_buffer_for_layer(ascend_state, 0) is per_layer


def test_receive_buffer_for_layer_refuses_an_ascend_communicator_without_layer_buffers():
    """An Ascend communicator must not silently share one buffer between layouts."""
    from vllm_ascend.distributed.eplb.eplb_communicator import AscendGlooEplbCommunicator

    communicator = MagicMock(spec=[])
    communicator.__class__ = AscendGlooEplbCommunicator
    state = SimpleNamespace(communicator=communicator, expert_buffer=[object()])

    with pytest.raises(RuntimeError, match="must implement expert_buffer_for_layer"):
        state_module._receive_buffer_for_layer(state, 0)


@pytest.mark.parametrize("fail_refresh", [True, False])
def test_sparse_commit_updates_routing_before_ack(monkeypatch, fail_refresh):
    order = []
    ack = MagicMock()
    ack.record.side_effect = lambda: order.append("ack")
    layer = 2
    model = _model(
        pending_result=state_module._AscendAsyncLayerResult(
            layer, torch.tensor([1, 0]), torch.tensor([[1], [0]]), torch.ones(2), object(), ack, True, 1.2
        ),
        communicator=MagicMock(),
        model=SimpleNamespace(expert_weights=[[], [], []]),
        physical_to_logical_map=torch.zeros(3, 2),
        logical_to_physical_map=torch.zeros(3, 2, 1),
        logical_replica_count=torch.zeros(3, 2),
        num_committed_layers=0,
        rebalanced=True,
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
    call_order: list[str] = []
    communicator = object.__new__(state_module.AscendHixlEplbCommunicator)
    communicator._eplb_hixl_phase_timings = [
        SimpleNamespace(
            launch_ms=1.0,
            transfer_ms=2.0,
            confirmation_ms=3.0,
            request_count=5,
            transfer_bytes=6,
        )
    ]
    expert_buffer = [object()]
    communicator._expert_buffers_by_layer = [expert_buffer]
    consumed_event = MagicMock()
    model_state = _model(
        num_committed_layers=0,
        pending_result=state_module._AscendAsyncLayerResult(
            layer_idx=0,
            new_physical_to_logical_map=torch.tensor([0]),
            new_logical_to_physical_map=torch.tensor([[0]]),
            new_logical_replica_count=torch.tensor([1]),
            transfer_metadata=object(),
            consumed_event=consumed_event,
            is_last_result=True,
        ),
        rebalanced=True,
        communicator=communicator,
        model=SimpleNamespace(num_moe_layers=1, expert_weights=[[object()]]),
        expert_buffer=expert_buffer,
        physical_to_logical_map=torch.full((1, 1), -1, dtype=torch.int32),
        logical_to_physical_map=torch.full((1, 1, 1), -1, dtype=torch.int32),
        logical_replica_count=torch.zeros((1, 1), dtype=torch.int32),
        model_name="model",
        _eplb_migration_span_steps=7,
        _eplb_migration_deferred_steps=2,
        _eplb_foreground_wait_ms=0.25,
    )
    monkeypatch.setattr(
        patch_eplb._eplb_state,
        "move_from_buffer",
        MagicMock(side_effect=lambda **_kwargs: call_order.append("move")),
    )
    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    log_info = MagicMock()
    monkeypatch.setattr(patch_eplb.logger, "info", log_info)

    monkeypatch.setattr(state_module, "refresh_model_routing_tables", MagicMock())
    model_state._move_to_workspace(0)

    assert call_order == ["move"]
    assert model_state.physical_to_logical_map.tolist() == [[0]]
    assert model_state.logical_to_physical_map.tolist() == [[[0]]]
    assert model_state.logical_replica_count.tolist() == [[1]]
    consumed_event.record.assert_called_once_with()
    assert "_eplb_hixl_phase_timings" not in communicator.__dict__
    assert not hasattr(model_state, "_eplb_migration_span_steps")
    assert not hasattr(model_state, "_eplb_migration_deferred_steps")
    assert not hasattr(model_state, "_eplb_foreground_wait_ms")
    hixl_log = next(call for call in log_info.call_args_list if call.args[0].startswith("HIXL EPLB transfer:"))
    assert hixl_log.args[6] == 0.25
    assert hixl_log.args[-2:] == (7, 2)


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
    routed.ckpt_gate_proj_name = "gate_proj"
    routed.ckpt_down_proj_name = "down_proj"
    routed.ckpt_up_proj_name = "up_proj"
    routed.lora_base_layer_prefix = ""
    routed.shared_expert_online_loader = None
    wrapper = torch.nn.Module()
    wrapper.experts = routed
    wrapper.num_logical_experts = 4
    wrapper.num_physical_experts = 6

    assert default_loader.compute_eplb_local_expert_ids(5, 3, 2, 1) == {0, 2, 3, 4}
    routed._static_logical_to_local_slot = {0: 0, 1: 1, 3: 2}
    gate_entries = [eid for _, _, eid, shard in routed.get_expert_mapping() if shard == "w1"]
    assert gate_entries == [0, 1, 2, 3]
    make_entries = [
        eid
        for _, _, eid, shard in RoutedExperts.make_expert_params_mapping(
            wrapper, "gate_proj", "down_proj", "up_proj", num_experts=4, num_redundant_experts=2
        )
        if shard == "w1"
    ]
    assert make_entries == [0, 1, 2, 3]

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
    dummy_self = SimpleNamespace(local_expert_ids=None)
    moe_model_cfg = SimpleNamespace(is_moe=True, get_num_experts=lambda: 4)
    with (
        patch("vllm.config.get_current_vllm_config", return_value=vllm_cfg),
        patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=1),
        patch("vllm.model_executor.models.interfaces.get_mixture_of_experts_model", return_value=wrapper),
    ):
        default_loader.DefaultModelLoader._init_ep_weight_filter(dummy_self, wrapper, moe_model_cfg)
    assert dummy_self.local_expert_ids == {0, 1, 3}

    controller = MagicMock()
    saved_utils_init = loader_utils.initialize_model
    saved_base_init = base_loader.initialize_model
    built = torch.nn.Linear(2, 2)
    inner_built = torch.nn.Linear(1, 1)
    inner_cfg = SimpleNamespace(quant_config=None, model_config=SimpleNamespace(is_moe=True))

    def _fake_init(vllm_config, *, prefix="", model_class=None, model_config=None):
        if not prefix:
            assert loader_utils.initialize_model(inner_cfg, prefix="language_model") is inner_built
            return built
        return inner_built

    ctrl_token = ACTIVE_STATIC_CONTROLLER.set(controller)
    try:
        loader_utils.initialize_model = _fake_init
        patch_eplb._patch_static_weight_loading()
        assert base_loader.initialize_model is loader_utils.initialize_model
        vllm_init_cfg = SimpleNamespace(quant_config=None, model_config=moe_model_cfg)
        assert loader_utils.initialize_model(vllm_init_cfg) is built
        controller.bind_model_for_static_load.assert_called_once_with(built, vllm_init_cfg, moe_model_cfg)
        assert ACTIVE_STATIC_CONTROLLER.get() is controller
    finally:
        loader_utils.initialize_model = saved_utils_init
        base_loader.initialize_model = saved_base_init
        ACTIVE_STATIC_CONTROLLER.reset(ctrl_token)


@pytest.mark.parametrize("scenario", ["local_stale", "remote_stale", "inactive", "mismatch", "reset"])
def test_vote_only_acknowledges_active_models(monkeypatch, scenario):
    values = torch.ones(1, 1, 2)
    model = SimpleNamespace(
        eplb_stats=_snapshot(PreparedLoadStats(values)),
        _load_mapping_generation=2 if scenario == "local_stale" else 1,
        rebalanced=True,
        pending_result=None,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 1
    state.wait_for_rearrangement = MagicMock(side_effect=[1, None])
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    inactive = SimpleNamespace(rebalanced=False, pending_result=None)
    state.model_states = {"model": model}
    if scenario in ("inactive", "mismatch", "reset"):
        state.model_states["draft"] = inactive
    state._hixl_session = None
    group = SimpleNamespace(device_group=SimpleNamespace(rank=lambda: 0), cpu_group=SimpleNamespace(size=lambda: 2))
    monkeypatch.setattr(patch_eplb._async_worker, "get_eplb_group", lambda: group)
    votes = []

    def vote(flag, *, group):
        votes.append(flag.tolist())
        flag[0] = 1 if scenario == "reset" else 2
        flag[1] = 1 if scenario.endswith("stale") else 0
        flag[2] = 2
        if scenario in ("mismatch", "reset"):
            flag[3] = 1
        if scenario == "reset":
            state.ft_reset_epoch += 1
            model.rebalanced = False

    def consume(*, stream, timeout=None):
        assert model.pending_result.layer_idx is None and model.pending_result.is_last_result
        model.pending_result = None
        model.rebalanced = False
        return True

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    monkeypatch.setattr(patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=consume))
    worker = _run_cycles
    worker(state, None)
    assert not model.rebalanced
    assert votes == ([[1, int(scenario == "remote_stale"), 1]] if scenario.endswith("stale") else [[1, 0, 1, 0]])
    assert model.pending_result is None and inactive.pending_result is None


def test_old_publication_does_not_vote_on_replacement_group(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 2
    state.model_states = {"target": SimpleNamespace(rebalanced=True)}
    replacement = SimpleNamespace(cpu_group=object(), device_group=object())
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: replacement)
    monkeypatch.setattr(patch_eplb._async_worker, "get_eplb_group", lambda: replacement)
    vote = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    async_transfer.transfer_cycle(state, None, 1, object())
    vote.assert_not_called()
    assert state.model_states["target"].rebalanced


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
    stats = object() if has_stats else None
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 1
    state.model_states = {"model": SimpleNamespace(rebalanced=rebalanced, eplb_stats=stats)}
    current_group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=current_group if epoch == 1 else object()),
    )
    reduce_mock = MagicMock()
    if vote_result is not None:

        def fake_all_reduce(votes, *, group):
            assert group is current_group
            votes.copy_(torch.tensor(vote_result, dtype=torch.int32))

        reduce_mock.side_effect = fake_all_reduce
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_mock)

    assert state.owner_stats_ready(epoch, current_group) is expected
    if vote_result is None:
        reduce_mock.assert_not_called()


@pytest.mark.parametrize(
    ("ft", "reset_epoch", "records_error"),
    [(True, 3, True), (True, 4, False), (False, 3, False)],
)
def test_release_ft_records_recoverable_cycle_error(monkeypatch, ft, reset_epoch, records_error):
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=ft)
    state._hixl_session = None
    state.ft_reset_epoch = reset_epoch
    state.rearrange_epoch = 3
    state.rearrange_cpu_group = object()
    error = RuntimeError("transfer failed")
    monkeypatch.setattr(patch_eplb, "vllm_version_is", lambda target: target == "0.36.0")
    monkeypatch.setattr(patch_eplb, "transfer_cycle", MagicMock(side_effect=error))

    with pytest.raises(RuntimeError, match="transfer failed"):
        patch_eplb._async_worker._transfer_cycle(state, MagicMock(), False)

    if records_error:
        assert state.async_worker_recoverable_error == (error, 3)
    else:
        assert getattr(state, "async_worker_recoverable_error", None) is None


def test_release_error_is_ignored_while_worker_stops():
    state = _release_state()
    state.async_worker_stop = SimpleNamespace(is_set=lambda: True)

    state._record_release_cycle_error(RuntimeError("shutdown failed"), state.ft_reset_epoch)

    assert state.async_worker_recoverable_error is None


def test_release_three_arg_transfer_cycle_forwards_publication_epoch(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=False)
    state._hixl_session = None
    state.ft_reset_epoch = 2
    state.rearrange_epoch = 1
    group = object()
    state.rearrange_cpu_group = group
    stream = MagicMock()
    transfer_cycle = MagicMock()
    monkeypatch.setattr(patch_eplb, "vllm_version_is", lambda target: target == "0.36.0")
    monkeypatch.setattr(patch_eplb, "transfer_cycle", transfer_cycle)

    patch_eplb._async_worker._transfer_cycle(state, stream, False)

    transfer_cycle.assert_called_once_with(state, stream, 1, group)


def test_vote_cancels_stopping_and_stale_planning_error(monkeypatch):
    group = SimpleNamespace(size=lambda: 2)
    state = SimpleNamespace(ft_reset_epoch=2)
    monkeypatch.setattr(
        async_transfer._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=group),
    )
    seen: list[list[int]] = []

    def all_reduce(flag, *, group):
        seen.append(flag.tolist())
        # Simulate one peer still in the current epoch while this rank is
        # stopping or stale: current-count is one short of the group size.
        flag.copy_(torch.tensor([0, 0, 0, 1], dtype=torch.int32))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    state.async_worker_stop = SimpleNamespace(is_set=lambda: True)
    assert async_transfer._vote(state, 2, group, True) is False
    assert seen[-1][3] == 0

    state.async_worker_stop = SimpleNamespace(is_set=lambda: False)
    assert async_transfer._vote(state, 2, group, True, RuntimeError("planner failed")) is False
    assert seen[-1][1] == 1


def test_drain_async_fails_fast_on_recoverable_error():
    state = AscendEplbState.__new__(AscendEplbState)
    state.is_async = True
    state.async_worker = SimpleNamespace(is_alive=lambda: True)
    state.ft_reset_epoch = 0
    state.async_worker_recoverable_error = (RuntimeError("boom"), 0)
    state.model_states = {"model": SimpleNamespace(rebalanced=True, pending_result=None)}

    with pytest.raises(RuntimeError, match="cannot drain pending rearrangement"):
        state.drain_async()


class _FakeReleaseEvent:
    def __init__(self):
        self._recorded_event = threading.Event()
        self.wait_error = None
        self.wait_result = True
        self.records = 0

    @property
    def _recorded(self):
        return self._recorded_event

    def record(self, *args, **kwargs):
        self.records += 1
        self._recorded_event.set()

    def wait(self, stream=None, timeout=None):
        if self.wait_error is not None:
            self._recorded_event.clear()
            raise self.wait_error
        if not self.wait_result:
            return False
        self._recorded_event.clear()
        return True


def _release_state(epoch=3, ft=True):
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=ft)
    state.ft_reset_epoch = epoch
    state.rearrange_epoch = epoch
    state.rearrange_cpu_group = object()
    state.async_worker_recoverable_error = None
    state.async_worker_fatal_error = None
    state.async_worker_error = None
    return state


def test_release_event_snapshots_publication_before_wait():
    state = _release_state()
    first_group = state.rearrange_cpu_group
    event = _FakeReleaseEvent()
    adapter = state_module._ReleaseRearrangeEvent(event, state)

    adapter.record()
    state.rearrange_epoch = 4
    state.rearrange_cpu_group = object()

    assert adapter.wait(stream=None, timeout=0.1) is True
    assert adapter.take_waited_publication() == (3, first_group)
    assert adapter.take_waited_publication() is None


def test_release_event_snapshots_after_record_wait():
    state = _release_state(epoch=3)
    event = _FakeReleaseEvent()
    adapter = state_module._ReleaseRearrangeEvent(event, state)
    result = {}

    def waiter():
        result["ready"] = adapter.wait(stream=None, timeout=2)

    thread = threading.Thread(target=waiter)
    thread.start()
    new_group = object()
    state.rearrange_epoch = 4
    state.rearrange_cpu_group = new_group
    adapter.record()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert result["ready"] is True
    assert adapter.take_waited_publication() == (4, new_group)


def test_release_event_wait_failure_records_and_clears_stale_epoch():
    state = _release_state(epoch=3)
    session = SimpleNamespace(_error=None, _usable=True)
    state._hixl_session = session
    event = _FakeReleaseEvent()
    error = RuntimeError("device wait failed")
    event.wait_error = error
    adapter = state_module._ReleaseRearrangeEvent(event, state)
    adapter.record()

    with pytest.raises(RuntimeError, match="device wait failed"):
        adapter.wait(stream=None, timeout=0.1)
    assert state.async_worker_recoverable_error == (error, 3)
    assert session._error is error
    assert session._usable is False

    stale_state = _release_state(epoch=2)
    stale_event = _FakeReleaseEvent()
    stale_state.rearrange_epoch = 2
    stale_event.wait_error = RuntimeError("stale wait failed")
    stale_adapter = state_module._ReleaseRearrangeEvent(stale_event, stale_state)
    stale_adapter.record()
    stale_state.ft_reset_epoch = 3
    with pytest.raises(RuntimeError, match="stale wait failed"):
        stale_adapter.wait(stream=None, timeout=0.1)
    assert stale_state.async_worker_recoverable_error is None


def test_release_event_timeout_and_unrecorded_guard():
    state = _release_state()
    event = _FakeReleaseEvent()
    event.wait_result = False
    adapter = state_module._ReleaseRearrangeEvent(event, state)
    adapter.record()
    assert adapter.wait(stream=None, timeout=0.1) is False
    assert state.async_worker_recoverable_error is None

    unrecorded = state_module._ReleaseRearrangeEvent(_FakeReleaseEvent(), state)
    assert unrecorded.wait(stream=None, timeout=0.01) is False

    state2 = _release_state()
    event2 = _FakeReleaseEvent()
    adapter2 = state_module._ReleaseRearrangeEvent(event2, state2)
    adapter2.record()
    state2.rearrange_epoch = 4
    with pytest.raises(RuntimeError, match="previous event"):
        adapter2.record()
    assert adapter2.wait(stream=None, timeout=0.1) is True
    assert adapter2.take_waited_publication() == (3, state2.rearrange_cpu_group)


def test_release_transfer_cycle_uses_waited_publication_snapshot(monkeypatch):
    state = _release_state(epoch=2)
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=False)
    state._hixl_session = None
    state.rearrange_epoch = 5
    old_group = object()
    state.rearrange_event = SimpleNamespace(take_waited_publication=lambda: (1, old_group))
    stream = MagicMock()
    transfer_cycle = MagicMock()
    monkeypatch.setattr(patch_eplb, "vllm_version_is", lambda target: target == "0.36.0")
    monkeypatch.setattr(patch_eplb, "transfer_cycle", transfer_cycle)

    patch_eplb._async_worker._transfer_cycle(state, stream, False)

    args = transfer_cycle.call_args.args
    assert args[0] is state and args[1] is stream
    assert args[2:] == (1, old_group)


def test_multi_model_noop_returns_early_after_stop(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 0
    state.async_worker_stop = threading.Event()
    state.model_states = {
        "first": SimpleNamespace(rebalanced=True),
        "second": SimpleNamespace(rebalanced=True),
    }
    state.owner_stats_ready = MagicMock(return_value=state_module.PublicationOutcome.ACK_NOOP)
    published = []

    def publish_noop(*args):
        published.append(args[1])
        state.async_worker_stop.set()
        return True

    monkeypatch.setattr(async_transfer, "_publish_noop", publish_noop)
    cpu_group = SimpleNamespace(size=lambda: 2)
    group = SimpleNamespace(cpu_group=cpu_group, device_group=object())
    monkeypatch.setattr(async_transfer._async_worker, "get_eplb_group", lambda: group)
    reduce_mock = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_mock)

    async_transfer.transfer_cycle(state, MagicMock(), 0, cpu_group)

    assert published == [state.model_states["first"]]
    reduce_mock.assert_not_called()


def test_stale_cycle_skips_local_preparation(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 1
    state.async_worker_stop = threading.Event()
    state.model_states = {"model": SimpleNamespace(rebalanced=True)}
    state.owner_stats_ready = MagicMock(return_value=state_module.PublicationOutcome.PLAN)
    cpu_group = SimpleNamespace(size=lambda: 2)
    group = SimpleNamespace(cpu_group=cpu_group, device_group=object())
    monkeypatch.setattr(async_transfer._async_worker, "get_eplb_group", lambda: group)
    plan = MagicMock(side_effect=AssertionError("local preparation must be skipped"))
    monkeypatch.setattr(async_transfer, "_plan", plan)
    votes = []

    def all_reduce(flag, *, group):
        votes.append(flag.tolist())

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    async_transfer.transfer_cycle(state, MagicMock(), 0, cpu_group)

    plan.assert_not_called()
    assert votes == [[0, 0, 0, 0]]


def test_plan_stream_error_on_cancel_marks_hixl_session(monkeypatch):
    error = RuntimeError("set_stream failed")
    session = SimpleNamespace(_error=None, _usable=True)
    cpu_group = SimpleNamespace()
    group = SimpleNamespace(cpu_group=cpu_group, device_group=object())
    monkeypatch.setattr(async_transfer._async_worker, "get_eplb_group", lambda: group)
    state = SimpleNamespace(
        ft_reset_epoch=0,
        parallel_config=SimpleNamespace(enable_fault_tolerance=True),
        async_worker_stop=threading.Event(),
        _hixl_session=session,
    )
    model = SimpleNamespace(
        eplb_stats=None,
        communicator=SimpleNamespace(set_stream=MagicMock(side_effect=error)),
    )
    monkeypatch.setattr(async_transfer, "_vote", lambda *args, **kwargs: False)

    with pytest.raises(RuntimeError, match="set_stream failed"):
        async_transfer._plan(state, model, MagicMock(), 0, cpu_group)

    assert session._error is error
    assert session._usable is False


def test_cancel_old_cycle_does_not_vote_on_replaced_group(monkeypatch):
    state = SimpleNamespace(
        ft_reset_epoch=0,
        async_worker_stop=threading.Event(),
        cancel_publication=MagicMock(),
    )
    current_group = object()
    old_group = object()
    monkeypatch.setattr(
        async_transfer._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=current_group),
    )
    vote = MagicMock()
    monkeypatch.setattr(async_transfer, "_vote", vote)

    async_transfer._cancel_old_cycle(state, 0, old_group, has_more_work=True)

    vote.assert_not_called()
    state.cancel_publication.assert_called_once_with(0)

    async_transfer._cancel_old_cycle(state, 0, current_group, has_more_work=True)

    vote.assert_called_once_with(state, 0, current_group, False)


def test_empty_plan_noop_failure_joins_next_model_vote(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 0
    state.async_worker_stop = threading.Event()
    state.model_states = {
        "first": SimpleNamespace(rebalanced=True),
        "second": SimpleNamespace(rebalanced=True),
    }
    state.owner_stats_ready = MagicMock(return_value=state_module.PublicationOutcome.PLAN)
    cpu_group = SimpleNamespace(size=lambda: 2)
    group = SimpleNamespace(cpu_group=cpu_group, device_group=object())
    monkeypatch.setattr(async_transfer._async_worker, "get_eplb_group", lambda: group)
    mapping = torch.zeros((1, 2))
    plan = async_transfer._PlanOutcome(
        old=mapping,
        plan=async_transfer._MigrationPlan(mapping, [], None, None),
    )
    plan_mock = MagicMock(return_value=plan)
    monkeypatch.setattr(async_transfer, "_plan", plan_mock)

    def publish_noop(*args):
        state.ft_reset_epoch = 1
        state.model_states["first"].rebalanced = False
        return False

    monkeypatch.setattr(async_transfer, "_publish_noop", publish_noop)
    vote = MagicMock(side_effect=[True, False])
    monkeypatch.setattr(async_transfer, "_vote", vote)

    async_transfer.transfer_cycle(state, MagicMock(), 0, cpu_group)

    assert plan_mock.call_count == 1
    assert vote.call_count == 2
    assert vote.call_args_list[1].args[3] is False
