# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Use real Gloo collectives for staggered FT recovery and policy errors."""

import sys
import threading
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb import async_transfer, eplb_state
from vllm_ascend.distributed.eplb.async_transfer import transfer_cycle
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbModelState, AscendEplbState
from vllm_ascend.distributed.eplb.policy import AscendEplbStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy, StairPlan


def _check_reset(state, group, rank):
    model = AscendEplbModelState.__new__(AscendEplbModelState)
    model.model_name = "target"
    model.model = SimpleNamespace(num_physical_experts=2, num_expert_groups=1, expert_weights=[[]])
    model.communicator = SimpleNamespace(set_stream=lambda stream: None)
    model.physical_to_logical_map = torch.tensor([[0, 1]])
    model.logical_to_physical_map = torch.empty((1, 2, 1), dtype=torch.long)
    model.logical_replica_count = torch.ones((1, 2), dtype=torch.long)
    model.expert_buffer = []
    model.pending_result = None
    model._load_mapping_generation = 0
    state.model_states = {"target": model}
    state.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
    state._rank_node_ids = np.array([0, 0])
    state.rearrange_event = MagicMock()
    state.ft_reset_epoch = 0
    stats = PreparedLoadStats(torch.ones(1, 1, 2), np.ones(1))
    stage = async_transfer._stage_inputs

    def reset():
        state.ft_reset_epoch += 1
        model.rebalanced = False

    def copy_inputs(*args):
        result = stage(*args)
        if rank == 0 and phase == "staging":
            reset()
        return result

    def plan(snapshot, mapping):
        assert snapshot.cpu_group is group.cpu_group
        if rank == 0 and phase == "planning":
            reset()
        return mapping.flip(1)

    state.policy = SimpleNamespace(rebalance_experts=plan)

    class Ack:
        def wait(self, stream, timeout=None):
            model._move_to_workspace(rank)
            return True

        def record(self):
            assert model.pending_result is None

    with (
        patch.object(async_transfer, "_stage_inputs", copy_inputs),
        patch.object(async_worker, "CpuGpuEvent", Ack),
        patch.object(async_worker, "transfer_layer", return_value=None) as transfer,
        patch.object(eplb_state._eplb_state, "move_from_buffer"),
        patch.object(eplb_state, "refresh_model_routing_tables"),
    ):
        stream = MagicMock()
        for phase in ("readiness", "staging", "planning", "recover"):
            state._load_stats_epoch = state.ft_reset_epoch
            state.publish_async_load_stats({"target": stats})
            if rank == 0 and phase == "readiness":
                reset()
            transfer_cycle(state, stream, state.rearrange_epoch, state.rearrange_cpu_group)
            assert model.pending_result is None and not model.rebalanced
            if phase != "recover":
                transfer.assert_not_called()
                if rank == 1:
                    reset()
            else:
                transfer.assert_called_once()
                assert model.num_committed_layers == 1
                torch.testing.assert_close(model.physical_to_logical_map, torch.tensor([[1, 0]]))


def _stair_stats(model):
    return AscendEplbStats(
        torch.ones(1, 1, 2),
        2,
        1,
        1,
        2,
        np.ones(1),
        model._load_mapping_generation,
        np.array([1.2]),
        np.array([0, 0]),
    )


def _check_policy_failure(state, group, rank):
    # A planner can fail on just one rank. The healthy rank must receive the
    # error through the shared vote, whether its plan is empty or not.
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None

    for unchanged in (True, False):
        model.eplb_stats = object()
        target = model.physical_to_logical_map if unchanged else model.physical_to_logical_map.flip(1)

        def planner(*_args, target=target):
            if rank == 0:
                raise EplbPolicyProcessError("planner exited")
            return target.clone()

        with (
            patch.object(async_worker, "run_rebalance_experts", planner),
            pytest.raises(EplbPolicyProcessError, match="at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)

    # STAIR local preparation runs before the collective planner. A local
    # failure must be voted before any rank enters plan_sharded_rebalance,
    # independently of fault tolerance.
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    original_prepare = policy.prepare_worker_plan
    for ft in (False, True):
        state.parallel_config.enable_fault_tolerance = ft
        model.rebalanced = True
        model.pending_result = None
        model.eplb_stats = _stair_stats(model)

        def failing_prepare(stats, current_mapping):
            if rank == 0:
                raise RuntimeError("local preparation failed")
            return original_prepare(stats, current_mapping)

        with (
            patch.object(policy, "prepare_worker_plan", failing_prepare),
            patch.object(
                policy,
                "plan_sharded_rebalance",
                side_effect=AssertionError("entered collective"),
            ) as collective,
            pytest.raises(RuntimeError, match="planning failed on at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        collective.assert_not_called()
        assert model.pending_result is None

    # A failure inside the real STAIR sharded planner is agreed by its own
    # MIN vote and then propagated by the shared post-planning vote.
    for ft in (False, True):
        state.parallel_config.enable_fault_tolerance = ft
        model.rebalanced = True
        model.pending_result = None
        model.eplb_stats = _stair_stats(model)

        def failing_subprocess(*args, **kwargs):
            if rank == 0:
                raise RuntimeError("planner subprocess failed")
            return policy._plan_in_subprocess(*args, **kwargs)

        with (
            patch.object(policy, "_plan_in_subprocess", failing_subprocess),
            pytest.raises(RuntimeError, match="planning failed on at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        assert model.pending_result is None


def _check_staging_failure(state, group, rank):
    model = state.model_states["target"]
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    original_stage = async_transfer._stage_inputs

    def failing_stage(*args):
        if rank == 0:
            raise RuntimeError("staging failed")
        return original_stage(*args)

    for ft in (False, True):
        state.parallel_config.enable_fault_tolerance = ft
        model.rebalanced = True
        model.pending_result = None
        model.eplb_stats = _stair_stats(model)
        with (
            patch.object(async_transfer, "_stage_inputs", failing_stage),
            patch.object(
                policy,
                "plan_sharded_rebalance",
                side_effect=AssertionError("entered collective"),
            ) as collective,
            pytest.raises(RuntimeError, match="planning failed on at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        collective.assert_not_called()
        assert model.pending_result is None


def _check_set_stream_failure(state, group, rank):
    model = state.model_states["target"]
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    original_set_stream = model.communicator.set_stream

    def failing_set_stream(stream):
        if rank == 0:
            raise RuntimeError("set_stream failed")
        return original_set_stream(stream)

    for ft in (False, True):
        state.parallel_config.enable_fault_tolerance = ft
        model.rebalanced = True
        model.pending_result = None
        model.eplb_stats = _stair_stats(model)
        with (
            patch.object(model.communicator, "set_stream", failing_set_stream),
            patch.object(
                policy,
                "plan_sharded_rebalance",
                side_effect=AssertionError("entered collective"),
            ) as collective,
        ):
            if rank == 0:
                with pytest.raises(RuntimeError, match="set_stream failed"):
                    transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
            else:
                with pytest.raises(RuntimeError, match="planning failed on at least one rank"):
                    transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        collective.assert_not_called()
        assert model.pending_result is None


def _check_prepare_failure(state, group, rank):
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None
    model.eplb_stats = object()
    original_prepare = async_transfer._prepare_commit_maps

    def failing_prepare(*args):
        if rank == 0:
            raise RuntimeError("mapping preparation failed")
        return original_prepare(*args)

    with (
        patch.object(
            async_worker,
            "run_rebalance_experts",
            lambda *_args: model.physical_to_logical_map.flip(1),
        ),
        patch.object(async_transfer, "_prepare_commit_maps", failing_prepare),
        pytest.raises(RuntimeError, match="planning failed on at least one rank"),
    ):
        transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
    assert model.pending_result is None


def _check_stair_success_order(state, group, rank):
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None
    model.eplb_stats = _stair_stats(model)
    state.parallel_config.enable_fault_tolerance = False
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    calls = []
    original_all_reduce = torch.distributed.all_reduce
    original_all_gather = torch.distributed.all_gather

    def logging_all_reduce(tensor, *args, **kwargs):
        calls.append(("all_reduce", tuple(tensor.shape), kwargs.get("op", torch.distributed.ReduceOp.SUM)))
        return original_all_reduce(tensor, *args, **kwargs)

    def logging_all_gather(tensor_list, tensor, *args, **kwargs):
        calls.append(("all_gather", len(tensor_list), tuple(tensor.shape)))
        return original_all_gather(tensor_list, tensor, *args, **kwargs)

    def local_plan(
        logical_load_values,
        current_rank_expert_ids,
        last_committed_mean_ratios,
        rank_node_ids,
        config,
        sample_counts=None,
    ):
        current = np.asarray(current_rank_expert_ids)
        _, num_ranks, num_slots = current.shape
        return StairPlan(
            rank_expert_ids=current.copy(),
            source_rank_ids=np.broadcast_to(np.arange(num_ranks)[None, :, None], current.shape).copy(),
            source_slot_ids=np.broadcast_to(np.arange(num_slots)[None, None, :], current.shape).copy(),
            predicted_mean_ratios=np.full(current.shape[0], np.nan),
            imbalance_ratios=np.ones((current.shape[0], 4)),
        )

    class Ack:
        def wait(self, stream, timeout=None):
            model._move_to_workspace(rank)
            return True

        def record(self):
            assert model.pending_result is None

    with (
        patch.object(torch.distributed, "all_reduce", logging_all_reduce),
        patch.object(torch.distributed, "all_gather", logging_all_gather),
        patch.object(policy, "_plan_in_subprocess", local_plan),
        patch.object(async_worker, "CpuGpuEvent", Ack),
    ):
        transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)

    assert [call[0] for call in calls] == [
        "all_reduce",
        "all_reduce",
        "all_reduce",
        "all_gather",
        "all_gather",
        "all_reduce",
    ]
    assert calls[0][1] == (3,) and calls[1][1] == (4,)
    assert calls[2][2] == torch.distributed.ReduceOp.MIN
    assert calls[-1][1] == (4,)
    assert model.pending_result is None and not model.rebalanced


def _check_stop(state, group, rank):
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None
    state.async_worker_stop = threading.Event()
    state.async_worker_stop.set()
    with patch.object(async_worker, "transfer_layer") as transfer:
        transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        transfer.assert_not_called()
    assert not model.rebalanced


def _check_transfer_failure(state, group, rank):
    model = state.model_states["target"]
    model.model = SimpleNamespace(
        num_physical_experts=2,
        num_expert_groups=1,
        expert_weights=[[], []],
    )

    class Ack:
        def wait(self, stream=None, timeout=None):
            if rank == 1:
                state.ft_reset_epoch += 1
                model.rebalanced = False
            model.pending_result = None
            return True

        def record(self):
            pass

    for fail_mode in ("transfer", "publish", "post_publish"):
        model.physical_to_logical_map = torch.tensor([[0, 1], [0, 1]])
        model.logical_to_physical_map = torch.empty((2, 2, 1), dtype=torch.long)
        model.logical_replica_count = torch.ones((2, 2), dtype=torch.long)
        model.rebalanced = True
        model.pending_result = None
        model.eplb_stats = object()
        state.async_worker_stop = threading.Event()
        state.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
        state.ft_reset_epoch = 0
        state._load_stats_epoch = 0
        state._close_error = None
        state._hixl_session = None
        state.async_worker_recoverable_error = None
        error = RuntimeError(f"{fail_mode} failed")
        original_publish = async_transfer._publish_layer_result

        def transfer_layer(*args, fail_mode=fail_mode, error=error, **kwargs):
            if fail_mode == "transfer" and rank == 0 and kwargs.get("layer_idx") == 0:
                raise error
            return None

        def publish_layer_result(
            model_state_arg,
            model_arg,
            result,
            epoch,
            stream,
            fail_mode=fail_mode,
            error=error,
            original_publish=original_publish,
        ):
            if fail_mode == "publish" and rank == 0 and result.layer_idx == 0:
                raise error
            published = original_publish(model_state_arg, model_arg, result, epoch, stream)
            if fail_mode == "post_publish" and rank == 0 and result.layer_idx == 0:
                raise error
            return published

        transfer = MagicMock(side_effect=transfer_layer)
        with (
            patch.object(async_worker, "run_rebalance_experts", lambda *_args: model.physical_to_logical_map.flip(1)),
            patch.object(async_worker, "transfer_layer", transfer),
            patch.object(async_worker, "CpuGpuEvent", Ack),
            patch.object(async_transfer, "_publish_layer_result", publish_layer_result),
            patch.object(eplb_state._eplb_state, "move_from_buffer"),
            patch.object(eplb_state, "refresh_model_routing_tables"),
        ):
            if rank == 0:
                with pytest.raises(RuntimeError, match=f"{fail_mode} failed"):
                    transfer_cycle(state, MagicMock(), 0, group.cpu_group)
                assert state.async_worker_recoverable_error == (error, 0)
            else:
                transfer_cycle(state, MagicMock(), 0, group.cpu_group)
            assert transfer.call_count == 1
            assert model.pending_result is None
            assert not model.rebalanced


def _run_rank(rank, path):
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
        state = AscendEplbState.__new__(AscendEplbState)
        with (
            patch.object(async_worker, "get_eplb_group", return_value=group),
            patch.object(eplb_state, "get_eplb_group", return_value=group),
        ):
            _check_reset(state, group, rank)
            _check_policy_failure(state, group, rank)
            _check_staging_failure(state, group, rank)
            _check_set_stream_failure(state, group, rank)
            _check_prepare_failure(state, group, rank)
            _check_stair_success_order(state, group, rank)
            _check_stop(state, group, rank)
            _check_transfer_failure(state, group, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_rank_staggered_reset_and_policy_failure(tmp_path):
    start_method = "spawn" if sys.platform == "win32" else "fork"
    torch.multiprocessing.start_processes(
        _run_rank, args=(str(tmp_path / "store"),), nprocs=2, start_method=start_method
    )
