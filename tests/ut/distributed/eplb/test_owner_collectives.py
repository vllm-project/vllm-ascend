# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Use real Gloo collectives for staggered FT recovery and policy errors."""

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
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy, StairPlan, StairTarget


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


def _check_policy_failure(state, group, rank):
    # A planner can fail on just one rank. The healthy rank must receive the
    # error through the shared vote, whether its plan is empty or not.
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None

    def stair_target(mapping):
        layers, slots = mapping.shape
        num_ranks = 2
        slots_per_rank = slots // num_ranks
        plan = StairPlan(
            rank_expert_ids=mapping.numpy().reshape(layers, num_ranks, slots_per_rank),
            source_rank_ids=np.zeros((layers, num_ranks, slots_per_rank), dtype=np.int64),
            source_slot_ids=np.zeros((layers, num_ranks, slots_per_rank), dtype=np.int64),
            predicted_mean_ratios=np.ones(layers),
            imbalance_ratios=None,
        )
        return StairTarget(mapping, plan)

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

    # The local STAIR path (plan_for_worker) must report its failure the same
    # way, with both empty and non-empty plans on the healthy peer.
    policy = StairEplbPolicy(StairConfig())
    state.policy = policy
    for unchanged in (True, False):
        model.eplb_stats = AscendEplbStats(
            torch.ones(1, 1, 2),
            2,
            1,
            1,
            2,
            np.ones(1),
            model._load_mapping_generation,
            np.array([1.2]),
            np.array([0, 1]),
        )

        def local_plan(_stats, current_mapping, unchanged=unchanged):
            if rank == 0:
                raise RuntimeError("planner exited")
            target = current_mapping if unchanged else current_mapping.flip(1)
            return stair_target(target)

        with (
            patch.object(policy, "plan_for_worker", local_plan),
            pytest.raises(RuntimeError, match="planning failed on at least one rank"),
        ):
            transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
        assert model.pending_result is None


def _check_staging_failure(state, group, rank):
    model = state.model_states["target"]
    model.rebalanced = True
    model.pending_result = None
    model.eplb_stats = object()
    original_stage = async_transfer._stage_inputs

    def failing_stage(*args):
        if rank == 0:
            raise RuntimeError("staging failed")
        return original_stage(*args)

    with (
        patch.object(async_transfer, "_stage_inputs", failing_stage),
        pytest.raises(RuntimeError, match="planning failed on at least one rank"),
    ):
        transfer_cycle(state, MagicMock(), state.ft_reset_epoch, group.cpu_group)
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
            _check_prepare_failure(state, group, rank)
            _check_stop(state, group, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_rank_staggered_reset_and_policy_failure(tmp_path):
    torch.multiprocessing.start_processes(_run_rank, args=(str(tmp_path / "store"),), nprocs=2, start_method="fork")
