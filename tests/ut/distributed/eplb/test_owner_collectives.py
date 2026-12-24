# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Use real Gloo collectives for ordering and staggered FT recovery."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError

from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.async_transfer import transfer_cycle
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbModelState, AscendEplbState
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats, RoundRobinLayers


def _check_order(state, group, rank):
    models = [("target", 1), ("draft", 10)]
    for layers in (1, 4):  # high-padding AllReduce, then ReduceScatter
        local = {
            key: PreparedLoadStats(torch.full((1, layers, 2), value + rank))
            for key, value in (models if rank == 0 else reversed(models))
        }
        shards = state.collector.reduce(local, group, assignment=RoundRobinLayers)
        for key, value in models:
            expected = torch.full((1, layers, 2), 2 * value + 1)
            torch.testing.assert_close(shards[key].values, expected[:, rank::2])


def _check_reset(state, group, rank):
    model = AscendEplbModelState.__new__(AscendEplbModelState)
    model.model_name = "target"
    model.model = SimpleNamespace(num_physical_experts=2, num_expert_groups=1, expert_weights=[[]])
    model.communicator = SimpleNamespace(set_stream=lambda stream: None, wait_for_completion=lambda *args: None)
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
    stats = PreparedLoadStats.shard(torch.ones(1, 1 - rank, 2), np.arange(rank, 1, 2), 1, np.ones(1))
    stage = model.staging.stage

    def reset():
        state.ft_reset_epoch += 1
        state.collector.reset()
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
    model.staging.stage = copy_inputs

    class Ack:
        def wait(self, stream):
            model._move_to_workspace(rank)

        def record(self):
            assert model.pending_result is None

    with (
        patch.object(async_worker, "CpuGpuEvent", Ack),
        patch.object(async_worker, "transfer_layer", return_value=None) as transfer,
        patch.object(eplb_state._eplb_state, "move_from_buffer"),
        patch.object(eplb_state, "refresh_model_routing_tables"),
    ):
        for phase in ("readiness", "staging", "planning", "recover"):
            state._load_stats_epoch = state.ft_reset_epoch
            state.publish_async_load_stats({"target": stats})
            if rank == 0 and phase == "readiness":
                reset()
            transfer_cycle(state, None, state.rearrange_epoch, state.rearrange_cpu_group)
            assert model.pending_result is None and not model.rebalanced
            assert not state.collector.consumers
            if phase != "recover":
                transfer.assert_not_called()
                if rank == 1:
                    reset()
            else:
                transfer.assert_called_once()
                assert model.num_committed_layers == 1
                torch.testing.assert_close(model.physical_to_logical_map, torch.tensor([[1, 0]]))


def _check_policy_failure(state, group, rank):
    # A full-window policy can fail on just one rank. The other rank must
    # receive the error at its first layer vote, including an empty plan.
    model = state.model_states["target"]
    model.eplb_stats = object()
    model.rebalanced = True

    def plan(*args):
        if rank == 0:
            raise EplbPolicyProcessError("planner exited")
        return model.physical_to_logical_map

    with (
        patch.object(async_worker, "run_rebalance_experts", plan),
        pytest.raises(EplbPolicyProcessError, match="at least one rank"),
    ):
        transfer_cycle(state, None, state.ft_reset_epoch, group.cpu_group)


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
            _check_order(state, group, rank)
            _check_reset(state, group, rank)
            _check_policy_failure(state, group, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_rank_reversed_models_and_staggered_reset(tmp_path):
    torch.multiprocessing.start_processes(_run_rank, args=(str(tmp_path / "store"),), nprocs=2, start_method="fork")
