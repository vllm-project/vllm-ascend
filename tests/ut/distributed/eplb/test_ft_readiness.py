# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Foreground EPLB readiness across fault recovery on two real Gloo ranks."""

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState


def _run_rank(rank, path, scenario):
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        group = SimpleNamespace(cpu_group=dist.group.WORLD, cpu_all_reduce_=dist.all_reduce)
        state = AscendEplbState.__new__(AscendEplbState)
        state.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
        state._hixl_session = state._close_error = state.async_worker = None
        state.ft_reset_epoch = 1
        state.async_worker_fatal_error = state.async_worker_recoverable_error = None
        state.async_worker_error = None  # vLLM 0.36.0 release
        model = SimpleNamespace(pending_result=object(), rebalanced=True)

        class _WaitEvent:
            def __init__(self, error=None):
                self.error = error

            @property
            def _recorded(self):
                return SimpleNamespace(is_set=lambda: False, wait=lambda timeout=None: True)

            def record(self):
                pass

            def wait(self, stream=None, timeout=None):
                if self.error is not None:
                    raise self.error
                return True

        with (
            patch.object(eplb_state, "get_ep_group", return_value=group),
            patch.object(eplb_state._eplb_state, "get_ep_group", return_value=group),
        ):
            if scenario == "release_wait_failure":
                with patch.object(eplb_state, "vllm_version_is", lambda version: version == "0.36.0"):
                    state.rearrange_epoch = state.ft_reset_epoch
                    state.rearrange_cpu_group = None
                    error = RuntimeError("device wait failed") if rank == 0 else None
                    event = _WaitEvent(error)
                    adapter = eplb_state._ReleaseRearrangeEvent(event, state)
                    adapter.record()
                    if rank == 0:
                        model.pending_result = None
                        with pytest.raises(RuntimeError, match="device wait failed"):
                            adapter.wait(stream=None, timeout=0.1)
                        assert state.async_worker_recoverable_error == (error, state.ft_reset_epoch)
                    else:
                        assert adapter.wait(stream=None, timeout=0.1) is True
                    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                        state._all_ranks_result_ready(model)
            elif scenario == "release_recoverable_error":
                with patch.object(eplb_state, "vllm_version_is", lambda version: version == "0.36.0"):
                    if rank == 0:
                        model.pending_result = None
                        state.async_worker_recoverable_error = (RuntimeError("transfer failed"), state.ft_reset_epoch)
                    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                        state._all_ranks_result_ready(model)
                    # A reset bumps the epoch and clears stale pending results;
                    # the old epoch's error must not affect the new vote.
                    state.ft_reset_epoch += 1
                    model.pending_result = object()
                    assert state._all_ranks_result_ready(model)
            elif scenario == "drain_recoverable_error":
                state.is_async = True
                model.pending_result = None
                state.model_states = {"model": model}
                if rank == 0:
                    state.async_worker_recoverable_error = (
                        RuntimeError("transfer failed"),
                        state.ft_reset_epoch,
                    )
                with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                    state.drain_async()
            elif scenario != "reset_between_votes":
                if rank == 0:
                    model.pending_result = None
                    error = RuntimeError("transfer failed")
                    if scenario == "fatal_exit":
                        state.async_worker = SimpleNamespace(is_alive=lambda: False)
                        state.async_worker_fatal_error = error
                    else:
                        state.async_worker_recoverable_error = (error, state.ft_reset_epoch)
                    state.async_worker_error = error
                with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                    state._all_ranks_result_ready(model)
            else:
                # Both ranks have an old result. Reset can discard it before
                # a pipelined readiness vote is consumed on the next step.
                state._all_ranks_result_ready(model)
                state.ft_reset_epoch += 1
                model.pending_result = None
                assert not state._all_ranks_result_ready(model)
                model.pending_result = object()
                assert state._all_ranks_result_ready(model)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize(
    "scenario",
    [
        "one_rank_error",
        "fatal_exit",
        "reset_between_votes",
        "release_recoverable_error",
        "release_wait_failure",
        "drain_recoverable_error",
    ],
)
def test_ft_readiness(tmp_path, scenario):
    start_method = "spawn" if sys.platform == "win32" else "fork"
    torch.multiprocessing.start_processes(
        _run_rank, args=(str(tmp_path / "store"), scenario), nprocs=2, start_method=start_method
    )
