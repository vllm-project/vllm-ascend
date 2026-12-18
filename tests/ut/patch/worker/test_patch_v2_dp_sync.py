# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from vllm.v1.worker.gpu import dp_utils

from vllm_ascend.distributed import utils as dist_utils
from vllm_ascend.patch.worker.patch_v2 import patch_model_runner as runner


@pytest.mark.parametrize("tp_rank", [0, 2])
def test_vision_dp_exchange(monkeypatch, tp_rank):
    dp = SimpleNamespace(rank_in_group=0, ranks=[tp_rank, tp_rank + 4], cpu_group=object(), world_size=2)
    tp = SimpleNamespace(rank_in_group=tp_rank, ranks=list(range(4)), cpu_group=object())
    monkeypatch.setattr(runner, "get_dp_group", lambda: dp)
    monkeypatch.setattr(runner, "get_tp_group", lambda: tp)
    monkeypatch.setattr(dp_utils, "dist", dist)
    original = dist.all_reduce
    runner.install_vision_dp_sync()
    assert dist.all_reduce is original
    comm = Mock(wraps=dist)
    comm.ReduceOp = dist.ReduceOp
    monkeypatch.setattr(runner, "dist", comm)
    monkeypatch.setattr(dist_utils, "dist", comm)
    batch = torch.zeros(6, 2, dtype=torch.int32)
    batch[:, 0] = torch.tensor([8, 2, 1, 1, 0, 8])
    other = torch.tensor([12, 2, 1, 1, 0, 12])

    def gather(tensor, outputs, **kwargs):
        outputs[0].copy_(tensor)
        outputs[1].zero_()
        outputs[1][:, 1] = other

    comm.reduce.side_effect = lambda modes, **kwargs: modes.zero_()
    comm.gather.side_effect = gather
    comm.broadcast.return_value = None
    dp_utils.dist.all_reduce(batch, group=dp.cpu_group)
    assert comm.reduce.call_args.kwargs == dict(dst=0, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    assert comm.broadcast.call_args.kwargs == dict(src=0, group=tp.cpu_group)
    if tp_rank == 0:
        assert comm.broadcast.call_count == 2
        assert batch[1, 0] == 0
        assert torch.equal(batch[:, 1], other)
    else:
        comm.gather.assert_not_called()
        comm.broadcast.assert_called_once()

    comm.all_reduce.return_value = None
    dp_utils.dist.all_reduce(batch, group=tp.cpu_group)
    comm.all_reduce.assert_called_once()
