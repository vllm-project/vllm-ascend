# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from vllm_ascend.ops.triton.qwen4_exp import mtp_sampling  # noqa: F401


def _check_draft_argmax(rank, world_size, rendezvous):
    torch_npu.npu.set_device(rank)
    dist.init_process_group(
        "hccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(minutes=3)
    )
    try:
        width = 512
        logits = torch.full((5, world_size * width), -1.0, dtype=torch.bfloat16)
        # A NaN-only shard must lose to a finite score, but tie with -inf.
        logits[0, :width] = torch.nan
        logits[0, width + 1] = 3
        logits[1, :width] = torch.nan
        logits[1, width:] = -torch.inf
        logits[2, width - 1 : width + 1] = 2
        logits[3, -1] = 4
        logits[4, 0] = 5
        logits = logits.npu()
        local = logits.chunk(world_size, dim=-1)[rank].contiguous()
        pair = torch.ops.vllm.ascend_pack_local_argmax_pair(local, greedy_argmax(local), rank * width)
        gathered = pair.new_empty((world_size * pair.shape[0], 2))
        dist.all_gather_into_tensor(gathered, pair)
        actual = torch.ops.vllm.ascend_reduce_tp_argmax_pairs(gathered, world_size)
        torch.testing.assert_close(actual, greedy_argmax(logits), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@pytest.mark.parametrize("world_size", [2, 4])
def test_qwen4_mtp_draft_argmax_tp(world_size, tmp_path):
    if torch_npu.npu.device_count() < world_size:
        pytest.skip(f"Requires {world_size} NPU devices")
    mp.spawn(_check_draft_argmax, args=(world_size, (tmp_path / "hccl").as_uri()), nprocs=world_size, join=True)
