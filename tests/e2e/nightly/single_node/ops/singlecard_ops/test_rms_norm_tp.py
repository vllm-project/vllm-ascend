# SPDX-License-Identifier: Apache-2.0
"""TP smoke tests for the vllm-ascend FP32 RMSNorm helper."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from vllm_ascend.ops.rms_norm_tp import rms_norm_tp


def _golden(x, w, eps):
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    return ((x32 * torch.rsqrt(var + eps)) * w.float()).to(x.dtype)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_tp_modes_single_rank():
    """On a single rank all three modes must agree with the local FP32 chain.

    Skipped under ``torchrun``: every worker would try to be rank 0 of its own
    world-size-1 group on the same address, and the second one blocks in the
    TCP store until the port timeout.
    """
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        pytest.skip("world-size-1 case; run outside torchrun")
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1, init_method="tcp://127.0.0.1:29587")
    torch.manual_seed(17)
    x = torch.randn(16, 5120, dtype=torch.float32)
    w = torch.randn(5120, dtype=torch.float32)
    gold = _golden(x, w, 1e-6)
    for mode in ("all_reduce", "replicated", "gather"):
        got = rms_norm_tp(x, w, group=None, mode=mode, use_custom_op=False)
        torch.testing.assert_close(got, gold, rtol=1e-5, atol=1e-6)
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
def test_tp_modes_npu_world2():
    """Run with ``torchrun --nproc-per-node=2``.

    ``torchrun`` exports ``RANK``/``WORLD_SIZE`` but does not create the
    process group, so this test creates it: with HCCL on one device per rank.
    Without the variables the test is a single-process run and is skipped.
    """
    if os.getenv("WORLD_SIZE") is None:
        pytest.skip("requires torchrun --nproc-per-node=2 (WORLD_SIZE unset)")
    world = int(os.environ["WORLD_SIZE"])
    if world < 2:
        pytest.skip(f"needs >= 2 ranks, got {world}")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        hidden = 5120
        assert hidden % world == 0, f"{hidden} must shard evenly over {world} ranks"
        shard = hidden // world
        # Same logical row on every rank, so the comparison is against the
        # full-hidden golden below instead of only checking for finiteness.
        torch.manual_seed(23)
        full_x = torch.randn(8, hidden, dtype=torch.float32, device="npu")
        full_w = torch.randn(hidden, dtype=torch.float32, device="npu")
        gold = _golden(full_x, full_w, 1e-6)
        cols = slice(rank * shard, (rank + 1) * shard)
        x = full_x[:, cols].contiguous()
        w = full_w[cols].contiguous()
        for mode in ("all_reduce", "gather"):
            got = rms_norm_tp(x, w, group=None, mode=mode, use_custom_op=False)
            assert got.shape == x.shape
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got, gold[:, cols], rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()
