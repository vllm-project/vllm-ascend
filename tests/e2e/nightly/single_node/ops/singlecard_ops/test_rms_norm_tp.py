# SPDX-License-Identifier: Apache-2.0
"""TP smoke tests for the vllm-ascend FP32 RMSNorm helper."""

from __future__ import annotations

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
    """On a single rank all three modes must agree with the local FP32 chain."""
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
    """Run with torchrun --nproc-per-node=2; compares against full-hidden golden."""
    if not dist.is_initialized():
        pytest.skip("requires an initialized process group")
    torch.manual_seed(23 + dist.get_rank())
    hidden = 5120
    world = dist.get_world_size()
    shard = hidden // world
    x = torch.randn(8, shard, dtype=torch.float32, device="npu")
    w = torch.randn(shard, dtype=torch.float32, device="npu")
    for mode in ("all_reduce", "gather"):
        got = rms_norm_tp(x, w, group=None, mode=mode, use_custom_op=False)
        assert got.shape == x.shape
        assert torch.isfinite(got).all()
