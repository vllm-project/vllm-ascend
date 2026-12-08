# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Ascend 950 operator")


def reference(x, gate, weight, eps, silu=False):
    ranks, capacity, heads, dim = gate.shape
    tokens = x.shape[0]
    out = torch.zeros((ranks, capacity, heads, dim), dtype=torch.bfloat16)
    f = x.float().view(tokens, ranks, heads, dim)
    g = gate[:, :tokens].float()
    out[:, :tokens] = (
        (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).transpose(0, 1)
        * weight.float()
        * (F.silu(g) if silu else g.sigmoid())
    ).bfloat16()
    return out


@pytest.mark.parametrize(
    "ranks,capacity,tokens,weight_dtype,silu",
    [
        (8, 48, 48, torch.bfloat16, False),
        (8, 48, 48, torch.float32, False),
        (8, 17, 12, torch.float32, True),
        (1, 65, 64, torch.bfloat16, False),
        (1, 1, 0, torch.float32, False),
        (1, 0, 0, torch.float32, False),
    ],
)
def test_fused_transpose_gated_rmsnorm(ranks, capacity, tokens, weight_dtype, silu):
    eps = 1e-6
    x = torch.full((tokens, ranks, 12, 128), 0.5, dtype=torch.bfloat16)
    gate = torch.zeros((ranks, capacity, 12, 128), dtype=torch.bfloat16)
    if silu:
        gate[:, :tokens] = 0.5
    gate[:, tokens:] = torch.nan
    weight = torch.ones((128,), dtype=weight_dtype)
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    result = op(x.npu(), gate.npu(), weight.npu(), tokens, eps, silu)
    torch.testing.assert_close(result.cpu(), reference(x, gate, weight, eps, silu), rtol=2e-3, atol=2e-3)
    assert torch.count_nonzero(result[:, tokens:]).item() == 0


def test_fused_transpose_gated_rmsnorm_out_graph():
    eps = 1e-6
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm.out
    weight = torch.ones((128,), dtype=torch.float32, device="npu")
    output = torch.ones((1, 48, 12, 128), dtype=torch.bfloat16, device="npu")
    x = output[0, :45]
    raw_gate = torch.zeros((1, 48, 14, 128), dtype=torch.bfloat16, device="npu")
    gate = raw_gate[:, :, 1:13, :]
    gate[:, 45:] = torch.nan
    result = op(x, gate, weight, 45, eps, False, output)
    assert result.data_ptr() == output.data_ptr()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op(x, gate, weight, 45, eps, False, output)
    for value in (0.5, -0.25):
        x.fill_(value)
        expected = reference(x.cpu(), gate.cpu(), weight.cpu(), eps)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-3, atol=2e-3)
        assert torch.count_nonzero(output[:, 45:]).item() == 0


def test_fused_transpose_gated_rmsnorm_meta_layout():
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    gate = torch.empty((1, 48, 14, 128), device="meta", dtype=torch.bfloat16)[:, :, 1:13]
    x = torch.empty((48, 12, 128), device="meta", dtype=torch.bfloat16)
    w = torch.empty((128,), device="meta")
    out = op(x, gate, w, 48, 1e-6, False)
    assert out.shape == gate.shape and out.is_contiguous()
    assert op.out(x, gate, w, 48, 1e-6, False, out) is out
