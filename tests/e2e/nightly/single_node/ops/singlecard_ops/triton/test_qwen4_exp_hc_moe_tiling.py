# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen HC/MoE tiling and fallback contracts."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final
from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add


@pytest.mark.parametrize("rows", [0, 1, 31, 32, 33, 128, 896, 1792])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_hc_channels_and_fallback(rows, dtype):
    r = torch.randn(rows, 10256, device="npu", dtype=dtype)[:, :10240]
    x = torch.randn(rows, 2576, device="npu", dtype=dtype)[:, :2560]
    g = torch.randn(rows, 6, device="npu", dtype=dtype)[:, 1:5]
    expected = (
        (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :] * g.float()[:, :, None])
        .reshape(rows, 10240)
        .to(dtype)
    )
    torch.testing.assert_close(_hc_combine_final(r, x, g, 4), expected, rtol=1e-5, atol=1e-5)
    expected = (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :]).reshape(rows, 10240).to(dtype)
    torch.testing.assert_close(_hc_combine_final(r, x, None, 4), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 128, 896, 1792])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_moe_rows_strides_and_replay(rows, dtype):
    shared = torch.randn(rows, 2576, device="npu", dtype=dtype)[:, :2560]
    routed = torch.randn(rows, 2592, device="npu", dtype=dtype)[:, :2560]
    gate = torch.randn(rows, 3, device="npu", dtype=dtype)[:, 1:2]
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    expected = torch.sigmoid(gate) * shared + routed
    torch.testing.assert_close(shared_expert_gate_add(shared, gate, routed), expected, rtol=tolerance, atol=tolerance)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = shared_expert_gate_add(shared, gate, routed)
    gate.copy_(torch.randn_like(gate))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, torch.sigmoid(gate) * shared + routed, rtol=tolerance, atol=tolerance)
