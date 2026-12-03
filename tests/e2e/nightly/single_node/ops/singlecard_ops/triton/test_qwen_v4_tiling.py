# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen tiling and its boundary/fallback contracts."""

import pytest
import torch

from vllm_ascend.ops.triton.fla.fused_gdn_prepare import fused_gdn_prepare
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


@pytest.mark.parametrize("rows", [0, 1, 31, 32, 33, 128, 307, 1792, 3892])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gdn_rows_and_padding(rows, dtype):
    packed = torch.randn(rows, 8208, device="npu", dtype=dtype)[:, :8192]
    ba = torch.randn(rows, 56, device="npu", dtype=torch.float32)[:, 4:52]
    core = torch.full((rows, 24, 128), float("nan"), device="npu", dtype=dtype)
    q, z, b, a, out = fused_gdn_prepare(packed, ba, 5120, 24, 128, core_attn_out=core)
    torch.testing.assert_close(q, packed[:, :5120], rtol=0, atol=0)
    torch.testing.assert_close(z, packed[:, 5120:].reshape(rows, 24, 128), rtol=0, atol=0)
    torch.testing.assert_close(b, ba[:, :24], rtol=0, atol=0)
    torch.testing.assert_close(a, ba[:, 24:], rtol=0, atol=0)
    assert out.data_ptr() == core.data_ptr()
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 128, 896, 1792])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_moe_rows_strides_and_replay(rows, dtype):
    s = torch.randn(rows, 2576, device="npu", dtype=dtype)[:, :2560]
    r = torch.randn(rows, 2592, device="npu", dtype=dtype)[:, :2560]
    g = torch.randn(rows, 3, device="npu", dtype=dtype)[:, 1:2]
    expected = torch.sigmoid(g) * s + r
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(shared_expert_gate_add(s, g, r), expected, rtol=tolerance, atol=tolerance)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = shared_expert_gate_add(s, g, r)
    g.copy_(torch.randn_like(g))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, torch.sigmoid(g) * s + r, rtol=tolerance, atol=tolerance)
