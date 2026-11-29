# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add


@pytest.mark.parametrize("rows,width", [(0, 2560), (1, 128), (32, 2560), (1792, 2560), (2048, 2560), (7, 129)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_expert_gate_add(rows, width, dtype):
    # Unequal row strides catch accidental assumptions about packed inputs.
    shared = torch.randn(rows, width + 16, device="npu", dtype=dtype)[:, :width]
    routed = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]
    gate = torch.randn(rows, 3, device="npu", dtype=dtype)[:, 1:2]
    expected = torch.sigmoid(gate) * shared + routed
    actual = shared_expert_gate_add(shared, gate, routed)
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
