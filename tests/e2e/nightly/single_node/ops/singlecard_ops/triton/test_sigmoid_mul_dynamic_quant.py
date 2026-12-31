# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.ops.triton.activation.sigmoid_mul_dynamic_quant import sigmoid_mul_dynamic_quant


def _check_against_dynamic_quant(attn_output, gate):
    gated = attn_output * torch.sigmoid(gate)
    expected, expected_scale = torch_npu.npu_dynamic_quant(gated, dst_type=torch.int8)
    actual, scale = sigmoid_mul_dynamic_quant(attn_output, gate)

    torch.testing.assert_close(scale, expected_scale, rtol=1e-6, atol=0)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.device == expected.device
    # FP32 division and reciprocal multiplication may straddle a rounding tie.
    # Allow adjacent codes only when the normalized value is at their midpoint.
    actual, expected = actual.cpu(), expected.cpu()
    rows, cols = torch.where(actual != expected)
    if rows.numel():
        lhs, rhs = actual[rows, cols].double(), expected[rows, cols].double()
        assert ((lhs - rhs).abs() == 1).all()
        normalized = gated.cpu()[rows, cols].double() / expected_scale.cpu()[rows]
        torch.testing.assert_close(normalized, (lhs + rhs) / 2, atol=4 * torch.finfo(torch.float32).eps * 127, rtol=0)
    return actual


@pytest.mark.parametrize("tokens,width", [(1, 4096), (17, 256), (8, 512), (9, 1024), (63, 2048), (12800, 4096)])
@torch.inference_mode()
def test_sigmoid_mul_dynamic_quant(tokens, width):
    torch.manual_seed(42)
    attn_output = torch.randn(tokens, width, dtype=torch.bfloat16, device="npu")
    _check_against_dynamic_quant(attn_output, torch.randn_like(attn_output))


@torch.inference_mode()
def test_zero_rows_and_exact_rounding_ties():
    # A zero gate halves the second row, giving scale 1 and signed half-integers.
    attn_output = torch.zeros(3, 4096, dtype=torch.bfloat16)
    attn_output[1, :8] = torch.tensor([254, -254, 1, -1, 3, -3, 5, -5])
    attn_output[2, -2:] = torch.tensor([-4, 4])
    gate = torch.zeros_like(attn_output)
    gate[2, -2:] = torch.tensor([100, -100])
    attn_output, gate = attn_output.npu(), gate.npu()
    before = attn_output.clone(), gate.clone()
    codes = _check_against_dynamic_quant(attn_output, gate)
    assert not codes[0].any()
    assert codes[1, :8].tolist() == [127, -127, 0, 0, 2, -2, 2, -2]
    torch.testing.assert_close((attn_output, gate), before, rtol=0, atol=0)
