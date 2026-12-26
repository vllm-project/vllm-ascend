# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.activation import AscendFatreluAndMul, AscendMulAndSilu
from vllm_ascend.ops.triton.activation.gated_mul import gated_mul


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 4096), (128, 8192), (2, 3, 2080), (17, 32)])
@pytest.mark.parametrize("threshold", [None, -0.5, 0.0, 0.1, 0.5])
def test_gated_mul(dtype, shape, threshold):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=dtype)
    left, right = x.chunk(2, dim=-1)
    if threshold is not None:
        left[..., :4] = torch.tensor([threshold, -1, 0, 1], dtype=dtype)
        right[..., :4] = 2
    device_x = x.npu()
    result = gated_mul(device_x, threshold)
    if threshold is None:
        expected = left * F.silu(right.float()).to(dtype)
        tol = 2**-9 if dtype == torch.float16 else 2**-6
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)
    else:
        expected = F.threshold(left, torch.tensor(threshold, dtype=dtype).item(), 0.0) * right
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device_x.cpu(), x, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("threshold", [None, 0.1, -0.1, 0.3])
def test_gated_mul_replay(dtype, threshold):
    x = torch.randn(16, 4096, device="npu", dtype=dtype)
    graph = torch.npu.NPUGraph()
    # Exercise OOT dispatch without creating a model configuration.
    op = AscendMulAndSilu if threshold is None else AscendFatreluAndMul
    layer = object.__new__(op)
    layer.threshold = threshold
    with patch("vllm_ascend.ops.triton.activation.gated_mul.gated_mul", wraps=gated_mul) as kernel:
        layer.forward_oot(x)
        kernel.assert_not_called()
        with torch.npu.graph(graph):
            out = layer.forward_oot(x)
        kernel.assert_called_once()
    for _ in range(3):
        x.normal_()
        if threshold is not None:
            x[:, 0] = threshold
            x[:, 2048] = 1
        graph.replay()
        left, right = x.chunk(2, dim=-1)
        if threshold is not None:
            expected = F.threshold(left, threshold, 0.0) * right
            tol = 0.0
        else:
            expected = left * F.silu(right)
            tol = 2**-9 if dtype == torch.float16 else 2**-6
        torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
