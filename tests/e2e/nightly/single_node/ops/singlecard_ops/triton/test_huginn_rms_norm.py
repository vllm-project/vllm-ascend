# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.huginn_rms_norm import fused_huginn_rms_norm

HIDDEN_SIZE = 5280
EPS = 1e-6


@pytest.fixture(scope="module")
def device():
    if not torch.npu.is_available() or torch.npu.get_device_name() != "Ascend910B3":
        pytest.skip("Requires Ascend 910B3")
    return torch.device("npu")


def _inputs(rows, device):
    torch.manual_seed(5379)
    x = torch.randn(rows, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    residual = torch.randn_like(x) * 0.5
    weight = torch.randn(HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    residual[0].zero_()
    # Include signed zeros, a BF16 tie in the residual add, and exact cancellation.
    x[:, 0] = -0.0
    residual[:, 0] = -0.0
    x[:, 1] = 1.0078125
    residual[:, 1] = 0.00390625
    residual[:, 2] = -x[:, 2]
    return x, weight, residual


def _reference(x, weight, residual, eps=EPS):
    if residual is not None:
        x = residual + x
    fp32 = x.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def _assert_bitwise_equal(result, reference):
    assert result.is_contiguous()
    torch.testing.assert_close(result.view(torch.int16), reference.view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 16, 31, 32, 128, 512, 1024, 3072])
@pytest.mark.parametrize("add_residual", [False, True])
def test_huginn_rms_norm_bitwise_parity(rows, add_residual, device):
    x, weight, residual = _inputs(rows, device)
    residual = residual if add_residual else None
    result = fused_huginn_rms_norm(x, weight, residual, EPS)
    _assert_bitwise_equal(result, _reference(x, weight, residual))


@pytest.mark.parametrize("eps", [EPS, 0.001])
def test_huginn_rms_norm_wide_range(eps, device):
    x, weight, residual = _inputs(63, device)
    exponents = torch.arange(HIDDEN_SIZE, dtype=torch.float32, device=device).remainder(41) - 20
    scale = torch.exp2(exponents).to(torch.bfloat16)
    x = x * scale
    residual = residual * scale
    result = fused_huginn_rms_norm(x, weight, residual, eps)
    _assert_bitwise_equal(result, _reference(x, weight, residual, eps))


@pytest.mark.parametrize("rows", [32, 3072])
def test_huginn_rms_norm_graph_replay(rows, device):
    x, weight, residual = _inputs(rows, device)
    fused_huginn_rms_norm(x, weight, residual, EPS)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fused_huginn_rms_norm(x, weight, residual, EPS)

    x.neg_()
    residual.mul_(0.25)
    weight.neg_()
    graph.replay()
    _assert_bitwise_equal(output, _reference(x, weight, residual))
