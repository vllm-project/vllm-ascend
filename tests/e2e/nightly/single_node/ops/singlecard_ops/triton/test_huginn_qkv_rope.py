# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.models.huginn import RavenAttention
from vllm_ascend.ops.triton.huginn_qkv_rope import fused_huginn_qkv_rope

HEADS = 55
HEAD_DIM = 96
HIDDEN_SIZE = HEADS * HEAD_DIM


@pytest.fixture(scope="module")
def device():
    if not torch.npu.is_available() or torch.npu.get_device_name() != "Ascend910B3":
        pytest.skip("Requires Ascend 910B3")
    return torch.device("npu")


def _inputs(rows, device):
    torch.manual_seed(3627)
    qkv = torch.randn(rows, 3 * HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    bias = torch.randn(2, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device) * 0.125
    # Exercise ties in the BF16 bias add and signed zeros in V.
    qkv[:, 0] = 1.0
    qkv[:, 1] = 1.0078125
    bias[0, 0, :2] = 0.00390625
    qkv[:, -1] = -0.0
    scale = 10000 ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    angles = torch.outer(torch.arange(31, 31 + rows, dtype=torch.float32), scale)
    cos = angles.cos().unsqueeze(1).to(device)
    sin = angles.sin().unsqueeze(1).to(device)
    return qkv, bias, cos, sin


def _reference(qkv, bias, cos, sin):
    query, key, value = qkv.split(HIDDEN_SIZE, dim=-1)
    q = RavenAttention.rotate(query.unflatten(-1, (HEADS, HEAD_DIM)) + bias[0], cos, sin).flatten(-2)
    k = RavenAttention.rotate(key.unflatten(-1, (HEADS, HEAD_DIM)) + bias[1], cos, sin).flatten(-2)
    return q, k, value.contiguous()


def _assert_bitwise_equal(actual, expected):
    for result, reference in zip(actual, expected, strict=True):
        assert result.is_contiguous()
        torch.testing.assert_close(result.view(torch.int16), reference.view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 16, 31, 32, 128, 511, 512, 1024, 3072])
def test_huginn_qkv_rope_bitwise_parity(rows, device):
    args = _inputs(rows, device)
    _assert_bitwise_equal(fused_huginn_qkv_rope(*args), _reference(*args))


@pytest.mark.parametrize("rows", [32, 3072])
def test_huginn_qkv_rope_graph_replay(rows, device):
    args = _inputs(rows, device)
    fused_huginn_qkv_rope(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fused_huginn_qkv_rope(*args)

    args[0].neg_()
    args[3].neg_()
    graph.replay()
    _assert_bitwise_equal(output, _reference(*args))
