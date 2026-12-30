# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.triton.huginn_swiglu import INTERMEDIATE_SIZE, fused_huginn_swiglu


@pytest.fixture(scope="module")
def device():
    if not torch.npu.is_available() or torch.npu.get_device_name() != "Ascend910B3":
        pytest.skip("Requires Ascend 910B3")
    return torch.device("npu")


def _reference(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _assert_exact(actual, expected):
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [33, 64, 127, 256, 511, 512, 1024, 2048])
def test_huginn_swiglu_bitwise_parity(rows, device):
    torch.manual_seed(8811)
    gate_up = torch.randn((rows, 2 * INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device)
    _assert_exact(fused_huginn_swiglu(gate_up), _reference(gate_up))


@pytest.mark.parametrize("scale", [1.0, -1.0, 0.00390625])
def test_huginn_swiglu_all_gate_bit_patterns(scale, device):
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    gate = torch.zeros(33, INTERMEDIATE_SIZE, dtype=torch.bfloat16, device=device)
    gate.flatten()[: bits.numel()].copy_(bits.view(torch.bfloat16).to(device))
    gate_up = torch.cat((gate, torch.full_like(gate, scale)), dim=-1)
    _assert_exact(fused_huginn_swiglu(gate_up), _reference(gate_up))


def test_huginn_swiglu_graph_replay(device):
    gate_up = torch.randn((512, 2 * INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device)
    fused_huginn_swiglu(gate_up)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fused_huginn_swiglu(gate_up)

    gate_up.neg_()
    graph.replay()
    _assert_exact(output, _reference(gate_up))
