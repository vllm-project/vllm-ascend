# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.activation.geglu import geglu

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


def _unexpected_fallback(x):
    pytest.fail("Eligible input unexpectedly used the native fallback")


@pytest.mark.parametrize(
    ("rows", "width"), [(512, 2688), (513, 5376), (1024, 10752), (512, 12288), (513, 21504), (1024, 24576)]
)
def test_geglu_rounds_before_multiplication(rows, width):
    x = torch.randn((rows, 2 * width), device="npu", dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(gate, approximate="tanh") * up
    torch.testing.assert_close(geglu(x, _unexpected_fallback), expected, rtol=0, atol=0)


@pytest.mark.parametrize("block", [3072, 2688])
def test_geglu_finite_bf16_gate(block):
    gate = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)]
    repeats = block // math.gcd(gate.numel(), block)
    rows = gate.numel() * repeats // block
    repeats *= (512 + rows - 1) // rows
    gate = gate.repeat(repeats).reshape(-1, block).npu()
    x = torch.cat((gate, torch.ones_like(gate)), dim=-1)
    torch.testing.assert_close(
        geglu(x, _unexpected_fallback), torch.nn.functional.gelu(gate, approximate="tanh"), rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [2688, 21504])
def test_geglu_graph_replay(width):
    x = torch.randn((512, 2 * width), device="npu", dtype=torch.bfloat16)
    geglu(x, _unexpected_fallback)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = geglu(x, _unexpected_fallback)
    for _ in range(2):
        x.normal_()
        graph.replay()
        torch.npu.synchronize()
        gate, up = x.chunk(2, dim=-1)
        torch.testing.assert_close(output, torch.nn.functional.gelu(gate, approximate="tanh") * up, rtol=0, atol=0)
