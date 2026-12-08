# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Ascend 950 operator")


@pytest.mark.parametrize(
    "ranks,tokens,gate_cap,out_cap,width",
    [
        (8, 48, 48, 48, 1536),
        (1, 48, 48, 48, 1536),
        (1, 15, 16, 17, 2050),
        (4, 1, 8, 4, 126),
        (1, 0, 0, 0, 1536),
    ],
)
def test_mega_post_sfa_gate(ranks, tokens, gate_cap, out_cap, width):
    generator = torch.Generator().manual_seed(117)
    x = (torch.randn((tokens, ranks, width), generator=generator) * 0.5).bfloat16()
    gate = (torch.randn((ranks, gate_cap, width), generator=generator) * 0.5).bfloat16()
    gate[:, tokens:] = torch.nan
    expected = torch.zeros((ranks, out_cap, width), dtype=torch.bfloat16)
    expected[:, :tokens] = x.transpose(0, 1) * gate[:, :tokens].float().sigmoid().bfloat16()
    op = torch.ops._C_ascend.mega_post_sfa_gate
    params = (tokens, ranks, width, gate_cap, out_cap)
    actual = op(x.npu(), gate.npu(), *params)
    torch.testing.assert_close(actual.cpu().view_as(expected), expected, rtol=2e-3, atol=2e-3)
    assert torch.count_nonzero(actual.view_as(expected)[:, tokens:]).item() == 0
    assert op(x.to("meta"), gate.to("meta"), *params).shape == actual.shape


@pytest.mark.parametrize("width", [1536, 126, 2050])
def test_mega_post_sfa_gate_single_rank_graph(width):
    op = torch.ops._C_ascend.mega_post_sfa_gate
    generator = torch.Generator().manual_seed(117)
    x_cpu = torch.randn((48, width), generator=generator).bfloat16()
    gate_cpu = torch.randn((1, 48, width), generator=generator).bfloat16()
    x, gate = x_cpu.npu(), gate_cpu.npu()
    args = (48, 1, width, 48, 48)
    op(x, gate, *args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = op(x, gate, *args)
    for value in (1, -2):
        updated_gate = gate_cpu + value
        gate.copy_(updated_gate)
        graph.replay()
        expected = x_cpu.unsqueeze(0) * updated_gate.float().sigmoid().bfloat16()
        torch.testing.assert_close(result.cpu().view_as(expected), expected, rtol=2e-3, atol=2e-3)


def test_mega_post_sfa_gate_invalid_capacity():
    x = torch.ones((4, 128), device="npu", dtype=torch.bfloat16)
    gate = torch.zeros_like(x)
    with pytest.raises(RuntimeError, match="capacity"):
        torch.ops._C_ascend.mega_post_sfa_gate(x, gate, 4, 1, 128, 4, 3)
