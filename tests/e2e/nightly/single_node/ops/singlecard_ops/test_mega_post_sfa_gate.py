# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3 or A5"
)


@pytest.mark.parametrize(
    "ranks,tokens,gate_cap,out_cap,width",
    [
        (16, 4, 4, 4, 768),
        (16, 3, 4, 4, 768),
        (8, 48, 48, 48, 1536),
        (1, 48, 48, 48, 1536),
        (1, 15, 16, 17, 2050),
        (4, 1, 8, 4, 126),
        (16, 0, 0, 4, 768),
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


@pytest.mark.parametrize(
    "ranks,tokens,gate_cap,out_cap,width",
    [
        (16, 4, 4, 4, 768),
        (16, 3, 4, 4, 768),
        pytest.param(
            8,
            48,
            48,
            48,
            1536,
            marks=pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 BS12 specialization"),
        ),
        (1, 48, 48, 48, 1536),
        (1, 48, 48, 48, 126),
        (1, 48, 48, 48, 2050),
    ],
)
def test_mega_post_sfa_gate_graph(ranks, tokens, gate_cap, out_cap, width):
    op = torch.ops._C_ascend.mega_post_sfa_gate
    generator = torch.Generator().manual_seed(117)
    x_cpu = torch.randn((tokens, ranks, width), generator=generator).bfloat16()
    gate_cpu = torch.randn((ranks, gate_cap, width), generator=generator).bfloat16()
    gate_cpu[:, tokens:] = torch.nan
    x, gate = x_cpu.npu(), gate_cpu.npu()
    args = (tokens, ranks, width, gate_cap, out_cap)
    op(x, gate, *args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = op(x, gate, *args)
    for value in (1, -2):
        updated_x = x_cpu * value
        updated_gate = gate_cpu + value
        x.copy_(updated_x)
        gate.copy_(updated_gate)
        graph.replay()
        expected = torch.zeros((ranks, out_cap, width), dtype=torch.bfloat16)
        expected[:, :tokens] = updated_x.transpose(0, 1) * updated_gate[:, :tokens].float().sigmoid().bfloat16()
        torch.testing.assert_close(result.cpu().view_as(expected), expected, rtol=2e-3, atol=2e-3)


def test_mega_post_sfa_gate_invalid_capacity():
    x = torch.ones((4, 128), device="npu", dtype=torch.bfloat16)
    gate = torch.zeros_like(x)
    with pytest.raises(RuntimeError, match="capacity"):
        torch.ops._C_ascend.mega_post_sfa_gate(x, gate, 4, 1, 128, 4, 3)


def a3_reference(x, gate, tokens, out_cap):
    ranks, _, width = gate.shape
    out = torch.zeros((ranks, out_cap, width), dtype=torch.bfloat16)
    # Preserve the unfused operator's intermediate BF16 sigmoid rounding.
    out[:, :tokens] = x.transpose(0, 1) * gate[:, :tokens].float().sigmoid().bfloat16()
    return out


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3-only fusion coverage")
class TestMegaPostSfaGateA3:
    @pytest.fixture(scope="class", autouse=True)
    def require_custom_ops(self):
        assert enable_custom_op(), "A3 custom operator library failed to load"

    @pytest.mark.parametrize(
        "ranks,tokens,gate_cap,out_cap,width",
        [
            (16, 4, 4, 4, 768),
            (16, 3, 4, 4, 768),
            (8, 48, 48, 48, 1536),
            (1, 48, 48, 48, 1536),
            (1, 15, 16, 17, 2046),
            (1, 15, 16, 17, 2048),
            (1, 15, 16, 17, 2050),
            (4, 1, 8, 4, 126),
            (4, 1, 8, 4, 128),
            (4, 1, 8, 4, 130),
            (1, 63, 65, 65, 65),
            (16, 0, 0, 4, 768),
            (1, 0, 0, 0, 1536),
        ],
    )
    def test_mega_post_sfa_gate(self, ranks, tokens, gate_cap, out_cap, width):
        generator = torch.Generator().manual_seed(117)
        x = (torch.randn((tokens, ranks, width), generator=generator) * 0.5).bfloat16()
        gate = (torch.randn((ranks, gate_cap, width), generator=generator) * 0.5).bfloat16()
        gate[:, tokens:] = torch.nan
        expected = a3_reference(x, gate, tokens, out_cap)
        op = torch.ops._C_ascend.mega_post_sfa_gate
        params = (tokens, ranks, width, gate_cap, out_cap)
        x_npu, gate_npu = x.npu(), gate.npu()
        actual = op(x_npu, gate_npu, *params)
        torch.testing.assert_close(actual.cpu().view_as(expected), expected, rtol=8e-3, atol=2e-3)
        assert torch.count_nonzero(actual.view_as(expected)[:, tokens:]).item() == 0
        torch.testing.assert_close(x_npu.cpu(), x, rtol=0, atol=0)
        torch.testing.assert_close(gate_npu.cpu(), gate, rtol=0, atol=0, equal_nan=True)
        meta = op(x.to("meta"), gate.to("meta"), *params)
        assert meta.shape == actual.shape and meta.dtype == actual.dtype and meta.is_contiguous()

    @pytest.mark.parametrize(
        "ranks,tokens,gate_cap,out_cap,width",
        [
            (16, 4, 4, 4, 768),
            (16, 3, 4, 4, 768),
            (8, 48, 48, 48, 1536),
            (1, 48, 48, 48, 1536),
            (1, 48, 48, 48, 126),
            (1, 48, 48, 48, 2050),
        ],
    )
    def test_mega_post_sfa_gate_graph(self, ranks, tokens, gate_cap, out_cap, width):
        op = torch.ops._C_ascend.mega_post_sfa_gate
        generator = torch.Generator().manual_seed(117)
        x_cpu = torch.randn((tokens, ranks, width), generator=generator).bfloat16()
        gate_cpu = torch.randn((ranks, gate_cap, width), generator=generator).bfloat16()
        gate_cpu[:, tokens:] = torch.nan
        x, gate = x_cpu.npu(), gate_cpu.npu()
        args = (tokens, ranks, width, gate_cap, out_cap)
        op(x, gate, *args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = op(x, gate, *args)
        for value in (1, -2):
            updated_x = x_cpu * value
            updated_gate = gate_cpu + value
            x.copy_(updated_x)
            gate.copy_(updated_gate)
            graph.replay()
            expected = a3_reference(updated_x, updated_gate, tokens, out_cap)
            torch.testing.assert_close(result.cpu().view_as(expected), expected, rtol=8e-3, atol=2e-3)
            assert torch.count_nonzero(result.view_as(expected)[:, tokens:]).item() == 0

    def test_mega_post_sfa_gate_invalid_capacity(self):
        x = torch.ones((4, 128), device="npu", dtype=torch.bfloat16)
        gate = torch.zeros_like(x)
        with pytest.raises(RuntimeError, match="capacity"):
            torch.ops._C_ascend.mega_post_sfa_gate(x, gate, 4, 1, 128, 4, 3)
