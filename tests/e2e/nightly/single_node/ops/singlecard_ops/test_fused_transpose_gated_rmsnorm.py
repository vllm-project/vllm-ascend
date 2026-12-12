# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3 or A5"
)


def reference(x, gate, weight, eps, silu=False, *, compute_dtype=torch.float32):
    ranks, capacity, heads, dim = gate.shape
    tokens = x.shape[0]
    out = torch.zeros((ranks, capacity, heads, dim), dtype=compute_dtype)
    f = x.to(compute_dtype).view(tokens, ranks, heads, dim)
    g = gate[:, :tokens].to(compute_dtype)
    out[:, :tokens] = (
        (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).transpose(0, 1)
        * weight.to(compute_dtype)
        * (F.silu(g) if silu else g.sigmoid())
    )
    return out


def assert_norm_close(actual, x, gate, weight, eps, silu=False):
    expected = reference(x, gate, weight, eps, silu).bfloat16()
    rtol = atol = 2e-3
    if not torch.isclose(actual, expected, rtol=rtol, atol=atol).all():
        # FP32 reductions and the gate can round in opposite directions at a BF16 midpoint.
        # Require adjacent BF16 values and verify the midpoint with an independent FP64 calculation.
        precise = reference(x, gate, weight, eps, silu, compute_dtype=torch.float64)
        adjacent = torch.nextafter(expected, actual) == actual
        midpoint = (actual.double() + expected.double()) * 0.5
        near_midpoint = (precise - midpoint).abs() <= 8 * torch.finfo(torch.float32).eps * precise.abs()
        expected = torch.where(adjacent & near_midpoint, actual, expected)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "ranks,capacity,tokens,heads,weight_dtype,silu",
    [
        (8, 48, 48, 12, torch.bfloat16, False),
        (8, 48, 48, 12, torch.float32, False),
        (8, 17, 12, 12, torch.float32, True),
        (1, 65, 64, 12, torch.bfloat16, False),
        (1, 1, 0, 12, torch.float32, False),
        (1, 0, 0, 12, torch.float32, False),
        (16, 4, 4, 6, torch.bfloat16, False),
        (16, 4, 3, 6, torch.float32, True),
        (16, 4, 0, 6, torch.float32, False),
        (1, 9, 7, 6, torch.bfloat16, True),
        (3, 10, 9, 1, torch.float32, False),
    ],
)
@pytest.mark.parametrize("random_inputs", [False, True], ids=["constant", "random"])
def test_fused_transpose_gated_rmsnorm(ranks, capacity, tokens, heads, weight_dtype, silu, random_inputs):
    eps = 1e-6
    generator = torch.Generator().manual_seed(24596)
    x = torch.randn((tokens, ranks, heads, 128), generator=generator).bfloat16()
    gate = torch.randn((ranks, capacity, heads, 128), generator=generator).bfloat16()
    weight = torch.randn((128,), generator=generator).to(weight_dtype)
    if not random_inputs:
        x.fill_(0.5)
        gate.fill_(0.5 if silu else 0)
        weight.fill_(1)
    gate[:, tokens:] = torch.nan
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    result = op(x.npu(), gate.npu(), weight.npu(), tokens, eps, silu)
    assert_norm_close(result.cpu(), x, gate, weight, eps, silu)
    assert torch.count_nonzero(result[:, tokens:]).item() == 0


@pytest.mark.parametrize("capacity,tokens,heads,silu", [(48, 45, 12, False), (4, 3, 6, True), (9, 7, 1, False)])
def test_fused_transpose_gated_rmsnorm_out_graph(capacity, tokens, heads, silu):
    eps = 1e-6
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm.out
    weight = torch.linspace(-1.0, 1.0, 128, device="npu")
    output = torch.ones((1, capacity, heads, 128), dtype=torch.bfloat16, device="npu")
    x = output[0, :tokens]
    raw_gate = torch.zeros((1, capacity, heads + 2, 128), dtype=torch.bfloat16, device="npu")
    gate = raw_gate[:, :, 1 : heads + 1, :]
    gate[:, tokens:] = torch.nan
    result = op(x, gate, weight, tokens, eps, silu, output)
    assert result.data_ptr() == output.data_ptr()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op(x, gate, weight, tokens, eps, silu, output)
    for value in (0.5, -0.25):
        x.fill_(value)
        gate[:, :tokens].fill_(value * 3)
        expected = reference(x.cpu(), gate.cpu(), weight.cpu(), eps, silu).bfloat16()
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-3, atol=2e-3)
        assert torch.count_nonzero(output[:, tokens:]).item() == 0


@pytest.mark.parametrize("silu", [False, True])
def test_fused_transpose_gated_rmsnorm_tp16_graph(silu):
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    generator = torch.Generator().manual_seed(24596)
    x = torch.randn((3, 16, 6, 128), generator=generator).bfloat16().npu()
    gate = torch.randn((16, 4, 6, 128), generator=generator).bfloat16().npu()
    gate[:, 3:] = torch.nan
    weight = torch.linspace(-1.0, 1.0, 128).npu()
    op(x, gate, weight, 3, 1e-6, silu)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = op(x, gate, weight, 3, 1e-6, silu)
    for scale in (0.5, -0.25):
        x.mul_(scale)
        gate[:, :3].add_(scale)
        expected = reference(x.cpu(), gate.cpu(), weight.cpu(), 1e-6, silu).bfloat16()
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=2e-3, atol=2e-3)
        assert torch.count_nonzero(output[:, 3:]).item() == 0


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 BS12 specialization")
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_fused_transpose_gated_rmsnorm_bs12_graph(eps):
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    generator = torch.Generator().manual_seed(24596)
    x = torch.randn((48, 8, 12, 128), generator=generator).bfloat16().npu()
    gate = torch.randn((8, 48, 12, 128), generator=generator).bfloat16().npu()
    weight = torch.randn((128,), generator=generator).bfloat16().npu()
    op(x, gate, weight, 48, eps)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = op(x, gate, weight, 48, eps)
    for scale in (0.5, -0.25):
        x.mul_(scale)
        gate.add_(scale)
        graph.replay()
        assert_norm_close(output.cpu(), x.cpu(), gate.cpu(), weight.cpu(), eps)


def test_fused_transpose_gated_rmsnorm_meta_layout():
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    gate = torch.empty((1, 48, 14, 128), device="meta", dtype=torch.bfloat16)[:, :, 1:13]
    x = torch.empty((48, 12, 128), device="meta", dtype=torch.bfloat16)
    w = torch.empty((128,), device="meta")
    out = op(x, gate, w, 48, 1e-6, False)
    assert out.shape == gate.shape and out.is_contiguous()
    assert op.out(x, gate, w, 48, 1e-6, False, out) is out


def a3_reference(x, gate, weight, eps, silu=False):
    ranks, capacity, heads, dim = gate.shape
    tokens = x.shape[0]
    out = torch.zeros((ranks, capacity, heads, dim), dtype=torch.float32)
    f = x.float().view(tokens, ranks, heads, dim)
    g = gate[:, :tokens].float()
    out[:, :tokens] = (
        (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).transpose(0, 1)
        * weight.float()
        * (F.silu(g) if silu else g.sigmoid())
    )
    return out.bfloat16()


def assert_a3_norm_close(actual, x, gate, weight, eps, silu=False):
    # Allow a BF16 rounding step while keeping the FP32 a3_reference independent.
    torch.testing.assert_close(actual, a3_reference(x, gate, weight, eps, silu), rtol=8e-3, atol=2e-3)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3-only fusion coverage")
class TestFusedTransposeGatedRmsnormA3:
    @pytest.fixture(scope="class", autouse=True)
    def require_custom_ops(self):
        assert enable_custom_op(), "A3 custom operator library failed to load"

    @pytest.mark.parametrize(
        "ranks,capacity,tokens,heads",
        [
            (8, 47, 47, 12),
            (8, 48, 48, 12),
            (8, 49, 48, 12),
            (8, 17, 12, 12),
            (1, 65, 64, 12),
            (1, 1, 0, 12),
            (1, 0, 0, 12),
            (16, 4, 4, 6),
            (16, 4, 3, 6),
            (16, 4, 0, 6),
            (1, 9, 7, 6),
            (3, 10, 9, 1),
        ],
    )
    @pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("silu", [False, True], ids=["sigmoid", "silu"])
    @pytest.mark.parametrize("random_inputs", [False, True], ids=["constant", "random"])
    def test_fused_transpose_gated_rmsnorm(self, ranks, capacity, tokens, heads, weight_dtype, silu, random_inputs):
        eps = 1e-6
        generator = torch.Generator().manual_seed(24596)
        x = torch.randn((tokens, ranks, heads, 128), generator=generator).bfloat16()
        gate = torch.randn((ranks, capacity, heads, 128), generator=generator).bfloat16()
        weight = torch.randn((128,), generator=generator).to(weight_dtype)
        if not random_inputs:
            x.fill_(0.5)
            gate.fill_(0.5 if silu else 0)
            weight.fill_(1)
        gate[:, tokens:] = torch.nan
        op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
        x_npu, gate_npu, weight_npu = x.npu(), gate.npu(), weight.npu()
        result = op(x_npu, gate_npu, weight_npu, tokens, eps, silu)
        assert_a3_norm_close(result.cpu(), x, gate, weight, eps, silu)
        assert torch.count_nonzero(result[:, tokens:]).item() == 0
        torch.testing.assert_close(x_npu.cpu(), x, rtol=0, atol=0)
        torch.testing.assert_close(gate_npu.cpu(), gate, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(weight_npu.cpu(), weight, rtol=0, atol=0)
        meta = op(x.to("meta"), gate.to("meta"), weight.to("meta"), tokens, eps, silu)
        assert meta.shape == result.shape and meta.dtype == result.dtype and meta.is_contiguous()

    @pytest.mark.parametrize("capacity,tokens,heads,silu", [(48, 45, 12, False), (4, 3, 6, True), (9, 7, 1, False)])
    @pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("alias_input", [False, True], ids=["separate", "alias"])
    def test_fused_transpose_gated_rmsnorm_out_graph(self, capacity, tokens, heads, silu, weight_dtype, alias_input):
        eps = 1e-6
        op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm.out
        weight = torch.linspace(-1.0, 1.0, 128, dtype=weight_dtype, device="npu")
        output = torch.ones((1, capacity, heads, 128), dtype=torch.bfloat16, device="npu")
        x = output[0, :tokens] if alias_input else torch.ones_like(output[0, :tokens])
        raw_gate = torch.zeros((1, capacity, heads + 2, 128), dtype=torch.bfloat16, device="npu")
        gate = raw_gate[:, :, 1 : heads + 1, :]
        gate[:, tokens:] = torch.nan
        original_x = x.cpu().clone()
        result = op(x, gate, weight, tokens, eps, silu, output)
        assert result.data_ptr() == output.data_ptr()
        assert_a3_norm_close(result.cpu(), original_x, gate.cpu(), weight.cpu(), eps, silu)
        meta_out = output.to("meta")
        meta_gate = raw_gate.to("meta")[:, :, 1 : heads + 1, :]
        meta_x = meta_out[0, :tokens] if alias_input else x.to("meta")
        assert op(meta_x, meta_gate, weight.to("meta"), tokens, eps, silu, meta_out) is meta_out
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            op(x, gate, weight, tokens, eps, silu, output)
        for value in (0.5, -0.25):
            x.fill_(value)
            gate[:, :tokens].fill_(value * 3)
            original_x = x.cpu().clone()
            expected = a3_reference(original_x, gate.cpu(), weight.cpu(), eps, silu)
            graph.replay()
            torch.testing.assert_close(output.cpu(), expected, rtol=8e-3, atol=2e-3)
            # Check the actual input view as well as the returned output alias.
            expected_x = expected[0, :tokens] if alias_input else original_x
            torch.testing.assert_close(
                x.cpu(), expected_x, rtol=8e-3 if alias_input else 0, atol=2e-3 if alias_input else 0
            )
            assert torch.count_nonzero(output[:, tokens:]).item() == 0

    @pytest.mark.parametrize("silu", [False, True])
    def test_fused_transpose_gated_rmsnorm_tp16_graph(self, silu):
        op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
        generator = torch.Generator().manual_seed(24596)
        x = torch.randn((3, 16, 6, 128), generator=generator).bfloat16().npu()
        gate = torch.randn((16, 4, 6, 128), generator=generator).bfloat16().npu()
        gate[:, 3:] = torch.nan
        weight = torch.linspace(-1.0, 1.0, 128).npu()
        op(x, gate, weight, 3, 1e-6, silu)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = op(x, gate, weight, 3, 1e-6, silu)
        for scale in (0.5, -0.25):
            x.mul_(scale)
            gate[:, :3].add_(scale)
            expected = a3_reference(x.cpu(), gate.cpu(), weight.cpu(), 1e-6, silu)
            graph.replay()
            torch.testing.assert_close(output.cpu(), expected, rtol=8e-3, atol=2e-3)
            assert torch.count_nonzero(output[:, 3:]).item() == 0

    @pytest.mark.parametrize("eps", [1e-6, 1e-5])
    @pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
    def test_fused_transpose_gated_rmsnorm_bs12_graph(self, eps, weight_dtype):
        op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
        generator = torch.Generator().manual_seed(24596)
        x = torch.randn((48, 8, 12, 128), generator=generator).bfloat16().npu()
        gate = torch.randn((8, 48, 12, 128), generator=generator).bfloat16().npu()
        weight = torch.randn((128,), generator=generator).to(weight_dtype).npu()
        op(x, gate, weight, 48, eps)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = op(x, gate, weight, 48, eps)
        for scale in (0.5, -0.25):
            x.mul_(scale)
            gate.add_(scale)
            graph.replay()
            assert_a3_norm_close(output.cpu(), x.cpu(), gate.cpu(), weight.cpu(), eps)
