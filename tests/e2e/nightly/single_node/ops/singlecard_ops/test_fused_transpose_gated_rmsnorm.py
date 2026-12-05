# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.fixture(scope="module", autouse=True)
def load_custom_ops():
    assert enable_custom_op(), "Failed to load vLLM-Ascend native operators"


@pytest.mark.parametrize(
    "tokens,capacity,rank_heads,weight_dtype,is_silu",
    [(17, 32, 12, torch.float32, False), (4, 5, 3, torch.bfloat16, True), (0, 5, 3, torch.float32, False)],
)
def test_fused_transpose_gated_rmsnorm(tokens, capacity, rank_heads, weight_dtype, is_silu):
    tp_size, head_dim = 8, 128
    eps = 1e-6
    generator = torch.Generator().manual_seed(7)
    x = torch.randn((tokens, tp_size, rank_heads, head_dim), generator=generator).to(torch.bfloat16)
    gate = torch.randn((tp_size, capacity, rank_heads, head_dim), generator=generator).to(torch.bfloat16)
    gate[:, tokens:] = torch.nan
    weight = torch.randn(head_dim, generator=generator).to(weight_dtype)

    actual = torch.ops._C_ascend.fused_transpose_gated_rmsnorm(
        x.flatten(1, 2).npu(), gate.npu(), weight.npu(), tokens, eps, is_silu
    ).cpu()

    x_fp32 = x.float()
    norm = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    raw_gate = gate[:, :tokens].float()
    activated_gate = torch.nn.functional.silu(raw_gate) if is_silu else raw_gate.sigmoid()
    expected = (norm.transpose(0, 1) * weight.float() * activated_gate).to(torch.bfloat16)
    assert actual.shape == gate.shape
    torch.testing.assert_close(actual[:, :tokens], expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(actual[:, tokens:], torch.zeros_like(gate[:, tokens:]), rtol=0, atol=0)


def test_fused_transpose_gated_rmsnorm_rejects_mixed_devices():
    x = torch.ones((2, 1, 128), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros((1, 2, 1, 128), dtype=torch.bfloat16, device="npu")
    weight = torch.ones(128, device="cpu")
    with pytest.raises(RuntimeError, match="same NPU device"):
        torch.ops._C_ascend.fused_transpose_gated_rmsnorm(x, gate, weight, 2, 1e-6, False)


def test_fused_transpose_gated_rmsnorm_strided_gate():
    x = torch.ones((3, 2, 128), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros((1, 2, 3, 128), dtype=torch.bfloat16, device="npu").transpose(1, 2)
    weight = torch.ones(128, device="npu")
    op = torch.ops._C_ascend.fused_transpose_gated_rmsnorm
    actual = op(x, gate, weight, 3, 1e-6, False)
    meta = op(x.to("meta"), gate.to("meta"), weight.to("meta"), 3, 1e-6, False)
    out = x.view_as(actual)
    result = op.out(x, gate, weight, 3, 1e-6, False, out=out)

    assert meta.stride() == actual.stride()
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result.cpu(), actual.cpu(), rtol=0, atol=0)
