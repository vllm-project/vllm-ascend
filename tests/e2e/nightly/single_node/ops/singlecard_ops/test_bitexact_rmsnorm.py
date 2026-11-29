# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.bitexact_rmsnorm import bit_exact_rms_norm

HIDDEN = 5120


def native(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    variance = (x_f32 * x_f32).mean(-1, keepdim=True)
    inv = torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * (x_f32 * inv)).to(x.dtype)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="The bit-exact rsqrt LUT path is validated on Ascend A3 only.",
)
@pytest.mark.parametrize("rows", [0, 1, 16, 116])
@pytest.mark.parametrize("seed", [17, 23, 42])
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
@pytest.mark.parametrize("contiguous", [True, False])
def test_bitexact_rmsnorm(rows: int, seed: int, eps: float, contiguous: bool):
    generator = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, HIDDEN, generator=generator) * 2.0).to(torch.bfloat16).npu()
    weight = torch.randn(HIDDEN, generator=generator).to(torch.bfloat16).npu()
    if not contiguous:
        x = torch.randn(rows, HIDDEN * 2, generator=generator).to(torch.bfloat16).npu()[:, ::2]
        weight = torch.randn(HIDDEN * 2, generator=generator).to(torch.bfloat16).npu()[::2]

    actual = bit_exact_rms_norm(x, weight, eps)
    expected = native(x, weight, eps)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="The bit-exact rsqrt LUT path is validated on Ascend A3 only.",
)
def test_bitexact_rmsnorm_fallback():
    x = torch.randn(4, HIDDEN, dtype=torch.float16, device="npu")
    weight = torch.randn(HIDDEN, dtype=torch.float16, device="npu")
    assert torch.equal(
        bit_exact_rms_norm(x, weight, 1e-6).view(torch.int16),
        native(x, weight, 1e-6).view(torch.int16),
    )


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="The bit-exact rsqrt LUT path is validated on Ascend A3 only.",
)
def test_bitexact_rmsnorm_subnormal_eps_fallback():
    # eps below the smallest normal fp32 (2**-126) must not reach the LUT
    # path: with a zero row the native biased variance is subnormal, so the
    # wrapper has to route the call to the native chain.
    generator = torch.Generator().manual_seed(7)
    x = torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device="npu")
    weight = (torch.randn(HIDDEN, generator=generator) * 2.0).to(torch.bfloat16).npu()
    assert torch.equal(
        bit_exact_rms_norm(x, weight, 1e-40).view(torch.int16),
        native(x, weight, 1e-40).view(torch.int16),
    )
