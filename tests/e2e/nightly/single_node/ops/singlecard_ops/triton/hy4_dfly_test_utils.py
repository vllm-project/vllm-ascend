# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared input matrix and independent references for DFly norm tests."""

import torch

NORM_CASES = (
    (1, torch.bfloat16, False),
    (32, torch.bfloat16, True),
    (1, torch.float16, False),
    (1, torch.float32, False),
)


def norm_inputs(batch, dtype, strided):
    torch.manual_seed(1024)
    hidden = torch.randn(batch * 6, 8192 if strided else 4096, dtype=dtype, device="npu")
    residual = torch.randn_like(hidden)
    if strided:
        hidden, residual = hidden[:, ::2], residual[:, ::2]
    weight = torch.randn(4096, dtype=dtype, device="npu")
    gate = torch.randn_like(weight)
    return hidden, residual, weight, gate


def rms_reference(values, weight):
    values = values.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6) * weight.float()).to(weight.dtype)


def assert_float_close(actual, expected):
    rtol, atol, maximum = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[expected.dtype]
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert (actual.float() - expected.float()).abs().max() <= maximum
