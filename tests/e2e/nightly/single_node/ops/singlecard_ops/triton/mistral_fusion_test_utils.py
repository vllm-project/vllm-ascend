# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def assert_bf16_accuracy(actual, expected):
    """Apply both BF16 criteria in the Triton contribution guide."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    actual, expected = actual.float(), expected.float()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    error = (actual - expected).abs()
    assert ((error <= 2**-6 + 2**-6 * expected.abs()).float().mean()).item() >= 0.99
    assert error.max().item() <= 1.0


def ssmax_reference(query, log_positions, slope, bias):
    scale = log_positions.to(query.dtype)[:, None] * slope.to(query.dtype)[None, :]
    scale = scale + bias.to(query.dtype)[None, :]
    return query * scale[:, :, None]


def rope_tables(tokens, width=64, padded=False):
    angles = torch.randn(tokens, 1, 1, 32)
    cosine, sine = angles.cos(), angles.sin()
    if width == 64:
        cosine, sine = cosine.repeat(1, 1, 1, 2), sine.repeat(1, 1, 1, 2)
    if padded:
        # Slice on device, preserving the real gathered-table row stride.
        cosine = torch.cat((cosine, cosine), dim=-1).bfloat16().npu()[..., :width]
        sine = torch.cat((sine, sine), dim=-1).bfloat16().npu()[..., :width]
    else:
        cosine, sine = cosine.bfloat16().npu(), sine.bfloat16().npu()
    return cosine, sine


def query_inputs(tokens, heads, scalar_dtype):
    query = torch.randn(tokens, heads, 128).bfloat16().npu()
    logs = torch.arange(16384, 16384 + tokens).add(1).float().log().to(scalar_dtype).npu()
    slope = (0.02 + torch.rand(heads) * 0.08).to(scalar_dtype).npu()
    bias = (0.8 + torch.rand(heads) * 0.4).to(scalar_dtype).npu()
    return query, logs, slope, bias
