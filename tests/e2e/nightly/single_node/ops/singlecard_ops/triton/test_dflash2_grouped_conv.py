# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as grouped_conv


def _unexpected_fallback(*args):
    pytest.fail("The standard BF16 draft layer should use the Ascend kernel.")


@pytest.mark.parametrize(
    "batch,hidden,block_size,group_size,taps,side",
    [
        (0, 5120, 8, 16, 2, 0),
        (1, 5120, 8, 16, 2, 0),
        (32, 5120, 8, 16, 2, 1),
        (3, 1024, 8, 16, 2, 0),
        (2, 1536, 5, 32, 3, 1),  # Generic fallback.
    ],
)
def test_dflash2_grouped_conv(batch, hidden, block_size, group_size, taps, side, monkeypatch):
    if hidden == 5120 and batch:
        monkeypatch.setattr(grouped_conv, "upstream_grouped_conv", _unexpected_fallback)
    generator = torch.Generator().manual_seed(42)
    rows = batch * block_size
    groups = hidden // group_size
    x = torch.randn(rows, hidden, generator=generator, dtype=torch.bfloat16)
    projection = torch.randn(rows, 2, taps, groups, generator=generator, dtype=x.dtype)
    base = torch.randn(2, taps, hidden, generator=generator, dtype=x.dtype)

    # Slice on device to retain the model's row stride and the second side's storage offset.
    delta = projection.to("npu")[:, side]
    actual = grouped_conv.dflash2_grouped_conv(x.to("npu"), delta, base.to("npu")[side], block_size, group_size)

    # Keep requests separate so the first token cannot read the previous request's tail.
    blocks = x.float().reshape(batch, block_size, hidden)
    coefficients = projection[:, side].float().reshape(batch, block_size, taps, groups)
    expected = torch.zeros_like(blocks)
    for tap in range(taps):
        weight = base[side, tap].float() + coefficients[:, tap:, tap].repeat_interleave(group_size, dim=-1)
        expected[:, tap:] += blocks[:, : block_size - tap] * weight
    torch.testing.assert_close(actual.cpu(), expected.reshape_as(x).to(x.dtype))


def test_dflash2_grouped_conv_inner_slices():
    x = torch.randn(1024, 8, device="npu", dtype=torch.bfloat16).T
    delta = torch.randn(8, 2, 128, device="npu", dtype=x.dtype)[..., ::2]
    base = torch.randn(2, 2048, device="npu", dtype=x.dtype)[:, ::2]
    expected = grouped_conv.dflash2_grouped_conv(x.contiguous(), delta.contiguous(), base.contiguous(), 8, 16)
    actual = grouped_conv.dflash2_grouped_conv(x, delta, base, 8, 16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_dflash2_grouped_conv_replay_request_boundary():
    # With unit weights and zero delta the first row of request two must
    # equal its input even when the preceding request ends in NaNs.
    x = torch.ones(16, 5120, device="npu", dtype=torch.bfloat16)
    delta = torch.zeros(16, 2, 2, 320, device="npu", dtype=x.dtype)[:, 1]
    base = torch.ones(2, 5120, device="npu", dtype=x.dtype)
    grouped_conv.dflash2_grouped_conv(x, delta, base, 8, 16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = grouped_conv.dflash2_grouped_conv(x, delta, base, 8, 16)
    x[7].fill_(float("nan"))
    x[8].fill_(3)
    graph.replay()
    torch.testing.assert_close(out[8], x[8], atol=0, rtol=0)
    torch.testing.assert_close(out[9], x[8] + x[9], atol=0, rtol=0)
