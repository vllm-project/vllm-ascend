# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as grouped_conv


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "batch,hidden,block_size,group_size,taps,expect_fallback",
    [
        (0, 5120, 8, 16, 2, False),
        (1, 5120, 8, 16, 2, False),
        (32, 5120, 8, 16, 2, False),
        (3, 1024, 8, 16, 2, False),
        (3, 5120, 4, 16, 2, False),
        (3, 5120, 16, 16, 2, False),
        (3, 5120, 32, 16, 2, False),
        (2, 5120, 5, 16, 2, True),  # Unsupported query width.
        (2, 1536, 8, 32, 3, True),  # Generic fallback.
    ],
)
def test_dflash2_grouped_conv(batch, hidden, block_size, group_size, taps, side, expect_fallback):
    generator = torch.Generator().manual_seed(42)
    rows = batch * block_size
    groups = hidden // group_size
    x = torch.randn(rows, hidden, generator=generator, dtype=torch.bfloat16)
    projection = torch.randn(rows, 2, taps, groups, generator=generator, dtype=x.dtype)
    base = torch.randn(2, taps, hidden, generator=generator, dtype=x.dtype)

    # Slice on device to retain the model's row stride and the second side's storage offset.
    delta = projection.to("npu")[:, side]
    with patch.object(grouped_conv, "upstream_grouped_conv", wraps=grouped_conv.upstream_grouped_conv) as fallback:
        actual = grouped_conv.dflash2_grouped_conv(x.to("npu"), delta, base.to("npu")[side], block_size, group_size)
    assert fallback.called == expect_fallback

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


@pytest.mark.parametrize("block_size", [4, 8, 16, 32])
def test_dflash2_grouped_conv_replay_request_boundary(block_size):
    # With unit weights and zero delta the first row of request two must
    # equal its input even when the preceding request ends in NaNs.
    x = torch.ones(2 * block_size, 5120, device="npu", dtype=torch.bfloat16)
    delta = torch.zeros(2 * block_size, 2, 2, 320, device="npu", dtype=x.dtype)[:, 1]
    base = torch.ones(2, 5120, device="npu", dtype=x.dtype)
    grouped_conv.dflash2_grouped_conv(x, delta, base, block_size, 16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = grouped_conv.dflash2_grouped_conv(x, delta, base, block_size, 16)
    x[block_size - 1].fill_(float("nan"))
    x[block_size].fill_(3)
    graph.replay()
    torch.testing.assert_close(out[block_size], x[block_size], atol=0, rtol=0)
    torch.testing.assert_close(out[block_size + 1], x[block_size] + x[block_size + 1], atol=0, rtol=0)
