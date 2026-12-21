# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU accuracy and ACLGraph replay test for ascend_dflash2_grouped_conv."""

from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as grouped_conv


@pytest.mark.parametrize(
    ("num_rows", "block_size"),
    [(8, 8), (32, 8), (64, 8), (128, 8), (256, 8), (64, 7), (13, 8)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ascend_dflash2_grouped_conv_parity_and_aclgraph(num_rows: int, block_size: int, dtype: torch.dtype) -> None:
    device = "npu:0"
    group_size, hidden_size, taps = 16, 2048, 2
    num_groups = hidden_size // group_size
    torch.manual_seed(42)
    x = torch.randn(num_rows, hidden_size, device=device, dtype=dtype)
    delta = torch.randn(num_rows, taps, num_groups, device=device, dtype=dtype)
    base = torch.randn(taps, hidden_size, device=device, dtype=dtype)

    ref = dflash2_grouped_conv(x, delta, base, block_size, group_size)
    with patch.object(grouped_conv, "upstream_grouped_conv", side_effect=AssertionError("unexpected fallback")):
        out = grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

    # Verify ACLGraph capture and in-place input mutation replay.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_out = grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    x.copy_(torch.randn_like(x))
    delta.copy_(torch.randn_like(delta))
    graph.replay()
    torch.npu.synchronize()
    ref2 = dflash2_grouped_conv(x, delta, base, block_size, group_size)
    assert torch.equal(graph_out.view(torch.int16), ref2.view(torch.int16))


def _reference(x, delta, base, block_size, group_size):
    # Only read rows from the same request, including a partial final request.
    x, delta, base = x.float(), delta.float(), base.float()
    expected = torch.zeros_like(x)
    rows = torch.arange(x.shape[0])
    for tap in range(base.shape[0]):
        active = rows[rows % block_size >= tap]
        weight = base[tap] + delta[active, tap].repeat_interleave(group_size, dim=-1)
        expected[active] += x[active - tap] * weight
    return expected


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "rows,hidden,block_size,group_size,taps,dtype,expect_fallback",
    [
        (0, 5120, 8, 16, 2, torch.bfloat16, False),
        (8, 5120, 8, 16, 2, torch.bfloat16, False),
        (256, 5120, 8, 16, 2, torch.bfloat16, False),
        (24, 1024, 8, 16, 2, torch.bfloat16, False),
        (12, 5120, 4, 16, 2, torch.bfloat16, False),
        (48, 5120, 16, 16, 2, torch.bfloat16, False),
        (96, 5120, 32, 16, 2, torch.bfloat16, False),
        (13, 2048, 8, 16, 2, torch.bfloat16, False),
        (64, 2048, 7, 16, 2, torch.float16, False),
        (8, 3072, 8, 32, 2, torch.bfloat16, False),
        (8, 4096, 8, 16, 2, torch.bfloat16, False),
        (2, 1024, 1, 1, 2, torch.bfloat16, False),
        (8, 2048, 8, 1024, 2, torch.bfloat16, False),
        # Vary one fast-path requirement at a time.
        (34, 5120, 17, 16, 2, torch.bfloat16, True),
        (16, 1536, 8, 16, 2, torch.bfloat16, True),
        (16, 3072, 8, 12, 2, torch.bfloat16, True),
        (16, 2048, 8, 16, 3, torch.bfloat16, True),
        (16, 2048, 8, 16, 2, torch.float32, True),
    ],
)
def test_dflash2_grouped_conv(rows, hidden, block_size, group_size, taps, dtype, side, expect_fallback):
    generator = torch.Generator().manual_seed(42)
    groups = hidden // group_size
    x = torch.randn(rows, hidden, generator=generator, dtype=dtype)
    projection = torch.randn(rows, 2, taps, groups, generator=generator, dtype=dtype)
    base = torch.randn(2, taps, hidden, generator=generator, dtype=dtype)

    # Slice on device to retain the model's row stride and the second side's storage offset.
    delta = projection.to("npu")[:, side]
    with patch.object(grouped_conv, "upstream_grouped_conv", wraps=grouped_conv.upstream_grouped_conv) as fallback:
        actual = grouped_conv.ascend_dflash2_grouped_conv(
            x.to("npu"), delta, base.to("npu")[side], block_size, group_size
        )
    assert fallback.call_count == int(expect_fallback)

    expected = _reference(x, projection[:, side], base[side], block_size, group_size)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))


@pytest.mark.parametrize("hidden,expect_fallback", [(1024, False), (1536, True)])
def test_dflash2_grouped_conv_inner_slices(hidden, expect_fallback):
    x = torch.randn(hidden, 8, device="npu", dtype=torch.bfloat16).T
    delta = torch.randn(8, 2, 2 * (hidden // 16), device="npu", dtype=x.dtype)[..., ::2]
    base = torch.randn(2, 2 * hidden, device="npu", dtype=x.dtype)[:, ::2]
    with patch.object(grouped_conv, "upstream_grouped_conv", wraps=grouped_conv.upstream_grouped_conv) as fallback:
        actual = grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, 8, 16)
    assert fallback.call_count == int(expect_fallback)
    if expect_fallback:
        assert all(t.stride(-1) == 1 for t in fallback.call_args.args[:3])
    expected = _reference(x.cpu(), delta.cpu(), base.cpu(), 8, 16)
    torch.testing.assert_close(actual.cpu(), expected.to(x.dtype))


@pytest.mark.parametrize("block_size", [4, 8, 16, 32])
def test_dflash2_grouped_conv_replay_request_boundary(block_size):
    # With unit weights and zero delta the first row of request two must
    # equal its input even when the preceding request ends in NaNs.
    x = torch.ones(2 * block_size, 5120, device="npu", dtype=torch.bfloat16)
    delta = torch.zeros(2 * block_size, 2, 2, 320, device="npu", dtype=x.dtype)[:, 1]
    base = torch.ones(2, 5120, device="npu", dtype=x.dtype)
    grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, block_size, 16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = grouped_conv.ascend_dflash2_grouped_conv(x, delta, base, block_size, 16)
    # The masked prior tap adds +0 at a block start, even when the first product is -0.
    delta[0, 0, 0] = -1
    x[0, 0] = -1
    x[block_size - 1].fill_(float("nan"))
    x[block_size].fill_(3)
    graph.replay()
    assert out[0, 0].cpu().view(torch.int16).item() == 0
    torch.testing.assert_close(out[block_size], x[block_size], atol=0, rtol=0)
    torch.testing.assert_close(out[block_size + 1], x[block_size] + x[block_size + 1], atol=0, rtol=0)
