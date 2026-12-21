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


@pytest.mark.parametrize(
    "rows,hidden,block_size,group_size,taps,dtype,side,expect_fallback",
    [
        # Cover both packed projection offsets without repeating every shape.
        (256, 5120, 8, 16, 2, torch.bfloat16, 1, False),
        (12, 5120, 4, 16, 2, torch.float16, 0, False),
        (48, 5120, 16, 16, 2, torch.bfloat16, 1, False),
        (96, 5120, 32, 16, 2, torch.bfloat16, 1, False),
        (13, 3072, 8, 32, 2, torch.bfloat16, 1, False),
        (2, 1024, 1, 1, 2, torch.bfloat16, 0, False),
        (8, 2048, 8, 1024, 2, torch.bfloat16, 1, False),
        # Each fallback violates one requirement. Inner slices cover H=1536.
        (34, 5120, 17, 16, 2, torch.bfloat16, 1, True),
        (16, 3072, 8, 12, 2, torch.bfloat16, 1, True),
        (16, 2048, 8, 16, 3, torch.bfloat16, 1, True),
        (16, 2048, 8, 16, 2, torch.float32, 1, True),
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


@pytest.mark.parametrize("rows,hidden,block_size,dtype", [(16, 5120, 8, torch.bfloat16), (13, 2048, 7, torch.float16)])
def test_grouped_conv_aclgraph_replay(rows, hidden, block_size, dtype):
    # Exercise both the full-block and partial-block specializations.
    torch.manual_seed(42)
    x = torch.randn(rows, hidden, device="npu", dtype=dtype)
    delta = torch.randn(rows, 2, 2, hidden // 16, device="npu", dtype=dtype)[:, 1]
    base = torch.randn(2, hidden, device="npu", dtype=dtype)
    args = (x, delta, base, block_size, 16)
    with patch.object(grouped_conv, "upstream_grouped_conv", side_effect=AssertionError("unexpected fallback")):
        eager = grouped_conv.ascend_dflash2_grouped_conv(*args)
    assert torch.equal(eager.view(torch.int16), dflash2_grouped_conv(*args).view(torch.int16))

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = grouped_conv.ascend_dflash2_grouped_conv(*args)

    # Change both captured inputs. The second request must not inherit the NaN.
    x[block_size:].neg_()
    delta[block_size:].neg_()
    x[block_size - 1].fill_(float("nan"))
    x[0, 0] = -1
    delta[0, 0, 0] = -base[0, 0]
    graph.replay()
    assert out[0, 0].cpu().view(torch.int16).item() == 0  # Masked tap adds +0 to -0.
    assert torch.isfinite(out[block_size]).all()
    ref = dflash2_grouped_conv(*args)
    torch.testing.assert_close(out, ref, atol=0, rtol=0, equal_nan=True)
