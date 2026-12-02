# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.models.qwen3_dflash2 import _grouped_conv
from vllm_ascend.ops.triton.spec_decode.dflash2_grouped_conv import dflash2_grouped_conv


def _reference(hidden, delta, base, block_size, num_groups, group_size):
    batch = hidden.shape[0] // block_size
    taps = base.shape[0]
    hidden_blocks = hidden.float().view(batch, block_size, num_groups, group_size)
    base_blocks = base.float().view(taps, num_groups, group_size)
    delta_blocks = delta.float().view(batch, block_size, taps, num_groups)
    expected = torch.zeros_like(hidden_blocks)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            expected[:, position] += (base_blocks[tap] + delta_blocks[:, position, tap, :, None]) * hidden_blocks[
                :, position - tap
            ]
    return expected.flatten(0, 1).flatten(-2).to(hidden.dtype)


def _assert_close(actual, expected, dtype):
    if dtype is torch.bfloat16:
        rtol, atol, max_error = 2**-6, 2**-6, 1.0
    else:
        rtol, atol, max_error = 2**-10, 2**-16, 0.01
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert (actual.float() - expected.float()).abs().max().item() <= max_error


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,num_groups,group_size,block_size,taps",
    [
        (1, 64, 16, 8, 2),
        (7, 13, 11, 5, 1),
        (7, 13, 11, 5, 3),
        (16, 64, 16, 8, 2),
        (16, 160, 16, 8, 2),
    ],
)
def test_grouped_conv_matches_reference(dtype, batch, num_groups, group_size, block_size, taps):
    torch.manual_seed(0)
    rows = batch * block_size
    hidden = torch.randn(rows, num_groups * group_size, device="npu", dtype=dtype)
    base = torch.randn(taps, num_groups * group_size, device="npu", dtype=dtype)
    projected = torch.randn(rows, 2, taps, num_groups, device="npu", dtype=dtype)
    delta = projected[:, 1]

    actual = _grouped_conv(hidden, delta, base, block_size, num_groups, group_size, taps)
    expected = _reference(hidden, delta, base, block_size, num_groups, group_size)
    _assert_close(actual, expected, dtype)


def test_grouped_conv_keeps_nonfinite_taps_inside_each_request():
    hidden = torch.tensor([[1.0, 1.0], [torch.nan, torch.inf], [2.0, 3.0], [5.0, 7.0]], device="npu")
    delta = torch.zeros(4, 2, 1, device="npu")
    base = torch.ones(2, 2, device="npu")

    output = _grouped_conv(hidden, delta, base, block_size=2, num_groups=1, group_size=2, taps=2)

    torch.testing.assert_close(output[2:].cpu(), torch.tensor([[2.0, 3.0], [7.0, 10.0]]))


def test_grouped_conv_empty_rows():
    hidden = torch.empty(0, 16, device="npu", dtype=torch.bfloat16)
    delta = torch.empty(0, 2, 1, device="npu", dtype=torch.bfloat16)
    base = torch.empty(2, 16, device="npu", dtype=torch.bfloat16)

    output = dflash2_grouped_conv(hidden, delta, base, block_size=8, group_size=16)

    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert output.device == hidden.device


def test_grouped_conv_compile_fullgraph():
    torch.manual_seed(1)
    rows, width, groups, group_size, taps = 16, 64, 4, 16, 2
    hidden = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    base = torch.randn(taps, width, device="npu", dtype=torch.bfloat16)
    delta = torch.randn(rows, taps, groups, device="npu", dtype=torch.bfloat16)

    def forward(x, coefficients, kernel):
        return dflash2_grouped_conv(x, coefficients, kernel, 8, group_size)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    actual = compiled(hidden, delta, base)
    expected = _reference(hidden, delta, base, 8, groups, group_size)
    _assert_close(actual, expected, hidden.dtype)


def test_grouped_conv_acl_graph_replay_uses_updated_inputs():
    torch.manual_seed(2)
    rows, width, groups, group_size, taps = 16, 64, 4, 16, 2
    hidden = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    base = torch.randn(taps, width, device="npu", dtype=torch.bfloat16)
    projected = torch.randn(rows, 2, taps, groups, device="npu", dtype=torch.bfloat16)
    delta = projected[:, 1]

    def invoke():
        return dflash2_grouped_conv(hidden, delta, base, 8, group_size)

    for _ in range(3):
        invoke()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = invoke()

    for _ in range(2):
        hidden.normal_()
        projected.normal_()
        base.normal_()
        graph.replay()
        expected = _reference(hidden, delta, base, 8, groups, group_size)
        _assert_close(actual, expected, hidden.dtype)
