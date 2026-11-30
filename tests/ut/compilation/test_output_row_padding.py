# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import fx

from vllm_ascend.compilation.passes.output_row_padding import rewrite_output_row_padding
from vllm_ascend.ops.triton.decode_row_pad import pad_rows_fake, pad_rows_for_reduce_scatter


def _graph(
    *, pad=(0, 0, 0, 14), value=None, dim=0, second_reader=False, output_buffer=True, device="npu:0", grad=False
):
    graph = fx.Graph()
    buf = graph.call_function(torch.empty, ((2, 1024),), {"dtype": torch.bfloat16, "device": device})
    graph.call_method("zero_", (buf,))
    src = buf if output_buffer else graph.placeholder("input_tensor")
    key = graph.call_method("view", (src, 2, 1024))
    key.meta["example_value"] = torch.empty((2, 1024), dtype=torch.bfloat16, requires_grad=grad)
    padded = graph.call_function(torch._C._nn.pad, (key, pad, "constant", value))
    reduced = graph.call_function(torch.ops.vllm.reduce_scatter.default, (padded, dim, 16, "tp:0"))
    graph.output((reduced, padded) if second_reader else reduced)
    return fx.GraphModule({}, graph)


def test_only_padding_changes_in_output_buffer_reduce_scatter():
    module = _graph()
    reduced = next(n for n in module.graph.nodes if n.target == torch.ops.vllm.reduce_scatter.default)
    assert rewrite_output_row_padding(module) == 1
    assert reduced.args[0].target == torch.ops.vllm.ascend_pad_rows_for_reduce_scatter.default
    assert reduced.args[0].args[1] == 14
    assert reduced.args[1:] == (0, 16, "tp:0")
    module.graph.lint()
    assert rewrite_output_row_padding(module) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"value": 1},
        {"value": -0.0},
        {"pad": (0, 1, 0, 0)},
        {"second_reader": True},
        {"output_buffer": False},
        {"device": "cpu"},
        {"grad": True},
    ],
)
def test_other_pad_patterns_are_preserved(kwargs):
    module = _graph(**kwargs)
    assert rewrite_output_row_padding(module) == 0


@pytest.mark.parametrize("pad", [0, 5, -1])
def test_cpu_fallback_matches_pad(pad):
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    y = pad_rows_for_reduce_scatter(x, pad)
    gold = torch.nn.functional.pad(x, (0, 0, 0, pad))
    assert torch.equal(y, gold)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(gold.sum(), x)[0])


def test_higher_rank_tensor_preserves_native_padding_dimension():
    x = torch.arange(24).reshape(2, 3, 4)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    assert torch.equal(pad_rows_for_reduce_scatter(x, 2), expected)
    assert pad_rows_fake(x.to("meta"), 2).shape == expected.shape
