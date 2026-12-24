# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(
    ("group_kind", "use_mapping", "expect_scatter"),
    [
        ("pcp", False, False),
        ("pcp", True, True),
        ("singleton_pcp", True, False),
        ("explicit_tp", True, True),
    ],
)
def test_pcp_output_reduction_matches_allreduce_then_local_mapping(rank, group_kind, use_mapping, expect_scatter):
    layer = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    torch.nn.Module.__init__(layer)
    layer.input_is_parallel = True
    layer.tp_rank = rank
    layer.tp_size = 4
    layer.skip_bias_add = False
    layer.bias = None
    layer.reduce_results = True
    layer.return_bias = True
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    layer.quant_method = SimpleNamespace(apply=lambda _, inputs, bias: inputs @ weight)
    group = SimpleNamespace(
        world_size=4,
        all_reduce=Mock(side_effect=lambda values: values * 4),
        reduce_scatter=Mock(side_effect=lambda values, dim: (values * 4).chunk(4, dim=dim)[rank]),
    )
    if group_kind == "pcp":
        layer.pcp_group = group
        layer.tp_group = SimpleNamespace(world_size=1)
    else:
        layer.pcp_group = None if group_kind == "explicit_tp" else SimpleNamespace(world_size=1)
        layer.tp_group = group
    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    mapping = torch.tensor([0, 7, 1, 6, 2, 5, 3, 4])
    output, bias = layer(inputs, pcp_output_indices=mapping if use_mapping else None)
    full_output = (inputs @ weight) * 4
    expected = full_output[mapping].chunk(4)[rank] if expect_scatter else full_output
    assert torch.equal(output, expected)
    assert bias is None
    assert group.reduce_scatter.call_count == int(expect_scatter)
    assert group.all_reduce.call_count == int(not expect_scatter)
