# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(
    ("group_kind", "use_mapping", "expect_scatter"),
    [
        ("pcp", False, False),
        ("pcp", True, True),
        ("singleton_pcp", True, False),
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
        layer.pcp_group = SimpleNamespace(world_size=1)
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


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("use_mapping", [False, True])
@pytest.mark.parametrize("reduce_tp", [False, True])
def test_pcp_projection_metadata_matches_explicit_glm_mapping(rank, use_mapping, reduce_tp):
    pcp = SimpleNamespace(
        world_size=2,
        all_reduce=Mock(side_effect=lambda rows: rows * 2),
        reduce_scatter=Mock(side_effect=lambda rows, dim: (rows * 2).chunk(2, dim=dim)[rank]),
    )
    tp = SimpleNamespace(world_size=3, all_reduce=Mock(side_effect=lambda rows: rows * 3))
    mapping = torch.tensor([0, 2, 1, 0])
    local_indices = mapping.chunk(2)[rank]
    local_mask = torch.tensor([True, rank == 0])
    metadata = SimpleNamespace(
        pcp_output_indices=mapping if use_mapping else None,
        pcp_local_output_indices=local_indices,
        pcp_local_padding=~local_mask,
    )
    forward_context = SimpleNamespace(attn_metadata={"kda": metadata})
    layer = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    torch.nn.Module.__init__(layer)
    layer.pcp_group, layer.tp_group = pcp, tp
    layer.pcp_output_layer_name = "kda"
    layer.input_is_parallel = True
    layer.tp_rank = rank
    layer.skip_bias_add = False
    layer.bias = None
    layer.reduce_results = reduce_tp
    layer.return_bias = False
    layer.quant_method = SimpleNamespace(apply=lambda _, inputs, bias: inputs)
    partial = torch.arange(8, dtype=torch.float32).view(4, 2)
    with (
        patch.object(recurrent_pcp, "get_forward_context", return_value=forward_context),
        patch.object(recurrent_pcp, "get_pcp_group", return_value=pcp),
        patch.object(recurrent_pcp, "get_tp_group", return_value=tp),
        patch.object(torch.ops.vllm, "recurrent_pcp_reduce_output", recurrent_pcp.recurrent_pcp_reduce_output),
    ):
        output = layer(partial)
    expected = (partial[local_indices] * (6 if reduce_tp else 2)).masked_fill(~local_mask[:, None], 0)
    torch.testing.assert_close(output, expected)
    assert pcp.reduce_scatter.call_count == int(use_mapping)
    assert pcp.all_reduce.call_count == int(not use_mapping)
    assert tp.all_reduce.call_count == int(reduce_tp)
