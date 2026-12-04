# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import head_parallel
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("use_mapping", [False, True])
def test_pcp_output_reduction_matches_allreduce_then_local_mapping(rank, use_mapping):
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
    layer.pcp_group = group
    layer.tp_group = SimpleNamespace(world_size=1)
    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    mapping = torch.tensor([0, 7, 1, 6, 2, 5, 3, 4])
    output, bias = layer(inputs, pcp_output_indices=mapping if use_mapping else None)
    full_output = (inputs @ weight) * 4
    expected = full_output[mapping].chunk(4)[rank] if use_mapping else full_output
    assert torch.equal(output, expected)
    assert bias is None
    assert group.reduce_scatter.call_count == int(use_mapping)
    assert group.all_reduce.call_count == int(not use_mapping)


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
    metadata = SimpleNamespace(pcp_output_indices=mapping if use_mapping else None)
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
    with patch.object(head_parallel, "get_forward_context", return_value=forward_context):
        output = layer(partial)
    expected = (partial[mapping].chunk(2)[rank] if use_mapping else partial) * (6 if reduce_tp else 2)
    torch.testing.assert_close(output, expected)
    assert pcp.reduce_scatter.call_count == int(use_mapping)
    assert pcp.all_reduce.call_count == int(not use_mapping)
    assert tp.all_reduce.call_count == int(reduce_tp)
