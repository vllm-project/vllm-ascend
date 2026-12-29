# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.compilation import breakable_cudagraph
from vllm.config import CUDAGraphMode

from vllm_ascend.ops import head_parallel, recurrent_pcp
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
@pytest.mark.parametrize("use_mapping,shard_decode", [(False, False), (True, True), (True, False)])
@pytest.mark.parametrize("reduce_tp", [False, True])
def test_pcp_projection_metadata_matches_explicit_glm_mapping(rank, use_mapping, shard_decode, reduce_tp):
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
        pcp_scatter_mask=torch.tensor([True, True, True, False]),
        pcp_local_output_indices=local_indices,
        pcp_local_padding=~local_mask,
    )
    forward_context = SimpleNamespace(attn_metadata={"kda": metadata}, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    layer = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    torch.nn.Module.__init__(layer)
    layer.pcp_group, layer.tp_group = pcp, tp
    layer.pcp_output_layer_name = "kda"
    layer.pcp_shard_decode_requests = shard_decode
    layer.input_is_parallel = True
    layer.tp_rank = rank
    layer.skip_bias_add = False
    layer.bias = None
    layer.reduce_results = reduce_tp
    layer.return_bias = False
    layer.quant_method = SimpleNamespace(apply=lambda _, inputs, bias: inputs)
    partial = torch.arange(8, dtype=torch.float32).view(4, 2)
    with (
        patch.object(head_parallel, "get_forward_context", return_value=forward_context),
        patch.object(recurrent_pcp, "get_forward_context", return_value=forward_context),
        patch.object(torch.ops.vllm, "pcp_scatter_tokens", recurrent_pcp.pcp_scatter_tokens),
    ):
        output = layer(partial)
    expected = (partial[local_indices] * (6 if reduce_tp else 2)).masked_fill(~local_mask[:, None], 0)
    torch.testing.assert_close(output, expected)
    assert pcp.reduce_scatter.call_count == int(use_mapping)
    assert pcp.all_reduce.call_count == int(not use_mapping)
    assert tp.all_reduce.call_count == int(reduce_tp)


def test_dcp_breakable_replay_selects_collective_from_live_metadata(monkeypatch):
    pcp = SimpleNamespace(
        world_size=2,
        all_reduce=Mock(side_effect=lambda rows: rows * 2),
        reduce_scatter=Mock(side_effect=lambda rows, dim: (rows * 2).chunk(2, dim=dim)[1]),
    )
    layer = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    torch.nn.Module.__init__(layer)
    layer.pcp_group, layer.tp_group = pcp, SimpleNamespace(world_size=1)
    layer.pcp_output_layer_name = "kda"
    layer.pcp_shard_decode_requests = False
    layer.reduce_results = True
    ctx = SimpleNamespace(attn_metadata={}, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
    monkeypatch.setattr(head_parallel, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", recurrent_pcp.pcp_scatter_tokens)
    monkeypatch.setattr(breakable_cudagraph, "weak_ref_tensor", lambda x: x)
    capture = SimpleNamespace(_capturing=True, add_eager=Mock(side_effect=lambda fn: fn()))
    partial = torch.tensor([[10.0], [20.0], [30.0], [40.0]])

    def layout(local, padding, packed=None):
        return SimpleNamespace(
            pcp_local_output_indices=torch.tensor(local),
            pcp_local_padding=torch.tensor(padding),
            pcp_output_indices=None if packed is None else torch.tensor(packed),
        )

    ctx.attn_metadata["kda"] = layout([0, 1], [False, False])
    with patch.object(breakable_cudagraph.BreakableCUDAGraphCapture, "current", return_value=capture):
        output = layer._reduce_output(partial, None, None, False)
    capture.add_eager.assert_called_once()
    replay = capture.add_eager.call_args.args[0]
    address = output.data_ptr()
    # Same padded shape across pure prefill, mixed, replicated decode and an empty prefill rank.
    for metadata, expected in (
        (layout([1, 0], [False, True], [0, 2, 1, 0]), [40, 0]),
        (layout([0, 2], [False, False]), [20, 60]),
        (layout([0, 1], [False, False]), [20, 40]),
        (layout([0, 0], [True, True], [0, 1, 0, 0]), [0, 0]),
    ):
        ctx.attn_metadata["kda"] = metadata
        replay()
        assert output.data_ptr() == address
        assert output[:, 0].tolist() == expected
    assert pcp.reduce_scatter.call_count == 2
    assert pcp.all_reduce.call_count == 3
