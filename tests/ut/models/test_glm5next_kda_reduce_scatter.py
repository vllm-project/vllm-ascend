# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.glm5next.kda import PCPRowParallelLinear
from vllm_ascend.ops import collective_matmul


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(
    "use_mapping, packed, fused",
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True), (True, True, True)],
)
def test_pcp_output_reduction_matches_allreduce_then_local_mapping(monkeypatch, rank, use_mapping, packed, fused):
    layer = PCPRowParallelLinear.__new__(PCPRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.input_is_parallel = True
    layer.tp_rank = rank
    layer.tp_size = 4
    layer.skip_bias_add = False
    layer.bias = None
    layer.reduce_results = True
    layer.return_bias = True
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    layer.weight = weight.t()
    layer.quant_method = SimpleNamespace(apply=lambda _, inputs, bias: inputs @ weight)
    group = SimpleNamespace(
        world_size=4,
        all_reduce=Mock(side_effect=lambda values: values * 4),
        reduce_scatter=Mock(side_effect=lambda values, dim: (values * 4).chunk(4, dim=dim)[rank]),
    )
    layer.pcp_group = group
    layer.tp_group = SimpleNamespace(world_size=1)
    if fused:
        group.rank_in_group = rank
        group.device_group = Mock()
        group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "pcp"
        layer.tp_group = SimpleNamespace(world_size=2, all_reduce=lambda values: values * 2)

        def mm_reduce_scatter(x, w, comm, ranks, *, comm_mode):
            assert (comm, ranks, comm_mode) == ("pcp", 4, "aiv")
            return (x @ w * ranks).chunk(ranks)[rank]

        monkeypatch.setattr(collective_matmul, "_can_fuse_projection", lambda *args: True)
        monkeypatch.setattr(collective_matmul.torch_npu, "npu_mm_reduce_scatter_base", Mock(), raising=False)
        monkeypatch.setattr(collective_matmul.DeviceOperator, "npu_mm_reduce_scatter_base", mm_reduce_scatter)

    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    mapping = torch.tensor([0, 7, 1, 6, 2, 5, 3, 4])
    output, bias = layer(
        inputs[mapping] if packed else inputs,
        pcp_output_indices=mapping if use_mapping else None,
        pcp_output_packed=packed,
    )
    full_output = (inputs @ weight) * 4 * layer.tp_group.world_size
    expected = full_output[mapping].chunk(4)[rank] if use_mapping else full_output
    assert torch.equal(output, expected)
    assert bias is None
    assert group.reduce_scatter.call_count == int(use_mapping and not fused)
    assert group.all_reduce.call_count == int(not use_mapping)
