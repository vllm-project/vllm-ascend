# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_offload_utils import PreparedExpertTensor
from vllm_ascend.expert_offload.v2 import CpuExpertExecution, NativeWeightPlan


def test_chunked_weight_owners_and_scale_views():
    prepared, resident = {}, {}
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        first = torch.arange(48, dtype=torch.uint8).view(2, 24)
        last = torch.arange(24, dtype=torch.uint8).view(1, 24)
        prepared[name] = PreparedExpertTensor(first, 24, (last,))
        target = first.clone()
        if name.endswith("_scale"):
            target = target.view(2, 3, 4, 2).transpose(1, 2)
        resident[name] = target
    binding = SimpleNamespace(
        host_store=SimpleNamespace(prepared=prepared), resident=resident, num_experts=3, num_slots=2
    )
    plan = NativeWeightPlan(binding)
    sources, slots, lengths, experts, capacity = plan.native_dma_table()
    assert (experts, capacity, lengths) == (3, 2, [24] * 4)
    for index, (name, field) in enumerate(prepared.items()):
        assert sources[index] == [field.data[0].data_ptr(), field.data[1].data_ptr(), field.extra_data[0].data_ptr()]
        assert sources[index] == [view.data_ptr() for view in plan.nz_fields[index]]
        assert slots[index] == [resident[name].data_ptr(), resident[name].data_ptr() + 24]
        if name.endswith("_scale"):
            sample = plan.nz_fields[index][1]
            assert sample.stride() == resident[name][0].stride()
            torch.testing.assert_close(sample, field.data[1].view(3, 4, 2).transpose(0, 1))


@pytest.mark.parametrize("rows", [1, 8])
def test_route_split_uses_mapping_published_after_dma(rows):
    execution = CpuExpertExecution.__new__(CpuExpertExecution)
    execution.layer_idx = 0
    execution.log2phy = torch.tensor([0, 1, -1, -1])
    execution.backend = Mock()
    task = execution.backend.submit.return_value
    task.wait_for_weights.side_effect = lambda: execution.log2phy.copy_(torch.tensor([-1, 1, 0, -1]))
    ids = torch.tensor([[0, 1, 2, 3, -1, 4]], dtype=torch.int32).expand(rows, -1)
    weights = torch.tensor([[0.3, 0.2, 0.1, 0.0, 0.0, 0.0]]).expand(rows, -1)
    slots, scores, actual_task = execution.prepare(torch.zeros(rows, 64), ids, weights)
    assert actual_task is task
    assert slots.tolist() == [[0, 1, 0, 0, 0, 0]] * rows
    torch.testing.assert_close(scores, weights * torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    submitted = execution.backend.submit.call_args.kwargs
    assert submitted["topk_ids"].tolist() == [[0, 1, 2, -1, -1, -1]] * rows
    assert submitted["topk_weights"] is weights
