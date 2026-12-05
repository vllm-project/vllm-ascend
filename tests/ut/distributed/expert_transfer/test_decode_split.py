# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import expert_offload_method
from vllm_ascend.distributed.expert_transfer.decode_groups import group_ends, plan_transfers
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


def test_groups_keep_rows_intact_and_evict_farthest_next_use():
    groups = [{0, 4, 5}, {0, 1, 7}, {2, 4, 6}]
    plans = plan_transfers((0, 1, 2, 3), groups, None)
    assert [len(p.loads) for p in plans] == [2, 1, 2]
    assert 1 in plans[0].slots and 4 in plans[1].slots
    assert group_ends([[0, 1], [2, 3], [0, 4], [1, 5], [6, 7]], 4) == [2, 4, 5]


def test_eager_overflow_full_pool_tie_and_hit(expert_factory, manager_factory):
    layer, _ = expert_factory(experts=4, slots=2, cache_policy="lrc")
    manager = manager_factory(layer)
    manager.set_observation_batch(2, has_prefill=False)
    b = layer._expert_offload_binding
    ids = torch.tensor([[0, 1], [2, 3]])
    weights = torch.ones_like(ids, dtype=torch.float32)
    view, physical, _, _ = b.prepare(layer, ids, weights, allow_split=True)
    assert physical is ids and b.cache_policy.layer_step(0) == 2
    assert view.w13_weight is manager.full_pool.tensors["w13_weight"]
    ids = torch.tensor([[0, 1], [0, 1]])
    view, physical, _, _ = b.prepare(layer, ids, weights, allow_split=True)
    assert physical is ids and b.cache_policy.layer_step(0) == 4
    assert view.w13_weight is manager.full_pool.tensors["w13_weight"]


@pytest.mark.parametrize(("tail", "sizes"), [([2, 3], [1, 3]), ([4, 5], [1, 2, 1])])
def test_eager_split_executes_original_routes_and_row_metadata(
    expert_factory, manager_factory, monkeypatch, tail, sizes
):
    layer, _ = expert_factory(experts=12, cache_policy="lrc")
    manager = manager_factory(layer)
    manager.set_observation_batch(4, has_prefill=False)
    binding = layer._expert_offload_binding
    observe = Mock(wraps=binding.cache_policy.observe)
    monkeypatch.setattr(binding.cache_policy, "observe", observe)
    layer.ascend_pertoken_scale = torch.arange(4)
    layer.ascend_mc2_mask = torch.tensor([True, False, False, True])
    ids = torch.tensor([[0, 1], [2, 3], [2, 3], tail])
    hidden = torch.arange(8).view(4, 2)
    weights = torch.arange(8, dtype=torch.float32).view(4, 2)
    calls = []

    def apply(layer, x, topk_weights, topk_ids, **_kwargs):
        logical_ids = torch.tensor(binding.slot_to_expert)[topk_ids]
        calls.append((x, topk_weights, logical_ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask))
        return FusedExpertsResult(routed_out=logical_ids + x)

    original_comm = object()
    context = SimpleNamespace(moe_comm_method=original_comm)
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", context)
    method = object.__new__(expert_offload_method.ExpertOffloadMoEMethod)
    method.quant_method = SimpleNamespace(apply=apply)

    result = method.apply(layer, hidden, weights, ids)

    observe.assert_called_once_with(0, ids.tolist(), weights.tolist())
    assert binding.cache_policy.layer_step(0) == 4
    assert context.moe_comm_method is original_comm
    assert [call[0].size(0) for call in calls] == sizes
    for actual, expected in zip(
        zip(*calls), (hidden, weights, ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask)
    ):
        torch.testing.assert_close(torch.cat(actual), expected)
    torch.testing.assert_close(result.routed_out, ids + hidden)
