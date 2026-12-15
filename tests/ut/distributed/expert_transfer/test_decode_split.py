# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import expert_offload_method
from vllm_ascend.distributed.expert_transfer.decode_groups import plan_eager_split, plan_transfers
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


def test_split_protects_near_use_then_breaks_ties_by_lrc():
    policy = LRCExpertCachePolicy(1, 8, 4, 2)
    policy.observe(0, [[1, 2], [1, 2], [1, 4]])
    # 3 is colder but needed next. Of 1 and 2, evict the less popular 2.
    first, _ = plan_transfers((0, 1, 2, 3), [{0, 4}, {3, 4}], policy)
    assert first.loads == ((4, 2),)
    assert policy.layer_step(0) == 3


def test_eager_split_limits_passes_and_repeated_loads():
    policy = LRCExpertCachePolicy(1, 12, 2, 2)
    rows = [[i, i + 1] for i in range(5)]
    assert plan_eager_split(rows[:4], (0, 1), policy, 10) is not None
    assert plan_eager_split(rows, (0, 1), policy, 10) is None
    # Only two distinct misses, but reloading 0 and 1 reaches the full-pool budget.
    assert plan_eager_split([[2, 3], [0, 1]], (0, 1), policy, 4) is None


@pytest.mark.parametrize(("tail", "sizes"), [([2, 3], [1, 3]), ([4, 5], [1, 2, 1])])
def test_eager_split_executes_original_routes_and_row_metadata(
    expert_factory, manager_factory, monkeypatch, tail, sizes
):
    layer, _ = expert_factory(experts=12)
    manager = manager_factory(layer)
    manager.prepare_cache_observation(4, has_prefill=False)
    binding = layer._expert_offload_binding
    reference = binding.adapter.load_experts(binding.host_store, range(binding.num_experts), "cpu")
    layer.ascend_pertoken_scale = torch.arange(4)
    layer.ascend_mc2_mask = torch.tensor([True, False, False, True])
    ids = torch.tensor([[0, 1], [2, 3], [2, 3], tail])
    hidden = torch.arange(8).view(4, 2)
    weights = torch.arange(8, dtype=torch.float32).view(4, 2)
    calls = []

    def apply(layer, x, topk_weights, topk_ids, **_kwargs):
        logical_ids = torch.tensor(binding.slot_to_expert)[topk_ids]
        for name in binding.adapter.output_names:
            torch.testing.assert_close(getattr(layer, name)[topk_ids].float(), reference[name][logical_ids].float())
        calls.append((x, topk_weights, logical_ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask))
        return FusedExpertsResult(routed_out=logical_ids + x)

    original_comm = object()
    context = SimpleNamespace(moe_comm_method=original_comm)
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", context)
    method = object.__new__(expert_offload_method.ExpertOffloadMoEMethod)
    method.quant_method = SimpleNamespace(apply=apply)

    result = method.apply(layer, hidden, weights, ids)

    assert binding.lrc.layer_step(0) == 4
    assert context.moe_comm_method is original_comm
    assert [call[0].size(0) for call in calls] == sizes
    for actual, expected in zip(
        zip(*calls), (hidden, weights, ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask)
    ):
        torch.testing.assert_close(torch.cat(actual), expected)
    torch.testing.assert_close(result.routed_out, ids + hidden)
