# SPDX-License-Identifier: Apache-2.0
"""Reference checks for Qwen4 softmax expert selection on 310P."""

import pytest
import torch

from vllm_ascend._310p.fused_moe.grouped_topk_router import AscendGroupedTopKRouter310


@pytest.mark.parametrize("rows", [1, 4, 173, 1025])
@pytest.mark.parametrize("renormalize", [True, False])
def test_stable_router_preserves_close_scores_and_orders_ties(rows, renormalize):
    router = AscendGroupedTopKRouter310(
        top_k=3,
        global_num_experts=6,
        num_expert_group=None,
        topk_group=None,
        renormalize=renormalize,
        routed_scaling_factor=1.25,
    )
    assert not router.stable_softmax_routing
    router.stable_softmax_routing = True
    logits = torch.tensor([[0.5, 1.0, 1.0, 1.00001, 1.0, -1.0]]).repeat(rows, 1)
    weights, ids = router._compute_routing(torch.zeros(rows, 16), logits, None)
    assert ids.dtype == torch.int32
    assert torch.equal(ids, torch.tensor([[3, 1, 2]]).expand(rows, -1))
    expected = logits.double().softmax(dim=1)[:, [3, 1, 2]]
    if renormalize:
        expected /= expected.sum(dim=1, keepdim=True)
    torch.testing.assert_close(weights, (expected * 1.25).half(), rtol=0, atol=0)
