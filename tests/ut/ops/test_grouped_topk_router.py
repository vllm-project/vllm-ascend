# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


def _make_router(num_expert_group: int | None, topk_group: int | None) -> AscendGroupedTopKRouter:
    router = AscendGroupedTopKRouter.__new__(AscendGroupedTopKRouter)
    router.num_expert_group = num_expert_group
    router.topk_group = topk_group
    return router


@pytest.mark.parametrize(
    ("num_expert_group", "topk_group"),
    [
        (1, 1),
        (4, 4),
    ],
)
def test_native_grouped_topk_short_circuits_when_all_groups_selected(num_expert_group, topk_group):
    weights = torch.randn(16, 64, dtype=torch.bfloat16).sigmoid()
    router = _make_router(num_expert_group, topk_group)
    out = router._native_grouped_topk(weights)
    assert out is weights


@pytest.mark.parametrize(
    ("num_expert_group", "topk_group"),
    [
        (4, 8),
        (0, 0),
        (None, None),
        (0, 1),
    ],
)
def test_native_grouped_topk_invalid_group_config_raises(num_expert_group, topk_group):
    weights = torch.randn(16, 64, dtype=torch.bfloat16).sigmoid()
    router = _make_router(num_expert_group, topk_group)
    with pytest.raises(RuntimeError):
        router._native_grouped_topk(weights)


def test_native_grouped_topk_masks_unselected_groups():
    torch.manual_seed(0)
    weights = torch.randn(16, 288, dtype=torch.float32).sigmoid() + 0.1
    router = _make_router(num_expert_group=8, topk_group=4)
    out = router._native_grouped_topk(weights)
    assert out.shape == weights.shape
    zero_groups = (out.view(16, 8, 36).abs().sum(dim=-1) == 0).sum(dim=-1)
    assert torch.all(zero_groups == 4)


def test_native_grouped_topk_masks_all_groups_when_topk_group_is_zero():
    weights = torch.randn(16, 64, dtype=torch.bfloat16).sigmoid() + 0.1
    router = _make_router(num_expert_group=1, topk_group=0)
    out = router._native_grouped_topk(weights)
    assert torch.all(out == 0.0)
