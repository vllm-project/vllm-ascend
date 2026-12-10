# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AscendFusedTopKRouter.is_fused_supported.

The fused gating kernels consume router_logits ([num_tokens, num_experts]),
so the support check must be expressed on the expert count. Regression
coverage for checking hidden_size instead of num_experts and for the
self-contradictory topk_group capacity formula.
"""

import torch

from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter


def make_router(top_k, num_experts, num_expert_group, topk_group):
    return AscendFusedTopKRouter(
        top_k=top_k,
        global_num_experts=num_experts,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )


def fake_logits(num_experts):
    return torch.zeros(4, num_experts)


def test_supported_deepseek_like_config():
    # 256 experts / 8 groups / topk_group 4 / top_k 8: canonical fused case.
    router = make_router(top_k=8, num_experts=256, num_expert_group=8, topk_group=4)
    assert router.is_fused_supported(fake_logits(256))


def test_expert_count_not_hidden_size_decides():
    # 64 experts split evenly into 8 groups of 8: fused must be allowed even
    # though a typical hidden_size need not share these divisibility
    # properties (e.g. hidden_size=100 is not divisible by 8).
    router = make_router(top_k=2, num_experts=64, num_expert_group=8, topk_group=1)
    assert router.is_fused_supported(fake_logits(64))


def test_indivisible_expert_count_rejects():
    # 60 experts cannot be split into 8 groups: fusing would fail inside the
    # kernel at runtime, so the check must reject it even though a typical
    # hidden_size (e.g. 256) would be divisible.
    router = make_router(top_k=2, num_experts=60, num_expert_group=8, topk_group=1)
    assert not router.is_fused_supported(fake_logits(60))


def test_too_few_experts_per_group_rejects():
    # 16 experts / 8 groups = 2 per group, below the kernel minimum (>2).
    router = make_router(top_k=2, num_experts=16, num_expert_group=8, topk_group=1)
    assert not router.is_fused_supported(fake_logits(16))


def test_valid_grouped_topk_not_falsely_rejected():
    # Regression for the contradictory capacity formula: with 64 experts,
    # 8 groups and topk_group=4 the reachable pool is 4 * (64 / 8) = 32,
    # which comfortably covers top_k=8. The removed check compared top_k
    # against num_experts / (num_expert_group * topk_group) = 2 instead.
    router = make_router(top_k=8, num_experts=64, num_expert_group=8, topk_group=4)
    assert router.is_fused_supported(fake_logits(64))


def test_capacity_shortfall_still_rejects():
    # top_k=16 exceeds the reachable pool of 1 * (64 / 8) = 8 experts.
    router = make_router(top_k=16, num_experts=64, num_expert_group=8, topk_group=1)
    assert not router.is_fused_supported(fake_logits(64))


def test_no_grouping_defaults_to_single_group():
    router = AscendFusedTopKRouter(top_k=8, global_num_experts=128)
    assert router.is_fused_supported(fake_logits(128))
