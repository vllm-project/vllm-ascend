# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_ascend._310p.fused_moe.grouped_topk_router import AscendGroupedTopKRouter310


class CountMultiply(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
            self.count += 1
        return func(*args, **(kwargs or {}))


class TestScale310(unittest.TestCase):
    def test_softmax_routing_scale(self):
        router = AscendGroupedTopKRouter310(top_k=2, global_num_experts=3, num_expert_group=None, topk_group=None)
        for tokens in (1, 1024, 1025):
            for factor in (1.0, 0.5, 2.0):
                for norm in (False, True):
                    with self.subTest(tokens=tokens, factor=factor, renormalize=norm):
                        self.check_scale(router, tokens, factor, norm)

    def check_scale(self, router, tokens, factor, norm):
        router.renormalize = norm
        router.routed_scaling_factor = factor
        logits = torch.tensor([[0.5, 0.25, 0.125]], dtype=torch.float16).repeat(tokens, 1)
        ids = torch.tensor([[0, 1]], dtype=torch.int32).repeat(tokens, 1)

        def gate(chunk, k):
            return chunk[:, :k].contiguous(), ids[: len(chunk)], None

        with patch("torch_npu.npu_moe_gating_top_k_softmax", side_effect=gate), CountMultiply() as ops:
            weights, indices = router._compute_routing(torch.empty(tokens, 1), logits, torch.int32)

        expected = logits[:, :2]
        if norm:
            expected = expected / expected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(weights, expected * factor, rtol=0, atol=0)
        torch.testing.assert_close(indices, ids)
        self.assertEqual(ops.count, int(factor != 1.0))
