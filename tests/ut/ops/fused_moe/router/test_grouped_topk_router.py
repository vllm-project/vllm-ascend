#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import torch

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


class TestAscendGroupedTopKRouter(TestBase):
    def test_ungrouped_correction_bias_keeps_unbiased_routing_weights(self):
        bias = torch.tensor([-10.0, 5.0, -10.0, -10.0], dtype=torch.float32)
        router = AscendGroupedTopKRouter(
            top_k=2,
            global_num_experts=4,
            num_expert_group=None,
            topk_group=None,
            use_grouped_topk=False,
            renormalize=False,
            scoring_func="sigmoid",
            routed_scaling_factor=1.0,
            e_score_correction_bias=bias,
        )
        logits = torch.tensor([[0.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
        hidden = torch.zeros((1, 4), dtype=torch.float32)

        topk_weights, topk_ids = router._compute_routing(hidden, logits, indices_type=None)

        # Bias promotes expert 1 to top-1 and keeps expert 3 as top-2.
        self.assertEqual(topk_ids.tolist(), [[1, 3]])
        expected_scores = logits.sigmoid().gather(1, topk_ids.to(torch.int64))
        self.assertTrue(torch.allclose(topk_weights, expected_scores))
        # Routing weights must remain unbiased positive sigmoid probabilities, not negative biased scores.
        self.assertTrue(bool((topk_weights > 0).all().item()))

    def test_grouped_topk_negative_biased_scores_do_not_lose_to_masked_groups(self):
        # Group 0 (experts 0, 1) has higher biased score (-0.5) than group 1 (experts 2, 3: -2.0).
        # Masking unselected group 1 with 0.0 would wrongly beat group 0's negative biased scores.
        bias = torch.tensor([-1.0, -1.0, -2.5, -2.5], dtype=torch.float32)
        router = AscendGroupedTopKRouter(
            top_k=2,
            global_num_experts=4,
            num_expert_group=2,
            topk_group=1,
            use_grouped_topk=True,
            renormalize=False,
            scoring_func="sigmoid",
            routed_scaling_factor=1.0,
            e_score_correction_bias=bias,
        )
        logits = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        hidden = torch.zeros((1, 4), dtype=torch.float32)

        topk_weights, topk_ids = router._compute_routing(hidden, logits, indices_type=None)

        self.assertEqual(sorted(topk_ids[0].tolist()), [0, 1])
        expected_scores = logits.sigmoid().gather(1, topk_ids.to(torch.int64))
        self.assertTrue(torch.allclose(topk_weights, expected_scores))
