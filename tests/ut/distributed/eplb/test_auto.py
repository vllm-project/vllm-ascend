# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math
import unittest

from vllm_ascend.distributed.eplb.auto import can_skip_rearrangement


class TestAutoEplb(unittest.TestCase):
    def test_strict_peak_to_mean_threshold(self):
        for ratio_sum, expected in [(4.0, True), (4.25, True), (4.5, False), (5.0, False)]:
            with self.subTest(ratio_sum=ratio_sum):
                self.assertEqual(
                    can_skip_rearrangement(
                        {"target": (ratio_sum, 4)}, num_moe_layers={"target": 2}, window_size=2, threshold=1.125
                    ),
                    expected,
                )

    def test_each_model_must_be_balanced(self):
        # The pooled ratio is below 1.125 even when the draft alone is at 1.5.
        for draft, expected in [((2.0, 2), True), ((3.0, 2), False), (None, False)]:
            with self.subTest(draft=draft):
                self.assertEqual(
                    can_skip_rearrangement(
                        {"target": (16.0, 16), "draft": draft},
                        num_moe_layers={"target": 8, "draft": 1},
                        window_size=2,
                        threshold=1.125,
                    ),
                    expected,
                )

    def test_incomplete_or_invalid_evidence_keeps_planning(self):
        for stats in [None, (0.0, 0), (3.0, 3), (3.0, 4), (math.nan, 4), (math.inf, 4)]:
            with self.subTest(stats=stats):
                self.assertFalse(
                    can_skip_rearrangement(
                        {"target": stats}, num_moe_layers={"target": 2}, window_size=2, threshold=1.125
                    )
                )
        self.assertFalse(can_skip_rearrangement({}, num_moe_layers={}, window_size=2, threshold=1.125))
