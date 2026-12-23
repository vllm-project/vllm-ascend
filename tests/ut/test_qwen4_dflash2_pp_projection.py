# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

import torch
import torch.nn.functional as F

from benchmarks.benchmark_qwen4_dflash2_pp_projection import payload, project, split_fc


class TestAuxProjection(unittest.TestCase):
    def test_padded_hops(self):
        for stages, expected in [
            ([[0], [1, 2]], [(12, 24)]),
            ([[], [0, 1, 2]], [(0, 0)]),
            ([[0, 1, 2], [], []], [(42, 24), (14, 8)]),
            ([[], [0], [1, 2]], [(0, 0), (4, 8)]),
        ]:
            with self.subTest(stages=stages):
                hops = payload([19, 20, 31], stages, [2, 1, 4], 2, [3, 1][: len(expected)])
                self.assertEqual([(h["raw_bytes"], h["projected_bytes"]) for h in hops], expected)

    def test_global_columns_and_final_bias(self):
        x = torch.arange(20, dtype=torch.bfloat16).view(5, 4)
        weight = torch.tensor([[1, 2, -1, 3], [-2, 1, 0, 2]], dtype=torch.bfloat16)
        bias = torch.tensor([1, -2], dtype=torch.bfloat16)
        for stages in ([[0], [], [1, 2]], [[0, 1], [2]], [[0], [1], [2]], [[], [0, 1, 2]], [[0, 1, 2], []]):
            with self.subTest(stages=stages):
                parts = split_fc(stages, [1, 2, 1], weight)
                outputs = [project(list(chunk.split([1, 2, 1], dim=1)), parts, bias) for chunk in x.split(2)]
                torch.testing.assert_close(torch.cat(outputs), F.linear(x, weight, bias), atol=0, rtol=0)

    def test_fp32_running_sum(self):
        taps = [torch.tensor([[v]], dtype=torch.bfloat16) for v in (256, 1, -256)]
        parts = split_fc([[0], [1], [2]], [1, 1, 1], torch.ones(1, 3, dtype=torch.bfloat16))
        self.assertEqual(project(taps, parts).item(), 1)

    def test_invalid_layout(self):
        for stages in ([[1], [0]], [[0], [0]], [[], [0]]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                payload([19, 20], stages, [2, 1], 2, [3])
        for weight in (torch.ones(2, 2, dtype=torch.bfloat16), torch.ones(2, 3)):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                split_fc([[0], [1]], [2, 1], weight)
