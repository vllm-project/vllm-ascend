# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase

import torch

from vllm_ascend.attention.mxfp4_windows import build_hadamard, merge_windows, pack_static_v, rotate, window_plan


class TestC4Windows(TestCase):
    def test_grouped_rotation(self):
        gen = torch.Generator().manual_seed(42)
        q = torch.randn(3, 16, 256, generator=gen)
        k = torch.randn(7, 2, 256, generator=gen)
        h = build_hadamard(torch.device("cpu"), torch.float32)

        def scores(a, b):
            return a.transpose(0, 1) @ b.repeat_interleave(8, 1).permute(1, 2, 0)

        torch.testing.assert_close(scores(rotate(q, h), rotate(k, h)), scores(q, k), atol=5e-5, rtol=1e-5)

    def test_static_v_nibbles(self):
        x = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -100.0]).repeat(1, 2, 32)
        packed = pack_static_v(x, torch.ones(512))
        self.assertEqual(packed[0, 0, :4].tolist(), [0xA1, 0xC3, 0xE5, 0xF7])

    def test_invalid_pitch(self):
        for pitch in (257, 2**39):
            with self.assertRaisesRegex(ValueError, "pitch"):
                window_plan(None, None, None, 1, pitch, 1)

    def test_mixed_lengths_and_overlap(self):
        cu = torch.tensor([0, 1, 3, 4], dtype=torch.int32)
        seq = torch.tensor([17, 385, 513], dtype=torch.int32)
        bt = torch.tensor([[2, 0, 0, 0, 0], [1, 5, 7, 3, 0], [9, 8, 6, 4, 10]], dtype=torch.int32)
        plan = window_plan(cu, seq, bt, 4, 65536, 11)
        ids, mask, pos, table, mid = plan
        self.assertEqual(pos.tolist(), [16, 383, 384, 512])
        self.assertEqual(mask.sum(1).tolist(), [17, 384, 384, 384])
        self.assertEqual(mid.tolist(), [1, 1, 129])
        self.assertEqual(table[:, 0].tolist(), [2, 5, 8])
        self.assertEqual(ids.view(4, 2, 384)[2, 0, 128].item(), 5 * 256 + 1)
        # Unique per-token values expose overlap, skipped rows and wrong page order.
        k = torch.zeros(11, 2, 128, 256)
        v = torch.zeros_like(k)
        for row, limit in enumerate(seq.tolist()):
            for j in range(limit):
                v[bt[row, j // 128], :, j % 128] = j
        middle = torch.zeros(4, 16, 256)
        middle[:2] = torch.nan
        middle[2] = 128
        middle[3] = 192
        lse = torch.tensor([torch.inf, torch.inf, 0.0, torch.log(torch.tensor(129.0))]).expand(16, 4)
        out = merge_windows(torch.zeros_like(middle), (None, None, None, None, k, v), middle, lse, plan)
        torch.testing.assert_close(out, (pos.float() / 2).view(-1, 1, 1).expand_as(out), atol=1e-3, rtol=1e-5)
