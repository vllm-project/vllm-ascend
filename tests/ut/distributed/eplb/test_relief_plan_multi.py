#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) 2025 Linux Foundation. All rights reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Unit tests for ``build_relief_plan_multi`` plan/table encoding.

- plan encoding invariants: numel = (E+1) + 2T + 2M, monotone CSR,
  globally unique K>=2 weight slots in [0, n_weights), in-bounds move
  indices, canonical expert ordering
- table [8, E] row semantics: the -1 padding pattern of the phy/wslot
  rows, K row in [1, max_dup]
- degrade contract: an over-cap (K > max_dup) group must be subset-
  selected by the caller before entering the builder; passing one
  through directly raises
- error paths: mismatched lengths / k=0 / duplicate replicas / rank out
  of bounds
"""

import unittest

import torch

from vllm_ascend.distributed.eplb.lplb.npu_solve import build_relief_plan_multi

E, G, MAXD = 16, 8, 4


def mixed_lists():
    """Canonical input mixing K=1..4: returns (rank_lists, phy_lists).

    Group replicas land on distinct ranks (the k ranks with the most free
    slots), slots fill in order, phy = rank * S + slot with S=5.
    """
    S = 5
    free = [0] * G
    ks = [1] * 9 + [2] * 4 + [3] * 2 + [4] * 1  # sum(K) = 9+8+6+4 = 27
    rank_lists, phy_lists = [], []
    for k in ks:
        picks = sorted(range(G), key=lambda r: (free[r], r))[:k]
        assert len(picks) == k and all(free[r] < S for r in picks)
        pairs = sorted((r * S + free[r], r) for r in picks)
        for phy, r in pairs:
            free[r] += 1
        rank_lists.append([r for _, r in pairs])
        phy_lists.append([phy for phy, _ in pairs])
    return rank_lists, phy_lists


class TestReliefPlanMulti(unittest.TestCase):
    def test_plan_encoding_invariants(self):
        rank_lists, phy_lists = mixed_lists()
        plan, tbl, nw = build_relief_plan_multi(rank_lists, phy_lists, G, MAXD)
        T = sum(len(r) for r in rank_lists)
        M = sum(len(r) * (len(r) - 1) // 2 for r in rank_lists if len(r) >= 2)
        self.assertEqual(nw, sum(len(r) for r in rank_lists if len(r) >= 2))
        self.assertEqual(plan.numel(), (E + 1) + 2 * T + 2 * M)
        self.assertEqual(plan.dtype, torch.int32)
        start = plan[: E + 1].tolist()
        self.assertTrue(all(b > a for a, b in zip(start, start[1:])))
        self.assertEqual((start[0], start[-1]), (0, T))
        slots = [v for v in plan[E + 1 + T : E + 1 + 2 * T].tolist() if v >= 0]
        self.assertEqual(len(slots), len(set(slots)))
        self.assertTrue(all(0 <= v < nw for v in slots))
        moves = plan[E + 1 + 2 * T :].tolist()
        self.assertEqual(len(moves), 2 * M)
        self.assertTrue(all(0 <= v < T for v in moves))
        # K=1 entries carry slot = -1
        for e, ranks in enumerate(rank_lists):
            lo = start[e]
            for j in range(len(ranks)):
                expect = -1 if len(ranks) == 1 else None
                if expect is not None:
                    self.assertEqual(plan[E + 1 + T + lo + j].item(), expect)

    def test_table_rows(self):
        rank_lists, phy_lists = mixed_lists()
        _, tbl, _ = build_relief_plan_multi(rank_lists, phy_lists, G, MAXD)
        self.assertEqual(tuple(tbl.shape), (8, E))
        self.assertEqual(tbl.dtype, torch.int32)
        for e, ranks in enumerate(rank_lists):
            k = len(ranks)
            phys = tbl[:4, e].tolist()
            self.assertEqual(phys[:k].count(-1), 0)
            self.assertEqual(phys[k:].count(-1), 4 - k)
            self.assertEqual(phys[:k], sorted(phy_lists[e]))
            wslots = tbl[4:7, e].tolist()
            if k == 1:
                self.assertTrue(all(v == -1 for v in wslots))
            else:
                self.assertEqual(wslots[: k - 1].count(-1), 0)
                self.assertEqual(wslots[k - 1 :].count(-1), 4 - k)
            self.assertEqual(int(tbl[7, e]), k)

    def test_over_max_dup_rejected_and_degrade_contract(self):
        rank_lists, phy_lists = mixed_lists()
        S = 5
        # a K=5 group passed through directly must be rejected
        big_ranks = [0, 1, 2, 3, 4]
        big_phys = [r * S + r for r in big_ranks]
        with self.assertRaises(ValueError):
            build_relief_plan_multi([big_ranks] + rank_lists[1:], [big_phys] + phy_lists[1:], G, MAXD)
        # after the caller subset-selects it down, it enters fine
        static_phy = big_phys[0]
        degraded = ([static_phy // S], [static_phy])
        plan, tbl, nw = build_relief_plan_multi(
            [degraded[0]] + rank_lists[1:], [degraded[1]] + phy_lists[1:], G, MAXD
        )
        self.assertEqual(int(tbl[7, 0]), 1)
        self.assertTrue(all(int(tbl[4 + j, 0]) == -1 for j in range(3)))

    def test_error_paths(self):
        rl, pl = mixed_lists()
        with self.assertRaises(ValueError):
            build_relief_plan_multi(rl[:-1], pl, G, MAXD)  # mismatched lengths
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[]] + rl[1:], [[]] + pl[1:], G, MAXD)  # k=0
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[0, 0]] + rl[1:], [[0, 5]] + pl[1:], G, MAXD)  # duplicate rank
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[G]] + rl[1:], [[G * 5]] + pl[1:], G, MAXD)  # rank out of bounds


if __name__ == "__main__":
    unittest.main()
