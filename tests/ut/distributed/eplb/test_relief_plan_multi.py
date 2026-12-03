#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in a part of the vllm-ascend project.
# See the License for the specific language governing permissions and
# limitations under the License.
# You may not use this file except a part of the vllm-ascend project.
#
"""build_relief_plan_multi plan/table 编码单元测试（12-01 多副本）。

- plan 编码不变量（§6.1）：numel = (E+1)+2T+2M、CSR 单调、K≥2 slot 全局唯一
  且 ∈ [0,n_weights)、move 下标界内、专家序 canonical
- table [8,E] 行语义（§6.2）：phy/wslot 的 -1 padding 模式、K 行 ∈ [1,max_dup]
- 降级契约：K>max_dup 组由调用方降为静态单副本后方可入 builder；K>max_dup
  直传必须被拒（ValueError）
- 错误路径：长度不齐 / k=0 / 副本重复 / rank 出界
"""

import unittest

import torch

try:
    from lplb_npu.relief_plan import build_relief_plan_multi
    HAS_LPLB_NPU = True
except ImportError:
    HAS_LPLB_NPU = False

E, G, MAXD = 16, 8, 4


def mixed_lists():
    """K=1..4 混合的 canonical 输入：返回 (rank_lists, phy_lists)。

    同组副本异 rank（取剩余槽最多的前 k 个 rank），槽位按空闲顺次分配，
    phy = rank*S+slot，S=5。
    """
    S = 5
    free = [0] * G
    ks = [1] * 9 + [2] * 4 + [3] * 2 + [4] * 1  # ΣK = 9+8+6+4 = 27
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


@unittest.skipUnless(HAS_LPLB_NPU, "需要 lplb_npu 扩展（PYTHONPATH 指向 lplb-native）")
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
        slots = [v for v in plan[E + 1 + T: E + 1 + 2 * T].tolist() if v >= 0]
        self.assertEqual(len(slots), len(set(slots)))
        self.assertTrue(all(0 <= v < nw for v in slots))
        moves = plan[E + 1 + 2 * T:].tolist()
        self.assertEqual(len(moves), 2 * M)
        self.assertTrue(all(0 <= v < T for v in moves))
        # K=1 条目 slot=-1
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
                self.assertEqual(wslots[k - 1:].count(-1), 4 - k)
            self.assertEqual(int(tbl[7, e]), k)

    def test_over_max_dup_rejected_and_degrade_contract(self):
        rank_lists, phy_lists = mixed_lists()
        S = 5
        # K=5 组直传必须被拒
        big_ranks = [0, 1, 2, 3, 4]
        big_phys = [r * S + r for r in big_ranks]
        with self.assertRaises(ValueError):
            build_relief_plan_multi([big_ranks] + rank_lists[1:],
                                    [big_phys] + phy_lists[1:], G, MAXD)
        # 调用方降级（K>max → 静态单副本）后可入
        static_phy = big_phys[0]
        degraded = ([static_phy // S], [static_phy])
        plan, tbl, nw = build_relief_plan_multi(
            [degraded[0]] + rank_lists[1:], [degraded[1]] + phy_lists[1:], G, MAXD)
        self.assertEqual(int(tbl[7, 0]), 1)
        self.assertTrue(all(int(tbl[4 + j, 0]) == -1 for j in range(3)))

    def test_error_paths(self):
        rl, pl = mixed_lists()
        with self.assertRaises(ValueError):
            build_relief_plan_multi(rl[:-1], pl, G, MAXD)          # 长度不齐
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[]] + rl[1:], [[]] + pl[1:], G, MAXD)  # k=0
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[0, 0]] + rl[1:], [[0, 5]] + pl[1:], G, MAXD)  # rank 重复
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[G]] + rl[1:], [[G * 5]] + pl[1:], G, MAXD)  # rank 出界


if __name__ == "__main__":
    unittest.main()
