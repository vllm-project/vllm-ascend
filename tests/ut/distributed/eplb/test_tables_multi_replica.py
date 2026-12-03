#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in a part of the vllm-ascend project.
# See the License for the specific language governing permissions and
# limitations under the License.
# You may not use this file except in a part of the vllm-ascend project.
#
"""LayerTables 多副本组（12-01 relief 任意放置适配）单元测试。

覆盖 tables.py 新增的 replica CSR / group_of_expert / 出域口径：
- K=1..5 边界：单副本固定、K=2 边+组、K=3/4 入组、K>max_dup 只改出域统计
- CSR 结构：偏移单调、覆盖每专家、专家内物理 id 升序
- K=2 与旧边表一致性（CSR 两端 == phy_orig/phy_copy）
- f_mat 口径不变（gj/LP 零回归）：K≥3 仍按 1/n 均摊
- n==0（未放置）回退静态绑定单条目
"""

import unittest

import torch

from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

G, N, SLOTS = 8, 16, 5  # 8 rank × 5 槽 = 40 物理位，16 逻辑专家


def make_map(groups: dict[int, list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """按 {logical: [rank,...]} 造放置表与全零静态绑定的 log2phy。

    槽位从 rank 的空闲槽顺次分配；log2phy 静态绑定指向每专家首个实例。
    """
    gem = torch.full((G, N), -1, dtype=torch.int64)
    free = [0] * G
    for e, ranks in sorted(groups.items()):
        for r in ranks:
            gem[r, e] = free[r]
            free[r] += 1
    log2phy = torch.zeros(N, dtype=torch.int32)
    for e, ranks in sorted(groups.items()):
        r0 = ranks[0]
        log2phy[e] = r0 * SLOTS + int(gem[r0, e])
    return gem, log2phy


class TestMultiReplicaTables(unittest.TestCase):

    def test_k_boundaries_and_scope(self):
        # 0/1/2/3/4/5 副本各一个专家 + 两个单副本凑满
        groups = {0: [0], 1: [1], 2: [2, 3], 3: [4, 5, 6], 4: [7, 0, 1, 2], 5: [3, 4, 5, 6, 7]}
        for e in range(6, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        self.assertEqual(int(t.group_of_expert[0]), -1)  # K=1 静态
        self.assertEqual(int(t.group_of_expert[1]), -1)
        self.assertEqual(int(t.group_of_expert[2]), 0)   # K=2 首组
        self.assertEqual(int(t.group_of_expert[3]), 1)
        self.assertEqual(int(t.group_of_expert[4]), 2)
        self.assertEqual(int(t.group_of_expert[5]), 3)   # K=5 仍是组（CSR 记真值）
        self.assertEqual(t.n_replica_groups, 4)
        self.assertEqual(t.max_k, 5)
        self.assertEqual(t.n_out_of_scope_relief, 1)     # 只有 K=5>4 出域
        # 旧口径不回归：K≥3 计 3 个（K=3/4/5），K=2 走边
        self.assertEqual(t.n_out_of_scope, 3)
        self.assertEqual(t.n_edges, 1)

    def test_csr_structure(self):
        groups = {0: [3, 1], 1: [0], 2: [7, 2, 4], 3: [5]}
        for e in range(4, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        start = t.replica_start.tolist()
        self.assertEqual(len(start), N + 1)
        self.assertTrue(all(b > a for a, b in zip(start, start[1:])))
        self.assertEqual(start[0], 0)
        self.assertEqual(len(t.replica_rank), start[-1])
        self.assertEqual(len(t.replica_phy), start[-1])
        for e in range(N):
            lo, hi = start[e], start[e + 1]
            phys = t.replica_phy[lo:hi].tolist()
            ranks = t.replica_rank[lo:hi].tolist()
            self.assertEqual(len(phys), hi - lo)
            self.assertEqual(phys, sorted(phys))  # 专家内物理 id 升序（canonical）
            for phy, rank in zip(phys, ranks):
                self.assertEqual(phy // SLOTS, rank)
                self.assertEqual(int(gem[rank, e]), phy % SLOTS)

    def test_k2_consistent_with_edge_table(self):
        groups = {0: [2, 5], 1: [6, 1], 2: [0, 3]}
        for e in range(3, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        for e in (0, 1, 2):
            lo = int(t.replica_start[e])
            self.assertEqual(int(t.replica_phy[lo]), int(t.phy_orig[e]))   # 较小物理 id
            self.assertEqual(int(t.replica_phy[lo + 1]), int(t.phy_copy[e]))
            self.assertEqual(int(t.replica_rank[lo]), int(t.replica_phy[lo]) // SLOTS)

    def test_f_mat_unchanged_for_gj(self):
        # K=3 专家的 f_mat 仍按 1/3 均摊（LP 常数项口径零回归）
        groups = {0: [0, 1, 2]}
        for e in range(1, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        self.assertAlmostEqual(float(t.f_mat[0, 0]), 1 / 3)
        self.assertAlmostEqual(float(t.f_mat[1, 0]), 1 / 3)
        self.assertAlmostEqual(float(t.f_mat[2, 0]), 1 / 3)

    def test_unplaced_falls_back_to_static(self):
        groups = {e: [e % G] for e in range(N)}
        gem, log2phy = make_map(groups)
        gem[2, 5] = -1  # 制造一个未放置专家
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        lo, hi = int(t.replica_start[5]), int(t.replica_start[6])
        self.assertEqual(hi - lo, 1)  # 单条目 = 静态绑定
        self.assertEqual(int(t.replica_phy[lo]), int(log2phy[5]))
        self.assertEqual(int(t.group_of_expert[5]), -1)


if __name__ == "__main__":
    unittest.main()
