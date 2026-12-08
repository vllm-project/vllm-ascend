#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# See the limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""LPLB 放置真值链路单元测试（12-06 修复，139 main 窗腐坏回归）。

139 教训：hixl 动态重排把一个逻辑专家的两个槽放在同一 rank；
[R,E] 放置表单值 → 副本折叠（K=9→8）+ 槽数推断 16/17≠18 →
物理 id 全错 → relief balance 1.61。本文件钉死真值契约：
- l2p_full 优先：同 rank 双槽保留在 CSR、槽数必须显式、rank 解码正确
- 视图折叠是已知且被绕开的（_lplb_placement_views 返回真值旁路）
- relief 臂 update_layer_tables 缺真值当场抛错（fail-fast，禁静默腐坏）
- K>max_dup 组剪枝（替代降级静态）：≤cap、rank 去重、确定性、跨层轮转
- _relief_group_lists 组合契约（12-07 W1 崩溃回归）：剪枝返回 (phys, ranks)
  顺序正确喂给 build_relief_plan_multi——曾被按 (ranks, phys) 解包，物理 id
  灌进 rank_lists，首个 K>cap 刷新即 'replica rank outside the EP group'
"""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

try:
    from lplb_npu.relief_plan import build_relief_plan_multi
    HAS_LPLB_NPU = True
except ImportError:
    HAS_LPLB_NPU = False

G, N, SLOTS = 8, 128, 18  # 139 main 窗真实几何：8 rank × 18 槽（16 冗余）
K_MAX = 9  # l2p 列宽


def _hot_case():
    """两个 K=9 热点专家（各含 1 个同 rank 双槽）+ 126 个单副本专家。

    返回 (l2p, log2phy)。专家 0：原件 rank0/slot0 + 每 rank 冗余槽 16；
    专家 1：原件 rank1/slot1 + 每 rank 冗余槽 17（rank1 双槽）。
    其余专家 e：rank e%8 / slot e//8（每 rank 16 槽用满 0..15）。
    """
    l2p = torch.full((N, K_MAX), -1, dtype=torch.int64)
    for e in range(N):
        l2p[e, 0] = (e % G) * SLOTS + e // G
    hot0 = [0 * SLOTS + 0] + [r * SLOTS + 16 for r in range(G)]
    hot1 = [1 * SLOTS + 1] + [r * SLOTS + 17 for r in range(G)]
    for j, phy in enumerate(sorted(hot0)):
        l2p[0, j] = phy
    for j, phy in enumerate(sorted(hot1)):
        l2p[1, j] = phy
    log2phy = l2p[:, 0].to(torch.int32)
    return l2p, log2phy


def _map_from_l2p(l2p: torch.Tensor) -> torch.Tensor:
    """复刻 _lplb_placement_views 的 [R,E] 折叠（单值覆盖）。"""
    ep_size = int(l2p.max().item()) // SLOTS + 1
    gem = torch.full((ep_size, N), -1, dtype=torch.int64)
    for e in range(N):
        for v in l2p[e].tolist():
            if v >= 0:
                gem[v // SLOTS, e] = v % SLOTS
    return gem


class TestBuildLayerTablesTruth(unittest.TestCase):
    def setUp(self):
        self.l2p, self.log2phy = _hot_case()
        self.gem = _map_from_l2p(self.l2p)

    def test_intra_rank_duplicates_preserved(self):
        t = build_layer_tables(
            self.gem, self.log2phy, SLOTS, relief_max_dup=4, l2p_full=self.l2p
        )
        self.assertEqual(t.max_k, 9)
        self.assertEqual(t.n_replica_groups, 2)
        self.assertEqual(t.n_out_of_scope_relief, 2)  # 两个 K=9 > 4
        for e in (0, 1):
            lo, hi = int(t.replica_start[e]), int(t.replica_start[e + 1])
            self.assertEqual(hi - lo, 9)
            phys = t.replica_phy[lo:hi].tolist()
            truth = sorted(v for v in self.l2p[e].tolist() if v >= 0)
            self.assertEqual(phys, truth)  # 同 rank 双槽在 CSR 里
            for phy, rank in zip(phys, t.replica_rank[lo:hi].tolist()):
                self.assertEqual(phy // SLOTS, rank)  # 真 stride 解码

    def test_legacy_map_view_still_folds(self):
        # 不给 l2p 的旧口径（gj/遗留路径零回归）：K 折叠成 8——已知有损，
        # relief 臂禁止走这里（planner fail-fast 兜底，见下）
        t = build_layer_tables(self.gem, self.log2phy, SLOTS, relief_max_dup=4)
        self.assertEqual(t.max_k, 8)
        lo, hi = int(t.replica_start[0]), int(t.replica_start[1])
        self.assertEqual(hi - lo, 8)

    def test_no_duplicate_equivalence(self):
        l2p, log2phy = _hot_case()
        l2p[0, 1:] = -1  # 专家 0 退化为单副本
        # 专家 1 → K=5 且 rank 全不相同（0..4 各一）——无同 rank 双槽
        l2p[1, :5] = torch.tensor([17, 19, 53, 71, 89], dtype=torch.int64)
        l2p[1, 5:] = -1
        gem = _map_from_l2p(l2p)
        a = build_layer_tables(gem, log2phy, SLOTS)
        b = build_layer_tables(gem, log2phy, SLOTS, l2p_full=l2p)
        for field in ("replica_start", "replica_rank", "replica_phy"):
            self.assertTrue(
                torch.equal(getattr(a, field), getattr(b, field)),
                f"{field} should be identical without intra-rank duplicates",
            )
        self.assertEqual(a.max_k, b.max_k)

    def test_stride_required_with_l2p(self):
        with self.assertRaises(ValueError):
            build_layer_tables(self.gem, self.log2phy, l2p_full=self.l2p)

    def test_gj_fields_unchanged_by_l2p(self):
        a = build_layer_tables(self.gem, self.log2phy, SLOTS)
        b = build_layer_tables(self.gem, self.log2phy, SLOTS, l2p_full=self.l2p)
        for field in ("n_edges", "n_fixed", "n_out_of_scope", "f_mat", "phy_orig", "phy_copy"):
            if field == "f_mat":
                self.assertTrue(torch.equal(a.f_mat, b.f_mat))
            elif isinstance(getattr(a, field), torch.Tensor):
                self.assertTrue(torch.equal(getattr(a, field), getattr(b, field)))
            else:
                self.assertEqual(getattr(a, field), getattr(b, field))


class TestPlacementViewFold(unittest.TestCase):
    """_lplb_placement_views：map 折叠 + 真值旁路。"""

    def test_view_returns_truth_bypass(self):
        from vllm_ascend.distributed.eplb import eplb_state as es

        l2p, _ = _hot_case()
        fake_group = SimpleNamespace(world_size=G, rank_in_group=0)
        layer_state = SimpleNamespace(
            logical_to_physical_map=l2p, local_expert_count=SLOTS
        )
        with mock.patch.object(es, "get_ep_group", return_value=fake_group):
            gem, log2phy, l2p_out, slots = es._lplb_placement_views(layer_state)
        self.assertEqual(slots, SLOTS)
        self.assertTrue(torch.equal(l2p_out, l2p))
        # map 折叠是单值：专家 0 在 rank 0 只剩一个槽（后写覆盖）
        row0 = [v for v in gem[0].tolist() if v >= 0]
        self.assertEqual(len(row0), 17)  # 16 单副本 + 热点 0 的 1 个槽
        self.assertEqual(int(log2phy[0]), 0)


class TestPlannerReliefContract(unittest.TestCase):
    def setUp(self):
        self.l2p, self.log2phy = _hot_case()
        self.gem = _map_from_l2p(self.l2p)
        self.cfg = SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_use_fused_solve=False,
            lplb_refine_from=1,
            lplb_use_relief_solve=False,
            lplb_relief_passes=3,
        )

    def _planner(self):
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        with mock.patch.dict(os.environ, {"VLLM_ASCEND_LPLB_ROUTE_SOLVER": "relief"}):
            with mock.patch("torch.ops.load_library"):  # CPU 环境不加载 NPU DSO
                return LplbPlanner(self.cfg)

    def test_missing_truth_raises(self):
        planner = self._planner()
        with self.assertRaises(RuntimeError):
            planner.update_layer_tables(0, self.gem, self.log2phy.clone())

    def test_truth_flows_to_tables(self):
        planner = self._planner()
        planner.update_layer_tables(
            0, self.gem, self.log2phy.clone(),
            l2p_full=self.l2p, slots_per_rank=SLOTS,
        )
        t = planner.tables[0]
        self.assertEqual(t.max_k, 9)
        lo, hi = int(t.replica_start[0]), int(t.replica_start[1])
        self.assertEqual(
            t.replica_phy[lo:hi].tolist(),
            sorted(v for v in self.l2p[0].tolist() if v >= 0),
        )

    def test_prune_replicas_unit(self):
        planner = self._planner()
        planner._relief_max_dup = 4
        phys = [r * SLOTS + 16 for r in range(8)] + [17]  # 9 副本，rank0 双槽
        ranks = [r for r in range(8)] + [0]
        for layer_id in (0, 1, 7, 40):
            planner.pruned_replica_groups = 0
            p, r = planner._prune_replicas(phys, ranks, layer_id, 0)
            self.assertLessEqual(len(p), 4)
            self.assertEqual(len(set(r)), len(r))  # rank 去重
            self.assertEqual(planner.pruned_replica_groups, 1)
            for phy, rank in zip(p, r):
                self.assertEqual(phy // SLOTS, rank)
            self.assertIn(p[0], phys)  # 选出的都是真实副本
        # 确定性 + 跨层轮转（不同 layer 选不同起点）
        a = planner._prune_replicas(phys, ranks, 0, 0)
        b = planner._prune_replicas(phys, ranks, 0, 0)
        self.assertEqual(a, b)
        c = planner._prune_replicas(phys, ranks, 3, 0)
        self.assertNotEqual(a[0], c[0])

    def test_prune_replicas_load_aware(self):
        """负载感知选择（12-06 升级，sim_ksubset：k4_rot 53.1 vs k4_best 34.8）。"""
        planner = self._planner()
        planner._relief_max_dup = 4
        phys = [r * SLOTS + 16 for r in range(8)] + [17]  # 9 副本，rank0 双槽
        ranks = [r for r in range(8)] + [0]
        # rank 静态负载递减：贪心应选最轻的 rank 7..4，避开重 rank0
        base = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        planner.pruned_replica_groups = 0
        p, r = planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=base)
        self.assertEqual(r, [4, 5, 6, 7])  # 最轻 4 个 rank（升序返回）
        self.assertEqual(p, [4 * SLOTS + 16, 5 * SLOTS + 16,
                             6 * SLOTS + 16, 7 * SLOTS + 16])
        self.assertEqual(planner.pruned_replica_groups, 1)
        # tok/cap 计入已选 rank（原地改写 base）：50/4=12.5 →
        # r7=42.5 r6=52.5 r5=62.5 r4=72.5（r3=70 反超 r4）→ 下一组选 {3,5,6,7}
        _, r2 = planner._prune_replicas(phys, ranks, 0, 1, tok=100, rank_base=base)
        self.assertEqual(r2, [3, 5, 6, 7])
        # 无流量信号（tok=0）→ 轮转兜底，不按负载
        _, r3 = planner._prune_replicas(phys, ranks, 3, 0,
                                        tok=0, rank_base=[0.0] * 8)
        self.assertEqual(r3, [1, 3, 5, 7])  # (3+0)%8 起点、步长 2
        # 确定性（rank_base 会被原地改写，两份独立拷贝对比）
        b1 = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        b2 = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        self.assertEqual(
            planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=b1),
            planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=b2),
        )
        self.assertEqual(b1, b2)  # 两条路径对 base 的改写也一致

    @unittest.skipUnless(HAS_LPLB_NPU, "需要 lplb_npu 扩展（PYTHONPATH 指向 lplb-native）")
    def test_prune_feeds_builder(self):
        # 剪枝后的列表能被 build_relief_plan_multi 接受（表 K 行 ≤4）
        planner = self._planner()
        planner._relief_max_dup = 4
        phys = [r * SLOTS + 16 for r in range(8)]
        ranks = list(range(8))
        p, r = planner._prune_replicas(phys, ranks, 0, 0)
        plan, tbl, n_weights = build_relief_plan_multi(
            [list(r)] + [[e % G] for e in range(1, N)],
            [list(p)] + [[(e % G) * SLOTS + e // G] for e in range(1, N)],
            G, 4,
        )
        self.assertEqual(int(tbl[7, 0]), 4)  # K 行
        self.assertTrue(bool((tbl[:4, 0] >= 0).all()))

    @unittest.skipUnless(HAS_LPLB_NPU, "需要 lplb_npu 扩展（PYTHONPATH 指向 lplb-native）")
    def test_relief_group_lists_composition(self):
        """W1 首刷新崩溃回归（12-07）：真值表 → _relief_group_lists → 内核 builder。

        12-07 事故：_prune_replicas 契约是返回 (phys, ranks)，两个调用点都按
        (ranks, phys) 解包 → K>cap 组的物理 id（≥8，如 16/34/52…）灌进
        rank_lists → build_relief_plan_multi 在首个 hixl 刷新（K=9）抛
        'replica rank outside the EP group'；若选中 phy 恰好全 <8 则不炸但
        静默产错表。该接线原先藏在 _prepare_native_route 的 NPU 早退门后，
        CPU 不可触达——本用例钉死抽出的纯 host 侧组合契约。
        """
        planner = self._planner()
        planner.update_layer_tables(
            0, self.gem, self.log2phy.clone(),
            l2p_full=self.l2p, slots_per_rank=SLOTS,
        )
        t = planner.tables[0]
        self.assertEqual(t.max_k, 9)

        def check(hist):
            planner._last_hist.clear()
            if hist is not None:
                planner._last_hist[0] = hist
            rank_lists, phy_lists, entries, moves = planner._relief_group_lists(t, 0)
            self.assertEqual(len(rank_lists), N)
            for e, (ranks, phys) in enumerate(zip(rank_lists, phy_lists)):
                lo, hi = int(t.replica_start[e]), int(t.replica_start[e + 1])
                # 回归断言：交换解包时 K>4 组的 ranks 混入物理 id（≥G）
                self.assertTrue(all(0 <= r < G for r in ranks), (e, ranks))
                # 静默腐坏变体：phy 全 <G 时不炸，但 stride 解码必然错位
                for phy, rank in zip(phys, ranks):
                    self.assertEqual(phy // SLOTS, rank, (e, phys, ranks))
                self.assertEqual(len(ranks), len(phys))
                self.assertEqual(len(set(ranks)), len(ranks))  # rank 去重
                self.assertLessEqual(len(ranks), 4)
                self.assertGreaterEqual(len(ranks), 1)
                if hi - lo <= 4:  # 未超帽组原样透传 CSR
                    self.assertEqual(ranks, t.replica_rank[lo:hi].tolist())
                    self.assertEqual(phys, t.replica_phy[lo:hi].tolist())
                else:  # 超帽组：选出的 (rank, phy) 必须是原组真实成员
                    members = set(zip(
                        t.replica_rank[lo:hi].tolist(),
                        t.replica_phy[lo:hi].tolist()))
                    self.assertTrue(set(zip(ranks, phys)) <= members, (e, ranks, phys))
            plan, tbl, n_weights = build_relief_plan_multi(rank_lists, phy_lists, G, 4)
            self.assertEqual(
                tbl[7].tolist(), [len(r) for r in rank_lists],
            )  # 内核表 K 行与列表一致且 ≤ cap
            return entries, moves

        # hist=on（负载感知路径）：两个 K=9 组都走信号选择
        planner.pruned_load_aware = 0
        entries, moves = check(torch.arange(1, N + 1, dtype=torch.float32))
        self.assertEqual(planner.pruned_load_aware, 2)
        self.assertEqual(entries, (N - 2) + 2 * 4)  # 126 个 K=1 + 2 个剪到 4
        self.assertEqual(moves, 2 * (4 * 3 // 2))
        # hist=None（轮转兜底路径，如 boot 首建）：同样必须干净
        check(None)


if __name__ == "__main__":
    unittest.main()
