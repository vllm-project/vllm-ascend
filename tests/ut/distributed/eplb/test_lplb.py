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
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""LPLB P2 torch 原型单元测试（LPLB-P1-design.md §5 出口标准的可执行部分）。

- 表构建：含 LPLB 原理报告的贯穿算例（4 rank / 24 逻辑专家 / 40 物理槽位）
- LP 正确性：scipy.linprog(HiGHS) 对拍（§5-2）
- map：精确整数分流 + 确定性（AllGather 逐位一致的前置条件）
- redirect：端到端 + 门控回退
"""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linprog

from vllm_ascend.distributed.eplb.lplb import planner as planner_mod
from vllm_ascend.distributed.eplb.lplb import tables
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.presolve import presolve_layer
from vllm_ascend.distributed.eplb.lplb.tables import (
    FALLBACK_RATIO,
    LayerTables,
    build_layer_tables,
    orient_edges,
    reduce_to_mappable,
)


def _placement_to_global_map(rank_slots: list[list[int]], n_logical: int) -> torch.Tensor:
    """rank_slots[r] = 该 rank 各槽位的逻辑专家 id → global_expert_map [R, n_log]。"""
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _small_case():
    """4 rank / 8 逻辑专家 / 每 rank 3 槽：e0、e2 入域（2 实例），e4 出域（3 实例）。"""
    rank_slots = [
        [0, 1, 4],  # rank0
        [2, 3, 4],  # rank1
        [4, 5, 0],  # rank2
        [6, 7, 2],  # rank3
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    # rank0 视角静态绑定：2 实例取第 0 个（0 % 2），3 实例取第 0 个（0 % 3）
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _pdf_case():
    """LPLB 原理报告贯穿算例：4 rank / 24 逻辑专家 / 每 rank 10 槽（6 原件 + 4 副本）。

    r2o = [[3,2],[0,3],[1,0],[2,1]]，各 rank 选取热度前 4 原件（编号 6r..6r+3），
    rank t 槽位 6+j ← r2o[t][j%2] 的第 j 个被选专家（报告 §5 表）。
    """
    rank_slots = [
        [0, 1, 2, 3, 4, 5, 18, 13, 20, 15],  # rank0 ← D0 C1 D2 C3
        [6, 7, 8, 9, 10, 11, 0, 19, 2, 21],  # rank1 ← A0 D1 A2 D3
        [12, 13, 14, 15, 16, 17, 6, 1, 8, 3],  # rank2 ← B0 A1 B2 A3
        [18, 19, 20, 21, 22, 23, 12, 7, 14, 9],  # rank3 ← C0 B1 C2 B3
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=24)
    # rank0 视角静态绑定：2 实例取第 0 个
    log2phy = torch.zeros(24, dtype=torch.int32)
    for e in range(24):
        placed = [(r, int(global_map[r, e])) for r in range(4) if global_map[r, e] != -1]
        phys = sorted(r * 10 + s for r, s in placed)
        log2phy[e] = phys[0 % len(phys)]
    return global_map, log2phy


def _redundancy16_wrap_case(bound_parity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """8 rank / 64 逻辑专家 / 每卡 10 槽、冗余 16：物理槽 p 放逻辑专家 p % 64。

    rank 0-5 放原件，rank 6 放 e0-e5 的副本，rank 7 放 e6-e15 的副本
    （2026-11-25 dbg8 臂 C 的放置）。bound_parity = 静态绑定落在副本上的那类
    专家的奇偶（偶数 rank 视角为 1，奇数 rank 视角为 0），其余专家绑定原件。
    """
    ep_size, slots_per_rank, n_logical = 8, 10, 64
    rank_slots = [[(r * slots_per_rank + s) % n_logical for s in range(slots_per_rank)] for r in range(ep_size)]
    global_map = _placement_to_global_map(rank_slots, n_logical)
    log2phy = torch.zeros(n_logical, dtype=torch.int32)
    for e in range(n_logical):
        placed = [(r, int(global_map[r, e])) for r in range(ep_size) if global_map[r, e] != -1]
        phys = sorted(r * slots_per_rank + s for r, s in placed)
        log2phy[e] = phys[(e % 2 == bound_parity) % len(phys)]
    return global_map, log2phy


class TestBuildLayerTables(unittest.TestCase):
    def test_small_case_edges(self):
        global_map, log2phy = _small_case()
        t = build_layer_tables(global_map, log2phy)
        self.assertEqual(t.n_edges, 2)
        self.assertEqual(t.n_fixed, 5)  # e1 e3 e5 e6 e7
        self.assertEqual(t.n_out_of_scope, 1)  # e4
        self.assertEqual(t.edge_expert.tolist(), [0, 2])
        # e0: rank0 槽0（物理 0）为原件，rank2 槽2（物理 8）为副本
        self.assertEqual(int(t.phy_orig[0]), 0)
        self.assertEqual(int(t.phy_copy[0]), 8)
        # e2: rank1 槽0（物理 3）为原件，rank3 槽2（物理 11）为副本
        self.assertEqual(int(t.phy_orig[2]), 3)
        self.assertEqual(int(t.phy_copy[2]), 11)
        # f_mat：固定专家 1.0，出域专家 1/3 均分
        self.assertEqual(float(t.f_mat[0, 1]), 1.0)
        self.assertEqual(float(t.f_mat[2, 5]), 1.0)
        for r in range(3):
            self.assertAlmostEqual(float(t.f_mat[r, 4]), 1.0 / 3)
        self.assertEqual(float(t.f_mat[3, 4]), 0.0)  # e4 不在 rank3

    def test_small_case_lp_structure(self):
        global_map, log2phy = _small_case()
        t = build_layer_tables(global_map, log2phy)
        # NC = R + E = 6，NV = 2E + R + 2 = 10
        self.assertEqual(t.a_static.shape, (6, 10))
        # 边行 a_e + b_e = 1
        self.assertEqual(float(t.a_static[4, 0]), 1.0)
        self.assertEqual(float(t.a_static[4, 2]), 1.0)
        self.assertEqual(float(t.a_static[5, 1]), 1.0)
        self.assertEqual(float(t.a_static[5, 3]), 1.0)
        # slack 单位阵与 m 列
        self.assertEqual(float(t.a_static[0, 4]), 1.0)
        self.assertEqual(float(t.a_static[3, 7]), 1.0)
        self.assertEqual(float(t.a_static[0, 8]), -1.0)
        self.assertEqual(float(t.a_static[5, 8]), 0.0)  # 边行无 m
        # c：仅 m 与 x_M 非零
        self.assertEqual(float(t.c_vec[8]), 1.0)
        self.assertEqual(float(t.c_vec[9]), 1000.0)
        self.assertEqual(float(t.c_vec[:8].abs().sum()), 0.0)
        # 边行右端恒 1
        self.assertEqual(t.b_static[4:].tolist(), [1.0, 1.0])

    def test_pdf_case_all_hot_experts_in_scope(self):
        """贯穿算例：每 rank 4 个被选热门专家全部 2 实例入域，E=16。"""
        global_map, log2phy = _pdf_case()
        t = build_layer_tables(global_map, log2phy)
        self.assertEqual(t.n_edges, 16)
        self.assertEqual(t.n_fixed, 8)  # 未被选取的 8 个专家
        self.assertEqual(t.n_out_of_scope, 0)
        # rank1 槽6 = A0（e0）副本：e0 原件在 rank0 槽0（物理 0），副本物理 16
        self.assertEqual(int(t.phy_orig[0]), 0)
        self.assertEqual(int(t.phy_copy[0]), 16)
        # e19（D1）：原件 rank3 槽1（物理 31），副本 rank1 槽7（物理 17）
        # 约定全局物理 id 较小者为原件 → 17 < 31，原件在 rank1
        self.assertEqual(int(t.phy_orig[19]), 17)
        self.assertEqual(int(t.phy_copy[19]), 31)


class TestDroppedEdgePhysicalIds(unittest.TestCase):
    """回归（2026-11-25 dbg8 臂 C）：每卡槽数不能从丢边后的放置表数出来。

    该放置 16 条边不可定向（rank 0 占 10 条），reduce_to_mappable 丢 8 条。抹掉的
    若是 rank 0 上的原件，rank 0 行只剩 7 格；每卡槽数若从丢边后的表数出（7 而非
    10），rank ≥ 1 上实例的物理 id 全错，被分流的 token 落到别的专家上。
    """

    SLOTS_PER_RANK = 10
    N_DROPPED = 8
    KEPT_EDGES = [2, 3, 4, 5, 12, 13, 14, 15]  # 热度同权时的确定性抽取结果
    DIKIN_ITERS = 5
    BOUND_PARITIES = (0, 1)  # 奇数 rank 视角 / 偶数 rank 视角
    REDIRECT_TOKENS = 2048  # 每专家约 190 个 token，入域边的两个实例都会被分到

    @staticmethod
    def _true_instances(global_map: torch.Tensor, slots_per_rank: int) -> list[list[int]]:
        """逻辑专家 → 其全部实例的全局物理 id（rank × 每卡槽数 + 槽号）。"""
        ep_size, n_logical = global_map.shape
        return [
            sorted(r * slots_per_rank + int(global_map[r, e]) for r in range(ep_size) if global_map[r, e] != -1)
            for e in range(n_logical)
        ]

    @staticmethod
    def _planner_for(global_map: torch.Tensor, log2phy: torch.Tensor) -> LplbPlanner:
        cfg = SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=TestDroppedEdgePhysicalIds.DIKIN_ITERS,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
        )
        planner = LplbPlanner(cfg)
        layer = SimpleNamespace(
            global_expert_map=global_map,
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        planner.build_all_layers([layer])
        return planner

    def _assert_true_physical_ids(self, t: LayerTables, global_map: torch.Tensor) -> None:
        self.assertEqual(t.edge_expert.tolist(), self.KEPT_EDGES)
        true = self._true_instances(global_map, self.SLOTS_PER_RANK)
        for e in self.KEPT_EDGES:
            self.assertEqual(sorted([int(t.phy_orig[e]), int(t.phy_copy[e])]), true[e], f"e{e} 的物理 id")

    def test_dropping_erases_rank0_slots(self):
        """用例前提：丢边抹掉了 rank 0 的原件，否则本类测不到这个回归。"""
        for bound_parity in self.BOUND_PARITIES:
            with self.subTest(bound_parity=bound_parity):
                global_map, log2phy = _redundancy16_wrap_case(bound_parity)
                reduced, n_dropped, _ = reduce_to_mappable(global_map, log2phy)
                self.assertEqual(n_dropped, self.N_DROPPED)
                self.assertLess(int((reduced[0] != -1).sum()), self.SLOTS_PER_RANK)

    def test_planner_tables_keep_true_physical_ids(self):
        """主进程重建（init 时的全量路径）。"""
        for bound_parity in self.BOUND_PARITIES:
            with self.subTest(bound_parity=bound_parity):
                global_map, log2phy = _redundancy16_wrap_case(bound_parity)
                planner = self._planner_for(global_map, log2phy)
                self._assert_true_physical_ids(planner.tables[0], global_map)

    def test_presolve_tables_keep_true_physical_ids(self):
        """worker 子进程预解（presolve_layer）。"""
        for bound_parity in self.BOUND_PARITIES:
            with self.subTest(bound_parity=bound_parity):
                global_map, log2phy = _redundancy16_wrap_case(bound_parity)
                presolved = presolve_layer(global_map, log2phy, torch.ones(global_map.shape[1]), self.DIKIN_ITERS)
                self.assertIsNotNone(presolved)
                self.assertEqual(presolved["n_dropped"], self.N_DROPPED)
                self._assert_true_physical_ids(presolved["tables"], global_map)

    def test_redirect_lands_on_own_instances(self):
        """端到端：分流的每个物理 id 都是对应逻辑专家自己的实例。

        覆盖带热度重建的两条路径：主进程全量重建、注入 worker 预解成品。
        """
        for bound_parity in self.BOUND_PARITIES:
            global_map, log2phy = _redundancy16_wrap_case(bound_parity)
            n_logical = global_map.shape[1]
            heat = torch.ones(n_logical)
            presolved = presolve_layer(global_map, log2phy, heat, self.DIKIN_ITERS)
            true = self._true_instances(global_map, self.SLOTS_PER_RANK)
            for path in ("main", "presolved"):
                with self.subTest(bound_parity=bound_parity, path=path):
                    planner = self._planner_for(global_map, log2phy)
                    planner.update_layer_tables(
                        0,
                        global_map,
                        log2phy.clone(),
                        heat=heat,
                        presolved=presolved if path == "presolved" else None,
                    )
                    torch.manual_seed(20261125)
                    topk_ids = torch.randint(0, n_logical, (self.REDIRECT_TOKENS, 6))
                    out = planner.redirect(0, topk_ids, False, None)
                    self.assertIsNotNone(out)
                    for logical, physical in zip(topk_ids.reshape(-1).tolist(), out.reshape(-1).tolist()):
                        self.assertIn(physical, true[logical], f"e{logical} 落到物理 {physical}")
                    hit = set(out.reshape(-1).tolist())
                    for e in self.KEPT_EDGES:
                        self.assertTrue(set(true[e]) <= hit, f"e{e} 的两个实例都应有 token")


class TestSolve(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261117)  # 固定随机批，消除顺序依赖
        self.cfg = SimpleNamespace(lplb_min_tokens=0, lplb_dikin_iters=5)
        self.planner = LplbPlanner(self.cfg)
        self.planner.device = torch.device("cpu")
        self.planner.solve_count = torch.zeros((), dtype=torch.int64)
        self.planner.avail_fail_count = torch.zeros((), dtype=torch.int64)

    @staticmethod
    def _random_placement(ep_size=8, n_logical=32, n_redundant=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        slots_per_rank = (n_logical + n_redundant) // ep_size
        rank_slots = [[] for _ in range(ep_size)]
        for e in range(n_logical):  # 原件线性铺开
            rank_slots[e % ep_size].append(e)
        for i in range(n_redundant):  # 副本错位放置 → 前 8 个专家 2 实例（避开原件所在 rank）
            r = (i % ep_size + 1 + i // ep_size) % ep_size
            assert r != i % ep_size and len(rank_slots[r]) < slots_per_rank
            rank_slots[r].append(i)
        global_map = _placement_to_global_map(rank_slots, n_logical)
        log2phy = torch.arange(n_logical, dtype=torch.int32)  # 测试不关心静态值
        return global_map, log2phy

    def _m_achieved(self, t: LayerTables, w: torch.Tensor, ratio_edges: torch.Tensor) -> float:
        """用返回的 ratio 计算各 rank 实际负载的峰值（含固定负载）。"""
        load = t.f_mat @ w
        a_e = ratio_edges
        b_e = 1.0 - a_e
        w_e = w[t.edge_expert]
        load.index_add_(0, t.w_rows[: t.n_edges], w_e * a_e)
        load.index_add_(0, t.w_rows[t.n_edges :], w_e * b_e)
        return float(load.max())

    def test_vs_scipy_production_config(self):
        """生产配置（5 次 Dikin 迭代）vs HiGHS（§5-2）。

        实测性质（乘性更新形式）：第 5 次迭代处达到收敛（d_max<0.1 门控通过），
        继续迭代因 x_M→0 使 Gram 矩阵病态而退化——因此固定 5 次迭代 +
        avail 兜底是正确用法，本对拍也在该配置下进行。
        相对误差典型 ≤1e-3，偏斜输入下最差 ~3e-3，阈值取 1e-2。
        """
        global_map, log2phy = self._random_placement()
        t = build_layer_tables(global_map, log2phy)
        self.assertEqual(t.n_edges, 8)
        self.planner.dikin_iters = 5
        for seed in range(8):
            g = torch.Generator().manual_seed(seed * 7 + 1)
            w = (torch.rand(t.n_logical, generator=g) ** 4 * 1000).float()
            w_norm = w / w.max().clamp(min=1.0)
            a, b, c = LplbPlanner._build_lp(t, w_norm)
            res = linprog(
                c.numpy(),
                A_eq=a.numpy(),
                b_eq=b.numpy(),
                bounds=[(0, None)] * t.nv,
                method="highs",
            )
            self.assertEqual(res.status, 0)
            self.assertAlmostEqual(float(res.x[-1]), 0.0, places=3)  # x_M*→0
            before = int(self.planner.avail_fail_count)
            ratio = self.planner._solve(t, w)
            self.assertEqual(int(self.planner.avail_fail_count), before, f"seed{seed} avail 不应失败")
            m_star = float(res.fun)
            m_ours = self._m_achieved(t, w_norm, ratio)
            self.assertLess(
                abs(m_ours - m_star) / max(abs(m_star), 1e-6),
                1e-2,
                f"seed{seed}: m_ours={m_ours}, m_star={m_star}",
            )

    def test_nan_input_fallback(self):
        """病态输入：NaN 传播 → avail 失败 → 全边兜底 0.5（§4.6）。"""
        global_map, log2phy = _small_case()
        t = build_layer_tables(global_map, log2phy)
        w = torch.tensor([1.0, 1.0, float("nan"), 0.0, 1.0, 1.0, 1.0, 1.0])
        ratio = self.planner._solve(t, w)
        self.assertEqual(ratio.tolist(), [FALLBACK_RATIO] * t.n_edges)
        self.assertEqual(int(self.planner.avail_fail_count), 1)


class TestMap(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261117)  # 固定随机批，消除顺序依赖
        global_map, log2phy = _small_case()
        self.t = build_layer_tables(global_map, log2phy)
        self.cfg = SimpleNamespace(lplb_min_tokens=0, lplb_dikin_iters=5)
        self.planner = LplbPlanner(self.cfg)

    def test_exact_split_and_determinism(self):
        t = self.t
        # e0 100 个 token（入域），e3 10 个（固定），e4 50 个（出域）
        flat = torch.cat(
            [
                torch.zeros(100, dtype=torch.int64),
                torch.full((10,), 3, dtype=torch.int64),
                torch.full((50,), 4, dtype=torch.int64),
            ]
        )
        counts = torch.bincount(flat, minlength=t.n_logical)
        ratio = torch.zeros(t.n_logical)
        ratio[0] = 0.7  # e0：70 个去原件，30 个去副本
        out1 = self.planner._map(t, ratio, counts, flat)
        out2 = self.planner._map(t, ratio, counts, flat)
        self.assertTrue(torch.equal(out1, out2), "map 必须逐位确定（AllGather 一致性前提）")
        # 精确整数分流：round(0.7×100)=70
        self.assertEqual(int((out1 == 0).sum()), 70)  # 物理 0 = e0 原件
        self.assertEqual(int((out1 == 8).sum()), 30)  # 物理 8 = e0 副本
        # 非入域专家 → 静态绑定
        self.assertTrue(bool((out1[100:110] == 4).all()))  # e3 → log2phy 4
        self.assertTrue(bool((out1[110:] == 2).all()))  # e4 → log2phy 2

    def test_ratio_zero_all_to_copy(self):
        t = self.t
        flat = torch.zeros(37, dtype=torch.int64)
        counts = torch.bincount(flat, minlength=t.n_logical)
        ratio = torch.zeros(t.n_logical)  # e0 全去副本
        out = self.planner._map(t, ratio, counts, flat)
        self.assertTrue(bool((out == 8).all()))


class TestRedirect(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261117)  # 固定随机批，消除顺序依赖
        global_map, log2phy = _small_case()
        self.cfg = SimpleNamespace(lplb_min_tokens=0, lplb_dikin_iters=5)
        self.planner = LplbPlanner(self.cfg)
        layer = SimpleNamespace(
            global_expert_map=global_map,
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        self.planner.build_all_layers([layer])

    def test_redirect_hot_expert_split(self):
        """e0 极热：token 应在原件（物理 0）与副本（物理 8）间分流，总数守恒。"""
        topk_ids = torch.cat(
            [
                torch.zeros(200, dtype=torch.int64),
                torch.randint(1, 8, (200,), dtype=torch.int64),
            ]
        ).reshape(200, 2)
        out = self.planner.redirect(0, topk_ids, need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, topk_ids.shape)
        flat_out = out.reshape(-1)
        n_orig = int((flat_out == 0).sum())
        n_copy = int((flat_out == 8).sum())
        self.assertEqual(n_orig + n_copy, 200, "e0 的 token 必须在两个实例间守恒")
        # rank0 还有 e1、e4 固定/出域负载，e0 不应全留原件
        self.assertGreater(n_copy, 0)
        # 非入域专家不出现其静态绑定之外的物理 id
        self.assertEqual(int((flat_out == 16).sum()), 0)

    def test_redirect_inactive_layer_returns_none(self):
        self.assertIsNone(self.planner.redirect(99, torch.zeros(4, 2, dtype=torch.int64), False, None))

    def test_gating(self):
        from vllm_ascend.ascend_forward_context import MoECommType

        old_planner = planner_mod._PLANNER
        old_ctx = planner_mod._EXTRA_CTX
        # _EXTRA_CTX 是 forward context 代理，直接换为命名空间对象
        planner_mod._PLANNER = self.planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)
        try:
            layer = SimpleNamespace(
                eplb_layer_index=0,
                moe_config=SimpleNamespace(ep_group=None),
            )
            topk_ids = torch.zeros(64, 2, dtype=torch.int64)
            # 级 2：profile run
            self.assertIsNone(planner_mod.lplb_redirect(layer, topk_ids, True))
            # 级 4：token 阈值
            self.planner.min_tokens = 10_000
            self.assertIsNone(planner_mod.lplb_redirect(layer, topk_ids, False))
            self.planner.min_tokens = 0
            # 正常通过（AllGather 无需 ep_group）
            self.assertIsNotNone(planner_mod.lplb_redirect(layer, topk_ids, False))
            # 门控拒绝原因计数
            self.assertEqual(self.planner.gate_reject.get("profile_run"), 1)
            self.assertEqual(self.planner.gate_reject.get("min_tokens"), 1)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_ctx

    def test_debug_timing_and_metrics(self):
        """lplb_debug 开启：逐次计时、avail 详情、聚合指标可用。"""
        self.planner.debug = True
        topk_ids = torch.cat(
            [
                torch.zeros(200, dtype=torch.int64),
                torch.randint(1, 8, (200,), dtype=torch.int64),
            ]
        ).reshape(200, 2)
        out = self.planner.redirect(0, topk_ids, need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        self.assertEqual(self.planner._time_n, 1)
        self.assertGreater(self.planner._time_sum["total"], 0.0)
        # avail 详情：典型输入应收敛
        self.assertTrue(self.planner._last_debug["avail"])
        self.assertLess(self.planner._last_debug["residual"], 0.05)
        m = self.planner.metrics()
        self.assertEqual(m["timed_calls"], 1)
        self.assertGreater(m["avg_total_ms"], 0.0)
        self.assertIn("gate_reject", m)


class TestStaticMode(unittest.TestCase):
    """静态表模式（LPLB_ASCEND_MODE_FILE=static）。

    重建放置时用周期热度预解 ratio_static；redirect 跳过逐步 solve，
    与"同分布批"的逐步求解输出逐位一致。
    （2026-11-21：自适应触发门控已整体移除，相关用例随之删除。）"""

    def setUp(self):
        torch.manual_seed(20261117)  # 固定随机批，消除顺序依赖
        global_map, log2phy = _small_case()
        self.planner = LplbPlanner(
            SimpleNamespace(
                lplb_min_tokens=0,
                lplb_dikin_iters=5,
                lplb_debug=False,
                lplb_use_npu_solve=False,
                lplb_use_npu_count_map=False,
                lplb_refine_from=1,
            )
        )
        layer = SimpleNamespace(
            global_expert_map=global_map,
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        self.planner.build_all_layers([layer])
        # 周期热度：e0/e2 为入域热专家（与放置的边一致）；带热度重建以预解静态表
        self.heat = torch.ones(8)
        self.heat[0] = 50.0
        self.heat[2] = 30.0
        self.planner.update_layer_tables(0, global_map, log2phy.clone(), heat=self.heat)

    def _batch_proportional_to_heat(self) -> torch.Tensor:
        flat = torch.repeat_interleave(torch.arange(8), self.heat.long())
        return flat[torch.randperm(flat.numel())].reshape(-1, 1).expand(-1, 2).contiguous()

    def test_static_ratio_precomputed_and_used(self):
        self.assertIsNotNone(self.tables_ratio_static())
        topk = self._batch_proportional_to_heat()
        out_live = self.planner.redirect(0, topk, False, None)
        self.assertIsNotNone(out_live)
        solves_live = int(self.planner.solve_count.item())
        # 切静态模式：同批输出一致且不再逐步求解
        self.planner.mode_file = "/tmp/_lplb_mode_ut"
        self.planner._mode_cache = (0.0, "static")
        out_static = self.planner.redirect(0, topk, False, None)
        self.assertTrue(torch.equal(out_live, out_static))
        self.assertEqual(int(self.planner.solve_count.item()), solves_live)

    def tables_ratio_static(self):
        return self.planner.tables[0].ratio_static


if __name__ == "__main__":
    unittest.main()


def _oriented_degrees(pairs: list[tuple[int, int]], flips: list[int]) -> tuple[list[int], list[int]]:
    """定向后 8 个 rank 的 (出度, 入度)：flip=1 表示第 k 条边交换朝向。"""
    out_degree, in_degree = [0] * 8, [0] * 8
    for (a, b), flip in zip(pairs, flips):
        origin, copy = (b, a) if flip else (a, b)
        out_degree[origin] += 1
        in_degree[copy] += 1
    return out_degree, in_degree


def test_orient_edges_exact_above_exhaustive_limit() -> None:
    """冗余 16 / EP8 的 16 条边超出穷举上限：仍须给出每 rank 出入度 ≤ 2 的定向，且结果确定。"""
    pairs = [(min(r, (r + 1 + j) % 8), max(r, (r + 1 + j) % 8)) for r in range(8) for j in range(2)]
    flips = orient_edges(pairs, 8)
    assert flips is not None and len(flips) == len(pairs)
    out_degree, in_degree = _oriented_degrees(pairs, flips)
    assert max(out_degree) <= 2 and max(in_degree) <= 2
    assert orient_edges(pairs, 8) == flips


def test_orient_edges_rejects_overloaded_rank_above_limit() -> None:
    """rank 0 挂 5 条边（超过两侧额度之和 4），边数 16 > 穷举上限 → 判不可行。"""
    pairs = [(0, k) for k in range(1, 6)] + [
        (1, 2),
        (3, 4),
        (5, 6),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
        (5, 7),
        (6, 7),
        (2, 6),
        (1, 7),
    ]
    assert len(pairs) == 16
    assert orient_edges(pairs, 8) is None


def test_orient_edges_search_agrees_with_exhaustive(monkeypatch) -> None:
    """把穷举上限压到 4，让同一批随机边集改走带记忆搜索：可行性判定与穷举一致，解可行。"""
    rng = np.random.default_rng(0)
    instances = []
    for _ in range(60):
        n = int(rng.integers(5, 13))
        pairs = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in rng.integers(0, 8, size=(n, 2)) if a != b]
        instances.append(pairs)
    exhaustive = [orient_edges(pairs, 8) is not None for pairs in instances]
    assert any(exhaustible is False for exhaustible in exhaustive), "样本里应含有不可行实例"
    monkeypatch.setattr(tables, "_EXHAUSTIVE_MAX_EDGES", 4)
    for pairs, feasible in zip(instances, exhaustive):
        flips = orient_edges(pairs, 8)
        assert (flips is not None) == feasible
        if flips is not None:
            out_degree, in_degree = _oriented_degrees(pairs, flips)
            assert max(out_degree) <= 2 and max(in_degree) <= 2
