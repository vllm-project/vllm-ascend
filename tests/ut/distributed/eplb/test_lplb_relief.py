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
"""LPLB Relief 求解器单元测试（arXiv 2611.11402 整数逐边移半，relief.py）。

- 轮次表：轮内 rank 不相交（每轮向量化更新与逐边 Gauss–Seidel 位级等价的
  充要条件）、全覆盖、确定性、退化用例
- 求解器：空边集 / 零 token / 重复求解确定性；attainment vs scipy HiGHS
  精确最优；pass 数单调收敛（论文消融一致）
- planner 胶水：轮次缓存随放置重建、_solve_relief 契约、redirect 端到端
  落点守恒（relief 开/关两臂）
- 配置：lplb_relief_passes 校验
"""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from scipy.optimize import linprog

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.relief import (
    build_relief_rounds,
    relief_solve,
)
from vllm_ascend.distributed.eplb.lplb.tables import FALLBACK_RATIO, build_layer_tables

G_SMALL, N_SMALL, SLOTS_SMALL, N_REPLICA_SMALL = 4, 24, 7, 4
G_RING, N_RING, SLOTS_RING, N_REPLICA_RING = 8, 128, 18, 16

DRAWS = 16384  # 每次计数的总 token 数（16k prefill 步量级）
PASS_DEFAULT = 3
PASS_CONVERGE = 9
ATTAIN_FLOOR_DEFAULT = 0.99  # 均匀/坡度场景 I=3（11-30 回放同口径）
ATTAIN_FLOOR_SKEW = 0.985  # 热集压边的场景对拓扑敏感，I=3 放宽
ATTAIN_FLOOR_CONVERGE = 0.995  # I=9 收敛档


def _ring_case(g_size, n_logical, slots_per_rank, n_replica):
    """确定性环放置：原件 e→(rank e%G, slot e//G)；前 n_replica 个专家复制到
    下一 rank 的高位冗余槽（每 rank n_replica//G 个副本槽）。返回
    (global_map, log2phy)。"""
    global_map = torch.full((g_size, n_logical), -1, dtype=torch.int64)
    for e in range(n_logical):
        global_map[e % g_size, e] = e // g_size
    per_rank = n_replica // g_size
    for e in range(n_replica):
        global_map[(e % g_size + 1) % g_size, e] = (
            slots_per_rank - per_rank + (e // g_size) % per_rank
        )
    log2phy = torch.tensor(
        [(e % g_size) * slots_per_rank + e // g_size for e in range(n_logical)],
        dtype=torch.int32,
    )
    return global_map, log2phy


def _scenario_counts(n_logical, draws, name, n_replica, seed):
    """uniform / ramp（max/mean≈1.65）/ hot16_50（热集=入域边专家占 50%）。"""
    rng = np.random.default_rng(seed)
    if name == "uniform":
        return rng.multinomial(draws, np.full(n_logical, 1.0 / n_logical)).astype(np.int64)
    if name == "ramp":
        w = np.sort(np.linspace(2.357, 1.0, n_logical))[::-1]
        return rng.multinomial(draws, w / w.sum()).astype(np.int64)
    hot = np.full(n_logical, 0.5 / (n_logical - n_replica))
    hot[:n_replica] = 0.5 / n_replica
    return rng.multinomial(draws, hot / hot.sum()).astype(np.int64)


def _tables_of(global_map, log2phy):
    slots_per_rank = int((global_map[0] != -1).sum().item())
    return build_layer_tables(global_map, log2phy, slots_per_rank)


def _maxload(ratio, counts, tables):
    """ratio_to_orig → 最大 rank 负载（原件 ratio·tok + 副本 (1−ratio)·tok + 固定）。"""
    n_edges = tables.n_edges
    edge_tok = counts[tables.edge_expert.numpy()].astype(np.float64)
    loads = (tables.f_mat.numpy().astype(np.float64) @ counts.astype(np.float64))
    np_ratio = np.asarray(ratio, dtype=np.float64)
    for k in range(n_edges):
        o, c = int(tables.w_rows[k]), int(tables.w_rows[n_edges + k])
        loads[o] += np_ratio[k] * edge_tok[k]
        loads[c] += (1.0 - np_ratio[k]) * edge_tok[k]
    return float(loads.max())


def _lp_opt_maxload(counts, tables):
    """min-max LP 精确最优（HiGHS）的最大 rank 负载；attainment 参照。

    约束（α=to-orig 份额）：Σ_{r_o} t·α − Σ_{r_p} t·α − T ≤ −(base[r] + Σ_{r_p} t)。
    """
    n_edges, ep_size = tables.n_edges, tables.ep_size
    tok = counts[tables.edge_expert.numpy()].astype(np.float64)
    base = tables.f_mat.numpy().astype(np.float64) @ counts.astype(np.float64)
    a_mat, b_vec = [], []
    for r in range(ep_size):
        row = np.zeros(n_edges + 1)
        row[-1] = -1.0
        replica_tok = 0.0
        for k in range(n_edges):
            if int(tables.w_rows[k]) == r:
                row[k] = tok[k]
            elif int(tables.w_rows[n_edges + k]) == r:
                row[k] = -tok[k]
                replica_tok += tok[k]
        a_mat.append(row)
        b_vec.append(-(base[r] + replica_tok))
    c_vec = np.zeros(n_edges + 1)
    c_vec[-1] = 1.0
    res = linprog(
        c_vec, A_ub=np.array(a_mat), b_ub=np.array(b_vec),
        bounds=[(0.0, 1.0)] * n_edges + [(0.0, None)], method="highs",
    )
    assert res.success, res.message
    return _maxload(res.x[:n_edges], counts, tables)


class TestReliefRounds(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        origins, copies = [], []
        for _ in range(30):
            a, b = rng.integers(0, G_RING, 2)
            if a != b:
                origins.append(int(a))
                copies.append(int(b))
        self.origins = torch.tensor(origins)
        self.copies = torch.tensor(copies)
        self.rounds = build_relief_rounds(self.origins, self.copies)

    def test_rounds_cover_all_edges(self):
        covered = sorted(k for rd in self.rounds for k in rd.tolist())
        self.assertEqual(covered, list(range(len(self.origins))))

    def test_round_edges_are_rank_disjoint(self):
        for rd in self.rounds:
            ranks = {int(self.origins[k]) for k in rd.tolist()} | {
                int(self.copies[k]) for k in rd.tolist()
            }
            self.assertEqual(len(ranks), 2 * len(rd), "同轮边共享 rank 会破坏向量化等价性")

    def test_rounds_deterministic(self):
        again = build_relief_rounds(self.origins, self.copies)
        self.assertEqual([rd.tolist() for rd in self.rounds], [rd.tolist() for rd in again])

    def test_same_rank_pair_gets_own_round_each(self):
        rounds = build_relief_rounds(
            torch.zeros(5, dtype=torch.int64), torch.ones(5, dtype=torch.int64)
        )
        self.assertEqual(len(rounds), 5)
        self.assertTrue(all(len(rd) == 1 for rd in rounds))

    def test_empty_edges_give_empty_rounds(self):
        empty = torch.zeros(0, dtype=torch.int64)
        self.assertEqual(build_relief_rounds(empty, empty), [])


class TestReliefSolve(unittest.TestCase):
    def setUp(self):
        self.global_map, self.log2phy = _ring_case(
            G_RING, N_RING, SLOTS_RING, N_REPLICA_RING
        )
        self.tables = _tables_of(self.global_map, self.log2phy)
        self.n_edges = self.tables.n_edges
        self.origins = self.tables.w_rows[: self.n_edges]
        self.copies = self.tables.w_rows[self.n_edges :]
        self.rounds = build_relief_rounds(self.origins, self.copies)

    def _solve(self, counts, n_passes=PASS_DEFAULT):
        counts_t = torch.tensor(counts)
        tok = counts_t[self.tables.edge_expert].to(torch.int64)
        fixed = torch.round(
            self.tables.f_mat.to(torch.float64) @ counts_t.to(torch.float64)
        ).to(torch.int64)
        return relief_solve(
            tok, fixed, self.origins, self.copies, self.rounds, n_passes
        )

    def test_contract_and_range(self):
        counts = _scenario_counts(N_RING, DRAWS, "ramp", N_REPLICA_RING, seed=11)
        ratio, avail = self._solve(counts)
        self.assertTrue(bool(avail), "整数算术无收敛失败面，avail 恒真")
        self.assertEqual(ratio.shape, (self.n_edges,))
        self.assertTrue(bool((ratio >= 0.0).all() and (ratio <= 1.0).all()))

    def test_deterministic_repeats(self):
        counts = _scenario_counts(N_RING, DRAWS, "uniform", N_REPLICA_RING, seed=5)
        ratio_a, _ = self._solve(counts)
        ratio_b, _ = self._solve(counts)
        self.assertTrue(torch.equal(ratio_a, ratio_b), "同输入必须逐位一致（AllGather 前置）")

    def test_zero_token_edge_falls_back(self):
        counts = _scenario_counts(N_RING, DRAWS, "ramp", N_REPLICA_RING, seed=3)
        counts[int(self.tables.edge_expert[2])] = 0
        ratio, _ = self._solve(counts)
        self.assertAlmostEqual(float(ratio[2]), FALLBACK_RATIO, places=6)

    def test_empty_edge_set(self):
        ratio, avail = relief_solve(
            torch.zeros(0, dtype=torch.int64),
            torch.zeros(G_RING, dtype=torch.int64),
            torch.zeros(0, dtype=torch.int64),
            torch.zeros(0, dtype=torch.int64),
            [],
            1,
        )
        self.assertEqual(ratio.shape, (0,))
        self.assertTrue(bool(avail))


class TestReliefVsLp(unittest.TestCase):
    """attainment = T_LP 最优 / T_relief；与 11-30 离线回放（relief_replay）同口径。"""

    def _attainment(self, scen, n_passes, seed=11):
        global_map, log2phy = _ring_case(G_RING, N_RING, SLOTS_RING, N_REPLICA_RING)
        tables = _tables_of(global_map, log2phy)
        counts = _scenario_counts(N_RING, DRAWS, scen, N_REPLICA_RING, seed=seed)
        counts_t = torch.tensor(counts)
        tok = counts_t[tables.edge_expert].to(torch.int64)
        fixed = torch.round(
            tables.f_mat.to(torch.float64) @ counts_t.to(torch.float64)
        ).to(torch.int64)
        rounds = build_relief_rounds(
            tables.w_rows[: tables.n_edges], tables.w_rows[tables.n_edges :]
        )
        ratio, _ = relief_solve(
            tok, fixed, tables.w_rows[: tables.n_edges], tables.w_rows[tables.n_edges :],
            rounds, n_passes,
        )
        t_relief = _maxload(ratio.numpy(), counts, tables)
        t_lp = _lp_opt_maxload(counts, tables)
        return t_lp / t_relief

    def test_attainment_default_passes(self):
        for scen, floor in (
            ("uniform", ATTAIN_FLOOR_DEFAULT),
            ("ramp", ATTAIN_FLOOR_DEFAULT),
            ("hot16_50", ATTAIN_FLOOR_SKEW),
        ):
            with self.subTest(scenario=scen):
                self.assertGreaterEqual(self._attainment(scen, PASS_DEFAULT), floor)

    def test_more_passes_monotonically_improve(self):
        attainments = [
            self._attainment("hot16_50", n_passes) for n_passes in (PASS_DEFAULT, 6, PASS_CONVERGE)
        ]
        for lo, hi in zip(attainments, attainments[1:]):
            self.assertGreaterEqual(hi, lo - 1e-9, "pass 数增加不应劣化（论文消融）")
        self.assertGreaterEqual(attainments[-1], ATTAIN_FLOOR_CONVERGE)

    def test_relief_beats_no_split_under_skew(self):
        global_map, log2phy = _ring_case(G_RING, N_RING, SLOTS_RING, N_REPLICA_RING)
        tables = _tables_of(global_map, log2phy)
        counts = _scenario_counts(N_RING, DRAWS, "ramp", N_REPLICA_RING, seed=11)
        counts_t = torch.tensor(counts)
        tok = counts_t[tables.edge_expert].to(torch.int64)
        fixed = torch.round(
            tables.f_mat.to(torch.float64) @ counts_t.to(torch.float64)
        ).to(torch.int64)
        rounds = build_relief_rounds(
            tables.w_rows[: tables.n_edges], tables.w_rows[tables.n_edges :]
        )
        ratio, _ = relief_solve(
            tok, fixed, tables.w_rows[: tables.n_edges], tables.w_rows[tables.n_edges :],
            rounds, PASS_DEFAULT,
        )
        t_relief = _maxload(ratio.numpy(), counts, tables)
        t_no_split = _maxload(np.ones(tables.n_edges), counts, tables)
        self.assertLess(t_relief, t_no_split, "skew 下劈分必须优于全留原件")


class TestPlannerRelief(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261130)
        global_map, log2phy = _ring_case(G_RING, N_RING, SLOTS_RING, N_REPLICA_RING)
        self.cfg = SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_use_fused_solve=False,
            lplb_refine_from=1,
            lplb_use_relief_solve=True,
            lplb_relief_passes=PASS_DEFAULT,
        )
        self.planner = LplbPlanner(self.cfg)
        layer = SimpleNamespace(
            global_expert_map=global_map,
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        self.planner.build_all_layers([layer])
        self.global_map, self.log2phy = global_map, log2phy
        self.n_logical = global_map.shape[1]
        self.tables = self.planner.tables[0]

    def _true_instances(self):
        return [
            sorted(
                int(r * SLOTS_RING + self.global_map[r, e])
                for r in range(G_RING)
                if self.global_map[r, e] != -1
            )
            for e in range(self.n_logical)
        ]

    def test_rounds_cache_built_on_placement_rebuild(self):
        rounds = self.planner.relief_rounds[0]
        covered = sorted(k for rd in rounds for k in rd.tolist())
        self.assertEqual(covered, list(range(self.tables.n_edges)))
        # 放置刷新（分钟级）必须重建缓存而非残留旧轮次
        self.planner.update_layer_tables(0, self.global_map, self.log2phy.clone())
        self.assertIn(0, self.planner.relief_rounds)

    def test_solve_relief_contract(self):
        counts = torch.tensor(
            _scenario_counts(N_RING, DRAWS, "ramp", N_REPLICA_RING, seed=11)
        )
        solves_before = int(self.planner.solve_count.item())
        ratio = self.planner._solve_relief(0, self.tables, counts.to(torch.int32))
        self.assertEqual(ratio.shape, (self.tables.n_edges,))
        self.assertTrue(bool((ratio >= 0.0).all() and (ratio <= 1.0).all()))
        self.assertEqual(int(self.planner.solve_count.item()), solves_before + 1)

    def test_redirect_relief_lands_on_own_instances(self):
        """端到端（relief 臂）：每个物理 id 都是对应逻辑专家自己的实例；
        热点边专家的 token 在两个实例间守恒且双侧都有落点（整数移半对大 gap
        必然劈分）。"""
        hot_expert = int(self.tables.edge_expert[0])
        others = torch.randint(0, self.n_logical - 1, (256, 6))
        others[others >= hot_expert] += 1  # 随机段避开热点专家，热点计数恰 128*6
        topk_ids = torch.cat(
            [
                torch.full((128, 6), hot_expert, dtype=torch.int64),
                others,
            ]
        )
        out = self.planner.redirect(0, topk_ids, need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        true = self._true_instances()
        for logical, physical in zip(
            topk_ids.reshape(-1).tolist(), out.reshape(-1).tolist()
        ):
            self.assertIn(physical, true[logical], f"e{logical} 落到物理 {physical}")
        flat_hot = out.reshape(-1)[topk_ids.reshape(-1) == hot_expert]
        hot_true = true[hot_expert]
        self.assertEqual(len(flat_hot), 128 * 6)
        for physical in flat_hot.tolist():
            self.assertIn(physical, hot_true)
        self.assertTrue(all(p in flat_hot.tolist() for p in hot_true), "热点专家两个实例都应承压")

    def test_dispatch_off_keeps_lp_arm(self):
        """默认关：不配 relief 旗标的 planner 不建轮次缓存、redirect 仍可用。"""
        cfg = SimpleNamespace(lplb_min_tokens=0, lplb_dikin_iters=5)
        planner = LplbPlanner(cfg)
        layer = SimpleNamespace(
            global_expert_map=self.global_map,
            log2phy=self.log2phy.clone(),
            get_log2phy_map=lambda: self.log2phy.clone(),
        )
        planner.build_all_layers([layer])
        self.assertFalse(planner.relief_rounds)
        topk_ids = torch.randint(0, self.n_logical, (64, 6))
        out = planner.redirect(0, topk_ids, need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        true = self._true_instances()
        for logical, physical in zip(
            topk_ids.reshape(-1).tolist(), out.reshape(-1).tolist()
        ):
            self.assertIn(physical, true[logical])


class TestReliefConfig(unittest.TestCase):
    def test_relief_passes_must_be_positive(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_relief_passes=0)
        config = EplbConfig(mode="dynamic", enable_lplb=True, lplb_relief_passes=3)
        self.assertEqual(config.lplb_relief_passes, 3)


if __name__ == "__main__":
    unittest.main()
