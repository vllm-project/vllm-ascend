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
"""LPLB NPU 内核 solve 路径（npu_solve.py 逻辑置换适配器）的单元测试。

对拍标准（总体计划 §8 / 设计文档 §5-2）：与 torch 参考实现比较逐边原件比例，
容差 1e-2（LP 最优解可非唯一，不要求逐变量相等）；可用性语义一致
（内核已对不可用 group 原地落 0.5）。

view 构建测试为纯 host 逻辑（CPU 即可）；内核对拍需要 NPU，无卡环境自动跳过。
"""

import types
import unittest

import torch

from vllm_ascend.distributed.eplb.lplb.npu_solve import (
    _KERNEL_GEOMETRY,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

EP = 8


def _make_tables(
    edges: list[tuple[int, int, int]], n_logical: int = 16, out_of_scope: list[tuple[int, list[int]]] | None = None
):
    """构造 LayerTables（每 rank 等槽数，不足用哑固定专家补齐）。

    edges: (专家 id, 原件 rank, 副本 rank)。注意 build_layer_tables 的原件约定
    是"全局物理 id 较小者"——副本放在更小 rank 时原件身份会翻转，构造用例时
    保证 原件rank < 副本rank 即可保持直觉语义。
    out_of_scope: (专家 id, [rank, ...]) 指定 ≥3 实例专家（rank 升序给出）。
    其余专家按 e % EP 单实例放置。
    """
    edge_experts = {e for e, _, _ in edges}
    oos_experts = {e for e, _ in (out_of_scope or [])}
    slots: dict[int, list[int]] = {r: [] for r in range(EP)}
    for e in range(n_logical):
        if e not in edge_experts and e not in oos_experts:
            slots[e % EP].append(e)
    for e, o, c in edges:
        slots[o].append(e)
        slots[c].append(e)
    for e, ranks in out_of_scope or []:
        for r in ranks:
            slots[r].append(e)
    # 每 rank 等槽数：用哑固定专家（单实例、测试负载恒 0）补齐
    n_slots = max(len(v) for v in slots.values())
    next_e = n_logical
    for r in range(EP):
        while len(slots[r]) < n_slots:
            slots[r].append(next_e)
            next_e += 1
    n_logical = next_e
    gem = torch.full((EP, n_logical), -1, dtype=torch.int64)
    for r in range(EP):
        for slot, e in enumerate(slots[r]):
            gem[r, e] = slot
    log2phy = torch.arange(n_logical, dtype=torch.int32)
    return build_layer_tables(gem, log2phy)


class TestBuildNpuView(unittest.TestCase):
    """虚拟视图构建（host 侧，CPU 可跑）。"""

    def test_chain_edges_dup1(self):
        # 链：7 条边左右端点互不共享 → Δ=1 → D=1，r2o 单列即全排列
        tables = _make_tables([(e, e, e + 1) for e in range(7)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        _g = _KERNEL_GEOMETRY[EP]
        _local = _g["n_logical"] // EP
        self.assertEqual(int(view.phy2log.numel()), EP * (_local + 1))
        # r2o 单列必须是全排列
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))
        # 值域契约
        self.assertGreaterEqual(int(view.phy2log.min()), 0)
        self.assertLess(int(view.phy2log.max()), 256)
        # 每条边：原件比例索引 = o*D+d
        for k in range(tables.n_edges):
            o = tables.w_rows[k].item()
            self.assertIn(view.ratio_idx[k].item(), {o * view.dup + 0})

    def test_shared_origin_dup2(self):
        # 同一原件 rank 出两条边 → 朝向优化翻一条边后单侧度全 1 → D=1
        # （定向自由变量：LP 对原件/副本对称，翻转不改变优化问题，§P4）
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 3, 4)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))
        # 比例索引 = o*D+d（d 恒 0）；flip 标记与定向一致
        for k in range(tables.n_edges):
            self.assertEqual(view.ratio_idx[k].item(), view.edge_o[k].item() * view.dup)
        # 同原 tables 原件 rank 的两条边必有一条被翻转
        self.assertEqual(int(view.flip.sum().item()), 1)

    def test_wrap_around_origin_flip(self):
        # 闭环边（每 rank 出/入度各 1）→ 定向后 Δ=1 → D=1
        tables = _make_tables([(e, e, (e + 1) % EP) for e in range(8)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))

    def test_degree3_mappable_by_orientation(self):
        # 同一 rank 出三条边（单侧度 3 但无向总度 3≤4）→ 翻一条边后
        # out=2/in=1，可映射（朝向优化放宽了旧版直接回退的边界）
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 0, 3)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 2)
        for d in range(2):
            self.assertEqual(sorted(view.r2o[:, d].tolist()), list(range(EP)))

    def test_degree5_fallback(self):
        # 同一 rank 关联五条边（无向总度 5>4）→ 定向也救不了 → 不可映射
        tables = _make_tables([(e, 0, e + 1) for e in range(5)])
        self.assertIsNone(build_npu_view(tables))

    def test_out_of_scope_share(self):
        # 出域专家按 1/ndup 分摊到承载 rank 的固定槽
        tables = _make_tables([(1, 1, 2)], out_of_scope=[(0, [0, 3, 5])])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        # 出域专家 0 应占 3 个 workload 填充位，scale=1/3
        mask = view.wk_src == 0
        self.assertEqual(int(mask.sum()), 3)
        for s in view.wk_scale[mask].tolist():
            self.assertAlmostEqual(s, 1.0 / 3, places=6)

    def test_no_edges(self):
        tables = _make_tables([])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        self.assertEqual(len(view.ratio_idx), 0)


class TestNpuSolveParity(unittest.TestCase):
    """内核 vs torch 对拍（需要 NPU + lplb_npu 扩展）。"""

    def setUp(self):
        if not (torch.npu.is_available() and kernel_available()):
            self.skipTest("需要 NPU 与 lplb_npu 扩展")
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        self.device = torch.device("npu:0")
        torch.npu.set_device(self.device)
        cfg = types.SimpleNamespace(
            lplb_min_tokens=1,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=True,
        )
        self.planner = LplbPlanner(cfg)
        self.planner.device = self.device
        self.planner.solve_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.planner.avail_fail_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.planner._wk_buffer = torch.zeros(256, dtype=torch.int32, device=self.device)
        self.planner._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)

    def _parity(self, tables, hist: torch.Tensor, tol: float = 1e-2):
        self.assertEqual(hist.numel(), tables.n_logical)
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        tables_d = tables.to_device(self.device)
        view_d = view.to_device(self.device)
        w = hist.to(self.device).float()
        ratio_torch = self.planner._solve(tables_d, w)
        avail_before = int(self.planner._npu_avail.item())
        ratio_npu = self.planner._solve_npu(view_d, hist.to(self.device))
        avail_after = int(self.planner._npu_avail.item())
        self.assertEqual(ratio_torch.shape, ratio_npu.shape)
        if avail_after > avail_before:
            # 两侧均可解：逐边比例容差比对
            err = (ratio_npu - ratio_torch).abs().max().item()
            self.assertLessEqual(err, tol, f"ratio 对拍误差 {err}")
        else:
            # 内核判不可用：probs 已原地落 0.5
            self.assertTrue(torch.allclose(ratio_npu, torch.full_like(ratio_npu, 0.5)))

    def test_parity_chain(self):
        tables = _make_tables([(e, e, e + 1) for e in range(7)])
        g = torch.Generator().manual_seed(42)
        hist = torch.randint(0, 2000, (tables.n_logical,), generator=g, dtype=torch.int32)
        self._parity(tables, hist)

    def test_parity_skewed(self):
        # 偏斜负载：边专家冷热悬殊
        tables = _make_tables([(e, e, e + 1) for e in range(7)])
        hist = torch.zeros(tables.n_logical, dtype=torch.int32)
        hist[0] = 20000  # 热点
        hist[1] = 8000
        hist[8] = 500
        self._parity(tables, hist)

    def test_parity_with_out_of_scope(self):
        tables = _make_tables([(1, 1, 2), (2, 2, 3)], out_of_scope=[(0, [0, 3, 5])])
        g = torch.Generator().manual_seed(7)
        hist = torch.randint(100, 5000, (tables.n_logical,), generator=g, dtype=torch.int32)
        self._parity(tables, hist)

    def test_avail_fallback_semantics(self):
        # 病态输入（单槽极端值）：内核拒绝时 probs 必须为 0.5，且输出有限合法。
        # 注：适配器经 float32 转换，极端值取 2**30 避免 int32 溢出（真实负载
        # hist ≤ T*K ≤ 2^18，远低于精度阈值 2^24，无此问题）。
        tables = _make_tables([(0, 0, 1)])
        view = build_npu_view(tables).to_device(self.device)
        hist = torch.zeros(tables.n_logical, dtype=torch.int32)
        hist[0] = 2**30
        hist = hist.to(self.device)
        ratio = self.planner._solve_npu(view, hist)
        self.assertTrue(torch.isfinite(ratio).all())
        self.assertTrue(((ratio >= -1e-4) & (ratio <= 1 + 1e-4)).all())


if __name__ == "__main__":
    unittest.main()
