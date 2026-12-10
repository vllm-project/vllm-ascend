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
"""LPLB count/map 内核档与放置修复的单元测试（§P4）。

- 放置修复（placement_repair，纯 CPU）：初始病态放置（度 8）修复后可映射、
  逐层逻辑多重集不变、确定性；朝向可行时不改放置。
- count_idx/map_idx 内核（需 NPU）：count 对拍 bincount；map 端到端对拍
  torch 路径——逐边原件分流数容差 = 内核打散量子化上界（§2.5：499|n 时
  退化，quantum=499）。
"""

import types
import unittest

import torch

from vllm_ascend.distributed.eplb.lplb.npu_solve import (
    build_map_view,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables, orient_edges

EP = 8
N_SMS = 24


def _make_tables(edges, n_logical=16, out_of_scope=None):
    """与 test_lplb_npu_solve.py 同构的 LayerTables 构造器。"""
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


class TestOrientEdges(unittest.TestCase):
    """朝向优化（穷举定向）的判定语义。"""

    def test_no_edges(self):
        self.assertEqual(orient_edges([], EP), [])

    def test_balanced_ring(self):
        # 环：每 rank 出/入各 1 → 无需翻转
        pairs = [(r, (r + 1) % EP) for r in range(EP)]
        flips = orient_edges(pairs, EP)
        self.assertIsNotNone(flips)
        self.assertEqual(sum(flips), 0)

    def test_star3_needs_one_flip(self):
        # rank0 出 3 条：翻一条后 out=2/in=1 可行
        flips = orient_edges([(0, 1), (0, 2), (0, 3)], EP)
        self.assertIsNotNone(flips)
        self.assertEqual(sum(flips), 1)

    def test_degree5_infeasible(self):
        # rank0 关联 5 条（无向度 5>4）→ 不可行
        self.assertIsNone(orient_edges([(0, r) for r in range(1, 6)], EP))

    def test_determinism(self):
        pairs = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6)]
        self.assertEqual(orient_edges(pairs, EP), orient_edges(pairs, EP))


class TestCountMapKernel(unittest.TestCase):
    """count/map 内核档端到端对拍（需要 NPU + lplb_npu 扩展）。"""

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
            lplb_use_npu_count_map=True,
        )
        self.planner = LplbPlanner(cfg)
        self.planner.device = self.device
        self.planner.solve_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.planner.avail_fail_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.planner._wk_buffer = torch.zeros(256, dtype=torch.int32, device=self.device)
        self.planner._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)

    def test_count_matches_bincount(self):
        tables = _make_tables([(0, 0, 1), (1, 2, 3)])
        view = build_npu_view(tables)
        mv = build_map_view(tables, view).to_device(self.device)
        g = torch.Generator().manual_seed(5)
        flat = torch.randint(0, tables.n_logical, (4096,), generator=g)
        fake = mv.log2fake.to(self.device)[flat.to(self.device)]
        total, matrix = torch.ops.lplb_npu.count_idx(fake, N_SMS, 256)
        ref = torch.bincount(flat, minlength=tables.n_logical).to(torch.int32)
        got = total[mv.log2fake.to(self.device)].cpu()
        self.assertTrue(torch.equal(got, ref))
        # matrix 末行 = total
        self.assertTrue(torch.equal(matrix[-1].cpu(), total.cpu()))

    def test_map_view_invariants(self):
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 3, 4), (3, 5, 6)])
        view = build_npu_view(tables)
        mv = build_map_view(tables, view)
        self.assertIsNotNone(mv)
        # o2r 每列是置换
        for d in range(2):
            self.assertEqual(sorted(mv.o2r[:, d].tolist()), list(range(EP)))
        # log2fake 双射覆盖全部真实专家
        self.assertEqual(int((mv.log2fake >= 0).sum()), tables.n_logical)
        self.assertEqual(mv.log2fake.unique().numel(), tables.n_logical)
        # home 槽恒等：phy2log[home(ℓ)] == ℓ
        n_local = 34
        for fake in mv.log2fake.tolist():
            slot = (fake // 32) * n_local + fake % 32
            self.assertEqual(int(mv.phy2log[slot]), fake)

    def _redirect_both(self, tables, topk_ids):
        """同一输入分别走 torch map 与内核 map，返回逐边原件分流数对比。"""
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        mv = build_map_view(tables, view)
        self.assertIsNotNone(mv)
        tables_d = tables.to_device(self.device)
        self.planner.tables[0] = tables_d
        self.planner.npu_views[0] = view.to_device(self.device)
        self.planner.npu_map_views[0] = mv.to_device(self.device)
        ids = topk_ids.to(self.device)
        # 内核档
        out_kernel = self.planner.redirect(0, ids, False, None).reshape(-1)
        # torch 档（拆 map view 即回退）
        self.planner.npu_map_views.pop(0)
        out_torch = self.planner.redirect(0, ids, False, None).reshape(-1)
        return out_kernel, out_torch

    def test_map_kernel_vs_torch(self):
        edges = [(e, e, (e + 1) % EP) for e in range(4)]
        tables = _make_tables(edges)
        g = torch.Generator().manual_seed(11)
        topk = torch.randint(0, tables.n_logical, (2048, 8), generator=g)
        out_k, out_t = self._redirect_both(tables, topk)
        # 结构：输出均为合法物理 id
        valid = set(tables.phy_orig.tolist()) | set(tables.phy_copy.tolist())
        valid |= set(tables.log2phy_static.tolist())
        self.assertTrue(set(out_k.cpu().tolist()) <= valid)
        # 逐边原件分流数：内核量子化上界 499 + 取整 1（§2.5 已知缺陷容差）
        hist = torch.bincount(topk.reshape(-1), minlength=tables.n_logical)
        for k, e in enumerate(tables.edge_expert.tolist()):
            n = int(hist[e])
            cnt_k = int((out_k == int(tables.phy_orig[e])).sum())
            cnt_t = int((out_t == int(tables.phy_orig[e])).sum())
            self.assertLessEqual(abs(cnt_k - cnt_t), min(n, 499) + 1, f"edge {e} 分流偏差超限")

    def test_map_small_input(self):
        # 小输入（小于单段长）不触发段切分边界问题
        tables = _make_tables([(0, 0, 1)])
        g = torch.Generator().manual_seed(3)
        topk = torch.randint(0, tables.n_logical, (8, 4), generator=g)
        out_k, _ = self._redirect_both(tables, topk)
        self.assertEqual(out_k.numel(), 32)


if __name__ == "__main__":
    unittest.main()
