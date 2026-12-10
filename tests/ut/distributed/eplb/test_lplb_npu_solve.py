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
"""Unit tests for the solve-kernel path (npu_solve.py logical permutation
adapter and the lplb_solve / lplb_solve_fused operators).

View construction is pure host logic and runs on CPU.  The kernel tests
need an NPU and the in-tree extension; without one they skip.

Kernel quality contract (replacing the deleted torch reference solver):
- the achieved max rank load matches the scipy HiGHS min-max LP optimum
  within 1e-2 relative (the LP optimum can be non-unique, so per-edge
  ratios are not compared variable-wise)
- the fused solve op is bit-exact against the per-op chain
- deterministic repeats, ratio range, and graceful behaviour on
  degenerate (overflow-scale) input.
"""

import types
import unittest

import numpy as np
import torch
from scipy.optimize import linprog

from vllm_ascend.distributed.eplb.lplb.npu_solve import (
    _KERNEL_GEOMETRY,
    build_map_view,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

EP = 8


def _make_tables(
    edges: list[tuple[int, int, int]], n_logical: int = 16, out_of_scope: list[tuple[int, list[int]]] | None = None
):
    """Build LayerTables with equal slots per rank (padded with dummy fixed
    experts whose test load is always zero).

    edges: (expert, origin rank, copy rank).  build_layer_tables defines
    the origin as the smaller global physical id -- keeping origin rank <
    copy rank preserves the intuitive semantics.
    out_of_scope: (expert, [rank, ...]) defines >=3-instance experts.
    Every other expert is placed once at e % EP.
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


def _maxload(tables, w: torch.Tensor, ratio: torch.Tensor) -> float:
    """Origin-share ratios -> max rank load (fixed load + edge shares)."""
    load = tables.f_mat @ w.double()
    tok = w[tables.edge_expert].double()
    for k in range(tables.n_edges):
        load[int(tables.edge_origin_rank[k])] += ratio[k] * tok[k]
        load[int(tables.edge_host_rank[k])] += (1.0 - ratio[k]) * tok[k]
    return float(load.max())


def _lp_opt_maxload(tables, w: torch.Tensor) -> float:
    """Exact min-max LP optimum (HiGHS) for the same placement.

    Variables: per-edge origin share a_e in [0,1] and the bound T; rank
    rows constrain the origin-side load to stay under T."""
    n_edges, ep_size = tables.n_edges, tables.ep_size
    tok = w[tables.edge_expert].numpy().astype(np.float64)
    base = (tables.f_mat @ w.double()).numpy().astype(np.float64)
    a_mat, b_vec = [], []
    for r in range(ep_size):
        row = np.zeros(n_edges + 1)
        row[-1] = -1.0
        replica_tok = 0.0
        for k in range(n_edges):
            if int(tables.edge_origin_rank[k]) == r:
                row[k] = tok[k]
            elif int(tables.edge_host_rank[k]) == r:
                row[k] = -tok[k]
                replica_tok += tok[k]
        a_mat.append(row)
        b_vec.append(-(base[r] + replica_tok))
    c_vec = np.zeros(n_edges + 1)
    c_vec[-1] = 1.0
    res = linprog(
        c_vec,
        A_ub=np.array(a_mat),
        b_ub=np.array(b_vec),
        bounds=[(0.0, 1.0)] * n_edges + [(0.0, None)],
        method="highs",
    )
    assert res.success, res.message
    return float(res.fun)


class TestBuildNpuView(unittest.TestCase):
    """Virtual view construction (host-side, CPU-runnable)."""

    def test_chain_edges_dup1(self):
        # a chain: 7 edges with pairwise distinct endpoints -> delta=1 ->
        # D=1, the single r2o column is a permutation
        tables = _make_tables([(e, e, e + 1) for e in range(7)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        _g = _KERNEL_GEOMETRY[EP]
        _local = _g["n_logical"] // EP
        self.assertEqual(int(view.phy2log.numel()), EP * (_local + 1))
        # the single r2o column must be a permutation
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))
        # value-domain contract
        self.assertGreaterEqual(int(view.phy2log.min()), 0)
        self.assertLess(int(view.phy2log.max()), 256)
        # per edge: the origin ratio index is (oriented origin)*D + d
        for k in range(tables.n_edges):
            o = int(view.edge_o[k])
            self.assertIn(view.ratio_idx[k].item(), {o * view.dup + 0})

    def test_shared_origin_dup2(self):
        # two edges sharing an origin rank -> the orientation search flips
        # one, single-side degrees all 1 -> D=1 (orientation is a free
        # variable: the LP is symmetric under origin/copy swap)
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 3, 4)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))
        for k in range(tables.n_edges):
            self.assertEqual(view.ratio_idx[k].item(), view.edge_o[k].item() * view.dup)
        # exactly one of the two edges at the shared origin is flipped
        self.assertEqual(int(view.flip.sum().item()), 1)

    def test_wrap_around_origin_flip(self):
        # a closed ring (per rank out/in degree 1) -> oriented delta=1 -> D=1
        tables = _make_tables([(e, e, (e + 1) % EP) for e in range(8)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 1)
        self.assertEqual(sorted(view.r2o[:, 0].tolist()), list(range(EP)))

    def test_degree3_mappable_by_orientation(self):
        # three edges at one rank (single-side degree 3, undirected degree
        # 3 <= 4) -> one flip gives out=2/in=1: mappable
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 0, 3)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        self.assertEqual(view.dup, 2)
        for d in range(2):
            self.assertEqual(sorted(view.r2o[:, d].tolist()), list(range(EP)))

    def test_degree5_fallback(self):
        # five edges at one rank (undirected degree 5 > 4): orientation
        # cannot help -> unmappable
        tables = _make_tables([(e, 0, e + 1) for e in range(5)])
        self.assertIsNone(build_npu_view(tables))

    def test_out_of_scope_share(self):
        # >=3-instance experts spread 1/ndup into the fixed slots of their
        # hosting ranks
        tables = _make_tables([(1, 1, 2)], out_of_scope=[(0, [0, 3, 5])])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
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


class TestNpuSolve(unittest.TestCase):
    """Solve-kernel contract (needs NPU + the in-tree extension)."""

    def setUp(self):
        if not (torch.npu.is_available() and kernel_available()):
            self.skipTest("requires an NPU and the in-tree lplb operators")
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        self.device = torch.device("npu:0")
        torch.npu.set_device(self.device)
        cfg = types.SimpleNamespace(lplb_min_tokens=1, lplb_debug=False)
        self.planner = LplbPlanner(cfg)
        self.planner.device = self.device
        self.planner._wk_buffer = torch.zeros(512, dtype=torch.int32, device=self.device)
        self.planner._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)

    def _solve(self, tables, hist: torch.Tensor) -> torch.Tensor:
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        return self.planner._solve_npu(view.to_device(self.device), hist.to(self.device))

    def test_ratio_range_and_determinism(self):
        tables = _make_tables([(e, e, e + 1) for e in range(7)])
        g = torch.Generator().manual_seed(42)
        hist = torch.randint(0, 2000, (tables.n_logical,), generator=g, dtype=torch.int32)
        ratio_a = self._solve(tables, hist)
        ratio_b = self._solve(tables, hist)
        self.assertEqual(ratio_a.shape, (tables.n_edges,))
        self.assertTrue(bool(((ratio_a >= 0.0) & (ratio_a <= 1.0)).all()))
        self.assertTrue(torch.equal(ratio_a, ratio_b), "identical inputs must solve bitwise-identically")

    def test_maxload_matches_lp_optimum(self):
        # achieved max rank load vs the scipy HiGHS min-max optimum,
        # chain and heavily skewed loads
        for hist in (
            torch.randint(0, 2000, (16,), generator=torch.Generator().manual_seed(42), dtype=torch.int32),
            torch.tensor([20000, 8000, 500, 0, 0, 0, 0, 0, 300, 300, 300, 300, 300, 300, 300, 300], dtype=torch.int32),
        ):
            with self.subTest(hist=hist.tolist()[:3]):
                tables = _make_tables([(e, e, e + 1) for e in range(7)])
                self.assertEqual(tables.n_logical, hist.numel())
                ratio = self._solve(tables, hist)
                w = hist.to(torch.float64)
                m_ours = _maxload(tables, w, ratio.to(torch.float64))
                m_lp = _lp_opt_maxload(tables, w)
                self.assertLessEqual(
                    abs(m_ours - m_lp) / max(abs(m_lp), 1e-6),
                    1e-2,
                    f"achieved max load {m_ours} vs LP optimum {m_lp}",
                )

    def test_fused_solve_bit_exact(self):
        tables = _make_tables([(e, e, (e + 1) % EP) for e in range(6)])
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        map_view = build_map_view(tables, view)
        self.assertIsNotNone(map_view)
        view_d = view.to_device(self.device)
        map_view_d = map_view.to_device(self.device)
        g = torch.Generator().manual_seed(9)
        hist = torch.randint(0, 3000, (tables.n_logical,), generator=g, dtype=torch.int32).to(self.device)
        ratio = self.planner._solve_npu(view_d, hist)
        self.planner._fused_tabs.clear()
        self.planner._map_bufs.clear()
        ow = torch.full((tables.ep_size * 2,), 0.5, dtype=torch.float32, device=self.device)
        self.planner.tables[0] = tables.to_device(self.device)
        self.planner._solve_npu_fused(0, view_d, map_view_d, hist, ow)
        torch.npu.synchronize()
        # translate the fused o_weight back to tables-origin ratios
        ratio_fused = torch.where(view_d.flip, 1.0 - ow[map_view_d.ow_idx], ow[map_view_d.ow_idx])
        self.assertTrue(torch.equal(ratio, ratio_fused), "fused solve must be bit-exact vs the per-op chain")

    def test_degenerate_input_stays_finite(self):
        # overflow-scale input (far beyond any real histogram, which stays
        # below 2^18): the output must stay finite and in range; the
        # kernel may mark the group unavailable, in which case it floors
        # the ratios to 0.5
        tables = _make_tables([(0, 0, 1)])
        hist = torch.zeros(tables.n_logical, dtype=torch.int32)
        hist[0] = 2**30
        ratio = self._solve(tables, hist)
        self.assertTrue(torch.isfinite(ratio).all())
        self.assertTrue(bool(((ratio >= -1e-4) & (ratio <= 1 + 1e-4)).all()))


if __name__ == "__main__":
    unittest.main()
