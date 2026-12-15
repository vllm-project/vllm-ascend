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
"""Unit tests for the count/map operators and the orientation search.

- orient_edges (pure host, CPU-runnable): feasibility semantics and
  determinism of the exhaustive orientation.
- map view invariants (pure host): per-column permutations, bijective
  log2fake, home-slot identity.
- lplb_count_idx vs torch.bincount and the per-op redirect chain vs the
  unified route op (NPU-gated): per-edge origin split counts agree
  within the kernel's dispersion quantization bound (the (cnt*499+41)%n
  dispersion degenerates to a 499 quantum when 499 divides n).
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
    """Same LayerTables constructor shape as test_lplb_npu_solve.py."""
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
    """Semantics of the exhaustive orientation search."""

    def test_no_edges(self):
        self.assertEqual(orient_edges([], EP), [])

    def test_balanced_ring(self):
        # a ring: per rank out/in degree 1 each -> no flips needed
        pairs = [(r, (r + 1) % EP) for r in range(EP)]
        flips = orient_edges(pairs, EP)
        self.assertIsNotNone(flips)
        self.assertEqual(sum(flips), 0)

    def test_star3_needs_one_flip(self):
        # rank 0 with 3 outgoing edges: one flip gives out=2/in=1
        flips = orient_edges([(0, 1), (0, 2), (0, 3)], EP)
        self.assertIsNotNone(flips)
        self.assertEqual(sum(flips), 1)

    def test_degree5_infeasible(self):
        # rank 0 on 5 edges (undirected degree 5 > 4) -> infeasible
        self.assertIsNone(orient_edges([(0, r) for r in range(1, 6)], EP))

    def test_determinism(self):
        pairs = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6)]
        self.assertEqual(orient_edges(pairs, EP), orient_edges(pairs, EP))


class TestMapViewInvariants(unittest.TestCase):
    """Map-view structure (host-side, CPU-runnable)."""

    def test_map_view_invariants(self):
        tables = _make_tables([(0, 0, 1), (1, 0, 2), (2, 3, 4), (3, 5, 6)])
        view = build_npu_view(tables)
        mv = build_map_view(tables, view)
        self.assertIsNotNone(mv)
        # every o2r column is a permutation
        for d in range(2):
            self.assertEqual(sorted(mv.o2r[:, d].tolist()), list(range(EP)))
        # log2fake is a bijection covering every real expert
        self.assertEqual(int((mv.log2fake >= 0).sum()), tables.n_logical)
        self.assertEqual(mv.log2fake.unique().numel(), tables.n_logical)
        # home-slot identity: phy2log[home(l)] == l
        n_local = 34
        for fake in mv.log2fake.tolist():
            slot = (fake // 32) * n_local + fake % 32
            self.assertEqual(int(mv.phy2log[slot]), fake)


class TestCountMapKernel(unittest.TestCase):
    """count/map operators end to end (needs NPU + the extension)."""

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
        self.planner._ar_buffer = torch.zeros(256, dtype=torch.int32, device=self.device)

    def test_count_matches_bincount(self):
        tables = _make_tables([(0, 0, 1), (1, 2, 3)])
        view = build_npu_view(tables)
        mv = build_map_view(tables, view).to_device(self.device)
        g = torch.Generator().manual_seed(5)
        flat = torch.randint(0, tables.n_logical, (4096,), generator=g)
        fake = mv.log2fake.to(self.device)[flat.to(self.device)]
        total, matrix = torch.ops._C_ascend.lplb_count_idx(fake, N_SMS, 256)
        ref = torch.bincount(flat, minlength=tables.n_logical).to(torch.int32)
        got = total[mv.log2fake.to(self.device)].cpu()
        self.assertTrue(torch.equal(got, ref))
        # the matrix's last row is the total
        self.assertTrue(torch.equal(matrix[-1].cpu(), total.cpu()))

    def _install_layer(self, tables):
        """Install the layer into the planner on device and build the
        native route plan (lp arm)."""
        view = build_npu_view(tables)
        self.assertIsNotNone(view)
        mv = build_map_view(tables, view)
        self.assertIsNotNone(mv)
        self.planner.tables[0] = tables.to_device(self.device)
        self.planner.npu_views[0] = view.to_device(self.device)
        self.planner.npu_map_views[0] = mv.to_device(self.device)
        self.planner._prepare_native_route(
            0, self.planner.tables[0], self.planner.npu_views[0], self.planner.npu_map_views[0]
        )
        return self.planner._native_route_tables.get(0)

    def test_route_op_matches_per_op_chain(self):
        # the unified route op vs the per-op count/solve/map chain over
        # the same tables: per-edge origin split counts agree within the
        # dispersion quantum
        edges = [(e, e, (e + 1) % EP) for e in range(4)]
        tables = _make_tables(edges)
        self.assertIsNotNone(self._install_layer(tables))
        g = torch.Generator().manual_seed(11)
        topk = torch.randint(0, tables.n_logical, (2048, 8), generator=g)
        ids32 = topk.to(self.device).to(torch.int32)
        out_route = self.planner.redirect(0, ids32, False, None)
        self.assertIsNotNone(out_route)
        # force the per-op path: drop the native plan, keep the views
        self.planner._native_route_tables.pop(0, None)
        out_perop = self.planner.redirect(0, topk.to(self.device), False, None)
        self.assertIsNotNone(out_perop)
        out_k = out_route.reshape(-1)
        out_p = out_perop.reshape(-1)
        valid = set(tables.phy_orig.tolist()) | set(tables.phy_copy.tolist())
        valid |= set(tables.log2phy_static.tolist())
        self.assertTrue(set(out_k.cpu().tolist()) <= valid)
        hist = torch.bincount(topk.reshape(-1), minlength=tables.n_logical)
        for e in tables.edge_expert.tolist():
            n = int(hist[e])
            cnt_k = int((out_k == int(tables.phy_orig[e])).sum())
            cnt_p = int((out_p == int(tables.phy_orig[e])).sum())
            self.assertLessEqual(abs(cnt_k - cnt_p), min(n, 499) + 1, f"edge {e} split deviation over bound")

    def test_small_input(self):
        # inputs smaller than one segment must not trip segmentation edges
        tables = _make_tables([(0, 0, 1)])
        self._install_layer(tables)
        g = torch.Generator().manual_seed(3)
        topk = torch.randint(0, tables.n_logical, (8, 4), generator=g)
        out = self.planner.redirect(0, topk.to(self.device).to(torch.int32), False, None)
        self.assertIsNotNone(out)
        self.assertEqual(out.numel(), 32)


if __name__ == "__main__":
    unittest.main()
