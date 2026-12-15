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
"""LPLB table/planner unit tests.

- table building: the worked example of the design report (4 ranks /
  24 logical experts / 40 physical slots) and a small case
- matrix plan layout: the layer-invariant LP coefficient plan of the lp
  route kernel
- dropped-edge physical ids: regression that slots-per-rank must come
  from the pre-drop placement (post-drop counting under-reports and
  corrupts every physical id)
- redirect gates: profile-run / min-token rejections and their counters
  (the pass-through path needs the kernels and lives in the NPU-gated
  files)
- orientation search: feasibility above the exhaustive limit
"""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from vllm_ascend.distributed.eplb.lplb import planner as planner_mod
from vllm_ascend.distributed.eplb.lplb import tables
from vllm_ascend.distributed.eplb.lplb.matrix_plan import build_matrix_plan
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.tables import (
    build_layer_tables,
    orient_edges,
    reduce_to_mappable,
)


def _placement_to_global_map(rank_slots: list[list[int]], n_logical: int) -> torch.Tensor:
    """rank_slots[r] = logical expert ids of rank r's slots -> [R, n_log]."""
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _small_case():
    """4 ranks / 8 logical experts / 3 slots each: e0, e2 in scope (2
    instances), e4 out of scope (3 instances)."""
    rank_slots = [
        [0, 1, 4],  # rank0
        [2, 3, 4],  # rank1
        [4, 5, 0],  # rank2
        [6, 7, 2],  # rank3
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    # rank0 static binding: 2-instance experts take the first (0 % 2), the
    # 3-instance expert the first (0 % 3)
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _pdf_case():
    """The design report's worked example: 4 ranks / 24 logical experts /
    10 slots per rank (6 origins + 4 replicas).

    r2o = [[3,2],[0,3],[1,0],[2,1]]; each rank picks the top-4 hottest
    origins (ids 6r..6r+3); rank t's slot 6+j holds the j-th picked
    expert of r2o[t][j%2]."""
    rank_slots = [
        [0, 1, 2, 3, 4, 5, 18, 13, 20, 15],  # rank0 <- D0 C1 D2 C3
        [6, 7, 8, 9, 10, 11, 0, 19, 2, 21],  # rank1 <- A0 D1 A2 D3
        [12, 13, 14, 15, 16, 17, 6, 1, 8, 3],  # rank2 <- B0 A1 B2 A3
        [18, 19, 20, 21, 22, 23, 12, 7, 14, 9],  # rank3 <- C0 B1 C2 B3
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=24)
    log2phy = torch.zeros(24, dtype=torch.int32)
    for e in range(24):
        placed = [(r, int(global_map[r, e])) for r in range(4) if global_map[r, e] != -1]
        phys = sorted(r * 10 + s for r, s in placed)
        log2phy[e] = phys[0 % len(phys)]
    return global_map, log2phy


def _redundancy16_wrap_case(bound_parity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """8 ranks / 64 logical experts / 10 slots per rank, 16 redundant:
    physical slot p holds logical expert p % 64.

    Ranks 0-5 hold origins, rank 6 the replicas of e0-e5, rank 7 the
    replicas of e6-e15.  bound_parity selects the parity class of experts
    whose static binding lands on a replica (1 from an even rank's view,
    0 from an odd rank's); all other experts bind their origin."""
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
        # e0: rank0 slot0 (physical 0) origin, rank2 slot2 (physical 8) copy
        self.assertEqual(int(t.phy_orig[0]), 0)
        self.assertEqual(int(t.phy_copy[0]), 8)
        # e2: rank1 slot0 (physical 3) origin, rank3 slot2 (physical 11) copy
        self.assertEqual(int(t.phy_orig[2]), 3)
        self.assertEqual(int(t.phy_copy[2]), 11)
        # f_mat: fixed experts 1.0, out-of-scope experts spread 1/3
        self.assertEqual(float(t.f_mat[0, 1]), 1.0)
        self.assertEqual(float(t.f_mat[2, 5]), 1.0)
        for r in range(3):
            self.assertAlmostEqual(float(t.f_mat[r, 4]), 1.0 / 3)
        self.assertEqual(float(t.f_mat[3, 4]), 0.0)  # e4 not on rank3

    def test_pdf_case_all_hot_experts_in_scope(self):
        """Worked example: every rank's 4 picked hot experts are all
        2-instance and in scope, E=16."""
        global_map, log2phy = _pdf_case()
        t = build_layer_tables(global_map, log2phy)
        self.assertEqual(t.n_edges, 16)
        self.assertEqual(t.n_fixed, 8)  # the 8 unpicked experts
        self.assertEqual(t.n_out_of_scope, 0)
        # rank1 slot6 = A0 (e0) copy: e0's origin is rank0 slot0 (physical
        # 0), the copy is physical 16
        self.assertEqual(int(t.phy_orig[0]), 0)
        self.assertEqual(int(t.phy_copy[0]), 16)
        # e19 (D1): origin rank3 slot1 (physical 31), copy rank1 slot7
        # (physical 17); convention: the smaller global physical id is the
        # origin -> 17 < 31, origin on rank1
        self.assertEqual(int(t.phy_orig[19]), 17)
        self.assertEqual(int(t.phy_copy[19]), 31)


class TestMatrixPlan(unittest.TestCase):
    def test_layout_invariants(self):
        # a dup=2 r2o over 8 groups: 16 edges
        r2o = torch.tensor([[3, 2], [0, 3], [1, 0], [2, 1], [5, 4], [6, 7], [7, 5], [4, 6]], dtype=torch.int32)
        group, duplicates = r2o.shape
        edges = group * duplicates
        columns = 2 * edges + group + 2
        stride = ((columns + 7) // 8) * 8
        plan = build_matrix_plan(r2o)
        self.assertEqual(plan.dtype, torch.int32)
        self.assertEqual(plan.numel(), ((edges + 7) // 8) * 8 + (group + edges) * stride)
        # the copy-edge permutation is ordered as the scalar row sum
        lanes = torch.arange(duplicates, dtype=torch.int32)
        expect = (r2o * duplicates + lanes).sort(dim=1).values.flatten()
        self.assertTrue(torch.equal(plan[:edges], expect))
        # template bits: rank balance rows carry the slack column and the
        # Big-M column, edge rows sum a_e + b_e against -M
        template = plan[((edges + 7) // 8) * 8 :].view(group + edges, stride).view(torch.float32)
        for rank in range(group):
            self.assertEqual(float(template[rank, 2 * edges + rank]), 1.0)
            self.assertEqual(float(template[rank, 2 * edges + group]), -1.0)
        for edge in range(edges):
            self.assertEqual(float(template[group + edge, edge]), 1.0)
            self.assertEqual(float(template[group + edge, edges + edge]), 1.0)
            self.assertEqual(float(template[group + edge, columns - 1]), -1.0)

    def test_deterministic(self):
        r2o = torch.randint(0, 8, (8, 2), generator=torch.Generator().manual_seed(1)).int()
        self.assertTrue(torch.equal(build_matrix_plan(r2o), build_matrix_plan(r2o)))


class TestDroppedEdgePhysicalIds(unittest.TestCase):
    """Regression: slots-per-rank must not be counted from the
    post-edge-drop placement.

    The placement here has 16 non-orientable edges (rank 0 on 10);
    reduce_to_mappable drops 8.  When a dropped edge erases a rank-0
    origin, rank 0's row keeps only 7 cells; counting slots per rank from
    that map (7 instead of 10) shifts every physical id on ranks >= 1,
    and split tokens land on other experts."""

    SLOTS_PER_RANK = 10
    N_DROPPED = 8
    KEPT_EDGES = [2, 3, 4, 5, 12, 13, 14, 15]  # deterministic picks at equal heat
    BOUND_PARITIES = (0, 1)  # odd-rank view / even-rank view

    @staticmethod
    def _true_instances(global_map: torch.Tensor, slots_per_rank: int) -> list[list[int]]:
        """Logical expert -> global physical ids of all its instances."""
        ep_size, n_logical = global_map.shape
        return [
            sorted(r * slots_per_rank + int(global_map[r, e]) for r in range(ep_size) if global_map[r, e] != -1)
            for e in range(n_logical)
        ]

    def _assert_true_physical_ids(self, t, global_map: torch.Tensor) -> None:
        self.assertEqual(t.edge_expert.tolist(), self.KEPT_EDGES)
        true = self._true_instances(global_map, self.SLOTS_PER_RANK)
        for e in self.KEPT_EDGES:
            self.assertEqual(sorted([int(t.phy_orig[e]), int(t.phy_copy[e])]), true[e], f"physical ids of e{e}")

    def test_dropping_erases_rank0_slots(self):
        # precondition: the drop really erases rank-0 origins, otherwise
        # this class cannot catch the regression
        for bound_parity in self.BOUND_PARITIES:
            with self.subTest(bound_parity=bound_parity):
                global_map, log2phy = _redundancy16_wrap_case(bound_parity)
                reduced, n_dropped, _ = reduce_to_mappable(global_map, log2phy)
                self.assertEqual(n_dropped, self.N_DROPPED)
                self.assertLess(int((reduced[0] != -1).sum()), self.SLOTS_PER_RANK)

    def test_planner_tables_keep_true_physical_ids(self):
        # in-process rebuild (the full path taken at init)
        for bound_parity in self.BOUND_PARITIES:
            with self.subTest(bound_parity=bound_parity):
                global_map, log2phy = _redundancy16_wrap_case(bound_parity)
                cfg = SimpleNamespace(lplb_min_tokens=0, lplb_debug=False)
                planner = LplbPlanner(cfg)
                layer = SimpleNamespace(
                    global_expert_map=global_map,
                    log2phy=log2phy.clone(),
                    get_log2phy_map=lambda l2p=log2phy: l2p.clone(),
                )
                planner.build_all_layers([layer])
                self._assert_true_physical_ids(planner.tables[0], global_map)

    def test_update_with_heat_keeps_true_physical_ids(self):
        # the same rebuild through the heat-guided path
        for bound_parity in self.BOUND_PARITIES:
            global_map, log2phy = _redundancy16_wrap_case(bound_parity)
            cfg = SimpleNamespace(lplb_min_tokens=0, lplb_debug=False)
            planner = LplbPlanner(cfg)
            layer = SimpleNamespace(
                global_expert_map=global_map,
                log2phy=log2phy.clone(),
                get_log2phy_map=lambda l2p=log2phy: l2p.clone(),
            )
            planner.build_all_layers([layer])
            planner.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(global_map.shape[1]))
            self._assert_true_physical_ids(planner.tables[0], global_map)


class TestRedirectGates(unittest.TestCase):
    def setUp(self):
        global_map, log2phy = _small_case()
        self.global_map, self.log2phy = global_map, log2phy
        cfg = SimpleNamespace(lplb_min_tokens=0, lplb_debug=False)
        self.planner = LplbPlanner(cfg)
        layer = SimpleNamespace(
            global_expert_map=global_map,
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        self.planner.build_all_layers([layer])

    def test_inactive_layer_returns_none(self):
        self.assertIsNone(self.planner.redirect(99, torch.zeros(4, 2, dtype=torch.int64), False, None))

    def test_gating_rejects_and_counts(self):
        from vllm_ascend.ascend_forward_context import MoECommType

        old_planner = planner_mod._PLANNER
        old_ctx = planner_mod._EXTRA_CTX
        # _EXTRA_CTX is a forward-context proxy; swap in a plain namespace
        planner_mod._PLANNER = self.planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)
        try:
            layer = SimpleNamespace(
                eplb_layer_index=0,
                moe_config=SimpleNamespace(ep_group=None),
            )
            topk_ids = torch.zeros(64, 2, dtype=torch.int64)
            # level 2: profile run
            self.assertIsNone(planner_mod.lplb_redirect(layer, topk_ids, True))
            # level 4: token threshold
            self.planner.min_tokens = 10_000
            self.assertIsNone(planner_mod.lplb_redirect(layer, topk_ids, False))
            self.planner.min_tokens = 0
            # gate rejections are counted per reason
            self.assertEqual(self.planner.gate_reject.get("profile_run"), 1)
            self.assertEqual(self.planner.gate_reject.get("min_tokens"), 1)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_ctx

    def test_no_ep_group_on_collective_paths(self):
        from vllm_ascend.ascend_forward_context import MoECommType

        old_planner = planner_mod._PLANNER
        old_ctx = planner_mod._EXTRA_CTX
        planner_mod._PLANNER = self.planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.ALLTOALL)
        try:
            layer = SimpleNamespace(eplb_layer_index=0, moe_config=None)
            self.assertIsNone(
                planner_mod.lplb_redirect(layer, torch.zeros(64, 2, dtype=torch.int64), False)
            )
            self.assertEqual(self.planner.gate_reject.get("no_ep_group"), 1)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_ctx


def _oriented_degrees(pairs: list[tuple[int, int]], flips: list[int]) -> tuple[list[int], list[int]]:
    """(out, in) degrees of the 8 ranks after orientation; flip=1 swaps
    the k-th edge."""
    out_degree, in_degree = [0] * 8, [0] * 8
    for (a, b), flip in zip(pairs, flips):
        origin, copy = (b, a) if flip else (a, b)
        out_degree[origin] += 1
        in_degree[copy] += 1
    return out_degree, in_degree


def test_orient_edges_exact_above_exhaustive_limit() -> None:
    # 16 redundant / EP8 edges exceed the exhaustive limit: the search
    # must still produce per-rank degrees <= 2, deterministically
    pairs = [(min(r, (r + 1 + j) % 8), max(r, (r + 1 + j) % 8)) for r in range(8) for j in range(2)]
    flips = orient_edges(pairs, 8)
    assert flips is not None and len(flips) == len(pairs)
    out_degree, in_degree = _oriented_degrees(pairs, flips)
    assert max(out_degree) <= 2 and max(in_degree) <= 2
    assert orient_edges(pairs, 8) == flips


def test_orient_edges_rejects_overloaded_rank_above_limit() -> None:
    # rank 0 on 5 edges (beyond the two-side budget of 4), 16 edges >
    # exhaustive limit -> correctly declared infeasible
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
    # push the exhaustive limit down to 4 so the same random edge sets go
    # through the memoized search: feasibility verdicts agree and the
    # solutions are feasible
    rng = np.random.default_rng(0)
    instances = []
    for _ in range(60):
        n = int(rng.integers(5, 13))
        pairs = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in rng.integers(0, 8, size=(n, 2)) if a != b]
        instances.append(pairs)
    exhaustive = [orient_edges(pairs, 8) is not None for pairs in instances]
    assert any(feasible is False for feasible in exhaustive), "the sample must contain infeasible instances"
    monkeypatch.setattr(tables, "_EXHAUSTIVE_MAX_EDGES", 4)
    for pairs, feasible in zip(instances, exhaustive):
        flips = orient_edges(pairs, 8)
        assert (flips is not None) == feasible
        if flips is not None:
            out_degree, in_degree = _oriented_degrees(pairs, flips)
            assert max(out_degree) <= 2 and max(in_degree) <= 2


if __name__ == "__main__":
    unittest.main()
