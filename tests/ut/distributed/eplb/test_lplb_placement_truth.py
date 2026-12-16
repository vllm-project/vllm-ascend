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
"""Unit tests for the LPLB placement-truth pipeline.

A dynamic rearrangement may place both slots of one logical expert on the
same rank; the [R, E] placement map is single-valued, so deriving the
replica view from it folds duplicates (K=9 -> 8) and under-counts slots,
corrupting every physical id downstream.  These tests pin the truth
contract:
- l2p_full precedence: intra-rank duplicate slots survive in the CSR,
  the slot stride must be explicit, rank decoding is exact
- the [R, E] view fold is known and bypassed (_lplb_placement_views
  returns the truth alongside)
- the relief arm's update_layer_tables fails fast when the truth inputs
  are missing (no silent corruption)
- over-cap (K > max_dup) groups are subset-selected, not collapsed:
  respects the cap, deduplicates by rank, deterministic, rotates across
  layers
- the _relief_group_lists composition contract: the pruning helper
  returns (phys, ranks) and both must be fed to the plan builder in the
  right order -- a swapped unpack silently writes physical ids into the
  rank lists and corrupts the kernel table
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.distributed.eplb.lplb.npu_solve import build_relief_plan_multi
from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

G, N, SLOTS = 8, 128, 18  # production geometry: 8 ranks x 18 slots (16 redundant)
K_MAX = 9  # l2p column width


def _hot_case():
    """Two K=9 hotspot experts (one intra-rank duplicate slot each) plus
    126 single-replica experts.  Returns (l2p, log2phy)."""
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
    """Mirror the [R, E] fold of _lplb_placement_views (last write wins)."""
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
        t = build_layer_tables(self.gem, self.log2phy, SLOTS, relief_max_dup=4, l2p_full=self.l2p)
        self.assertEqual(t.max_k, 9)
        self.assertEqual(t.n_replica_groups, 2)
        self.assertEqual(t.n_out_of_scope_relief, 2)  # both K=9 > 4
        for e in (0, 1):
            lo, hi = int(t.replica_start[e]), int(t.replica_start[e + 1])
            self.assertEqual(hi - lo, 9)
            phys = t.replica_phy[lo:hi].tolist()
            truth = sorted(v for v in self.l2p[e].tolist() if v >= 0)
            self.assertEqual(phys, truth)  # the intra-rank duplicate slot survives
            for phy, rank in zip(phys, t.replica_rank[lo:hi].tolist()):
                self.assertEqual(phy // SLOTS, rank)  # decoded with the true stride

    def test_legacy_map_view_still_folds(self):
        # legacy path without l2p (zero regression for the lp arm): K folds
        # to 8 -- known lossy, the relief arm must never land here (the
        # planner fails fast instead, see below)
        t = build_layer_tables(self.gem, self.log2phy, SLOTS, relief_max_dup=4)
        self.assertEqual(t.max_k, 8)
        lo, hi = int(t.replica_start[0]), int(t.replica_start[1])
        self.assertEqual(hi - lo, 8)

    def test_no_duplicate_equivalence(self):
        l2p, log2phy = _hot_case()
        l2p[0, 1:] = -1  # expert 0 degenerates to a single replica
        # expert 1 -> K=5 with all-distinct ranks -- no intra-rank duplicate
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
    """_lplb_placement_views: the map fold plus the truth bypass."""

    def test_view_returns_truth_bypass(self):
        from vllm_ascend.distributed.eplb import eplb_state as es

        l2p, _ = _hot_case()
        fake_group = SimpleNamespace(world_size=G, rank_in_group=0)
        layer_state = SimpleNamespace(logical_to_physical_map=l2p, local_expert_count=SLOTS)
        with mock.patch.object(es, "get_ep_group", return_value=fake_group):
            gem, log2phy, l2p_out, slots = es._lplb_placement_views(layer_state)
        self.assertEqual(slots, SLOTS)
        self.assertTrue(torch.equal(l2p_out, l2p))
        # the map fold is single-valued: expert 0 keeps one slot on rank 0
        row0 = [v for v in gem[0].tolist() if v >= 0]
        self.assertEqual(len(row0), 17)  # 16 single-replica + one slot of hotspot 0
        self.assertEqual(int(log2phy[0]), 0)


class TestPlannerReliefContract(unittest.TestCase):
    def setUp(self):
        self.l2p, self.log2phy = _hot_case()
        self.gem = _map_from_l2p(self.l2p)
        self.cfg = SimpleNamespace(
            lplb_min_tokens=0,
            lplb_debug=False,
            lplb_route_solver="relief",
            lplb_max_dup=4,
            lplb_relief_passes=3,
        )

    def _planner(self):
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        return LplbPlanner(self.cfg)

    def test_missing_truth_raises(self):
        planner = self._planner()
        with self.assertRaises(RuntimeError):
            planner.update_layer_tables(0, self.gem, self.log2phy.clone())

    def test_truth_flows_to_tables(self):
        planner = self._planner()
        planner.update_layer_tables(
            0,
            self.gem,
            self.log2phy.clone(),
            l2p_full=self.l2p,
            slots_per_rank=SLOTS,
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
        phys = [r * SLOTS + 16 for r in range(8)] + [17]  # 9 replicas, rank 0 duplicated
        ranks = [r for r in range(8)] + [0]
        for layer_id in (0, 1, 7, 40):
            planner.pruned_replica_groups = 0
            p, r = planner._prune_replicas(phys, ranks, layer_id, 0)
            self.assertLessEqual(len(p), 4)
            self.assertEqual(len(set(r)), len(r))  # rank dedup
            self.assertEqual(planner.pruned_replica_groups, 1)
            for phy, rank in zip(p, r):
                self.assertEqual(phy // SLOTS, rank)
            self.assertIn(p[0], phys)  # every pick is a real replica
        # determinism + cross-layer rotation (different layers start elsewhere)
        a = planner._prune_replicas(phys, ranks, 0, 0)
        b = planner._prune_replicas(phys, ranks, 0, 0)
        self.assertEqual(a, b)
        c = planner._prune_replicas(phys, ranks, 3, 0)
        self.assertNotEqual(a[0], c[0])

    def test_prune_replicas_load_aware(self):
        """Load-aware selection: greedy over static rank load + shares of
        already-selected groups (round-robin leaves roughly half the
        step time on the table on skewed workloads)."""
        planner = self._planner()
        planner._relief_max_dup = 4
        phys = [r * SLOTS + 16 for r in range(8)] + [17]  # 9 replicas, rank 0 duplicated
        ranks = [r for r in range(8)] + [0]
        # static rank load descending: greedy must pick the lightest ranks
        # 7..4 and avoid the heavy rank 0
        base = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        planner.pruned_replica_groups = 0
        p, r = planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=base)
        self.assertEqual(r, [4, 5, 6, 7])  # the 4 lightest ranks (ascending)
        self.assertEqual(p, [4 * SLOTS + 16, 5 * SLOTS + 16, 6 * SLOTS + 16, 7 * SLOTS + 16])
        self.assertEqual(planner.pruned_replica_groups, 1)
        # tok/cap lands on the selected ranks (base is updated in place):
        # 50/4 = 12.5 -> r7=42.5 r6=52.5 r5=62.5 r4=72.5 (r3=70 overtakes
        # r4) -> the next group picks {3, 5, 6, 7}
        _, r2 = planner._prune_replicas(phys, ranks, 0, 1, tok=100, rank_base=base)
        self.assertEqual(r2, [3, 5, 6, 7])
        # no traffic signal (tok=0) -> round-robin fallback, not by load
        _, r3 = planner._prune_replicas(phys, ranks, 3, 0, tok=0, rank_base=[0.0] * 8)
        self.assertEqual(r3, [1, 3, 5, 7])  # start (3+0)%8, step 2
        # determinism (rank_base is mutated in place; compare two copies)
        b1 = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        b2 = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]
        self.assertEqual(
            planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=b1),
            planner._prune_replicas(phys, ranks, 0, 0, tok=50, rank_base=b2),
        )
        self.assertEqual(b1, b2)  # both paths mutate base identically

    def test_prune_feeds_builder(self):
        # the pruned lists must be accepted by build_relief_plan_multi
        # (kernel table K row <= 4)
        planner = self._planner()
        planner._relief_max_dup = 4
        phys = [r * SLOTS + 16 for r in range(8)]
        ranks = list(range(8))
        p, r = planner._prune_replicas(phys, ranks, 0, 0)
        plan, tbl, n_weights = build_relief_plan_multi(
            [list(r)] + [[e % G] for e in range(1, N)],
            [list(p)] + [[(e % G) * SLOTS + e // G] for e in range(1, N)],
            G,
            4,
        )
        self.assertEqual(int(tbl[7, 0]), 4)  # K row
        self.assertTrue(bool((tbl[:4, 0] >= 0).all()))

    def test_relief_group_lists_composition(self):
        """Truth tables -> _relief_group_lists -> kernel plan builder.

        Regression: _prune_replicas returns (phys, ranks); a call site that
        unpacks the pair swapped writes physical ids (>= G) into
        rank_lists, and the plan builder rejects the first over-cap
        refresh with 'replica rank outside the EP group' -- or, when the
        selected physical ids happen to stay below G, silently produces a
        wrong table.  This test pins the pure host-side composition
        contract (reachable without a device)."""
        planner = self._planner()
        planner.update_layer_tables(
            0,
            self.gem,
            self.log2phy.clone(),
            l2p_full=self.l2p,
            slots_per_rank=SLOTS,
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
                # swapped unpacking mixes physical ids (>= G) into ranks
                self.assertTrue(all(0 <= r < G for r in ranks), (e, ranks))
                # the silent variant: phy < G does not raise, but the
                # stride decoding is necessarily misaligned
                for phy, rank in zip(phys, ranks):
                    self.assertEqual(phy // SLOTS, rank, (e, phys, ranks))
                self.assertEqual(len(ranks), len(phys))
                self.assertEqual(len(set(ranks)), len(ranks))  # rank dedup
                self.assertLessEqual(len(ranks), 4)
                self.assertGreaterEqual(len(ranks), 1)
                if hi - lo <= 4:  # in-cap groups pass the CSR through
                    self.assertEqual(ranks, t.replica_rank[lo:hi].tolist())
                    self.assertEqual(phys, t.replica_phy[lo:hi].tolist())
                else:  # over-cap: every picked (rank, phy) is a true member
                    members = set(zip(t.replica_rank[lo:hi].tolist(), t.replica_phy[lo:hi].tolist()))
                    self.assertTrue(set(zip(ranks, phys)) <= members, (e, ranks, phys))
            plan, tbl, n_weights = build_relief_plan_multi(rank_lists, phy_lists, G, 4)
            self.assertEqual(
                tbl[7].tolist(),
                [len(r) for r in rank_lists],
            )  # the kernel table K row matches the lists and stays <= cap
            return entries, moves

        # hist on (load-aware path): both K=9 groups go through selection
        planner.pruned_load_aware = 0
        entries, moves = check(torch.arange(1, N + 1, dtype=torch.float32))
        self.assertEqual(planner.pruned_load_aware, 2)
        self.assertEqual(entries, (N - 2) + 2 * 4)  # 126 K=1 + 2 groups pruned to 4
        self.assertEqual(moves, 2 * (4 * 3 // 2))
        # hist None (round-robin fallback, e.g. the first build at boot):
        # must be equally clean
        check(None)


if __name__ == "__main__":
    unittest.main()
