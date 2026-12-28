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
"""LPLB unit tests: layer tables, host planning, mocked-operator runtime
paths, and the NPU-gated device contract (skips without the extension)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ascend_config import EplbConfig, clear_ascend_config, init_ascend_config
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device import device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.eplb import eplb_state as eplb_state_mod
from vllm_ascend.distributed.eplb import lplb as planner_mod
from vllm_ascend.distributed.eplb.eplb_state import (
    AscendEplbLayerState,
    _LplbMainLayerView,
    refresh_model_routing_tables,
)
from vllm_ascend.distributed.eplb.lplb import (
    LplbPlanner,
    _relief_ub_bytes,
    build_layer_tables,
    build_relief_plan_multi,
    kernel_available,
)
from vllm_ascend.patch.platform.patch_fused_moe import _LplbRouterLayerView

G = 8  # EP group size shared by every case below
N_LOGICAL = 128  # production-scale ring geometry (DSv4-like)
SLOTS_RING = 18
N_REPLICA_RING = 16
K_MAX = 9  # l2p column width
N_SMALL, SLOTS_SMALL = 16, 5  # small multi-replica table geometry
E, MAXD = 16, 4  # relief plan encoding case

# captured before any test patches torch.ops._C_ascend
_REAL_OPS = kernel_available()


def _ring_case(g_size, n_logical, slots_per_rank, n_replica):
    """Deterministic ring placement: origin e -> (rank e%G, slot e//G); the
    first n_replica experts copied to the next rank's high slots."""
    global_map = torch.full((g_size, n_logical), -1, dtype=torch.int64)
    for e in range(n_logical):
        global_map[e % g_size, e] = e // g_size
    per_rank = n_replica // g_size
    for e in range(n_replica):
        global_map[(e % g_size + 1) % g_size, e] = slots_per_rank - per_rank + (e // g_size) % per_rank
    log2phy = torch.tensor(
        [(e % g_size) * slots_per_rank + e // g_size for e in range(n_logical)],
        dtype=torch.int32,
    )
    return global_map, log2phy


def _l2p_of(global_map, slots_per_rank, k_width=4):
    g_size, n_logical = global_map.shape
    l2p = torch.full((n_logical, k_width), -1, dtype=torch.int64)
    for e in range(n_logical):
        cols = sorted(r for r in range(g_size) if int(global_map[r, e]) >= 0)
        for j, r in enumerate(cols[:k_width]):
            l2p[e, j] = r * slots_per_rank + int(global_map[r, e])
    return l2p


def _hot_case():
    """Two K=9 hotspot experts (one intra-rank duplicate slot each) plus 126
    single-replica experts.  Returns (l2p, log2phy)."""
    l2p = torch.full((N_LOGICAL, K_MAX), -1, dtype=torch.int64)
    for e in range(N_LOGICAL):
        l2p[e, 0] = (e % G) * SLOTS_RING + e // G
    hot0 = [0 * SLOTS_RING + 0] + [r * SLOTS_RING + 16 for r in range(G)]
    hot1 = [1 * SLOTS_RING + 1] + [r * SLOTS_RING + 17 for r in range(G)]
    for j, phy in enumerate(sorted(hot0)):
        l2p[0, j] = phy
    for j, phy in enumerate(sorted(hot1)):
        l2p[1, j] = phy
    log2phy = l2p[:, 0].to(torch.int32)
    return l2p, log2phy


def make_map(groups: dict[int, list[int]], n_logical: int, slots_per_rank: int):
    """{logical: [rank, ...]} -> (gem, log2phy bound to the first instance)."""
    gem = torch.full((G, n_logical), -1, dtype=torch.int64)
    free = [0] * G
    for e, ranks in sorted(groups.items()):
        for r in ranks:
            gem[r, e] = free[r]
            free[r] += 1
    log2phy = torch.zeros(n_logical, dtype=torch.int32)
    for e, ranks in sorted(groups.items()):
        r0 = ranks[0]
        log2phy[e] = r0 * slots_per_rank + int(gem[r0, e])
    return gem, log2phy


def mixed_lists():
    """Canonical relief-encoding input mixing K=1..4 over G=8 ranks (S=5)."""
    S = 5
    free = [0] * G
    ks = [1] * 9 + [2] * 4 + [3] * 2 + [4] * 1  # sum(K) = 9+8+6+4 = 27
    rank_lists, phy_lists = [], []
    for k in ks:
        picks = sorted(range(G), key=lambda r: (free[r], r))[:k]
        assert len(picks) == k and all(free[r] < S for r in picks)
        pairs = sorted((r * S + free[r], r) for r in picks)
        for phy, r in pairs:
            free[r] += 1
        rank_lists.append([r for _, r in pairs])
        phy_lists.append([phy for phy, _ in pairs])
    return rank_lists, phy_lists


class _FakeOp:
    def __init__(self, side_effect):
        self.calls = []
        self.side_effect = side_effect

    def __call__(self, *args):
        self.calls.append(args)
        return self.side_effect(*args)


def _make_v5_ops():
    def _count_hist(ids, hist, n_logical):
        assert ids.numel() > 0, "lplb_count_hist requires ids.numel() > 0"
        hist.add_(1)

    def _finish_v5(ids, hist, hist_zero, *_rest):
        assert ids.numel() > 0, "lplb_relief_finish_v5 requires ids.numel() > 0"
        hist_zero.zero_()
        return torch.zeros_like(ids)

    return SimpleNamespace(
        lplb_count_hist=_FakeOp(side_effect=_count_hist),
        lplb_relief_finish_v5=_FakeOp(side_effect=_finish_v5),
    )


class _MockedOpsTestCase(unittest.TestCase):
    """Patch torch.ops._C_ascend with fakes for host-logic tests."""

    skip_when_real = False

    def setUp(self):
        if self.skip_when_real and _REAL_OPS:
            self.skipTest("mocked-operator test; the real device path is covered on NPU")
        self._ops = _make_v5_ops()
        patcher = patch.object(torch.ops, "_C_ascend", self._ops, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)


def _planner(**overrides):
    cfg = SimpleNamespace(lplb_min_tokens=0)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return LplbPlanner(cfg)


def _make_relief_planner(min_tokens: int = 256) -> LplbPlanner:
    """Planner with layer 0 armed the fixed-buffer way: an active relief plan
    backed by fixed relief buffers (``plan_meta`` included)."""
    planner = _planner(lplb_min_tokens=min_tokens)
    planner._graph_possible = True
    planner._npu_avail = torch.zeros(1, dtype=torch.int32)
    planner.tables[0] = SimpleNamespace(n_logical=N_LOGICAL, ep_size=8)
    entries, moves, n_weights, plan, tbl = _ring_plan(8, N_LOGICAL, list(range(16)), extra_copies=1)
    planner._update_relief_fixed_bufs(0, plan, tbl, 8, n_weights, entries, moves, N_LOGICAL, torch.device("cpu"))
    planner._relief_plans.add(0)
    return planner


def _ring_plan(ep_size: int, n_logical: int, dup_experts: list[int], extra_copies: int = 1):
    """Deterministic ring (rank_lists, phy_lists) -> plan encoding tuple."""
    slots_per_rank = (n_logical // ep_size) + 4
    rank_lists = []
    phy_lists = []
    for e in range(n_logical):
        r0 = e % ep_size
        rs = [r0]
        ps = [r0 * slots_per_rank + (e // ep_size)]
        if e in dup_experts:
            for c in range(1, extra_copies + 1):
                rc = (r0 + c) % ep_size
                rs.append(rc)
                ps.append(rc * slots_per_rank + (n_logical // ep_size) + c - 1)
        rank_lists.append(rs)
        phy_lists.append(ps)
    entries = sum(len(x) for x in rank_lists)
    moves = sum(len(x) * (len(x) - 1) // 2 for x in rank_lists)
    plan, tbl, n_weights = build_relief_plan_multi(rank_lists, phy_lists, ep_size, 4)
    return entries, moves, n_weights, plan, tbl


def _make_fixed_planner():
    planner = _make_relief_planner(min_tokens=0)
    return planner, planner._relief_bufs[0]


class TestMultiReplicaTables(unittest.TestCase):
    def test_k_boundaries(self):
        # one expert each with 0/1/2/3/4/5 replicas + single-replica fillers
        groups = {0: [0], 1: [1], 2: [2, 3], 3: [4, 5, 6], 4: [7, 0, 1, 2], 5: [3, 4, 5, 6, 7]}
        for e in range(6, N_SMALL):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups, N_SMALL, SLOTS_SMALL)
        t = build_layer_tables(G, log2phy, SLOTS_SMALL, _l2p_of(gem, SLOTS_SMALL, G))
        self.assertEqual(t.n_replica_groups, 4)
        self.assertEqual(t.max_k, 5)


class TestBuildLayerTablesTruth(unittest.TestCase):
    def setUp(self):
        self.l2p, self.log2phy = _hot_case()

    def test_intra_rank_duplicates_preserved(self):
        t = build_layer_tables(G, self.log2phy, SLOTS_RING, self.l2p)
        self.assertEqual(t.max_k, 9)
        self.assertEqual(t.n_replica_groups, 2)
        for e in (0, 1):
            lo, hi = int(t.replica_start[e]), int(t.replica_start[e + 1])
            self.assertEqual(hi - lo, 9)
            phys = t.replica_phy[lo:hi].tolist()
            truth = sorted(v for v in self.l2p[e].tolist() if v >= 0)
            self.assertEqual(phys, truth)  # the intra-rank duplicate slot survives
            for phy, rank in zip(phys, t.replica_rank[lo:hi].tolist()):
                self.assertEqual(phy // SLOTS_RING, rank)  # decoded with the true stride

    def test_truth_args_required(self):
        # slots_per_rank and l2p_full are hard requirements of the truth
        # builder: the [R,E] map alone cannot express intra-rank duplicates
        with self.assertRaises(TypeError):
            build_layer_tables(G, self.log2phy, l2p_full=self.l2p)


class TestReliefPlanMulti(unittest.TestCase):
    def test_plan_encoding_invariants(self):
        rank_lists, phy_lists = mixed_lists()
        plan, tbl, nw = build_relief_plan_multi(rank_lists, phy_lists, G, MAXD)
        T = sum(len(r) for r in rank_lists)
        M = sum(len(r) * (len(r) - 1) // 2 for r in rank_lists if len(r) >= 2)
        self.assertEqual(nw, sum(len(r) for r in rank_lists if len(r) >= 2))
        self.assertEqual(plan.numel(), (E + 1) + 2 * T + 2 * M)
        self.assertEqual(plan.dtype, torch.int32)
        start = plan[: E + 1].tolist()
        self.assertTrue(all(b > a for a, b in zip(start, start[1:])))
        self.assertEqual((start[0], start[-1]), (0, T))
        slots = [v for v in plan[E + 1 + T : E + 1 + 2 * T].tolist() if v >= 0]
        self.assertEqual(len(slots), len(set(slots)))  # weight slots unique
        self.assertTrue(all(0 <= v < nw for v in slots))
        moves = plan[E + 1 + 2 * T :].tolist()
        self.assertEqual(len(moves), 2 * M)
        self.assertTrue(all(0 <= v < T for v in moves))
        for e, ranks in enumerate(rank_lists):  # K=1 entries carry slot = -1
            if len(ranks) == 1:
                self.assertEqual(plan[E + 1 + T + start[e]].item(), -1)

    def test_error_paths(self):
        rl, pl = mixed_lists()
        with self.assertRaises(ValueError):
            build_relief_plan_multi(rl[:-1], pl, G, MAXD)  # mismatched lengths
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[]] + rl[1:], [[]] + pl[1:], G, MAXD)  # k=0
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[0, 0]] + rl[1:], [[0, 5]] + pl[1:], G, MAXD)  # duplicate rank
        with self.assertRaises(ValueError):
            build_relief_plan_multi([[G]] + rl[1:], [[G * 5]] + pl[1:], G, MAXD)  # rank out of bounds


class TestPlannerReliefContract(unittest.TestCase):
    def setUp(self):
        self.l2p, self.log2phy = _hot_case()
        self.cfg = SimpleNamespace(lplb_min_tokens=0)

    def test_missing_truth_raises(self):
        planner = LplbPlanner(self.cfg)
        with self.assertRaises(RuntimeError):
            planner.update_layer_tables(0, G, self.log2phy.clone())

    def test_relief_group_lists_composition(self):
        """Truth tables -> _relief_group_lists -> kernel plan builder; a
        swapped (phys, ranks) unpack corrupts the kernel table."""
        planner = LplbPlanner(self.cfg)
        planner.update_layer_tables(0, G, self.log2phy.clone(), l2p_full=self.l2p, slots_per_rank=SLOTS_RING)
        t = planner.tables[0]
        self.assertEqual(t.max_k, 9)

        def check(hist):
            planner._last_hist.clear()
            if hist is not None:
                planner._last_hist[0] = hist
            rank_lists, phy_lists, entries, moves = planner._relief_group_lists(t, 0)
            self.assertEqual(len(rank_lists), N_LOGICAL)
            for e, (ranks, phys) in enumerate(zip(rank_lists, phy_lists)):
                lo, hi = int(t.replica_start[e]), int(t.replica_start[e + 1])
                self.assertTrue(all(0 <= r < G for r in ranks), (e, ranks))
                for phy, rank in zip(phys, ranks):
                    self.assertEqual(phy // SLOTS_RING, rank, (e, phys, ranks))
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
            self.assertEqual(tbl[7].tolist(), [len(r) for r in rank_lists])
            return entries, moves

        # hist on (load-aware path): both K=9 groups go through selection
        planner.pruned_load_aware = 0
        entries, moves = check(torch.arange(1, N_LOGICAL + 1, dtype=torch.float32))
        self.assertEqual(planner.pruned_load_aware, 2)
        self.assertEqual(entries, (N_LOGICAL - 2) + 2 * 4)  # 126 K=1 + 2 groups pruned to 4
        self.assertEqual(moves, 2 * (4 * 3 // 2))
        check(None)  # round-robin fallback (first build at boot) is equally clean


class TestEplbConfig(unittest.TestCase):
    def tearDown(self):
        clear_ascend_config()

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_min_tokens=-1)
        with self.assertRaises(ValueError):
            EplbConfig(mode="static", enable_lplb=True)
        cfg = EplbConfig(mode="dynamic", enable_lplb=True)
        self.assertEqual(cfg.lplb_min_tokens, 2048)

    def test_from_additional_config(self):
        cfg = EplbConfig.from_additional_config({"enable_lplb": True})
        self.assertTrue(cfg.enable_lplb)


class TestUbMirror(unittest.TestCase):
    def test_formula_and_legal_geometries(self):
        self.assertEqual(_relief_ub_bytes(128, 8, 160, 240, 96), 6864)
        # worst legal footprint stays inside the 160 KiB budget
        worst = max(
            _relief_ub_bytes(e, ep, 4 * e, 16 * e, 4 * e) for e in (128, 256, 512) for ep in (2, 4, 8, 16, 32, 64)
        )
        self.assertLessEqual(worst, 160 * 1024)


class TestV5FastPath(_MockedOpsTestCase):
    skip_when_real = True

    def setUp(self):
        super().setUp()
        self.planner, self.bufs = _make_fixed_planner()
        self.ids = torch.zeros(64, 8, dtype=torch.int32)

    def test_ping_pong_and_args(self):
        p = self.planner
        out = p.redirect(0, self.ids, False, None)
        self.assertIsNotNone(out)
        bufs = p._relief_bufs[0]
        self.assertEqual(bufs["h0"].numel(), N_LOGICAL)
        self.assertEqual(bufs["h0"].dtype, torch.int32)
        self.assertEqual(bufs["weights"].numel(), bufs["max_weights"])
        self.assertEqual(bufs["weights"].dtype, torch.float32)
        self.assertIsNot(bufs["h0"].data_ptr(), bufs["h1"].data_ptr())
        self.assertEqual(bufs["flip"], 1)  # toggled by the first call
        args = torch.ops._C_ascend.lplb_relief_finish_v5.calls[0]
        self.assertIs(args[0], self.ids)  # (ids, hist, hist_zero, tbl8, plan, weights, avail, ...)
        self.assertIs(args[1], bufs["h0"])
        self.assertIs(args[2], bufs["h1"])
        self.assertIs(args[3], bufs["tbl8"])
        self.assertIs(args[4], bufs["plan"])
        self.assertIs(args[5], bufs["weights"])
        self.assertIs(args[6], p._npu_avail)
        self.assertEqual(args[7:12], (8, bufs["max_weights"], bufs["max_entries"], bufs["max_moves"], 3))
        self.assertIs(args[12], bufs["meta"])  # plan_meta is a required arg
        p.redirect(0, self.ids, False, None)
        args = torch.ops._C_ascend.lplb_relief_finish_v5.calls[1]
        self.assertIs(args[1], bufs["h1"])
        self.assertIs(args[2], bufs["h0"])
        self.assertEqual(bufs["flip"], 0)

    def test_missing_or_mismatched_fixed_buffers_fall_back_to_static(self):
        # no fixed buffers behind the relief plan -> graceful None, no kernel
        p = self.planner
        p._relief_bufs.pop(0)
        self.assertIsNone(p.redirect(0, self.ids, False, None))
        self.assertEqual(p.gate_reject.get("no_fixed_bufs"), 1)
        self.assertEqual(len(self._ops.lplb_count_hist.calls), 0)
        self.assertEqual(len(self._ops.lplb_relief_finish_v5.calls), 0)
        # stale geometry (the device/width mismatch corner) -> same clean fallback
        p2, _ = _make_fixed_planner()
        p2.tables[0] = SimpleNamespace(n_logical=N_LOGICAL + 8, ep_size=8)
        self.assertIsNone(p2.redirect(0, self.ids, False, None))
        self.assertEqual(p2.gate_reject.get("no_fixed_bufs"), 1)


class TestEpUnlockPlans(unittest.TestCase):
    """Relief plans build host-side for any EP size >= 2."""

    def _build(self, g_size, n_logical, slots, n_replica):
        p = _planner()
        global_map, log2phy = _ring_case(g_size, n_logical, slots, n_replica)
        p.update_layer_tables(0, g_size, log2phy, _l2p_of(global_map, slots), slots)
        tables = p.tables.get(0)
        self.assertIsNotNone(tables, "tables must be built on CPU (host side)")
        self.assertGreater(tables.n_replica_groups, 0)
        rank_lists, phy_lists, entries, moves = p._relief_group_lists(tables, 0)
        plan, tbl, n_weights = build_relief_plan_multi(rank_lists, phy_lists, g_size, 4)
        self.assertEqual(plan.numel(), n_logical + 1 + 2 * entries + 2 * moves)
        self.assertEqual(tbl.shape, (8, n_logical))
        self.assertLessEqual(_relief_ub_bytes(n_logical, g_size, entries, moves, n_weights), 160 * 1024)
        return tables, entries

    def test_ep4_ring_builds(self):
        tables, entries = self._build(4, N_LOGICAL, 34, 16)
        self.assertEqual(tables.ep_size, 4)
        self.assertEqual(entries, N_LOGICAL + 16)  # one copy edge per duplicated expert

    def test_ep32_dsv4_scale_builds(self):
        tables, _ = self._build(32, 256, 10, 64)
        self.assertEqual(tables.ep_size, 32)
        self.assertEqual(tables.n_logical, 256)


class TestFixedCapacityAndInPlaceRefresh(unittest.TestCase):
    def test_inplace_refresh_keeps_identical_data_ptrs_across_varying_placements(self):
        planner = LplbPlanner(SimpleNamespace(lplb_min_tokens=0))
        dev = torch.device("cpu")
        # K=2 refresh, then a K=4 refresh with much larger entries/moves/
        # n_weights, then a K=1 zero-redundancy refresh: same buffers
        e1, m1, nw1, p1, t1 = _ring_plan(8, N_LOGICAL, list(range(16)), extra_copies=1)
        b1 = planner._update_relief_fixed_bufs(0, p1, t1, 8, nw1, e1, m1, N_LOGICAL, dev)
        ptrs = {k: b1[k].data_ptr() for k in ("h0", "h1", "weights", "plan", "tbl8", "meta")}
        self.assertEqual(b1["meta"].tolist(), [e1, m1, nw1, 8])
        e2, m2, nw2, p2, t2 = _ring_plan(8, N_LOGICAL, list(range(40, 64)), extra_copies=3)
        self.assertNotEqual((e1, m1, nw1), (e2, m2, nw2))
        b2 = planner._update_relief_fixed_bufs(0, p2, t2, 8, nw2, e2, m2, N_LOGICAL, dev)
        self.assertIs(b2, b1)
        for k, ptr in ptrs.items():
            self.assertEqual(b2[k].data_ptr(), ptr, f"buffer {k} reallocated on placement refresh")
        self.assertEqual(b2["meta"].tolist(), [e2, m2, nw2, 8])
        self.assertTrue(torch.equal(b2["plan"][: p2.numel()], p2))
        e3, m3, nw3, p3, t3 = _ring_plan(8, N_LOGICAL, [], extra_copies=0)
        self.assertEqual((e3, m3, nw3), (N_LOGICAL, 0, 0))
        b3 = planner._update_relief_fixed_bufs(0, p3, t3, 8, nw3, e3, m3, N_LOGICAL, dev)
        self.assertIs(b3, b1)
        for k, ptr in ptrs.items():
            self.assertEqual(b3[k].data_ptr(), ptr, f"buffer {k} reallocated on K=1 refresh")
        self.assertEqual(b3["meta"].tolist(), [N_LOGICAL, 0, 0, 8])


class TestGraphCaptureRedirect(_MockedOpsTestCase):
    def _run_lplb_redirect(self, planner, ids, capturing: bool):
        ep_group = SimpleNamespace(device_group="ep_pg")
        layer = SimpleNamespace(eplb_layer_index=0, moe_config=SimpleNamespace(ep_group=ep_group))
        old_planner = planner_mod._PLANNER
        old_extra = planner_mod._EXTRA_CTX
        planner_mod._PLANNER = planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.MC2)
        try:
            with (
                patch.object(planner_mod, "_is_graph_capturing", return_value=capturing),
                patch.object(planner_mod, "get_forward_context", side_effect=AssertionError("no ctx")),
            ):
                return planner_mod.lplb_redirect(layer, ids, False)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_extra

    def test_gate_rejects_graph_capture(self):
        planner, _ = _make_fixed_planner()
        ids = torch.zeros(32, 8, dtype=torch.int32)
        out = self._run_lplb_redirect(planner, ids, capturing=True)
        self.assertIsNone(out)
        self.assertEqual(planner.gate_reject.get("graph_capture"), 1)
        self.assertEqual(len(self._ops.lplb_count_hist.calls), 0)
        self.assertEqual(len(self._ops.lplb_relief_finish_v5.calls), 0)


class TestDpAttentionConfig(unittest.TestCase):
    def tearDown(self):
        clear_ascend_config()

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_ascend_config_allows_lplb_with_dp_attention(self, _mock_check):
        from vllm.config import VllmConfig

        clear_ascend_config()
        vc = VllmConfig()
        vc.parallel_config.data_parallel_size = 2
        vc.parallel_config.enable_eplb = True
        vc.additional_config = {"eplb_config": {"enable_lplb": True}}
        ascend_cfg = init_ascend_config(vc)
        self.assertTrue(ascend_cfg.eplb_config.enable_lplb)
        self.assertEqual(ascend_cfg.eplb_config.lplb_min_tokens, 2048)


class TestDpAttentionMinTokensGate(unittest.TestCase):
    def test_cross_rank_gate_agrees_when_ranks_straddle_min_tokens(self):
        planner = _make_relief_planner(min_tokens=256)
        recorded_ranks = []

        def _fake_redirect(layer_id, topk_ids, need_all_reduce, ep_group):
            recorded_ranks.append((topk_ids.shape[0], need_all_reduce))
            return None if topk_ids.numel() == 0 else topk_ids

        planner.redirect = _fake_redirect  # type: ignore[method-assign]
        ep_group = SimpleNamespace(device_group="ep_pg")
        layer = SimpleNamespace(eplb_layer_index=0, moe_config=SimpleNamespace(ep_group=ep_group))
        # ranks 4096/128/0 tokens: global sum 4224 >= 256 -> ALL ranks pass
        dp_ctx = SimpleNamespace(
            dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([4096, 128, 0], dtype=torch.int32))
        )
        old_planner = planner_mod._PLANNER
        old_extra = planner_mod._EXTRA_CTX
        planner_mod._PLANNER = planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.MC2)
        try:
            with patch.object(planner_mod, "get_forward_context", return_value=dp_ctx):
                r0 = planner_mod.lplb_redirect(layer, torch.zeros(4096, 8, dtype=torch.int32), False)
                r1 = planner_mod.lplb_redirect(layer, torch.zeros(128, 8, dtype=torch.int32), False)
                r2 = planner_mod.lplb_redirect(layer, torch.empty(0, 8, dtype=torch.int32), False)
            self.assertIsNotNone(r0)
            self.assertIsNotNone(r1)
            self.assertIsNone(r2)
            self.assertEqual(recorded_ranks, [(4096, True), (128, True), (0, True)])
            self.assertEqual(planner.gate_reject.get("min_tokens", 0), 0)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_extra


class TestDpAttentionEmptyBatchCollective(_MockedOpsTestCase):
    def test_v5_empty_batch_joins_all_reduce_and_preserves_ping_pong_zero_invariant(self):
        planner = _make_relief_planner(min_tokens=0)
        ep_group = SimpleNamespace(device_group="ep_pg")
        ar_inputs = []
        ar_groups = []

        def _fake_all_reduce(tensor, group=None):
            ar_inputs.append(tensor.clone())
            ar_groups.append(group)
            tensor.add_(7)  # simulate peer rank contributions

        non_empty = torch.zeros(16, 8, dtype=torch.int32)
        empty = torch.empty(0, 8, dtype=torch.int32)

        with patch.object(planner_mod.dist, "all_reduce", side_effect=_fake_all_reduce):
            # non-empty: populates h0 -> all_reduce -> finish zeroes h1
            out1 = planner.redirect(0, non_empty, True, ep_group)
            self.assertIsNotNone(out1)
            self.assertEqual(len(torch.ops._C_ascend.lplb_count_hist.calls), 1)
            self.assertEqual(len(torch.ops._C_ascend.lplb_relief_finish_v5.calls), 1)
            self.assertTrue(torch.all(ar_inputs[0] == 1))

            # empty local batch: joins all_reduce with zeros, skips the
            # kernels, caches the global hist, zeroes the next ping-pong slot
            out2 = planner.redirect(0, empty, True, ep_group)
            self.assertIsNone(out2)
            self.assertEqual(len(torch.ops._C_ascend.lplb_count_hist.calls), 1)
            self.assertEqual(len(torch.ops._C_ascend.lplb_relief_finish_v5.calls), 1)
            self.assertEqual(ar_inputs[1].shape, (N_LOGICAL,))
            self.assertTrue(torch.all(ar_inputs[1] == 0))
            self.assertTrue(torch.all(planner._last_hist[0] == 7))
            bufs = planner._relief_bufs[0]
            self.assertTrue(torch.all(bufs[f"h{bufs['flip']}"] == 0))

        self.assertEqual(ar_groups, ["ep_pg", "ep_pg"])


class TestPlannerLayerBinding(unittest.TestCase):
    """P1-3: binding layers through AscendEplbLayerState isolates the target
    model's planner tables from draft models and rebuilt models."""

    def setUp(self):
        self._saved_planner = planner_mod._PLANNER
        planner_mod._PLANNER = None

    def tearDown(self):
        planner_mod._PLANNER = self._saved_planner

    @staticmethod
    def _layer_states(global_map, slots_per_rank, n_layers):
        """``AscendEplbLayerState`` objects + planner views over one placement."""
        l2p = _l2p_of(global_map, slots_per_rank)
        states, views = [], []
        for _ in range(n_layers):
            state = AscendEplbLayerState()
            state.logical_to_physical_map = l2p.clone()
            state.local_expert_count = slots_per_rank
            states.append(state)
            views.append(_LplbMainLayerView(state))
        return states, views

    def _ring(self):
        global_map, _ = _ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)
        with patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)):
            states, views = self._layer_states(global_map, SLOTS_RING, 2)
        return global_map, states, views

    def test_target_layers_bound_draft_routers_stay_static(self):
        _, t_states, t_views = self._ring()
        with patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)):
            d_state = AscendEplbLayerState()
            d_state.logical_to_physical_map = _l2p_of(_ring_case(G, N_LOGICAL, SLOTS_RING, 0)[0], SLOTS_RING)
            d_state.local_expert_count = SLOTS_RING
        planner = planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), t_views)
        self.assertEqual([s._lplb_layer_idx for s in t_states], [0, 1])
        self.assertTrue(all(s._lplb_planner is planner for s in t_states))
        self.assertIsNone(getattr(d_state, "_lplb_planner", None))  # never enumerated
        # router views resolve through the router's own eplb_state object
        ep = SimpleNamespace(device_group="ep_pg")
        self.assertEqual(_LplbRouterLayerView(SimpleNamespace(eplb_state=t_states[0]), ep).eplb_layer_index, 0)
        self.assertEqual(_LplbRouterLayerView(SimpleNamespace(eplb_state=t_states[1]), ep).eplb_layer_index, 1)
        self.assertEqual(_LplbRouterLayerView(SimpleNamespace(eplb_state=d_state), ep).eplb_layer_index, -1)

    def test_draft_refresh_never_overwrites_target_tables(self):
        _, t_states, t_views = self._ring()
        planner = planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), t_views)
        before = {i: t.replica_phy.clone() for i, t in planner.tables.items()}
        no_dup_map = _ring_case(G, N_LOGICAL, SLOTS_RING, 0)[0]
        with patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)):
            d_state = AscendEplbLayerState()
            d_state.logical_to_physical_map = _l2p_of(no_dup_map, SLOTS_RING)
            d_state.local_expert_count = SLOTS_RING
        empty_state = AscendEplbLayerState()  # placement never initialized
        draft_layers = [SimpleNamespace(eplb_state=d_state), SimpleNamespace(eplb_state=empty_state)]
        draft_model_state = SimpleNamespace(model=SimpleNamespace(moe_layers=draft_layers))
        with (
            patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)),
            patch.object(AscendEplbLayerState, "refresh_expert_replica_routing_table", lambda self: None),
        ):
            refresh_model_routing_tables(draft_model_state)
        self.assertEqual(sorted(planner.tables), [0, 1])  # target tables untouched
        for i, phy in before.items():
            self.assertTrue(torch.equal(planner.tables[i].replica_phy, phy))
        # positive control: a bound target layer refresh flows through
        t_states[0].logical_to_physical_map = _l2p_of(no_dup_map, SLOTS_RING)
        target_layers = [SimpleNamespace(eplb_state=s) for s in t_states]
        target_model_state = SimpleNamespace(model=SimpleNamespace(moe_layers=target_layers))
        with (
            patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)),
            patch.object(AscendEplbLayerState, "refresh_expert_replica_routing_table", lambda self: None),
        ):
            refresh_model_routing_tables(target_model_state, layer_idx=0)
        self.assertNotIn(0, planner.tables)  # no duplicates left -> static binding
        self.assertIn(1, planner.tables)

    def test_model_rebuild_binds_new_states_stales_old_routers(self):
        global_map, a_states, a_views = self._ring()
        with patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)):
            b_states, b_views = self._layer_states(global_map, SLOTS_RING, 2)
        planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), a_views)
        new_planner = planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), b_views)
        self.assertIs(planner_mod.get_lplb_planner(), new_planner)
        self.assertEqual([s._lplb_layer_idx for s in b_states], [0, 1])
        self.assertTrue(all(s._lplb_planner is new_planner for s in b_states))
        ep = SimpleNamespace(device_group="ep_pg")
        stale = _LplbRouterLayerView(SimpleNamespace(eplb_state=a_states[0]), ep)
        self.assertEqual(stale.eplb_layer_index, -1)  # old routers never reach new tables
        self.assertEqual(_LplbRouterLayerView(SimpleNamespace(eplb_state=b_states[1]), ep).eplb_layer_index, 1)
        ids = torch.zeros(4, 8, dtype=torch.int32)
        self.assertIsNone(new_planner.redirect(stale.eplb_layer_index, ids, False, None))


class TestSequenceParallelTokenGate(unittest.TestCase):
    def test_sp_sharded_local_tokens_use_global_dp_metadata_count(self):
        """dp_size=1 with sequence parallelism: the local SP shard holds 512
        tokens but dp_metadata carries the full 4096-token global count, so the
        gate must engage LPLB rather than fall back on the local count."""
        planner = _make_relief_planner(min_tokens=2048)
        engaged = []

        def _fake_redirect(layer_id, topk_ids, need_all_reduce, ep_group):
            engaged.append((layer_id, topk_ids.shape[0]))
            return topk_ids

        planner.redirect = _fake_redirect  # type: ignore[method-assign]
        ep_group = SimpleNamespace(device_group="ep_pg")
        layer = SimpleNamespace(eplb_layer_index=0, moe_config=SimpleNamespace(ep_group=ep_group))
        dp_ctx = SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([4096])))
        old_planner = planner_mod._PLANNER
        old_extra = planner_mod._EXTRA_CTX
        planner_mod._PLANNER = planner
        planner_mod._EXTRA_CTX = SimpleNamespace(moe_comm_type=MoECommType.MC2)
        try:
            with patch.object(planner_mod, "get_forward_context", return_value=dp_ctx):
                planner_mod.lplb_redirect(layer, torch.zeros(512, 8, dtype=torch.int32), False)
        finally:
            planner_mod._PLANNER = old_planner
            planner_mod._EXTRA_CTX = old_extra
        self.assertEqual(engaged, [(0, 512)])
        self.assertEqual(planner.gate_reject.get("min_tokens", 0), 0)


class TestKernelFailFast(_MockedOpsTestCase):
    skip_when_real = True

    @staticmethod
    def _raising_op(message):
        def _boom(*_args):
            raise RuntimeError(message)

        return _boom

    def test_count_hist_error_fails_fast_with_layer_context(self):
        planner, _ = _make_fixed_planner()
        self._ops.lplb_count_hist.side_effect = self._raising_op("aclnnLplbCountHist inner failure")
        with self.assertRaises(RuntimeError) as ctx:
            planner.redirect(0, torch.zeros(64, 8, dtype=torch.int32), False, None)
        message = str(ctx.exception)
        self.assertIn("layer 0", message)
        self.assertIn("ep_size=8", message)
        self.assertIn("tokens=64", message)
        self.assertIn("inner failure", message)
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)

    def test_relief_finish_error_fails_fast_with_layer_context(self):
        planner, _ = _make_fixed_planner()
        self._ops.lplb_relief_finish_v5.side_effect = self._raising_op("aclnnLplbReliefFinish inner failure")
        with self.assertRaises(RuntimeError) as ctx:
            planner.redirect(0, torch.zeros(64, 8, dtype=torch.int32), False, None)
        message = str(ctx.exception)
        self.assertIn("layer 0", message)
        self.assertIn("ep_size=8", message)
        self.assertIn("tokens=64", message)
        self.assertIn("inner failure", message)
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)
        self.assertEqual(len(self._ops.lplb_count_hist.calls), 1)  # count ran first


class TestStartupReadinessSummary(unittest.TestCase):
    """P2-2: one startup summary; degradation is never silent."""

    def setUp(self):
        self._saved_planner = planner_mod._PLANNER
        planner_mod._PLANNER = None

    def tearDown(self):
        planner_mod._PLANNER = self._saved_planner

    def _init_planner(self, global_map, slots_per_rank, kernels=True):
        with (
            patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)),
            patch.object(planner_mod, "kernel_available", return_value=kernels),
        ):
            l2p = _l2p_of(global_map, slots_per_rank)
            views = []
            for _ in range(2):
                state = AscendEplbLayerState()
                state.logical_to_physical_map = l2p.clone()
                state.local_expert_count = slots_per_rank
                views.append(_LplbMainLayerView(state))
            return planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), views)

    def test_active_layers_log_info_summary(self):
        global_map, _ = _ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)
        with self.assertLogs("vllm.logger", level="INFO") as logs:
            planner = self._init_planner(global_map, SLOTS_RING)
        self.assertIn("2/2 MoE layers active", "\n".join(logs.output))
        self.assertEqual(len(planner.tables), 2)

    def test_missing_kernels_log_warning_with_reason(self):
        global_map, _ = _ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)
        with self.assertLogs("vllm.logger", level="WARNING") as logs:
            self._init_planner(global_map, SLOTS_RING, kernels=False)
        joined = "\n".join(logs.output)
        self.assertIn("0/2 MoE layers active", joined)
        self.assertIn("unsupported_soc_or_ops_missing=2", joined)

    def test_unsupported_expert_count_logs_warning_with_reason(self):
        groups = {0: [0, 1], 1: [1, 2]}  # 12 logical experts: not a multiple of 8
        for e in range(2, 12):
            groups[e] = [e % G]
        gem, _ = make_map(groups, 12, SLOTS_SMALL)
        with self.assertLogs("vllm.logger", level="WARNING") as logs:
            self._init_planner(gem, SLOTS_SMALL)
        joined = "\n".join(logs.output)
        self.assertIn("0/2 MoE layers active", joined)
        self.assertIn("unsupported_expert_count=2", joined)


class TestKernelAvailability(_MockedOpsTestCase):
    """The packaged-SoC gate: A2 (ascend910b) and A3 (ascend910_93) only."""

    def test_supported_socs(self):
        for device_type, expected in (
            (AscendDeviceType.A2, True),
            (AscendDeviceType.A3, True),
            (AscendDeviceType._310P, False),
        ):
            with (
                patch.object(device_config, "get_ascend_device_type", return_value=device_type),
                self.subTest(device_type=device_type),
            ):
                self.assertIs(kernel_available(), expected)

    def test_missing_ops_disables_even_on_supported_soc(self):
        with (
            patch.object(device_config, "get_ascend_device_type", return_value=AscendDeviceType.A2),
            patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        ):
            self.assertFalse(kernel_available())


class _UntouchableDeviceMap(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise AssertionError(f"committed device map was read ({func.__name__})")


class TestSyncFreeHostRebuild(unittest.TestCase):
    def _bind(self, l2p, slots=SLOTS_RING):
        self.addCleanup(setattr, planner_mod, "_PLANNER", planner_mod._PLANNER)
        planner_mod._PLANNER = None
        st = AscendEplbLayerState()
        st.logical_to_physical_map, st.local_expert_count = l2p.clone(), slots
        ms = SimpleNamespace(model=SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=st)]))
        with patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)):
            return planner_mod.init_lplb_planner(SimpleNamespace(lplb_min_tokens=0), [_LplbMainLayerView(st)]), st, ms

    def _refresh(self, ms, host_map=None):
        with (
            patch.object(eplb_state_mod, "get_ep_group", return_value=SimpleNamespace(world_size=G)),
            patch.object(AscendEplbLayerState, "refresh_expert_replica_routing_table", lambda self: None),
        ):
            refresh_model_routing_tables(ms, 0, host_logical_to_physical_map=host_map)

    def test_host_rebuild_matches_legacy_without_device_read(self):
        cases = [
            _l2p_of(_ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)[0], SLOTS_RING),
            _hot_case()[0],
            _l2p_of(_ring_case(G, N_LOGICAL, SLOTS_RING, 0)[0], SLOTS_RING),
        ]
        for l2p in cases:
            leg, _, ms_l = self._bind(l2p)
            self._refresh(ms_l)
            host, st_h, ms_h = self._bind(l2p)
            st_h.logical_to_physical_map = l2p.clone().as_subclass(_UntouchableDeviceMap)
            self._refresh(ms_h, host_map=l2p.clone())
            self.assertEqual((sorted(leg.tables), leg._skip_reasons), (sorted(host.tables), host._skip_reasons))
            for lid, ref in leg.tables.items():
                got = host.tables[lid]
                self.assertEqual((ref.max_k, ref.n_replica_groups), (got.max_k, got.n_replica_groups))
                self.assertTrue(torch.equal(ref.replica_phy, got.replica_phy))
        _, st, ms = self._bind(cases[1])
        st.logical_to_physical_map = cases[1].clone().as_subclass(_UntouchableDeviceMap)
        with self.assertRaises(AssertionError):
            self._refresh(ms)

    def test_replay_skip_and_invalidation(self):
        l2p = _l2p_of(_ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)[0], SLOTS_RING)
        planner, st, ms = self._bind(l2p)
        before = planner.tables[0]
        with patch.object(planner_mod, "build_layer_tables", wraps=planner_mod.build_layer_tables) as built:
            self._refresh(ms, host_map=l2p.clone())
            self.assertEqual(built.call_count, 0)
            self.assertIs(planner.tables[0], before)
            moved = l2p.clone()
            moved[0, 1] = -1
            st.logical_to_physical_map = moved
            self._refresh(ms, host_map=moved.clone())
            self.assertEqual(built.call_count, 1)
        hot, _, ms_hot = self._bind(_hot_case()[0])
        hot._last_hist[0] = torch.arange(1, N_LOGICAL + 1, dtype=torch.float32)
        with patch.object(planner_mod, "build_layer_tables", wraps=planner_mod.build_layer_tables) as built:
            self._refresh(ms_hot, host_map=_hot_case()[0].clone())
            self.assertEqual(built.call_count, 1)
            hot._last_hist.clear()
            self._refresh(ms_hot, host_map=_hot_case()[0].clone())
            self.assertEqual(built.call_count, 1)

    def test_non_blocking_per_layer_staging(self):
        planner = _planner()
        e1, m1, nw1, p1, t1 = _ring_plan(8, N_LOGICAL, list(range(16)), extra_copies=1)
        e2, m2, nw2, p2, t2 = _ring_plan(8, N_LOGICAL, list(range(40, 64)), extra_copies=3)
        copies, real_copy = [], torch.Tensor.copy_

        def _spy(self, src, **kw):
            copies.append((self.data_ptr(), kw.get("non_blocking", False)))
            return real_copy(self, src, **kw)

        with patch.object(torch.Tensor, "copy_", _spy):
            b0 = planner._update_relief_fixed_bufs(0, p1, t1, 8, nw1, e1, m1, N_LOGICAL, torch.device("cpu"))
            b1 = planner._update_relief_fixed_bufs(1, p2, t2, 8, nw2, e2, m2, N_LOGICAL, torch.device("cpu"))
        ptrs = {b[k].data_ptr() for b in (b0, b1) for k in ("plan", "tbl8", "meta")}
        self.assertEqual([nb for p, nb in copies if p in ptrs], [True] * 6)
        self.assertTrue(torch.equal(b0["plan"][: p1.numel()], p1) and torch.equal(b0["tbl8"], t1))
        s0, s1 = planner._h2d_staging[0], planner._h2d_staging[1]
        self.assertTrue(all(s0[k].data_ptr() != s1[k].data_ptr() for k in ("plan", "tbl8", "meta")))
        before = {k: v.data_ptr() for k, v in s0.items()}
        planner._update_relief_fixed_bufs(0, p1, t1, 8, nw1, e1, m1, N_LOGICAL, torch.device("cpu"))
        self.assertEqual({k: v.data_ptr() for k, v in planner._h2d_staging[0].items()}, before)

    def test_async_commit_forwards_host_map(self):
        from vllm_ascend.patch.platform import patch_eplb as patch_eplb_mod

        host_l2p, got = _l2p_of(_ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)[0], SLOTS_RING), []
        ms = SimpleNamespace(
            model=SimpleNamespace(model_name="target", num_moe_layers=1),
            communicator=SimpleNamespace(),
            pending_result=patch_eplb_mod._AscendAsyncLayerResult(
                layer_idx=0,
                new_physical_to_logical_map=None,
                new_logical_to_physical_map=host_l2p,
                new_logical_replica_count=None,
                transfer_metadata=None,
                consumed_event=SimpleNamespace(record=lambda *a, **kw: None),
                is_last_result=True,
            ),
        )
        wrapped = patch_eplb_mod._wrap_move_to_workspace(lambda model_state, ep_rank: self.fail("must use Ascend path"))
        with (
            patch.object(
                patch_eplb_mod,
                "_move_changed_layer_to_workspace",
                lambda m, r: (
                    m.pending_result.consumed_event.record(),
                    setattr(m, "pending_result", None),
                ),
            ),
            patch.object(
                patch_eplb_mod,
                "refresh_model_routing_tables",
                lambda m, i, host_logical_to_physical_map=None: got.append((i, host_logical_to_physical_map)),
            ),
        ):
            self.assertIsNone(wrapped(model_state=ms, ep_rank=0))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][0], 0)
        self.assertIs(got[0][1], host_l2p)


class TestReliefRedirect(unittest.TestCase):
    """End-to-end relief arm on device (needs NPU + the extension)."""

    def setUp(self):
        if not (torch.npu.is_available() and kernel_available()):
            self.skipTest("requires an NPU and the in-tree lplb operators")
        torch.manual_seed(20261130)
        self.device = torch.device("npu:0")
        torch.npu.set_device(self.device)
        global_map, log2phy = _ring_case(G, N_LOGICAL, SLOTS_RING, N_REPLICA_RING)
        self.global_map = global_map.to(self.device)
        self.log2phy = log2phy.to(self.device)
        self.planner = LplbPlanner(SimpleNamespace(lplb_min_tokens=0))
        # the relief arm needs the placement truth: derive an l2p view from
        # the ring map (every expert 1-2 instances here)
        l2p = torch.full((N_LOGICAL, 2), -1, dtype=torch.int64, device=self.device)
        for e in range(N_LOGICAL):
            cols = [r for r in range(G) if int(self.global_map[r, e]) >= 0]
            for j, r in enumerate(sorted(cols)):
                l2p[e, j] = r * SLOTS_RING + int(self.global_map[r, e])
        layer = SimpleNamespace(
            ep_size=G,
            log2phy=self.log2phy.clone(),
            get_log2phy_map=lambda: self.log2phy.clone(),
            lplb_slots_per_rank=SLOTS_RING,
            lplb_l2p_full=l2p,
        )
        self.planner.build_all_layers([layer])
        self.n_logical = N_LOGICAL
        self.assertTrue(self.planner._relief_plans, "the relief plan must be built for this placement")

    def _true_instances(self):
        return [
            sorted(
                int(r * SLOTS_RING + self.global_map[r, e].item()) for r in range(G) if int(self.global_map[r, e]) >= 0
            )
            for e in range(self.n_logical)
        ]

    def test_redirect_lands_on_own_instances(self):
        true = self._true_instances()
        dup_experts = [e for e in range(self.n_logical) if len(true[e]) == 2]
        self.assertTrue(dup_experts)
        hot = dup_experts[0]
        others = torch.randint(0, self.n_logical - 1, (256, 6))
        others[others >= hot] += 1
        topk_ids = torch.cat([torch.full((128, 6), hot, dtype=torch.int64), others]).to(self.device)
        out = self.planner.redirect(0, topk_ids.to(torch.int32), need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        for logical, physical in zip(topk_ids.reshape(-1).tolist(), out.reshape(-1).cpu().tolist()):
            self.assertIn(physical, true[logical], f"expert {logical} landed on physical {physical}")
        flat_hot = out.reshape(-1)[topk_ids.reshape(-1).to(self.device) == hot]
        hot_true = true[hot]
        self.assertEqual(len(flat_hot), 128 * 6)
        for physical in flat_hot.cpu().tolist():
            self.assertIn(physical, hot_true)
        # the integer move-half split moves mass on any gap > 1
        self.assertTrue(all(p in flat_hot.cpu().tolist() for p in hot_true), "both instances must carry load")

    def test_redirect_deterministic(self):
        g = torch.Generator().manual_seed(4)
        topk = torch.randint(0, self.n_logical, (256, 8), generator=g).to(self.device).to(torch.int32)
        a = self.planner.redirect(0, topk, False, None)
        b = self.planner.redirect(0, topk, False, None)
        self.assertIsNotNone(a)
        self.assertTrue(torch.equal(a, b), "redirect must be bitwise deterministic")


if __name__ == "__main__":
    unittest.main()
