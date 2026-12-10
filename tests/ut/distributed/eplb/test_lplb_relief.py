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
"""Unit tests for the relief solver arm (lplb_relief_finish_multi).

The plan encoding and the host-side composition are covered by
test_relief_plan_multi.py and test_lplb_placement_truth.py; this file
covers:
- EplbConfig validation of the relief knobs (CPU)
- the end-to-end relief arm on device (NPU-gated): every routed token
  lands on a real instance of its logical expert, a hot expert's tokens
  spread over both of its instances (the integer move-half split moves
  mass whenever the load gap exceeds one unit), and identical inputs
  redirect bitwise-identically (AllGather determinism prerequisite).
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.distributed.eplb.lplb.npu_solve import kernel_available

G_RING, N_RING, SLOTS_RING, N_REPLICA_RING = 8, 128, 18, 16


def _ring_case(g_size, n_logical, slots_per_rank, n_replica):
    """Deterministic ring placement: origin e -> (rank e%G, slot e//G);
    the first n_replica experts are copied to the high redundant slots
    of the next rank.  Returns (global_map, log2phy)."""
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


class TestReliefConfig(unittest.TestCase):
    def test_relief_passes_must_be_positive(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_route_solver="relief", lplb_relief_passes=0)

    def test_route_solver_choices(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_route_solver="lp")
        cfg = EplbConfig(mode="dynamic", enable_lplb=True, lplb_route_solver="relief")
        self.assertEqual(cfg.lplb_route_solver, "relief")

    def test_max_dup_range(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_max_dup=5)
        with self.assertRaises(ValueError):
            EplbConfig(mode="dynamic", enable_lplb=True, lplb_max_dup=1)
        cfg = EplbConfig(mode="dynamic", enable_lplb=True, lplb_max_dup=4)
        self.assertEqual(cfg.lplb_max_dup, 4)

    def test_enable_requires_redundant_placement(self):
        with self.assertRaises(ValueError):
            EplbConfig(mode="static", enable_lplb=True)


class TestReliefRedirect(unittest.TestCase):
    """End-to-end relief arm on device (needs NPU + the extension)."""

    def setUp(self):
        if not (torch.npu.is_available() and kernel_available()):
            self.skipTest("requires an NPU and the in-tree lplb operators")
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        torch.manual_seed(20261130)
        self.device = torch.device("npu:0")
        torch.npu.set_device(self.device)
        global_map, log2phy = _ring_case(G_RING, N_RING, SLOTS_RING, N_REPLICA_RING)
        self.global_map = global_map.to(self.device)
        self.log2phy = log2phy.to(self.device)
        cfg = SimpleNamespace(
            lplb_min_tokens=0,
            lplb_debug=False,
            lplb_route_solver="relief",
            lplb_max_dup=4,
            lplb_relief_passes=3,
        )
        self.planner = LplbPlanner(cfg)
        layer = SimpleNamespace(
            global_expert_map=self.global_map,
            log2phy=self.log2phy.clone(),
            get_log2phy_map=lambda: self.log2phy.clone(),
            lplb_slots_per_rank=SLOTS_RING,
        )
        # the relief arm needs the placement truth: derive an l2p view
        # from the ring map (every expert 1-2 instances, no intra-rank
        # duplicates in this case)
        l2p = torch.full((N_RING, 2), -1, dtype=torch.int64, device=self.device)
        for e in range(N_RING):
            cols = [r for r in range(G_RING) if int(self.global_map[r, e]) >= 0]
            for j, r in enumerate(sorted(cols)):
                l2p[e, j] = r * SLOTS_RING + int(self.global_map[r, e])
        layer.lplb_l2p_full = l2p
        self.planner.build_all_layers([layer])
        self.n_logical = N_RING
        self.assertTrue(self.planner._relief_plans, "the relief plan must be built for this placement")

    def _true_instances(self):
        return [
            sorted(
                int(r * SLOTS_RING + self.global_map[r, e].item())
                for r in range(G_RING)
                if int(self.global_map[r, e]) >= 0
            )
            for e in range(self.n_logical)
        ]

    def test_redirect_lands_on_own_instances(self):
        true = self._true_instances()
        # a hot duplicated expert plus uniform background traffic
        dup_experts = [e for e in range(self.n_logical) if len(true[e]) == 2]
        self.assertTrue(dup_experts)
        hot = dup_experts[0]
        others = torch.randint(0, self.n_logical - 1, (256, 6))
        others[others >= hot] += 1
        topk_ids = torch.cat(
            [
                torch.full((128, 6), hot, dtype=torch.int64),
                others,
            ]
        ).to(self.device)
        out = self.planner.redirect(0, topk_ids.to(torch.int32), need_all_reduce=False, ep_group=None)
        self.assertIsNotNone(out)
        for logical, physical in zip(topk_ids.reshape(-1).tolist(), out.reshape(-1).cpu().tolist()):
            self.assertIn(physical, true[logical], f"expert {logical} landed on physical {physical}")
        flat_hot = out.reshape(-1)[topk_ids.reshape(-1).to(self.device) == hot]
        hot_true = true[hot]
        self.assertEqual(len(flat_hot), 128 * 6)
        for physical in flat_hot.cpu().tolist():
            self.assertIn(physical, hot_true)
        # the integer move-half split moves mass on any gap > 1: a hot
        # expert with 768 tokens on two ranks must load both instances
        self.assertTrue(all(p in flat_hot.cpu().tolist() for p in hot_true), "both instances must carry load")

    def test_redirect_deterministic(self):
        g = torch.Generator().manual_seed(4)
        topk = torch.randint(0, self.n_logical, (256, 8), generator=g).to(self.device).to(torch.int32)
        a = self.planner.redirect(0, topk, False, None)
        b = self.planner.redirect(0, topk, False, None)
        self.assertIsNotNone(a)
        self.assertTrue(torch.equal(a, b), "redirect must be bitwise deterministic")

    def test_gj_arm_still_routes_this_placement(self):
        # the same ring placement is also served by the gj arm (K=2
        # everywhere): both arms must land on real instances
        from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

        cfg = SimpleNamespace(lplb_min_tokens=0, lplb_debug=False, lplb_route_solver="gj")
        planner = LplbPlanner(cfg)
        layer = SimpleNamespace(
            global_expert_map=self.global_map,
            log2phy=self.log2phy.clone(),
            get_log2phy_map=lambda: self.log2phy.clone(),
        )
        planner.build_all_layers([layer])
        self.assertTrue(planner._native_route_tables, "the gj route plan must be built for this placement")
        true = self._true_instances()
        g = torch.Generator().manual_seed(8)
        topk = torch.randint(0, self.n_logical, (256, 8), generator=g).to(self.device).to(torch.int32)
        out = planner.redirect(0, topk, False, None)
        self.assertIsNotNone(out)
        for logical, physical in zip(topk.reshape(-1).cpu().tolist(), out.reshape(-1).cpu().tolist()):
            self.assertIn(physical, true[logical])


if __name__ == "__main__":
    unittest.main()
