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
"""Persistent map-buffer regression (_map_bufs: ratio/ow).

The buffers remove the per-call alloc+Fill stall points of the map stage
(a blocking alloc can drain the device queue in slow phases).  Contract:
- repeated calls reuse the same buffer objects (no reallocation, no
  residual state -- every use overwrites in full)
- a table rebuild (placement refresh) invalidates the cached buffers:
  edge counts and shapes change with the new tables, stale shapes would
  feed the kernels out-of-bounds views

Tested directly through _ensure_map_bufs so the test runs on CPU; the
buffers' end-to-end consumption is covered by the NPU-gated route tests.
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.tables import FALLBACK_RATIO


def _placement_to_global_map(rank_slots, n_logical):
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _case():
    rank_slots = [
        [0, 1, 4],
        [2, 3, 4],
        [4, 5, 0],
        [6, 7, 2],
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _make_planner():
    planner = LplbPlanner(SimpleNamespace(lplb_min_tokens=0, lplb_debug=False))
    global_map, log2phy = _case()
    layers = [
        SimpleNamespace(
            global_expert_map=global_map.clone(),
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        )
        for _ in range(2)
    ]
    planner.build_all_layers(layers)
    return planner


class TestMapBufPersistence(unittest.TestCase):
    def test_repeated_calls_reuse_same_buffers(self):
        planner = _make_planner()
        device = torch.device("cpu")
        t0, t1 = planner.tables[0], planner.tables[1]
        a = planner._ensure_map_bufs(0, t0, device)
        b = planner._ensure_map_bufs(0, t0, device)
        self.assertIs(a, b, "unchanged tables must reuse the cached buffers")
        self.assertIs(planner._map_bufs[0], a)
        # shape/dtype/value contract
        self.assertEqual(a["ratio"].shape, (t0.n_logical,))
        self.assertEqual(a["ratio"].dtype, torch.float32)
        self.assertEqual(a["ow"].shape, (t0.ep_size * 2,))
        self.assertTrue(bool((a["ow"] == FALLBACK_RATIO).all()), "ow starts at the static fallback ratio")
        # layers are independent
        c = planner._ensure_map_bufs(1, t1, device)
        self.assertIsNot(a, c)

    def test_shape_change_allocates_new_buffers(self):
        # a rebuild that changes n_logical must not reuse the old buffers
        planner = _make_planner()
        device = torch.device("cpu")
        old = planner._ensure_map_bufs(0, planner.tables[0], device)
        # shrink the logical expert count (e.g. a placement refresh that
        # dropped edges): shape mismatch -> fresh allocation
        trimmed = SimpleNamespace(n_logical=planner.tables[0].n_logical - 1, ep_size=planner.tables[0].ep_size)
        fresh = planner._ensure_map_bufs(0, trimmed, device)
        self.assertIsNot(fresh, old)
        self.assertEqual(fresh["ratio"].shape, (trimmed.n_logical,))

    def test_rebuild_invalidates_cached_buffers(self):
        # update_layer_tables pops the cached buffers: stale shapes must
        # never reach the kernels after a placement refresh
        planner = _make_planner()
        device = torch.device("cpu")
        old = planner._ensure_map_bufs(0, planner.tables[0], device)
        global_map, log2phy = _case()
        planner.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertNotIn(0, planner._map_bufs)
        new = planner._ensure_map_bufs(0, planner.tables[0], device)
        self.assertIsNot(new, old)


if __name__ == "__main__":
    unittest.main()
