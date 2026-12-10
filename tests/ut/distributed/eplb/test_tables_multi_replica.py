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
"""Unit tests for the multi-replica group view of LayerTables.

Covers the replica CSR / group_of_expert / out-of-scope accounting added
for the relief arm:
- K=1..5 boundaries: single replica fixed, K=2 edge + group, K=3/4 in
  group, K > max_dup only changes the out-of-scope metric
- CSR structure: monotone offsets, full coverage, ascending physical ids
  within an expert
- K=2 consistency with the legacy edge table (CSR endpoints ==
  phy_orig/phy_copy)
- f_mat semantics unchanged for the gj arm: K>=3 still spreads 1/n
- unplaced experts fall back to a single static-binding entry
"""

import unittest

import torch

from vllm_ascend.distributed.eplb.lplb.tables import build_layer_tables

G, N, SLOTS = 8, 16, 5  # 8 ranks x 5 slots = 40 physical, 16 logical experts


def make_map(groups: dict[int, list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a placement map from {logical: [rank, ...]} plus a log2phy
    static binding that points each expert at its first instance."""
    gem = torch.full((G, N), -1, dtype=torch.int64)
    free = [0] * G
    for e, ranks in sorted(groups.items()):
        for r in ranks:
            gem[r, e] = free[r]
            free[r] += 1
    log2phy = torch.zeros(N, dtype=torch.int32)
    for e, ranks in sorted(groups.items()):
        r0 = ranks[0]
        log2phy[e] = r0 * SLOTS + int(gem[r0, e])
    return gem, log2phy


class TestMultiReplicaTables(unittest.TestCase):
    def test_k_boundaries_and_scope(self):
        # one expert each with 0/1/2/3/4/5 replicas + single-replica fillers
        groups = {0: [0], 1: [1], 2: [2, 3], 3: [4, 5, 6], 4: [7, 0, 1, 2], 5: [3, 4, 5, 6, 7]}
        for e in range(6, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        self.assertEqual(int(t.group_of_expert[0]), -1)  # K=1 static
        self.assertEqual(int(t.group_of_expert[1]), -1)
        self.assertEqual(int(t.group_of_expert[2]), 0)  # K=2 first group
        self.assertEqual(int(t.group_of_expert[3]), 1)
        self.assertEqual(int(t.group_of_expert[4]), 2)
        self.assertEqual(int(t.group_of_expert[5]), 3)  # K=5 still a group (CSR records truth)
        self.assertEqual(t.n_replica_groups, 4)
        self.assertEqual(t.max_k, 5)
        self.assertEqual(t.n_out_of_scope_relief, 1)  # only K=5 > 4 out of scope
        # legacy metric unregressed: K>=3 counts 3 (K=3/4/5), K=2 is an edge
        self.assertEqual(t.n_out_of_scope, 3)
        self.assertEqual(t.n_edges, 1)

    def test_csr_structure(self):
        groups = {0: [3, 1], 1: [0], 2: [7, 2, 4], 3: [5]}
        for e in range(4, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        start = t.replica_start.tolist()
        self.assertEqual(len(start), N + 1)
        self.assertTrue(all(b > a for a, b in zip(start, start[1:])))
        self.assertEqual(start[0], 0)
        self.assertEqual(len(t.replica_rank), start[-1])
        self.assertEqual(len(t.replica_phy), start[-1])
        for e in range(N):
            lo, hi = start[e], start[e + 1]
            phys = t.replica_phy[lo:hi].tolist()
            ranks = t.replica_rank[lo:hi].tolist()
            self.assertEqual(len(phys), hi - lo)
            self.assertEqual(phys, sorted(phys))  # ascending physical ids within an expert (canonical)
            for phy, rank in zip(phys, ranks):
                self.assertEqual(phy // SLOTS, rank)
                self.assertEqual(int(gem[rank, e]), phy % SLOTS)

    def test_k2_consistent_with_edge_table(self):
        groups = {0: [2, 5], 1: [6, 1], 2: [0, 3]}
        for e in range(3, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        for e in (0, 1, 2):
            lo = int(t.replica_start[e])
            self.assertEqual(int(t.replica_phy[lo]), int(t.phy_orig[e]))  # smaller physical id
            self.assertEqual(int(t.replica_phy[lo + 1]), int(t.phy_copy[e]))
            self.assertEqual(int(t.replica_rank[lo]), int(t.replica_phy[lo]) // SLOTS)

    def test_f_mat_unchanged_for_gj(self):
        # a K=3 expert still spreads 1/3 per rank in f_mat (LP constant term)
        groups = {0: [0, 1, 2]}
        for e in range(1, N):
            groups[e] = [e % G]
        gem, log2phy = make_map(groups)
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        self.assertAlmostEqual(float(t.f_mat[0, 0]), 1 / 3)
        self.assertAlmostEqual(float(t.f_mat[1, 0]), 1 / 3)
        self.assertAlmostEqual(float(t.f_mat[2, 0]), 1 / 3)

    def test_unplaced_falls_back_to_static(self):
        groups = {e: [e % G] for e in range(N)}
        gem, log2phy = make_map(groups)
        gem[2, 5] = -1  # make one expert unplaced
        t = build_layer_tables(gem, log2phy, SLOTS, relief_max_dup=4)
        lo, hi = int(t.replica_start[5]), int(t.replica_start[6])
        self.assertEqual(hi - lo, 1)  # single entry = static binding
        self.assertEqual(int(t.replica_phy[lo]), int(log2phy[5]))
        self.assertEqual(int(t.group_of_expert[5]), -1)


if __name__ == "__main__":
    unittest.main()
