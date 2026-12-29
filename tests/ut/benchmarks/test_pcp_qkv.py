# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

from benchmarks.pcp_qkv.layout import BLOCK, TILE, Layout, split_programs


class TestPcpQkv(unittest.TestCase):
    def test_every_replica_reconstructs_the_sequence(self):
        for ranks, tokens in ((2, 16384), (4, 8192), (4, 128), (2, 384)):
            with self.subTest(ranks=ranks, tokens=tokens):
                layout = Layout(ranks, tokens)
                slabs = [list(range(i, i + layout.local // 2)) for i in range(0, tokens, layout.local // 2)]
                replicas = [[None] * ((layout.pages + 2) * BLOCK) for _ in range(ranks)]
                for sender in range(ranks):
                    shard = slabs[sender] + slabs[-1 - sender]
                    for tile, offsets in enumerate(layout.destinations(sender)):
                        for distance, first in enumerate(offsets):
                            replica = replicas[(sender + distance) % ranks]
                            self.assertLessEqual(first % BLOCK + TILE, BLOCK)
                            self.assertEqual(replica[first : first + TILE], [None] * TILE)
                            replica[first : first + TILE] = shard[tile * TILE : (tile + 1) * TILE]

                for rank, data in enumerate(replicas):
                    self.assertEqual(data[:BLOCK] + data[-BLOCK:], [None] * (2 * BLOCK))
                    logical = [t for p in layout.page_table(rank) for t in data[p * BLOCK : (p + 1) * BLOCK]]
                    self.assertEqual(logical, list(range(tokens)))

    def test_invalid_shapes_and_empty_worker_pools(self):
        for ranks, tokens in ((1, 128), (3, 128), (4, 0), (2, 129), (4, 2**31)):
            with self.subTest(ranks=ranks, tokens=tokens), self.assertRaises(ValueError):
                Layout(ranks, tokens)
        for q_programs in (-1, 0, 48, 49):
            with self.subTest(q_programs=q_programs), self.assertRaises(ValueError):
                split_programs(48, q_programs)
