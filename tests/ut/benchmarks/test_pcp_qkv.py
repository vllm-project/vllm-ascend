# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

from benchmarks.pcp_qkv.layout import BLOCK, TILE, Layout, cases, split_programs


class TestPcpQkv(unittest.TestCase):
    def test_every_replica_reconstructs_the_sequence(self):
        for ranks, tokens in ((2, 16384), (2, 15232), (4, 8192), (4, 128), (2, 384)):
            with self.subTest(ranks=ranks, tokens=tokens):
                layout = Layout(ranks, tokens)
                slabs = [list(range(i, i + layout.local // 2)) for i in range(0, tokens, layout.local // 2)]
                replicas = [[None] * ((layout.pages + 2) * BLOCK) for _ in range(ranks)]
                for sender in range(ranks):
                    shard = slabs[sender] + slabs[-1 - sender]
                    destinations = layout.slot_rows(sender)
                    self.assertEqual(len(destinations), ranks)
                    for receiver, slots in enumerate(destinations):
                        self.assertEqual(len(slots), layout.local)
                        replica = replicas[receiver]
                        for start in range(0, layout.local, TILE):
                            first = slots[start]
                            self.assertEqual(slots[start : start + TILE], list(range(first, first + TILE)))
                            self.assertLessEqual(first % BLOCK + TILE, BLOCK)
                            self.assertEqual(replica[first : first + TILE], [None] * TILE)
                            replica[first : first + TILE] = shard[start : start + TILE]

                for rank, data in enumerate(replicas):
                    self.assertEqual(data[:BLOCK] + data[-BLOCK:], [None] * (2 * BLOCK))
                    logical = [t for p in layout.page_table(rank) for t in data[p * BLOCK : (p + 1) * BLOCK]]
                    self.assertEqual(logical, list(range(tokens)))

    def test_profiled_pcp2_shards_share_pages_without_sharing_slots(self):
        layout = Layout(2, 2 * 7616)
        self.assertNotEqual(layout.page_table(0), layout.page_table(1))
        left, right = layout.slot_rows(0), layout.slot_rows(1)
        for receiver in range(2):
            # The zigzag cuts at tokens 3808 and 11424 fall inside two 128-token pages.
            table = layout.page_table(receiver)
            self.assertTrue(set(left[receiver]).isdisjoint(right[receiver]))
            shared = {s // BLOCK for s in left[receiver]} & {s // BLOCK for s in right[receiver]}
            self.assertEqual(shared, {table[3808 // BLOCK], table[11424 // BLOCK]})

    def test_breakdown_preserves_controls_and_isolates_writer_targets(self):
        for q, kv in ((24, 24), (32, 16)):
            with self.subTest(q=q, kv=kv):
                split = split_programs(48, q)
                controls = {
                    "serial": ("ipc", ((0, 48), (48, 0))),
                    "serial_split": ("ipc", ((0, kv), (q, 0))),
                    "concurrent": ("ipc", ((q, kv),)),
                }
                extra = {
                    "native_q": ("none", ()),
                    "kv_ipc_native_q": ("ipc", ((0, 48),)),
                    "q_full": ("none", ((48, 0),)),
                    "q_split": ("none", ((q, 0),)),
                    "kv_local_full": ("local", ((0, 48),)),
                    "kv_local_split": ("local", ((0, kv),)),
                    "kv_peer_full": ("peer", ((0, 48),)),
                    "kv_peer_split": ("peer", ((0, kv),)),
                    "kv_local_pair_full": ("local_pair", ((0, 48),)),
                    "kv_local_pair_split": ("local_pair", ((0, kv),)),
                    "kv_ipc_full": ("ipc", ((0, 48),)),
                    "kv_ipc_split": ("ipc", ((0, kv),)),
                }
                for breakdown, expected in ((False, controls), (True, controls | extra)):
                    plan = cases(48, split, breakdown)
                    self.assertEqual(len(plan), len(expected))
                    self.assertEqual({c.name: (c.target, c.launches) for c in plan}, expected)
                    native = {"native_q", "kv_ipc_native_q"} if breakdown else set()
                    self.assertEqual({c.name for c in plan if c.native_q}, native)
                    writers = set(controls) | native | ({"q_full", "q_split"} if breakdown else set())
                    self.assertEqual({c.name for c in plan if c.writes_q}, writers)

    def test_invalid_shapes_and_empty_worker_pools(self):
        for ranks, tokens in ((1, 128), (3, 128), (4, 0), (2, 129), (4, 2**31)):
            with self.subTest(ranks=ranks, tokens=tokens), self.assertRaises(ValueError):
                Layout(ranks, tokens)
        for q_programs in (-1, 0, 48, 49):
            with self.subTest(q_programs=q_programs), self.assertRaises(ValueError):
                split_programs(48, q_programs)
