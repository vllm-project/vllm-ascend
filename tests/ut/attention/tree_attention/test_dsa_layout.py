# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

import torch

from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, WIDTH, TreeSFARows, index_rows, make_index_plan


class TestTreeDSA(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def test_sfa_row_view_keeps_mla_pages_and_reuses_graph_addresses(self):
        # Intentionally use different MLA and QLI block IDs.
        table = torch.tensor([[17, 5], [13, 10]], dtype=torch.int32)
        qli = torch.tensor([[4, 2], [6, 3]], dtype=torch.int32)
        visibility = torch.eye(15, dtype=torch.bool).repeat(2, 1, 1)
        rows = index_rows((4, 187), (False, True), 0, self.device)
        plan = make_index_plan(rows, visibility, torch.tensor([131, 230]), qli, 7)
        view = TreeSFARows.build(rows, plan, table)
        addresses = [x.data_ptr() for x in (view.ends, view.lengths, view.block_table)]
        self.assertEqual(view.ends.tolist(), [1, 2, 3, 4, 191])
        self.assertEqual(view.lengths.tolist(), [128, 129, 129, 129, 230])
        self.assertEqual(view.block_table.tolist(), [[17, 5]] * 4 + [[13, 10]])
        self.assertNotEqual(plan.block_table[0].tolist(), view.block_table[0].tolist())
        # Recycle the same five rows with two unrelated partial verification trees.
        rows = index_rows((2, 3), (False, False), 0, self.device)
        plan.refresh(make_index_plan(rows, visibility, torch.tensor([83, 122]), qli, 7))
        new = TreeSFARows.build(rows, plan, table.flip(0), view.block_table)
        self.assertEqual(addresses, [t.data_ptr() for t in (new.ends, new.lengths, new.block_table)])
        self.assertEqual(view.ends.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(view.lengths.tolist(), [82, 83, 120, 121, 121])
        self.assertEqual(view.block_table.tolist(), [[13, 10]] * 2 + [[17, 5]] * 3)
        with self.assertRaises(ValueError):
            TreeSFARows.build(rows, plan, table[:, 0:1], new.block_table)

    def test_private_pages_match_independent_paths(self):
        # Every request has disjoint non-monotonic scheduler pages. The
        # reference walks parents, without using Top-K or a second layout.
        generator = torch.Generator().manual_seed(123)
        for batch in (1, 2, 4, 8):
            for start in (0, 1, 112, 113, 126, 127, 128, 2039, 2048, 8179, 16368):
                with self.subTest(batch=batch, start=start):
                    widths = (WIDTH,) * batch
                    rows = index_rows(widths, (False,) * batch, 0, self.device)
                    visibility = torch.zeros((batch, WIDTH - 1, WIDTH - 1), dtype=torch.bool)
                    paths = []
                    for r in range(batch):
                        path = [[0]]
                        for i in range(1, WIDTH):
                            parent = int(torch.randint(i, (), generator=generator))
                            path.append([*path[parent], i])
                            visibility[r, i - 1, [j - 1 for j in path[-1][1:]]] = True
                        paths.extend(path)
                    table = (1 + torch.randperm(batch * 128, generator=generator)).view(batch, 128).int()
                    first = int(table.max()) + 1
                    plan = make_index_plan(rows, visibility, torch.tensor([start + WIDTH] * batch), table, first)
                    for row, path in enumerate(paths):
                        r = row // WIDTH
                        tail = start // PAGE
                        self.assertEqual(plan.lengths[row], start + len(path))
                        self.assertEqual(plan.path[row, : len(path)].tolist(), path)
                        self.assertEqual(plan.block_table[row, :tail].tolist(), table[r, :tail].tolist())
                        self.assertEqual(plan.block_table[row, tail], first + row * 2)
                        if start % PAGE + len(path) > PAGE:
                            self.assertEqual(plan.block_table[row, tail + 1], first + row * 2 + 1)
                        physical = table[r].tolist()
                        positions = [*range(tail * PAGE, start), *(start + j for j in path)]
                        expected = [physical[p // PAGE] * PAGE + p % PAGE for p in positions]
                        self.assertEqual(plan.sources[row, : len(expected)].tolist(), expected)
                        self.assertTrue((plan.sources[row, len(expected) :] == -1).all())

    def test_prefill_truncation_and_graph_slot_reuse(self):
        # Two siblings, then a large prefill and a branch-less request.
        rows = index_rows((3, 507, 1), (False, True, False), 8, self.device)
        table = torch.arange(1, 25, dtype=torch.int32).reshape(3, 8)
        visibility = torch.eye(15, dtype=torch.bool).expand(3, 15, 15).clone()
        seq_lens = torch.tensor([130, 507, 512])
        plan = make_index_plan(rows, visibility, seq_lens, table, 25)
        self.assertEqual(plan.ends.tolist(), [1, 2, 3, 510, 511, 511, 511, 511])
        self.assertEqual(plan.lengths.tolist(), [128, 129, 129, 507, 512, 0, 0, 0])
        self.assertEqual(plan.path[2, :2].tolist(), [0, 2])
        self.assertEqual(plan.block_table[3:5].tolist(), table[1:3].tolist())
        self.assertTrue((plan.sources[3:] == -1).all())
        addresses = [t.data_ptr() for t in vars(plan).values()]
        rows = index_rows((2,), (False,), 8, self.device)
        plan.refresh(make_index_plan(rows, visibility[:1], torch.tensor([129]), table[2:], 25))
        self.assertEqual([t.data_ptr() for t in vars(plan).values()], addresses)
        self.assertEqual(plan.lengths.tolist(), [128, 129, 0, 0, 0, 0, 0, 0])
        self.assertEqual(plan.sources[1, 128], int(table[2, 1]) * PAGE)
        self.assertTrue((plan.sources[2:] == -1).all())
