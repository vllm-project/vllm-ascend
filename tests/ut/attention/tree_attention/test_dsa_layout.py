# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

import torch

from tests.glm_tree_utils import WIDTH, make_index_plan
from vllm_ascend.attention.tree_attention.dsa_layout import (
    MAX_PAGE_COUNT,
    MAX_ROWS,
    MAX_WIDTH,
    PAGE,
    TreeSFARows,
    index_rows,
)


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
        cases = [
            (WIDTH, (WIDTH,) * batch, (start,) * batch, False)
            for batch in (1, 2, 4, 8)
            for start in (0, 1, 112, 113, 126, 127, 128, 2039, 2048, 8179, 16368)
        ]
        cases.extend(
            [
                (4, (4,), (1023,), True),
                (8, (2, 7, 8), (1024, 2047, 2048), False),
                (32, (3, 5, 8, 12, 32), (1023, 4095, 8191, 16367, 16368), False),
                # Full-width paths use both private pages when the prefix tail occupies 127 slots.
                (MAX_WIDTH, (MAX_WIDTH,) * 8, tuple((1 << power) - 1 for power in range(13, 21)), True),
            ]
        )
        for tree_width, widths, starts, chain in cases:
            with self.subTest(tree_width=tree_width, widths=widths, starts=starts):
                batch = len(widths)
                rows = index_rows(widths, (False,) * batch, 0, self.device, tree_width=tree_width)
                visibility = torch.zeros((batch, tree_width - 1, tree_width - 1), dtype=torch.bool)
                paths = []
                for request, width in enumerate(widths):
                    request_paths = [[0]]
                    for node in range(1, width):
                        parent = node - 1 if chain else int(torch.randint(node, (), generator=generator))
                        path = [*request_paths[parent], node]
                        request_paths.append(path)
                        visibility[request, node - 1, [ancestor - 1 for ancestor in path[1:]]] = True
                    paths.extend((request, path) for path in request_paths)
                seq_lens = [start + width for start, width in zip(starts, widths, strict=True)]
                blocks = (max(seq_lens) + PAGE - 1) // PAGE
                table = (1 + torch.randperm(batch * blocks, generator=generator)).view(batch, blocks).int()
                first = batch * blocks + 1
                plan = make_index_plan(rows, visibility, torch.tensor(seq_lens), table, first)
                physical_pages = table.tolist()
                for row, (request, path) in enumerate(paths):
                    start = starts[request]
                    tail = start // PAGE
                    self.assertEqual(plan.lengths[row], start + len(path))
                    self.assertEqual(plan.path[row, : len(path)].tolist(), path)
                    self.assertTrue((plan.path[row, len(path) :] == tree_width).all())
                    self.assertTrue(torch.equal(plan.block_table[row, :tail], table[request, :tail]))
                    self.assertEqual(plan.block_table[row, tail], first + row * 2)
                    if start % PAGE + len(path) > PAGE:
                        self.assertEqual(plan.block_table[row, tail + 1], first + row * 2 + 1)
                    positions = [*range(tail * PAGE, start), *(start + node for node in path)]
                    physical = physical_pages[request]
                    expected = [physical[p // PAGE] * PAGE + p % PAGE for p in positions]
                    self.assertEqual(plan.sources[row, : len(expected)].tolist(), expected)
                    self.assertTrue((plan.sources[row, len(expected) :] == -1).all())

    def test_prefill_truncation_and_graph_slot_reuse(self):
        # Two siblings, then a large prefill and a branch-less request.
        rows = index_rows((3, 507, 1), (False, True, False), MAX_ROWS, self.device, tree_width=MAX_WIDTH)
        table = torch.arange(1, 25, dtype=torch.int32).reshape(3, 8)
        visibility = torch.eye(MAX_WIDTH - 1, dtype=torch.bool).expand(3, -1, -1).clone()
        seq_lens = torch.tensor([130, 507, 512])
        plan = make_index_plan(rows, visibility, seq_lens, table, 25)
        self.assertEqual(plan.ends.tolist(), [1, 2, 3, 510] + [511] * (MAX_ROWS - 4))
        self.assertEqual(plan.lengths.tolist(), [128, 129, 129, 507, 512] + [0] * (MAX_ROWS - 5))
        self.assertEqual(plan.path[2, :2].tolist(), [0, 2])
        self.assertEqual(plan.block_table[3:5].tolist(), table[1:3].tolist())
        self.assertTrue((plan.sources[3:] == -1).all())
        addresses = [t.data_ptr() for t in vars(plan).values()]
        rows = index_rows((2,), (False,), MAX_ROWS, self.device, tree_width=MAX_WIDTH)
        plan.refresh(make_index_plan(rows, visibility[:1], torch.tensor([129]), table[2:], 25))
        self.assertEqual([t.data_ptr() for t in vars(plan).values()], addresses)
        self.assertEqual(plan.lengths.tolist(), [128, 129] + [0] * (MAX_ROWS - 2))
        self.assertEqual(plan.sources[1, 128], int(table[2, 1]) * PAGE)
        self.assertTrue((plan.sources[2:] == -1).all())
        narrower = make_index_plan(rows, torch.eye(3, dtype=torch.bool)[None], torch.tensor([2]), table[:1], 25)
        with self.assertRaisesRegex(RuntimeError, "capture bucket"):
            plan.refresh(narrower)
        self.assertEqual(plan.lengths.tolist(), [128, 129] + [0] * (MAX_ROWS - 2))

    def test_rejects_out_of_range_widths_rows_and_slot_addresses(self):
        for widths, padding in (((MAX_WIDTH + 1,), 0), ((1,), MAX_ROWS + 1), ((MAX_WIDTH,) * 9, 0)):
            with self.subTest(widths=widths, padding=padding), self.assertRaises(ValueError):
                index_rows(widths, (False,) * len(widths), padding, self.device)
        rows = index_rows((2,), (False,), 0, self.device, tree_width=4)
        with self.assertRaisesRegex(ValueError, "int32 slots"):
            make_index_plan(
                rows, torch.eye(3, dtype=torch.bool)[None], torch.tensor([2]), torch.ones(1, 1), MAX_PAGE_COUNT
            )
