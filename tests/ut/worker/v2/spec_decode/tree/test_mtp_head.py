# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU checks independent of device plugin initialization."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

_SOURCE = Path(__file__).resolve().parents[6] / "vllm_ascend/worker/v2/spec_decode/tree/mtp_head.py"
_SPEC = importlib.util.spec_from_file_location("mtp_tree_head_under_test", _SOURCE)
head = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(head)


class TestMTPTerminalTree(unittest.TestCase):
    def test_terminal_topology_matches_packed_candidates(self):
        for depth, budget in ((1, 4), (3, 5), (3, 3)):
            with self.subTest(depth=depth, budget=budget):
                parents, depths = head.terminal_tree_topology(depth, budget)
                chain = torch.arange(10, 10 + depth).view(1, -1)
                terminals = torch.arange(20, 20 + budget - depth + 1).view(1, -1)
                out = torch.empty((1, budget), dtype=torch.long)
                head.pack_terminal_tree(chain, terminals, out)
                self.assertEqual(out.tolist(), [list(range(10, 10 + depth - 1)) + terminals[0].tolist()])
                for node in range(1, budget + 1):
                    self.assertLess(parents[node], node)
                    self.assertEqual(depths[node], depths[parents[node]] + 1)
                self.assertEqual(parents[depth:], (depth - 1,) * (budget - depth + 1))

    def test_terminal_candidates_keep_upstream_tie_break_and_unique_leaves(self):
        logits = torch.tensor([[4.0, 4.0, 4.0, 1.0], [2.0, 8.0, 6.0, 5.0]])
        greedy = torch.tensor([2, 1])
        original = logits.clone()
        out = torch.empty((2, 3), dtype=torch.long)
        head.fill_terminal_candidates(logits, greedy, out)
        self.assertEqual(out[:, 0].tolist(), greedy.tolist())
        self.assertEqual(set(out[0].tolist()), {0, 1, 2})
        self.assertEqual(out[1].tolist(), [1, 2, 3])
        torch.testing.assert_close(logits, original)

    def test_compaction_gathers_off_spine_ids_and_keeps_prefill_rows(self):
        batch = SimpleNamespace(
            num_reqs=2,
            num_tokens=9,
            query_start_loc=torch.tensor([0, 3, 9], dtype=torch.int32),
            positions=torch.tensor([40, 41, 42, 90, 91, 92, 93, 93, 93]),
            input_ids=torch.arange(100, 109),
        )
        hidden = torch.arange(18).view(9, 2)
        aux = [hidden.clone() + 100]
        path = torch.tensor([[-1, -1, -1, -1, -1, -1], [0, 1, 2, 5, -1, -1]])
        expected = torch.tensor([0, 1, 2, 3, 4, 5, 8, 7, 8])
        original_hidden = hidden.clone()
        head.compact_mtp_target_rows(batch, path, hidden, aux)
        self.assertEqual(batch.input_ids.tolist(), (100 + expected).tolist())
        torch.testing.assert_close(hidden, original_hidden[expected])
        torch.testing.assert_close(aux[0], original_hidden[expected] + 100)
        self.assertEqual(batch.positions.tolist(), [40, 41, 42, 90, 91, 92, 93, 94, 95])
        self.assertEqual(batch.query_start_loc.tolist(), [0, 3, 9])


if __name__ == "__main__":
    unittest.main()
