# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""PLE token histories must follow tree ancestry rather than physical rows."""

import importlib.util
import unittest
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/tree_metadata.py"
SPEC = importlib.util.spec_from_file_location("qwen4_tree_metadata_under_test", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
fill_tree_ngram_context = MODULE.fill_tree_ngram_context


class TestTreeNgramContext(unittest.TestCase):
    def test_forks_and_committed_prefix_against_path_reference(self):
        # Rows 3 and 4 are siblings; row 5 continues row 3, not row 4.
        parent_rows = [[-1, 0, 1, 1, 1, 3], [-1, 0, 0, 2, 1, 4]]
        for dtype in (torch.int32, torch.int64):
            for history in (1, 2, 4):
                with self.subTest(dtype=dtype, history=history):
                    tokens = torch.tensor([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]], dtype=dtype)
                    parents = torch.tensor(parent_rows, dtype=dtype)
                    prefix = torch.tensor(
                        [list(range(100, 100 + history)), list(range(200, 200 + history))], dtype=dtype
                    )
                    out = torch.empty((*tokens.shape, history), dtype=dtype)
                    address = out.data_ptr()
                    fill_tree_ngram_context(tokens, parents, prefix, out)
                    expected = []
                    for request, row in enumerate(parent_rows):
                        contexts = []
                        for node in range(len(row)):
                            path = []
                            parent = row[node]
                            while parent != -1:
                                path.append(tokens[request, parent].item())
                                parent = row[parent]
                            contexts.append((prefix[request].tolist() + path[::-1])[-history:])
                        expected.append(contexts)
                    self.assertEqual(out.tolist(), expected)
                    self.assertEqual(out.data_ptr(), address)

    def test_empty_shapes(self):
        for batch, nodes, history in ((0, 4, 2), (2, 0, 2), (2, 4, 0)):
            with self.subTest(shape=(batch, nodes, history)):
                fill_tree_ngram_context(
                    torch.zeros((batch, nodes), dtype=torch.int64),
                    torch.full((batch, nodes), -1, dtype=torch.int64),
                    torch.zeros((batch, history), dtype=torch.int64),
                    torch.empty((batch, nodes, history), dtype=torch.int64),
                )

    def test_rejects_mismatched_buffers(self):
        tokens = torch.zeros((2, 3), dtype=torch.int64)
        parents = torch.full((2, 3), -1, dtype=torch.int64)
        prefix = torch.zeros((2, 2), dtype=torch.int64)
        out = torch.empty((2, 3, 2), dtype=torch.int64)
        cases = (
            (tokens, parents[:, :2], prefix, out),
            (tokens, parents, prefix[:1], out),
            (tokens, parents, prefix, out[:, :2]),
            (tokens.float(), parents, prefix, out),
            (tokens, parents, prefix.int(), out),
        )
        for args in cases:
            with self.subTest(shapes=[tuple(t.shape) for t in args]), self.assertRaises(ValueError):
                fill_tree_ngram_context(*args)


if __name__ == "__main__":
    unittest.main()
