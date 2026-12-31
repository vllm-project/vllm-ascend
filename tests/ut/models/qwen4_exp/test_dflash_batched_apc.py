# SPDX-License-Identifier: Apache-2.0
"""Compare full physical state, including rejected future pages, on real Torch CPU."""

import importlib
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from tests.ut.models.qwen4_exp import test_general_tree_state as fixtures


class TestDFlashBatchedAPC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TestGeneralTreeState.setUpClass()

    def state(self, batched, dim_first, counts, seed):
        tree = fixtures.TestGeneralTreeState().state(prefix=True)
        tree.gdn_apc_canonical_mode = "off"
        tree.gdn_batched_apc = batched
        tree.counts_host = tuple(counts)
        spec_rows = sum(count >= 0 for count in counts)
        total_pages = max(1, spec_rows * 9 + 3)
        generator = torch.Generator().manual_seed(seed)
        conv_backing = torch.randn(total_pages, 11, 4, generator=generator).to(torch.bfloat16)
        if dim_first:
            conv_backing = conv_backing.transpose(1, 2).contiguous()
            conv = conv_backing[:, :2, :]
        else:
            conv = conv_backing[:, :, :2]
        temporal_backing = torch.randn(total_pages, 2, 5, generator=generator)
        temporal = temporal_backing[:, :, :2]
        pages_backing = torch.full((spec_rows, 12), -1, dtype=torch.long)
        if spec_rows:
            pages_backing[:, :9] = torch.randperm(spec_rows * 9, generator=generator).reshape(spec_rows, 9) + 1
        tree.gdn_layers = [NS(prefix="gdn", kv_cache=(conv, temporal))]
        tree.gdn_metadata = {"gdn": NS(spec_state_indices_tensor=pages_backing[:, :9])}
        return tree, (conv_backing, temporal_backing)

    def paths(self, counts):
        path = torch.full((len(counts), 9), -1, dtype=torch.long)
        fork = [-1, 0, 0, 1, 2, 2, 4, 5, 3]
        for row, count in enumerate(counts):
            if count < 0:
                continue
            nodes = fixtures.branch(fork, count) if row % 2 else list(range(count + 1))
            # Cancelled, partial and complete acceptance all keep exactly the
            # same full scheduled-width reorder, not just an accepted slice.
            nodes = nodes[:0] if row % 3 == 0 else nodes[: max(1, len(nodes) - row % 3)]
            path[row, : len(nodes)] = torch.tensor(nodes)
        return path

    def test_full_copy_equivalence_dynamic_counts_and_spec_row_partition(self):
        matrices = [(7,), (7, 7), (7,) * 64, (7, -1, 0, 1, 3, 7, -1, 2), (-1, 0, -1), ()]
        for dim_first in (False, True):
            for counts in matrices:
                with self.subTest(dim_first=dim_first, counts=counts):
                    baseline, expected = self.state(False, dim_first, counts, 19)
                    candidate, actual = self.state(True, dim_first, counts, 19)
                    path = self.paths(counts)
                    with patch(
                        "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=dim_first
                    ):
                        baseline._linearize_gdn_state(NS(), path)
                        apc = importlib.import_module("general_tree_cpu.tree_apc")
                        with patch.object(apc, "linearize_gdn_tree_batch", wraps=apc.linearize_gdn_tree_batch) as calls:
                            candidate._linearize_gdn_state(NS(), path)
                        grouped = {}
                        for count in counts:
                            if count > 0:
                                grouped[count] = grouped.get(count, 0) + 1
                        expected_calls = (
                            sum(math.ceil(n / 8) for n in grouped.values())
                            if len(counts) > 1 and all(c > 0 for c in counts)
                            else 0
                        )
                        self.assertEqual(calls.call_count, expected_calls)
                    for before, after in zip(expected, actual):
                        self.assertTrue(
                            torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8))
                        )
                    # Reuse the object while the same batch length changes
                    # prefill/spec classification and scheduled widths.
                    changed = tuple(min(c, 3) if c > 0 and c % 2 else -1 for c in counts)
                    baseline.counts_host = candidate.counts_host = changed
                    changed_path = self.paths(changed)
                    with patch(
                        "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first", return_value=dim_first
                    ):
                        baseline._linearize_gdn_state(NS(), changed_path)
                        candidate._linearize_gdn_state(NS(), changed_path)
                    for before, after in zip(expected, actual):
                        self.assertTrue(
                            torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8))
                        )


if __name__ == "__main__":
    unittest.main()
