# SPDX-License-Identifier: Apache-2.0
"""Prepared CPU fixture; real execution is scheduled outside NPU measurements."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.ut.models.test_qwen4_canonical_qsa import frame, initial_layer, path_to
from tests.ut.models.test_qwen4_general_tree_qsa import ToySparseQSA
from tests.ut.models.test_qwen4_tree_qsa import MainMetadata, indexer_metadata
from vllm_ascend.models.qwen4_exp.tree_qsa import QSAGeneralTreeStep
from vllm_ascend.models.qwen4_exp.tree_qsa_canonical import QSAGroupedCanonicalTransaction


class RecordingQSA(ToySparseQSA):
    def _run_qsa(self, hidden, positions, output, _tree_metadata, **kwargs):
        if not hasattr(self, "call_rows"):
            self.call_rows = []
        self.call_rows.append(tuple(hidden[:, 0].tolist()))
        super()._run_qsa(hidden, positions, output, _tree_metadata, **kwargs)
        if kwargs.get("gate") is not None:
            kwargs["gate"].copy_(hidden * 2 + 3)


def mixed_frame(parents, roots, ratio, ordinary, base):
    f = frame(parents, roots, ratio, base)
    f.widths[ordinary] = 12  # Larger than the tree parent budget of eight.
    starts = np.array([0, f.widths[0], sum(f.widths)])
    logical = []
    for request, width in enumerate(f.widths):
        depths = [0]
        for node in range(1, width):
            depths.append(node if request == ordinary else depths[parents[request][node]] + 1)
        logical.extend(roots[request] + depth for depth in depths)
    total = int(starts[-1])
    f.starts = starts
    f.positions = torch.tensor([logical, [x + 3 for x in logical], [x + 7 for x in logical]])
    f.hidden = torch.tensor([base + r * 50 + node + 0.125 for r in range(2) for node in range(f.widths[r])])[:, None]
    f.batch.query_start_loc_np = starts
    f.state.counts_host = tuple(-1 if r == ordinary else f.widths[r] - 1 for r in range(2))
    f.state.qsa_chain_plan = None
    f.metadata = {
        "main": MainMetadata(total, max(f.widths), f.table, torch.arange(total)),
        "raw": indexer_metadata([[1], [2]], starts.tolist(), storage=f.storage, compress_ratio=ratio),
        "compressed": indexer_metadata(f.table.tolist(), starts.tolist(), storage=32, compress_ratio=ratio),
    }
    return f


class TestMixedOrdinaryQSA(unittest.TestCase):
    def test_ordinary_once_tree_routing_and_next_forward(self):
        chain = list(range(-1, 7))
        fork = [-1, 0, 1, 1, 3, 0, 5, 6]
        for ratio in (4, 128):
            for hnd in (False, True):
                for ordinary in (0, 1):
                    for tree_row in (chain, fork):
                        with self.subTest(ratio=ratio, hnd=hnd, ordinary=ordinary, tree_row=tree_row):
                            roots = [126, 127] if ratio == 4 else [254, 255]
                            parents = [chain, chain]
                            parents[1 - ordinary] = tree_row
                            first = mixed_frame(parents, roots, ratio, ordinary, 1000)
                            initial = initial_layer(first, hnd)
                            baseline = RecordingQSA(initial.caches(), hnd, ratio)
                            candidate = RecordingQSA(initial.caches(), hnd, ratio)
                            for round_index in range(2):
                                f = first if round_index == 0 else frame([fork, chain], roots, ratio, 2000)
                                f.state.qsa_chain_mode = "validate"
                                f.state.qsa_chain_results = []
                                original_cpu = torch.Tensor.cpu
                                reads = []

                                def record_cpu(tensor, *args, _reads=reads, _cpu=original_cpu, **kwargs):
                                    _reads.append(tuple(tensor.shape))
                                    return _cpu(tensor, *args, **kwargs)

                                with patch.object(torch.Tensor, "cpu", record_cpu):
                                    transaction = QSAGroupedCanonicalTransaction(
                                        candidate, f.batch, f.state, "validate", split_ordinary=True
                                    )
                                    plan = f.state.qsa_chain_plan
                                    # A second layer constructor reuses the current
                                    # forward plan and must not transfer parents again.
                                    QSAGroupedCanonicalTransaction(
                                        candidate, f.batch, f.state, "validate", split_ordinary=True
                                    )
                                self.assertIs(f.state.qsa_chain_plan, plan)
                                self.assertEqual(len(reads), 1 if round_index == 0 else 0)
                                reference = QSAGeneralTreeStep(baseline, f.batch, f.state)
                                total = int(f.starts[-1])
                                outputs, gates = [], []
                                before_calls = len(getattr(candidate, "call_rows", []))
                                for step in (reference, transaction):
                                    output, gate = torch.empty(total + 3, 1), torch.full((total + 3, 1), -77.0)
                                    step.run(f.metadata, f.hidden, f.positions, output, {"gate": gate})
                                    outputs.append(output)
                                    gates.append(gate)
                                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
                                torch.testing.assert_close(gates[0], gates[1], rtol=0, atol=0)
                                self.assertIsNone(transaction.fallback)
                                if round_index == 0:
                                    rows = f.hidden[f.starts[ordinary] : f.starts[ordinary + 1], 0]
                                    self.assertEqual(candidate.call_rows[before_calls:].count(tuple(rows.tolist())), 1)
                                path = torch.full((2, 8), -1, dtype=torch.long)
                                counts = []
                                for request in range(2):
                                    if round_index == 0 and request == ordinary:
                                        counts.append(0)
                                        continue
                                    nodes = path_to(f.parents[request], f.widths[request] - 1)[:2]
                                    counts.append(len(nodes))
                                    path[request, : len(nodes)] = torch.tensor(nodes)
                                for step in (reference, transaction):
                                    step.commit(path, torch.tensor(counts))
                                for result in f.state.qsa_canonical_results:
                                    self.assertNotEqual(result["status"], "mismatch")
                                roots = [
                                    root + (f.widths[r] if round_index == 0 and r == ordinary else counts[r])
                                    for r, root in enumerate(roots)
                                ]


if __name__ == "__main__":
    unittest.main()
