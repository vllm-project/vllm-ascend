# SPDX-License-Identifier: Apache-2.0
"""Real Torch CPU snapshots; the sparse arithmetic fixture is not an NPU model."""

import random
import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from tests.ut.models.qsa_chain_serial_snapshot_reference import serial_snapshot_run
from tests.ut.models.test_qwen4_general_tree_qsa import ToySparseQSA
from tests.ut.models.test_qwen4_tree_qsa import MainMetadata, indexer_metadata
from vllm_ascend.models.qwen4_exp.tree_qsa import QSAGeneralTreeStep
from vllm_ascend.models.qwen4_exp.tree_qsa_chain import QSAChainPlan, QSAChainSegmentStep


class OldChain(QSAChainSegmentStep):
    run = serial_snapshot_run


def bits_equal(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def make_frame(n, roots, ratio, round_index):
    rng = random.Random(20261230 + round_index)
    widths = [8 if n == 1 else 2 + request % 7 for request in range(n)]
    parents = []
    for request in range(n):
        row = [-1] + [rng.randrange(node) for node in range(1, 8)]
        if request % 5 == 0 and round_index == 0:
            row = list(range(-1, 7))
        elif request % 5 == 1:
            row = [-1] + [0] * 7
        parents.append(row)
    starts = np.array([0, *np.cumsum(widths)])
    # Scramble physical owner order to reject assumptions that sorted journal
    # rows are in request order. Every mutable page remains request-private.
    page_ids = list(range(1, 3 * n + 1))
    allocation_rng = random.Random(331)
    allocation_rng.shuffle(page_ids)
    table = torch.tensor(page_ids).reshape(n, 3)
    raw_pages = list(range(1, n + 1))
    allocation_rng.shuffle(raw_pages)
    logical = []
    for request, width in enumerate(widths):
        depths = [0]
        for node in range(1, width):
            depths.append(depths[parents[request][node]] + 1)
        logical.extend(roots[request] + depth for depth in depths)
    total = int(starts[-1])
    batch = NS(num_reqs=n, query_start_loc_np=starts, spec_tree_parents=torch.tensor(parents, dtype=torch.int32))
    state = NS(
        counts_host=tuple(width - 1 for width in widths),
        max_depth=7,
        qsa_chain_plan=QSAChainPlan.from_host(parents, widths),
    )
    storage = 16 if ratio == 4 else 256
    metadata = {
        "main": MainMetadata(total, max(widths), table, torch.arange(total)),
        "raw": indexer_metadata([[page] for page in raw_pages], starts.tolist(), storage=storage, compress_ratio=ratio),
        "compressed": indexer_metadata(table.tolist(), starts.tolist(), storage=32, compress_ratio=ratio),
    }
    return NS(
        batch=batch,
        state=state,
        parents=parents,
        widths=widths,
        starts=starts,
        metadata=metadata,
        positions=torch.tensor([logical, [x + 3 for x in logical], [x + 7 for x in logical]]),
        hidden=(torch.arange(total).float() / 8 + 1000 * (round_index + 1))[:, None],
        storage=storage,
    )


class TestVectorSnapshots(unittest.TestCase):
    def test_all_snapshots_old_chain_general_and_two_round_commit(self):
        for n in (1, 2, 64):
            for ratio in (4, 128):
                for hnd in (False, True):
                    with self.subTest(n=n, ratio=ratio, hnd=hnd):
                        roots = [(126 if ratio == 4 else 254) + request % 2 for request in range(n)]
                        storage = 16 if ratio == 4 else 256
                        shape = (3 * n + 1, 2, 128, 2) if hnd else (3 * n + 1, 128, 2, 2)
                        shapes = [shape, shape, (n + 1, storage, 1, 1), (n + 1, storage, 1, 3), (3 * n + 1, 32, 1, 1)]
                        initial = [torch.arange(np.prod(s)).reshape(s).float() / 2048 for s in shapes]
                        initial[3] = initial[3].long()
                        models = [ToySparseQSA(initial, hnd, ratio) for _ in range(3)]
                        for round_index in range(2):
                            frame = make_frame(n, roots, ratio, round_index)
                            steps = [
                                cls(model, frame.batch, frame.state)
                                for cls, model in zip((QSAGeneralTreeStep, OldChain, QSAChainSegmentStep), models)
                            ]
                            outputs = []
                            for step in steps:
                                output = torch.empty((int(frame.starts[-1]) + 3, 1))
                                step.run(frame.metadata, frame.hidden, frame.positions, output, {})
                                outputs.append(output)
                            for output in outputs[1:]:
                                self.assertTrue(bits_equal(output, outputs[0]))
                            reference = steps[0]
                            for step in steps[1:]:
                                self.assertEqual(len(step.journals), len(reference.journals))
                                for actual, expected in zip(step.journals, reference.journals):
                                    self.assertTrue(bits_equal(actual.owners, expected.owners))
                                    for name in ("blocks", "rows", "parent"):
                                        self.assertTrue(
                                            bits_equal(getattr(actual.rows, name), getattr(expected.rows, name))
                                        )
                                    self.assertEqual(len(actual.rows.leaves), len(expected.rows.leaves))
                                    for a, b in zip(actual.rows.leaves, expected.rows.leaves):
                                        self.assertTrue(bits_equal(a, b))
                            self.assertEqual(steps[1].calls, steps[2].calls)
                            path = torch.full((n, 8), -1, dtype=torch.long)
                            counts = []
                            for request, width in enumerate(frame.widths):
                                nodes, tip = [], width - 1
                                while tip >= 0:
                                    nodes.append(tip)
                                    tip = frame.parents[request][tip]
                                nodes.reverse()
                                nodes = nodes[: (request + round_index) % (len(nodes) + 1)]
                                counts.append(len(nodes))
                                path[request, : len(nodes)] = torch.tensor(nodes)
                            for step in steps:
                                step.commit(path, torch.tensor(counts))
                            for model in models[1:]:
                                for actual, expected in zip(model.caches(), models[0].caches()):
                                    self.assertTrue(bits_equal(actual, expected))
                            roots = [root + count for root, count in zip(roots, counts)]


if __name__ == "__main__":
    unittest.main()
