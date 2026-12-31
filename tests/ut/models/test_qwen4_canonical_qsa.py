# SPDX-License-Identifier: Apache-2.0
"""Real transaction classes on CPU; sparse math is the existing test fixture."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from tests.ut.models.test_qwen4_general_tree_qsa import ToySparseQSA, oracle_metadata
from tests.ut.models.test_qwen4_tree_qsa import MainMetadata, indexer_metadata
from vllm_ascend.models.qwen4_exp.tree_qsa_canonical import QSACanonicalTransaction, QSAGroupedCanonicalTransaction
from vllm_ascend.models.qwen4_exp.tree_qsa_chain import QSAChainPlan


def frame(parents, roots, ratio, base):
    widths, starts = [8, 6], np.array([0, 8, 14])
    storage = 16 if ratio == 4 else 256
    table = torch.tensor([[1, 2, 3], [4, 5, 6]])
    depths = [[0] * 8 for _ in roots]
    for request in range(2):
        for node in range(1, 8):
            depths[request][node] = depths[request][parents[request][node]] + 1
    logical = [roots[r] + depths[r][n] for r in range(2) for n in range(widths[r])]
    positions = torch.tensor([logical, [p + 3 for p in logical], [p + 7 for p in logical]])
    hidden = torch.tensor([base + r * 50 + n + 0.125 for r in range(2) for n in range(widths[r])])[:, None]
    batch = NS(num_reqs=2, query_start_loc_np=starts, spec_tree_parents=torch.tensor(parents, dtype=torch.int32))
    state = NS(
        mode="dflash",
        counts_host=(7, 5),
        max_depth=7,
        qsa_chain_mode="off",
        qsa_chain_plan=QSAChainPlan.from_host(parents, widths),
        qsa_canonical_results=[],
    )
    metadata = {
        "main": MainMetadata(14, 8, table, torch.arange(14)),
        "raw": indexer_metadata([[1], [2]], starts.tolist(), storage=storage, compress_ratio=ratio),
        "compressed": indexer_metadata(table.tolist(), starts.tolist(), storage=32, compress_ratio=ratio),
    }
    return NS(
        parents=parents,
        roots=roots,
        ratio=ratio,
        storage=storage,
        table=table,
        widths=widths,
        starts=starts,
        logical=logical,
        positions=positions,
        hidden=hidden,
        batch=batch,
        state=state,
        metadata=metadata,
    )


def initial_layer(f, hnd):
    shape = (7, 2, 128, 2) if hnd else (7, 128, 2, 2)
    caches = [
        torch.zeros(shape),
        torch.zeros(shape),
        torch.zeros((3, f.storage, 1, 1)),
        torch.zeros((3, f.storage, 1, 3), dtype=torch.long),
        torch.zeros((7, 32, 1, 1)),
    ]
    layer = ToySparseQSA(caches, hnd, f.ratio)
    for req, root in enumerate(f.roots):
        for pos in range(root):
            value = req * 100 + pos / 8
            for cache in layer.kv_cache:
                layer.main_row(cache, int(f.table[req, pos // 128]), pos % 128).fill_(value)
            layer.indexer.raw_key_cache.key_cache[req + 1, pos % f.storage, 0, 0] = value
            layer.indexer.raw_key_cache.rope_position_cache[req + 1, pos % f.storage, 0] = torch.tensor(
                [pos, pos + 3, pos + 7]
            )
        for group in range(root // f.ratio):
            layer.indexer.compressed_key_cache.kv_cache[int(f.table[req, group // 32]), group % 32, 0, 0] = (
                req * 100 + (group * f.ratio + (f.ratio - 1) / 2) / 8
            )
    return layer


def path_to(parents, tip):
    out = []
    while tip >= 0:
        out.append(tip)
        tip = parents[tip]
    return list(reversed(out))


def execute(model, f, req, path):
    result = torch.empty((1, 1))
    for node in path:
        row = f.starts[req] + node
        model._run_qsa(
            f.hidden[row : row + 1],
            f.positions[:, row : row + 1],
            result,
            oracle_metadata(f.table, req, f.logical[row], f.ratio, f.storage),
        )
    return result


def oracle_outputs(model, f, hnd):
    output = torch.zeros((17, 1))
    for req, width in enumerate(f.widths):
        for node in range(width):
            oracle = ToySparseQSA(model.caches(), hnd, f.ratio)
            output[f.starts[req] + node] = execute(oracle, f, req, path_to(f.parents[req], node))[0]
    return output


class TestCanonicalNoJournal(unittest.TestCase):
    def test_raw_null_block_matches_native_slot_producer(self):
        # Native circular_qsa_slot_mapping explicitly reserves physical block
        # zero for dummy/padding and produces -1 slots for it. Other journal
        # kinds retain their own slot>=0 contract; this test is raw-only.
        from vllm.models.qwen4_exp.common.qsa_indexer import circular_qsa_slot_mapping

        chain = [list(range(-1, 7)) for _ in range(2)]
        for ratio in (4, 128):
            for null_first in (False, True):
                with self.subTest(ratio=ratio, null_first=null_first):
                    roots = [126, 127] if ratio == 4 else [254, 255]
                    f = frame(chain, roots, ratio, 1000)
                    initial = initial_layer(f, False)
                    if null_first:
                        f.metadata["raw"].block_table[0, 0] = 0
                    transaction = QSACanonicalTransaction(initial, f.batch, f.state, "validate")
                    _, _, view = transaction.candidate.stage(f.metadata, f.positions)
                    raw = view[initial.indexer.raw_key_cache.prefix]
                    native = circular_qsa_slot_mapping(
                        raw.block_table, raw.token_to_req, raw.logical_positions, f.storage
                    )
                    torch.testing.assert_close(raw.slot_mapping, native, rtol=0, atol=0)
                    self.assertEqual(bool((raw.slot_mapping[:8] < 0).all()), null_first)
                    transaction.reference.journals = transaction.reference._make_tree_journals(f.metadata, f.positions)
                    transaction._capture_raw_rings(view)
                    owners = torch.arange(2).repeat_interleave(f.storage)
                    positions = torch.arange(f.storage).repeat(2)
                    expected_slots = circular_qsa_slot_mapping(raw.block_table, owners, positions, f.storage)
                    for ring, slots, size in transaction.raw_checks.values():
                        self.assertEqual(size, f.storage)
                        torch.testing.assert_close(slots, expected_slots, rtol=0, atol=0)
                        self.assertEqual(bool(ring.valid[: f.storage].all()), not null_first)
                        self.assertTrue(bool(ring.valid[f.storage :].all()))

    def test_grouped_gate_scatter_and_ordinary_fallback(self):
        class GateQSA(ToySparseQSA):
            def _run_qsa(self, hidden, positions, output, _tree_metadata, **kwargs):
                super()._run_qsa(hidden, positions, output, _tree_metadata, **kwargs)
                kwargs["gate"].copy_(hidden * 2 + 3)

        chain = list(range(-1, 7))
        branch = [-1, 0, 1, 1, 3, 0, 5, 6]
        for ordinary in (False, True):
            f = frame([chain, chain if ordinary else branch], [126, 127], 4, 1000)
            if ordinary:
                f.state.counts_host = (-1, 5)
            f.state.qsa_chain_mode = "validate"
            f.state.qsa_chain_results = []
            initial = initial_layer(f, False)
            actual = GateQSA(initial.caches(), False, 4)
            transaction = QSAGroupedCanonicalTransaction(actual, f.batch, f.state, "validate")
            output, gate = torch.empty((17, 1)), torch.full((17, 1), -999.0)
            transaction.run(f.metadata, f.hidden, f.positions, output, {"gate": gate})
            torch.testing.assert_close(output, oracle_outputs(initial, f, False), rtol=0, atol=0)
            torch.testing.assert_close(gate[:14], f.hidden * 2 + 3, rtol=0, atol=0)
            torch.testing.assert_close(gate[14:], torch.full((3, 1), -999.0), rtol=0, atol=0)
            self.assertEqual(transaction.fallback is not None, ordinary)
            if ordinary:
                self.assertEqual(f.state.qsa_canonical_results[-1]["status"], "fallback")

    def test_grouped_mixed_three_rounds_partial_and_compression(self):
        chain = list(range(-1, 7))
        branch = [-1, 0, 1, 1, 3, 0, 5, 6]
        # Both global request orders, including the shorter branch request,
        # exercise global token scatter and local journal-owner remapping.
        for ratio in (4, 128):
            for hnd in (False, True):
                for reverse in (False, True):
                    for first_counts in ((0, 3), (3, 0), (8, 6)):
                        with self.subTest(ratio=ratio, hnd=hnd, reverse=reverse, counts=first_counts):
                            roots = [126, 127] if ratio == 4 else [254, 255]
                            initial = frame([chain, branch], roots, ratio, 1000)
                            actual = initial_layer(initial, hnd)
                            committed = ToySparseQSA(actual.caches(), hnd, ratio)
                            for round_index in range(3):
                                parents = [chain, branch] if (round_index % 2 == 0) != reverse else [branch, chain]
                                f = frame(parents, roots, ratio, 1000 + round_index * 1000)
                                f.state.qsa_chain_mode = "validate"
                                f.state.qsa_chain_results = []
                                transaction = QSAGroupedCanonicalTransaction(actual, f.batch, f.state, "validate")
                                output = torch.full((17, 1), -999.0)
                                transaction.run(f.metadata, f.hidden, f.positions, output, {})
                                torch.testing.assert_close(output, oracle_outputs(committed, f, hnd), rtol=0, atol=0)
                                counts = first_counts if round_index == 0 else (3, 4)
                                paths = []
                                for req, count in enumerate(counts):
                                    # Select a legal path of requested length;
                                    # branch tips 2/4 are a depth-three/four path.
                                    if parents[req] == chain:
                                        paths.append(list(range(count)))
                                    else:
                                        tip = max(range(f.widths[req]), key=lambda n: len(path_to(parents[req], n)))
                                        paths.append(path_to(parents[req], tip)[:count])
                                counts = tuple(map(len, paths))
                                accepted = torch.full((2, 8), -1, dtype=torch.long)
                                for req, path in enumerate(paths):
                                    accepted[req, : len(path)] = torch.tensor(path)
                                transaction.commit(accepted, torch.tensor(counts))
                                self.assertEqual(f.state.qsa_canonical_results[-1]["status"], "passed")
                                self.assertEqual(f.state.qsa_chain_results[-1]["status"], "passed")
                                for req, path in enumerate(paths):
                                    execute(committed, f, req, path)
                                roots = [root + count for root, count in zip(roots, counts)]

    def test_two_rounds_with_rejection_and_compression_boundaries(self):
        chain = [list(range(-1, 7)) for _ in range(2)]
        branch = [[-1, 0, 1, 1, 3, 0, 5, 6], [-1, 0, 1, 2, 1, 4, 5, 6]]
        for ratio in (4, 128):
            for hnd in (False, True):
                for counts in ((0, 0), (1, 1), (3, 4), (8, 6)):
                    for next_parents in (chain, branch):
                        with self.subTest(ratio=ratio, hnd=hnd, counts=counts, next_parents=next_parents):
                            roots = [126, 127] if ratio == 4 else [254, 255]
                            first = frame(chain, roots, ratio, 1000)
                            initial = initial_layer(first, hnd)
                            actual = ToySparseQSA(initial.caches(), hnd, ratio)
                            transaction = QSACanonicalTransaction(actual, first.batch, first.state, "validate")
                            output = torch.empty((17, 1))
                            transaction.run(first.metadata, first.hidden, first.positions, output, {})
                            self.assertFalse(transaction.candidate.journals)
                            torch.testing.assert_close(output, oracle_outputs(initial, first, hnd), rtol=0, atol=0)
                            self.assertEqual(
                                first.state.qsa_canonical_results[-1]["status"], "outputs_passed_pending_commit"
                            )
                            after_run = [cache.clone() for cache in actual.caches()]
                            accepted = torch.arange(8).repeat(2, 1)
                            transaction.commit(accepted, torch.tensor(counts))
                            self.assertEqual(first.state.qsa_canonical_results[-1]["status"], "passed")
                            # No-op commit is observable: no physical rollback.
                            for a, b in zip(actual.caches(), after_run):
                                torch.testing.assert_close(a, b, rtol=0, atol=0)
                            committed = ToySparseQSA(initial.caches(), hnd, ratio)
                            for req, count in enumerate(counts):
                                execute(committed, first, req, list(range(count)))
                            second = frame(
                                next_parents, [root + count for root, count in zip(roots, counts)], ratio, 2000
                            )
                            wanted = oracle_outputs(committed, second, hnd)
                            next_transaction = QSACanonicalTransaction(actual, second.batch, second.state, "validate")
                            next_transaction.run(second.metadata, second.hidden, second.positions, output, {})
                            torch.testing.assert_close(output, wanted, rtol=0, atol=0)
                            tips = [2, 4]
                            paths = [path_to(next_parents[req], tip) for req, tip in enumerate(tips)]
                            path_tensor = torch.zeros((2, 8), dtype=torch.long)
                            for req, path in enumerate(paths):
                                path_tensor[req, : len(path)] = torch.tensor(path)
                            next_transaction.commit(path_tensor, torch.tensor([len(path) for path in paths]))
                            self.assertEqual(
                                second.state.qsa_canonical_results[-1]["status"],
                                "passed" if next_parents == chain else "fallback",
                            )


if __name__ == "__main__":
    unittest.main()
