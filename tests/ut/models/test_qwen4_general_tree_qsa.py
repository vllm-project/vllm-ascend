# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache-transaction properties; toy math does not certify NPU QSA numerics."""

import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tests.ut.models.test_qwen4_tree_qsa import _MODULE, MainMetadata, indexer_metadata
from vllm_ascend.models.qwen4_exp.tree_qsa_chain import (
    QSAChainPlan,
    QSAChainSegmentStep,
    QSAChainTransaction,
    UnsupportedChainTransaction,
)


class ToySparseQSA:
    """CPU cache writer with compression and sparse visible-group reads.

    It deliberately reads ancestor raw rows and main/compressed cache rows so
    sibling leakage changes outputs. The oracle below runs each ancestor path
    independently without the transaction or its metadata-subsetting helper.
    """

    layer_name = "main"

    def __init__(self, caches, hnd, compress_ratio=4):
        self.kv_cache = tuple(cache.clone() for cache in caches[:2])
        self.indexer = SimpleNamespace(
            compress_ratio=compress_ratio,
            raw_key_cache=SimpleNamespace(
                prefix="raw", key_cache=caches[2].clone(), rope_position_cache=caches[3].clone()
            ),
            compressed_key_cache=SimpleNamespace(prefix="compressed", kv_cache=caches[4].clone()),
        )
        self._qsa_tree_row_axis = 2 if hnd else 1
        self.raw_storage = caches[2].shape[1]

    def caches(self):
        return (
            *self.kv_cache,
            self.indexer.raw_key_cache.key_cache,
            self.indexer.raw_key_cache.rope_position_cache,
            self.indexer.compressed_key_cache.kv_cache,
        )

    def main_row(self, cache, block, row):
        return cache[block, :, row] if self._qsa_tree_row_axis == 2 else cache[block, row]

    def _run_qsa(self, hidden, positions, output, _tree_metadata, **kwargs):
        del kwargs
        main, raw, compressed = (_tree_metadata[name] for name in ("main", "raw", "compressed"))
        keys, values = self.kv_cache
        ring = self.indexer.raw_key_cache.key_cache
        rope = self.indexer.raw_key_cache.rope_position_cache
        groups = self.indexer.compressed_key_cache.kv_cache
        ratio = self.indexer.compress_ratio
        chunks = {}
        for i in range(hidden.shape[0]):
            owner, pos = int(raw.token_to_req[i]), int(raw.logical_positions[i])
            chunks[(owner, pos)] = hidden[i, 0]
            slot = int(main.slot_mapping[i])
            if slot >= 0:
                self.main_row(keys, slot // 128, slot % 128).fill_(hidden[i, 0])
                self.main_row(values, slot // 128, slot % 128).fill_(2 * hidden[i, 0] + 1)
        # Compression reads the old ring before writing the current chunk.
        for i in range(hidden.shape[0]):
            owner, pos = int(raw.token_to_req[i]), int(raw.logical_positions[i])
            slot = int(compressed.slot_mapping[i])
            if slot >= 0:
                block = int(raw.block_table[owner, 0])
                group = [
                    chunks[(owner, p)] if (owner, p) in chunks else ring[block, p % self.raw_storage, 0, 0]
                    for p in range(pos - ratio + 1, pos + 1)
                ]
                groups[slot // 32, slot % 32, 0, 0] = torch.stack(group).sum() / ratio
        for i in range(hidden.shape[0]):
            slot = int(raw.slot_mapping[i])
            if slot >= 0:
                ring[slot // self.raw_storage, slot % self.raw_storage, 0, 0] = hidden[i, 0]
                rope[slot // self.raw_storage, slot % self.raw_storage, 0] = (
                    positions[:, i] if positions.ndim == 2 else positions[i]
                )
        for i in range(hidden.shape[0]):
            owner, pos = int(raw.token_to_req[i]), int(raw.logical_positions[i])
            main_sum = sum(
                self.main_row(keys, int(main.block_table[owner, p // 128]), p % 128).sum()
                for p in range(pos - 3, pos + 1)
            )
            visible = (pos + 1) // ratio
            candidates = torch.stack(
                [groups[int(compressed.block_table[owner, g // 32]), g % 32, 0, 0] for g in range(visible)]
            )
            output[i, 0] = main_sum + candidates.topk(min(2, visible)).values.sum()


def oracle_metadata(table, request, position, compress_ratio=4, raw_storage=16):
    main_slot = int(table[request, position // 128]) * 128 + position % 128
    main = MainMetadata(1, 1, table[request : request + 1], torch.tensor([main_slot]))
    raw = indexer_metadata([[request + 1]], [0, 1], storage=raw_storage, compress_ratio=compress_ratio)
    compressed = indexer_metadata(
        table[request : request + 1].tolist(), [0, 1], storage=32, compress_ratio=compress_ratio
    )
    for view in (raw, compressed):
        view.logical_positions = torch.tensor([position])
        view.seq_lens = torch.tensor([position + 1])
    raw.slot_mapping = torch.tensor([(request + 1) * raw_storage + position % raw_storage])
    group = position // compress_ratio
    compressed.slot_mapping = torch.tensor(
        [int(table[request, group // 32]) * 32 + group % 32 if (position + 1) % compress_ratio == 0 else -1]
    )
    return {"main": main, "raw": raw, "compressed": compressed}


class TestGeneralTreeQSA(unittest.TestCase):
    def test_random_topologies_equal_independent_paths_and_commits(self):
        # Different parent matrices per request, internal forks, truncated
        # trees, root-only decode, ordinary prefill and an empty request.
        for seed in range(10):
            for hnd in (False, True):
                with self.subTest(seed=seed, hnd=hnd):
                    self.check_tree(seed, hnd)

    def test_strided_dispatch_and_declined_fallback_preserve_tree_transactions(self):
        for supported in (False, True):
            for hnd in (False, True):
                calls = {"gather": 0, "scatter": 0}

                def gather(cache, slots, *, row_axis, calls=calls, supported=supported):
                    calls["gather"] += 1
                    if not supported or cache.dtype == torch.long:
                        return SimpleNamespace(supported=False)
                    block = cache.shape[row_axis]
                    safe = slots.clamp_min(0).long()
                    values = (
                        cache[safe // block, safe % block] if row_axis == 1 else cache[safe // block, :, safe % block]
                    )
                    return SimpleNamespace(supported=True, value=values.clone())

                def scatter(cache, slots, values, *, row_axis, calls=calls, supported=supported):
                    calls["scatter"] += 1
                    if not supported or cache.dtype == torch.long:
                        return SimpleNamespace(supported=False)
                    valid = slots >= 0
                    selected = slots[valid].long()
                    block = cache.shape[row_axis]
                    if row_axis == 1:
                        cache[selected // block, selected % block] = values[valid]
                    else:
                        cache[selected // block, :, selected % block] = values[valid]
                    return SimpleNamespace(supported=True)

                wrappers = SimpleNamespace(try_gather_qsa_rows=gather, try_scatter_qsa_rows_=scatter)
                with (
                    self.subTest(supported=supported, hnd=hnd),
                    patch.dict(sys.modules, {"vllm_ascend.ops.triton.qwen4_exp.qsa_row_copy": wrappers}),
                ):
                    self.check_tree(0, hnd, use_strided_row_copy=True)
                self.assertGreater(calls["gather"], 0)
                self.assertGreater(calls["scatter"], 0)

    def check_tree(self, seed, hnd, *, use_strided_row_copy=False):
        rng = random.Random(seed)
        slots, requests = 8, 5
        widths = [slots, slots - 2, 1, 2, 0]
        starts = np.array([0, *np.cumsum(widths)])
        parents = [[-1] + [rng.randrange(node) for node in range(1, slots)] for _ in range(requests)]
        if seed == 0:
            parents[0] = [-1] + list(range(slots - 1))
            parents[1] = [-1] + [0] * (slots - 1)
        roots = [126, 127, 128, 129, 130]
        depth = [[0] * slots for _ in range(requests)]
        for request in range(requests):
            for node in range(1, slots):
                depth[request][node] = depth[request][parents[request][node]] + 1
        logical = [
            roots[r] + (depth[r][node] if r != 3 else node) for r in range(requests) for node in range(widths[r])
        ]
        positions = torch.tensor([logical, [p + 3 for p in logical], [p + 7 for p in logical]])
        table = torch.arange(1, requests * 2 + 1).reshape(requests, 2)
        shape = (11, 2, 128, 2) if hnd else (11, 128, 2, 2)
        caches = [
            torch.zeros(shape),
            torch.zeros(shape),
            torch.zeros((6, 16, 1, 1)),
            torch.zeros((6, 16, 1, 3), dtype=torch.long),
            torch.zeros((11, 32, 1, 1)),
        ]
        initial = ToySparseQSA(caches, hnd)
        for r in range(requests):
            for p in range(roots[r]):
                value = torch.tensor(r * 100 + p / 8)
                for cache in initial.kv_cache:
                    initial.main_row(cache, int(table[r, p // 128]), p % 128).fill_(value)
                initial.indexer.raw_key_cache.key_cache[r + 1, p % 16, 0, 0] = value
                initial.indexer.raw_key_cache.rope_position_cache[r + 1, p % 16, 0] = torch.tensor([p, p + 3, p + 7])
            for group in range(roots[r] // 4):
                initial.indexer.compressed_key_cache.kv_cache[int(table[r, group // 32]), group % 32, 0, 0] = (
                    r * 100 + (group * 4 + 1.5) / 8
                )
        hidden = torch.tensor([r * 50 + node + 0.125 * seed for r in range(requests) for node in range(widths[r])])[
            :, None
        ]
        batch = SimpleNamespace(
            num_reqs=requests, query_start_loc_np=starts, spec_tree_parents=torch.tensor(parents, dtype=torch.int32)
        )
        state = SimpleNamespace(mode="dflash", counts_host=(7, 5, 0, -1, -1), max_depth=slots - 1)
        layer = ToySparseQSA(initial.caches(), hnd)
        step = _MODULE.QSAGeneralTreeStep(layer, batch, state, use_strided_row_copy=use_strided_row_copy)
        metadata = {
            "main": MainMetadata(len(logical), slots, table, torch.arange(len(logical))),
            "raw": indexer_metadata([[r + 1] for r in range(requests)], starts.tolist(), storage=16),
            "compressed": indexer_metadata(table.tolist(), starts.tolist(), storage=32),
        }
        output = torch.empty((len(logical) + 3, 1))
        step.run(metadata, hidden, positions, output, {})
        self.assertTrue(all(journal.rows.use_strided_row_copy == use_strided_row_copy for journal in step.journals))
        expected = torch.zeros_like(output)

        def path_to(request, tip):
            path = [tip]
            while path[-1] != 0:
                path.append(parents[request][path[-1]])
            return list(reversed(path))

        def execute_path(model, request, path):
            result = torch.empty((1, 1))
            for node in path:
                row = starts[request] + node
                model._run_qsa(
                    hidden[row : row + 1],
                    positions[:, row : row + 1],
                    result,
                    oracle_metadata(table, request, logical[row]),
                )
            return result

        for r in range(4):
            for node in range(widths[r]):
                oracle = ToySparseQSA(initial.caches(), hnd)
                path = list(range(node + 1)) if r == 3 else path_to(r, node)
                expected[starts[r] + node] = execute_path(oracle, r, path)[0]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        accepted_path = torch.zeros((requests, slots), dtype=torch.long)
        counts = torch.zeros(requests, dtype=torch.long)
        committed = ToySparseQSA(initial.caches(), hnd)
        for r in range(4):
            path = list(range(widths[r])) if r == 3 else path_to(r, rng.randrange(widths[r]))
            counts[r] = len(path)
            accepted_path[r, : len(path)] = torch.tensor(path)
            execute_path(committed, r, path)
        step.commit(accepted_path, counts)
        for actual, reference in zip(layer.caches(), committed.caches()):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_empty_batch_has_no_tree_cache_side_effects(self):
        batch = SimpleNamespace(
            num_reqs=0, query_start_loc_np=np.array([0]), spec_tree_parents=torch.empty((0, 5), dtype=torch.int32)
        )
        state = SimpleNamespace(mode="dflash", counts_host=())
        step = _MODULE.QSAGeneralTreeStep(None, batch, state)
        output = torch.ones((4, 2))
        step.run({}, torch.empty((4, 2)), torch.zeros(4, dtype=torch.long), output, {})
        torch.testing.assert_close(output, torch.zeros_like(output))
        step.commit(torch.empty((0, 5), dtype=torch.long), torch.empty(0, dtype=torch.long))

    def test_wide_tree_journals_logical_rows_before_flat_ring_trimming(self):
        # Twenty siblings have one depth, even though the flattened query is
        # wider than the eight-row ring. Its root row must remain journaled.
        width = 21
        parents = torch.tensor([[-1] + [0] * (width - 1)], dtype=torch.int32)
        batch = SimpleNamespace(num_reqs=1, query_start_loc_np=np.array([0, width]), spec_tree_parents=parents)
        state = SimpleNamespace(mode="dflash", counts_host=(width - 1,), max_depth=1)
        layer = SimpleNamespace(
            layer_name="main",
            kv_cache=(torch.zeros((3, 128, 1, 1)),),
            _qsa_tree_row_axis=1,
            indexer=SimpleNamespace(
                compress_ratio=4,
                raw_key_cache=SimpleNamespace(
                    prefix="raw", key_cache=torch.zeros((2, 8, 1, 1)), rope_position_cache=None
                ),
                compressed_key_cache=SimpleNamespace(prefix="compressed", kv_cache=torch.zeros((3, 32, 1, 1))),
            ),
        )
        metadata = {
            "main": MainMetadata(width, width, torch.tensor([[1]]), torch.arange(width)),
            "raw": indexer_metadata([[1]], [0, width], storage=8),
            "compressed": indexer_metadata([[1]], [0, width], storage=32),
        }
        step = _MODULE.QSAGeneralTreeStep(layer, batch, state)
        journals = step._make_tree_journals(metadata, torch.tensor([6] + [7] * (width - 1)))
        raw = journals[1].rows
        torch.testing.assert_close(raw.blocks * raw.block_size + raw.rows, torch.tensor([14, 15]))
        self.assertEqual(raw.parent.shape[0], 2)


class TestChainSegmentQSA(unittest.TestCase):
    def test_real_transaction_matches_independent_sparse_paths_and_partial_commits(self):
        for ratio in (4, 128):
            for hnd in (False, True):
                for forced_fallback in (False, True):
                    with self.subTest(ratio=ratio, hnd=hnd, forced_fallback=forced_fallback):
                        self.check_transaction(hnd, forced_fallback, ratio)

    def check_transaction(self, hnd, forced_fallback, ratio):
        parents = [[-1, 0, 1, 1, 3, 0, 5, 6], [-1, 0, 1, 2, 1, 4, 5, 6]]
        widths, roots = [8, 6], ([126, 127] if ratio == 4 else [254, 255])
        raw_storage = 16 if ratio == 4 else 256
        starts = np.array([0, 8, 14])
        table = torch.tensor([[1, 2, 3], [4, 5, 6]])
        shape = (7, 2, 128, 2) if hnd else (7, 128, 2, 2)
        caches = [
            torch.zeros(shape),
            torch.zeros(shape),
            torch.zeros((3, raw_storage, 1, 1)),
            torch.zeros((3, raw_storage, 1, 3), dtype=torch.long),
            torch.zeros((7, 32, 1, 1)),
        ]
        initial = ToySparseQSA(caches, hnd, ratio)
        for req, root in enumerate(roots):
            for pos in range(root):
                value = req * 100 + pos / 8
                for cache in initial.kv_cache:
                    initial.main_row(cache, int(table[req, pos // 128]), pos % 128).fill_(value)
                initial.indexer.raw_key_cache.key_cache[req + 1, pos % raw_storage, 0, 0] = value
                initial.indexer.raw_key_cache.rope_position_cache[req + 1, pos % raw_storage, 0] = torch.tensor(
                    [pos, pos + 3, pos + 7]
                )
            for group in range(root // ratio):
                initial.indexer.compressed_key_cache.kv_cache[int(table[req, group // 32]), group % 32, 0, 0] = (
                    req * 100 + (group * ratio + (ratio - 1) / 2) / 8
                )
        depths = [[0] * 8 for _ in roots]
        for req in range(2):
            for node in range(1, 8):
                depths[req][node] = depths[req][parents[req][node]] + 1
        logical = [roots[req] + depths[req][node] for req in range(2) for node in range(widths[req])]
        positions = torch.tensor([logical, [pos + 3 for pos in logical], [pos + 7 for pos in logical]])
        hidden = torch.tensor([req * 50 + node + 0.125 for req in range(2) for node in range(widths[req])])[:, None]
        batch = SimpleNamespace(
            num_reqs=2, query_start_loc_np=starts, spec_tree_parents=torch.tensor(parents, dtype=torch.int32)
        )
        state = SimpleNamespace(
            mode="dflash",
            counts_host=(7, 5),
            max_depth=7,
            qsa_chain_plan=QSAChainPlan.from_host(parents, widths),
            qsa_chain_results=[],
        )
        metadata = {
            "main": MainMetadata(14, 8, table, torch.arange(14)),
            "raw": indexer_metadata([[1], [2]], starts.tolist(), storage=raw_storage, compress_ratio=ratio),
            "compressed": indexer_metadata(table.tolist(), starts.tolist(), storage=32, compress_ratio=ratio),
        }
        layer = ToySparseQSA(initial.caches(), hnd, ratio)
        step = QSAChainTransaction(layer, batch, state, "validate")
        output = torch.empty((17, 1))
        capture_guard = (
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False)
            if hasattr(torch, "npu")
            else patch.dict({}, {})
        )
        writer_guard = (
            patch.object(
                QSAChainSegmentStep, "_writer_maps", side_effect=UnsupportedChainTransaction("forced alias rejection")
            )
            if forced_fallback
            else patch.dict({}, {})
        )
        with capture_guard, writer_guard:
            step.run(metadata, hidden, positions, output, {})
        self.assertEqual(state.qsa_chain_results[-1]["status"], "fallback" if forced_fallback else "passed")
        if not forced_fallback:
            self.assertLess(step.selected.calls, max(widths))

        def path_to(req, tip):
            path = []
            while tip >= 0:
                path.append(tip)
                tip = parents[req][tip]
            return list(reversed(path))

        def execute(model, req, path):
            result = torch.empty((1, 1))
            for node in path:
                row = starts[req] + node
                model._run_qsa(
                    hidden[row : row + 1],
                    positions[:, row : row + 1],
                    result,
                    oracle_metadata(table, req, logical[row], ratio, raw_storage),
                )
            return result

        expected_output = torch.zeros_like(output)
        for req, width in enumerate(widths):
            for node in range(width):
                oracle = ToySparseQSA(initial.caches(), hnd, ratio)
                expected_output[starts[req] + node] = execute(oracle, req, path_to(req, node))[0]
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
        for choices in ((-1, -1), (0, 1), (2, 3), (7, 5)):
            oracle = ToySparseQSA(initial.caches(), hnd, ratio)
            accepted = torch.zeros((2, 8), dtype=torch.long)
            counts = torch.zeros(2, dtype=torch.long)
            for req, tip in enumerate(choices):
                path = path_to(req, tip)
                counts[req] = len(path)
                if path:
                    accepted[req, : len(path)] = torch.tensor(path)
                    execute(oracle, req, path)
            step.commit(accepted, counts)
            for actual, expected in zip(layer.caches(), oracle.caches()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
