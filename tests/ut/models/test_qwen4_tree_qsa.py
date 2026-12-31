# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU coverage of the QSA branch transaction, independent of NPU kernels."""

import importlib.util
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/tree_qsa.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_tree_qsa_reference", _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


@dataclass
class MainMetadata:
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


def indexer_metadata(table, starts, storage=4, compress_ratio=4):
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata

    tokens = starts[-1]
    requests = len(starts) - 1
    width = max(np.diff(starts))
    return QSAIndexerMetadata(
        block_table=torch.tensor(table),
        slot_mapping=torch.arange(tokens),
        seq_lens=torch.zeros(requests, dtype=torch.long),
        query_start_loc=torch.tensor(starts),
        token_to_req=torch.zeros(tokens, dtype=torch.long),
        logical_positions=torch.arange(tokens),
        visible_blocks=torch.zeros(tokens, dtype=torch.int32),
        k_work_metadata=torch.empty((0, 2), dtype=torch.int32),
        common_slot_mapping=torch.arange(tokens),
        num_actual_tokens=tokens,
        num_decodes=requests,
        num_decode_tokens=tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        max_query_len=width,
        decode_query_len=width,
        max_seq_len=512,
        storage_block_size=storage,
        compress_ratio=compress_ratio,
    )


class TestQwen4TreeQSA(unittest.TestCase):
    def test_stage_rebuilds_sibling_slots_at_compression_and_ring_boundaries(self):
        main = MainMetadata(8, 4, torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.arange(8))
        metadata = {
            "main": main,
            "raw": indexer_metadata([[1], [2]], [0, 4, 8]),
            "compressed": indexer_metadata([[3], [4]], [0, 4, 8]),
        }
        layer = SimpleNamespace(
            layer_name="main",
            kv_cache=(torch.empty((7, 4, 1, 1)),),
            _qsa_tree_row_axis=1,
            indexer=SimpleNamespace(
                compress_ratio=4,
                raw_key_cache=SimpleNamespace(prefix="raw"),
                compressed_key_cache=SimpleNamespace(prefix="compressed"),
            ),
        )
        batch = SimpleNamespace(num_reqs=2, query_start_loc_np=np.array([0, 4, 8]))
        tree = SimpleNamespace(parents_host=(-1, 0, 1, 1), counts_host=(3, 3))
        step = _MODULE.QSATerminalForkStep(layer, batch, tree)
        positions = torch.tensor([5, 6, 7, 7, 6, 7, 8, 8])
        for leaf in (2, 3):
            with self.subTest(leaf=leaf):
                _, actual_positions, view = step._stage(metadata, [0, 1], [leaf], positions)
                torch.testing.assert_close(actual_positions, torch.tensor([7, 8]))
                torch.testing.assert_close(view["main"].slot_mapping, torch.tensor([11, 24]))
                torch.testing.assert_close(view["raw"].slot_mapping, torch.tensor([7, 8]))
                torch.testing.assert_close(view["compressed"].slot_mapping, torch.tensor([13, -1]))
                torch.testing.assert_close(view["raw"].seq_lens, torch.tensor([8, 9]))
                torch.testing.assert_close(view["raw"].query_start_loc, torch.tensor([0, 1, 2]))

    def test_journal_commits_each_requests_selected_leaf(self):
        for axis in (1, 2):
            with self.subTest(row_axis=axis):
                shape = (4, 5, 2, 3) if axis == 1 else (4, 2, 5, 3)
                cache = torch.arange(np.prod(shape)).reshape(shape).float()
                original = cache.clone()
                # Includes a page boundary, a wrapped circular row and padding.
                journal = _MODULE.PageRowJournal(cache, torch.tensor([5, 14, -1]), row_axis=axis)
                parent = journal.parent.clone()
                for offset in (1000, 2000):
                    journal.restore_parent()
                    journal.write(parent + offset)
                    journal.save_leaf()
                journal.restore_parent()
                torch.testing.assert_close(cache, original)
                journal.commit(torch.tensor([1, -1, 0]))
                expected = parent.clone()
                expected[0] += 2000
                torch.testing.assert_close(journal.read(), expected)
                # Padded slot must not corrupt page zero.
                torch.testing.assert_close(cache[0], original[0])

    def test_apc_shared_prefix_survives_private_tail_branch_commits(self):
        for root in (64, 128):
            with self.subTest(prefix_hit_tokens=root):
                # At 64 the allocator has copied shared page 1 into private
                # pages 2/3. At 128 page 1 stays shared and 2/3 are new tails.
                tables = [[2, 4], [3, 5]] if root == 64 else [[1, 2], [1, 3]]
                main = torch.arange(6 * 128).reshape(6, 128, 1, 1).float()
                compressed = torch.arange(6 * 32).reshape(6, 32, 1, 1).float()
                raw = torch.arange(3 * 8).reshape(3, 8, 1, 1).float()
                for cache in (main, compressed):
                    cache[2].copy_(cache[1])
                    cache[3].copy_(cache[1])
                before = [cache.clone() for cache in (main, raw, compressed)]
                layer = SimpleNamespace(
                    layer_name="main",
                    kv_cache=(main,),
                    _qsa_tree_row_axis=1,
                    indexer=SimpleNamespace(
                        compress_ratio=4,
                        raw_key_cache=SimpleNamespace(prefix="raw", key_cache=raw, rope_position_cache=None),
                        compressed_key_cache=SimpleNamespace(prefix="compressed", kv_cache=compressed),
                    ),
                )
                metadata = {
                    "main": MainMetadata(10, 5, torch.tensor(tables), torch.arange(10)),
                    "raw": indexer_metadata([[1], [2]], [0, 5, 10], storage=8),
                    "compressed": indexer_metadata(tables, [0, 5, 10], storage=32),
                }
                batch = SimpleNamespace(num_reqs=2, query_start_loc_np=np.array([0, 5, 10]))
                tree = SimpleNamespace(parents_host=(-1, 0, 1, 2, 2), counts_host=(4, 4))
                step = _MODULE.QSATerminalForkStep(layer, batch, tree)
                positions = torch.tensor([root, root + 1, root + 2, root + 3, root + 3] * 2)
                _, _, view = step._stage(metadata, [0, 1], range(3), positions)
                step.spine_journals = step._make_journals(view)
                for journal in step.spine_journals:
                    journal.write(journal.parent + 10)
                    journal.save_leaf()
                _, _, view = step._stage(metadata, [0, 1], [3], positions)
                step.journals = step._make_journals(view)
                for offset in (20, 30):
                    for journal in step.journals:
                        journal.write(journal.parent + offset)
                        journal.save_leaf()
                        journal.restore_parent()
                step._request_indices = torch.tensor([0, 1])
                step.commit(torch.tensor([[0, 1, 2, 4]] * 2), torch.tensor([1, 4]))
                torch.testing.assert_close(main[1], before[0][1])
                torch.testing.assert_close(compressed[1], before[2][1])
                row = root % 128
                torch.testing.assert_close(main[2, row + 1], before[0][2, row + 1])
                torch.testing.assert_close(main[3, row + 3], before[0][3, row + 3] + 30)
                compressed_row = root // 4 % 32
                torch.testing.assert_close(compressed[2, compressed_row], before[2][2, compressed_row])
                torch.testing.assert_close(compressed[3, compressed_row], before[2][3, compressed_row] + 30)

    def test_terminal_topology_and_prefill_discrimination(self):
        for parents, depth in (((-1, 0, 1, 2, 2, 2), 3), ((-1, 0, 0, 0), 1), ((-1, 0, 1), 2)):
            with self.subTest(parents=parents):
                self.assertEqual(_MODULE.terminal_fork_depth(parents), depth)
        for parents in ((), (0, 0), (-1, 0, 0, 2), (-1, 0, 1, 0)):
            with self.subTest(invalid=parents), self.assertRaises(ValueError):
                _MODULE.terminal_fork_depth(parents)
        batch = SimpleNamespace(num_reqs=3, query_start_loc_np=np.array([0, 4, 8, 9]))
        tree = SimpleNamespace(parents_host=(-1, 0, 1, 1), counts_host=(3, -1, 0))
        step = _MODULE.QSATerminalForkStep(None, batch, tree)
        self.assertEqual(step.requests, [0])
        self.assertEqual(step.ordinary, [1, 2])

    def test_commit_uses_processed_terminal_and_selected_path(self):
        cache = torch.zeros((3, 4, 1))
        journal = _MODULE.PageRowJournal(cache, torch.tensor([4, 8]))
        for value in (10, 20):
            journal.write(torch.full_like(journal.parent, value))
            journal.save_leaf()
        step = object.__new__(_MODULE.QSATerminalForkStep)
        step.depth = 2
        step._request_indices = torch.tensor([0, 2])
        step.journals = [journal]
        step.spine_journals = []
        # req0 accepts sibling node3; req2 stops at its parent.
        step.commit(torch.tensor([[0, 1, 3], [0, 0, 0], [0, 1, 2]]), torch.tensor([3, 1, 2]))
        torch.testing.assert_close(journal.read(), torch.tensor([[20.0], [0.0]]))

    def test_spine_commit_restores_rejection_at_every_depth(self):
        # Four requests reject after root, after either spine token, or accept
        # a terminal sibling. Raw rows cross ring wrap; compressed writes occur
        # on different spine depths for each request.
        depth = 3
        counts = torch.tensor([1, 2, 3, 4])
        positions = torch.tensor([[6, 7, 8], [7, 8, 9], [8, 9, 10], [9, 10, 11]])
        requests = torch.arange(1, 5)[:, None]
        raw_slots = (requests * 8 + positions.remainder(8)).flatten()
        compressed_slots = torch.where((positions + 1).remainder(4) == 0, requests * 8 + positions // 4, -1).flatten()
        for slots in (raw_slots, compressed_slots):
            with self.subTest(slots=slots.tolist()):
                cache = torch.arange(40).float().reshape(5, 8, 1)
                original = cache.clone()
                journal = _MODULE.PageRowJournal(cache, slots)
                journal.write(journal.parent + 100)
                journal.save_leaf()
                step = object.__new__(_MODULE.QSATerminalForkStep)
                step.depth = depth
                step._request_indices = torch.arange(4)
                step.spine_journals = [journal]
                step.journals = []
                step.commit(torch.tensor([[0, 1, 2, 4]] * 4), counts)
                expected = original.clone()
                for request in range(4):
                    for node in range(depth):
                        slot = int(slots[request * depth + node])
                        if slot >= 0 and node < counts[request]:
                            expected[slot // 8, slot % 8] += 100
                torch.testing.assert_close(cache, expected)

    def test_padding_never_races_a_real_slot_zero_write(self):
        cache = torch.zeros((2, 4, 1))
        journal = _MODULE.PageRowJournal(cache, torch.tensor([0, -1, -1]))
        journal.write(torch.tensor([[11.0], [99.0], [100.0]]))
        torch.testing.assert_close(cache[0, 0], torch.tensor([11.0]))

    def test_scheduler_truncation_preserves_partial_forks(self):
        batch = SimpleNamespace(num_reqs=4, query_start_loc_np=np.array([0, 6, 11, 15, 15]))
        tree = SimpleNamespace(parents_host=(-1, 0, 1, 2, 2, 2), counts_host=(5, 4, 3, 0))
        step = _MODULE.QSATerminalForkStep(None, batch, tree)
        self.assertEqual(step.requests, [0, 1])
        self.assertEqual(step.ordinary, [2])

    def test_narrow_raw_ring_fails_before_any_spine_write(self):
        batch = SimpleNamespace(num_reqs=1, query_start_loc_np=np.array([0, 5]))
        tree = SimpleNamespace(parents_host=(-1, 0, 1, 2, 2), counts_host=(4,))
        layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=4, raw_key_cache=SimpleNamespace(prefix="raw")))
        step = _MODULE.QSATerminalForkStep(layer, batch, tree)
        with self.assertRaisesRegex(ValueError, "open compression group"):
            step.run(
                {"raw": SimpleNamespace(storage_block_size=4)},
                torch.empty((5, 1)),
                torch.arange(5),
                torch.ones((5, 1)),
                {},
            )

    def test_empty_rank_keeps_output_shape_without_branch_work(self):
        batch = SimpleNamespace(num_reqs=0, query_start_loc_np=np.array([0]))
        tree = SimpleNamespace(parents_host=(-1, 0, 1, 1), counts_host=())
        step = _MODULE.QSATerminalForkStep(None, batch, tree)
        output = torch.ones((8, 2))
        step.run({}, torch.empty((8, 2)), torch.zeros(8, dtype=torch.long), output, {})
        torch.testing.assert_close(output, torch.zeros_like(output))
        step.commit(torch.empty((0, 4), dtype=torch.long), torch.empty(0, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
