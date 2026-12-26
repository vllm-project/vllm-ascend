# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the FlashMLA KV SWA batching policy.

Pins the can_batch eligibility gate on a fully controlled request/builder pair
and the group flush: per-request fallback, capture-mode bypass and the
pointer-record cache that feeds the batched triton launch.
"""

import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.models.deepseek_v41.flashmla_kv import batch_swa

_WINDOW = "a5-causal-swa:w128"


class _Req:
    def __init__(self, **overrides):
        tokens = 2
        self.num_input_tokens = tokens
        self.causal = True
        self.num_prefills = 0
        self.replay_seq_lens = None
        self.positions = torch.zeros(tokens, dtype=torch.int32)
        self.flat_slot_mapping = torch.zeros(tokens, dtype=torch.int32)
        self.block_table = torch.zeros(2, 4, dtype=torch.int32)
        self.query_start_loc = torch.zeros(3, dtype=torch.int32)
        self.num_reqs = 2
        self.storage_block_size = 128
        self.ori_sparse_indices = torch.zeros(tokens, 128, dtype=torch.int32)
        self.ori_topk_length = torch.zeros(tokens, dtype=torch.int32)
        self.flashmla_long_topk = 2
        for name, value in overrides.items():
            setattr(self, name, value)


def _builder(req, *, window_size=128, registered=True):
    metadata = {}
    if registered:
        metadata[_WINDOW] = (req.ori_sparse_indices, req.ori_topk_length)
    return types.SimpleNamespace(common_v41_batch_metadata=metadata, _window_size=window_size)


def _make_entry(builder, req, write):
    return (builder, req, (torch.zeros(2), torch.zeros(2), torch.zeros(2)), write)


class TestCanBatch(unittest.TestCase):
    def test_eligible_request_is_batched(self):
        req = _Req()
        self.assertTrue(batch_swa.can_batch(req, _builder(req)))

    def test_gate_rejects_every_disqualifying_condition(self):
        cases = {
            "non_causal": dict(causal=False),
            "prefill": dict(num_prefills=1),
            "replay": dict(replay_seq_lens=torch.zeros(1)),
            "missing_window": {},
            "mismatching_indices": dict(ori_sparse_indices=torch.zeros(2, 128, dtype=torch.int32)),
            "mismatching_topk": dict(ori_topk_length=torch.zeros(2, dtype=torch.int32)),
            "wrong_storage_block": dict(storage_block_size=64),
            "narrow_window": dict(ori_sparse_indices=torch.zeros(2, 64, dtype=torch.int32)),
            "too_few_positions": dict(positions=torch.zeros(1, dtype=torch.int32)),
            "too_few_slots": dict(flat_slot_mapping=torch.zeros(1, dtype=torch.int32)),
            "too_few_window_rows": dict(ori_sparse_indices=torch.zeros(1, 128, dtype=torch.int32)),
            "too_few_topk": dict(ori_topk_length=torch.zeros(1, dtype=torch.int32)),
            "ragged_positions": dict(positions=torch.zeros(1, 2, dtype=torch.int32)),
            "non_contiguous_positions": dict(positions=torch.zeros(2, 2, dtype=torch.int32)[0, ::2]),
            "wrong_slot_dtype": dict(flat_slot_mapping=torch.zeros(2, dtype=torch.float32)),
            "wrong_table_dtype": dict(block_table=torch.zeros(2, 4, dtype=torch.int64)),
            "ragged_table": dict(block_table=torch.zeros(2, 8, dtype=torch.int32)[:, ::2]),
            "ragged_query_start": dict(query_start_loc=torch.zeros(3, 2, dtype=torch.int32)[0]),
            "short_query_start": dict(query_start_loc=torch.zeros(2, dtype=torch.int32)),
            "small_table": dict(block_table=torch.zeros(1, 4, dtype=torch.int32)),
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                req = _Req(**overrides)
                builder = _builder(req, registered=(name not in ("missing_window", "mismatching_indices")))
                # The builder window must still match the registered metadata row.
                if name in ("mismatching_indices", "mismatching_topk"):
                    builder.common_v41_batch_metadata[_WINDOW] = (req.ori_sparse_indices, req.ori_topk_length)
                if name == "narrow_window":
                    builder.common_v41_batch_metadata[_WINDOW] = (req.ori_sparse_indices, req.ori_topk_length)
                self.assertFalse(batch_swa.can_batch(req, builder))


class TestFlushSwaGroups(unittest.TestCase):
    def _capture(self, entries):
        build = MagicMock()
        launch = MagicMock()
        with patch.object(batch_swa, "build_swa_rows", build), patch.object(batch_swa, "_batch_swa", launch):
            batch_swa.flush_swa_groups(entries)
        return build, launch

    @staticmethod
    def _two_entries(share_req=True):
        reqs = [_Req()] if share_req else [_Req(), _Req()]
        return [_make_entry(_builder(req), req, torch.zeros(2, dtype=torch.int32)) for req in reqs]

    def test_distinct_groups_fall_back_per_request(self):
        # Separate token buffers produce two single-entry groups: no batch.
        entries = self._two_entries(share_req=False)
        build, launch = self._capture(entries)
        launch.assert_not_called()
        self.assertEqual(build.call_count, 2)
        first_args, first_kwargs = build.call_args_list[0].args, build.call_args_list[0].kwargs
        self.assertIs(first_args[0], entries[0][1])
        self.assertIs(first_args[1], entries[0][1].ori_sparse_indices)
        self.assertIs(first_args[5], entries[0][2])
        self.assertIs(first_kwargs["write_slots"], entries[0][3])

    def test_capture_mode_bypasses_the_batched_launch(self):
        self._capture(self._two_entries())
        with patch.object(batch_swa, "build_swa_rows") as build, patch.object(
            batch_swa, "_batch_swa"
        ) as launch:
            batch_swa.flush_swa_groups(self._two_entries())
        launch.assert_not_called()
        self.assertEqual(build.call_count, 2)

    def test_matching_groups_share_one_pointer_record(self):
        build, launch = self._capture(self._two_entries())
        launch.assert_called_once()
        grid = launch.call_args[0][0]
        # grid = (cdiv(2 tokens, 16), 2 groups); the metadata descriptor holds
        # 5 tensor addresses per entry: slots, table, rows..., write.
        self.assertEqual(grid, (1, 2))
        first_builder, first, rows, write = self._two_entries()[0]
        record = first_builder._flashmla_swa_pointer_record
        # The record covers both entries: slots, table, the three row tensors
        # and the write buffer (6 addresses each).
        self.assertEqual(len(record[0]), 2)
        self.assertEqual(record[2][0][0], first.flat_slot_mapping)
        self.assertEqual(record[2][0][-1], write)
        descriptor = record[1]
        self.assertEqual(descriptor.dtype, torch.int64)
        self.assertTrue(torch.equal(descriptor, torch.tensor(record[0][0], dtype=torch.int64)))
        launch.assert_called()

    def test_reused_record_avoids_rebuilding_the_descriptor(self):
        req = _Req()
        builder = _builder(req)
        entries = [_make_entry(builder, req, torch.zeros(2, dtype=torch.int32))]
        entries.append(_make_entry(builder, req, torch.zeros(2, dtype=torch.int32)))
        with patch.object(batch_swa, "build_swa_rows"), patch.object(batch_swa, "_batch_swa") as launch:
            batch_swa.flush_swa_groups(entries)
            first_descriptor = builder._flashmla_swa_pointer_record[1]
            batch_swa.flush_swa_groups(entries)
        self.assertIs(builder._flashmla_swa_pointer_record[1], first_descriptor)
        self.assertEqual(launch.call_count, 2)

    def test_launch_arguments_mirror_first_request_geometry(self):
        req = _Req()
        req.flashmla_long_topk = 8
        req.flat_slot_mapping = torch.zeros(2, dtype=torch.int64)
        builder = _builder(req)
        entries = [_make_entry(builder, req, torch.zeros(2, dtype=torch.int64))]
        entries.append(_make_entry(builder, req, torch.zeros(2, dtype=torch.int64)))
        launch = MagicMock()
        with patch.object(batch_swa, "build_swa_rows"), patch.object(batch_swa, "_batch_swa", launch):
            batch_swa.flush_swa_groups(entries)
        args = launch.call_args[0]
        self.assertIs(args[0], req.query_start_loc)
        self.assertIs(args[1], req.positions)
        self.assertEqual(args[3], 2)
        self.assertEqual(args[4], 2)
        self.assertEqual(args[6], 4)
        # Width / page constants and the int64 slot flag are fixed for A5 SWA.
        self.assertEqual(args[7], 128)
        self.assertEqual(args[8], 128)
        self.assertEqual(args[9], 8)
        self.assertTrue(args[12])


if __name__ == "__main__":
    unittest.main()