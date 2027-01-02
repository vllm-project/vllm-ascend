# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the shared RecoverSSM spec-row classifiers."""

import unittest

import torch

from vllm_ascend.attention.recoverssm_metadata import (
    recoverssm_request_indices,
    recoverssm_spec_rows,
)


class TestRecoverssmSpecRows(unittest.TestCase):
    def test_mixed_batch_classification(self):
        # row0: prefill but carries draft tokens -> spec row
        # row1: decode with 1-token query -> active decode -> spec row
        # row2: decode with empty query but draft_tokens == 0 -> spec row
        # row3: prefill without drafts -> not a spec row
        is_prefilling = torch.tensor([True, False, False, True])
        query_start_loc = torch.tensor([0, 5, 6, 6, 9])
        draft_tokens = torch.tensor([3, -1, 0, -1], dtype=torch.int32)

        drafts, rows = recoverssm_spec_rows(is_prefilling, query_start_loc, draft_tokens, 4)

        self.assertEqual(rows.tolist(), [0, 1, 2])
        self.assertEqual(drafts.tolist(), [1, 1, 1, -1])
        self.assertEqual(drafts.dtype, torch.int32)

    def test_slots_beyond_num_reqs_stay_minus_one(self):
        # Spec-decode padding slots must never be classified as spec rows.
        # All in-window rows are prefilling, so only draft_tokens qualify them.
        is_prefilling = torch.tensor([True, True, True, True, False, False])
        query_start_loc = torch.tensor([0, 1, 2, 3, 4, 4, 4])
        draft_tokens = torch.full((6,), -1, dtype=torch.int32)
        draft_tokens[:2] = torch.tensor([2, 0])

        drafts, rows = recoverssm_spec_rows(is_prefilling, query_start_loc, draft_tokens, 4)

        self.assertEqual(rows.tolist(), [0, 1])
        self.assertEqual(drafts.tolist(), [1, 1, -1, -1, -1, -1])

    def test_no_spec_rows(self):
        is_prefilling = torch.tensor([True, True])
        query_start_loc = torch.tensor([0, 3, 5])
        draft_tokens = torch.tensor([-1, -1], dtype=torch.int32)

        drafts, rows = recoverssm_spec_rows(is_prefilling, query_start_loc, draft_tokens, 2)

        self.assertEqual(rows.numel(), 0)
        self.assertEqual(drafts.tolist(), [-1, -1])

    def test_decode_with_query_but_negative_drafts_is_still_spec(self):
        # active_decode alone must qualify the row (draft_tokens == -1).
        is_prefilling = torch.tensor([False])
        query_start_loc = torch.tensor([0, 2])
        draft_tokens = torch.tensor([-1], dtype=torch.int64)

        drafts, rows = recoverssm_spec_rows(is_prefilling, query_start_loc, draft_tokens, 1)

        self.assertEqual(rows.tolist(), [0])
        self.assertEqual(drafts.tolist(), [1])
        self.assertEqual(drafts.dtype, torch.int64)


class TestRecoverssmRequestIndices(unittest.TestCase):
    def test_count_mismatch_raises(self):
        rows = torch.tensor([0, 1, 2])
        with self.assertRaisesRegex(ValueError, "3 spec rows classified, but the builder produced 2"):
            recoverssm_request_indices(rows, 2, torch.device("cpu"))

    def test_empty_returns_none(self):
        self.assertIsNone(recoverssm_request_indices(torch.tensor([], dtype=torch.int64), 0, torch.device("cpu")))

    def test_contiguous_tail_returns_none(self):
        # Rows 0..n-1 exactly: no mapping needed.
        rows = torch.tensor([0, 1, 2])
        self.assertIsNone(recoverssm_request_indices(rows, 3, torch.device("cpu")))

    def test_sparse_rows_are_converted_to_int32(self):
        rows = torch.tensor([1, 4], dtype=torch.int64)
        out = recoverssm_request_indices(rows, 2, torch.device("cpu"))
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [1, 4])

    def test_first_row_nonzero_is_kept(self):
        # A gap at the head (row 0 absent) still requires the index mapping.
        rows = torch.tensor([2, 3])
        out = recoverssm_request_indices(rows, 2, torch.device("cpu"))
        self.assertEqual(out.tolist(), [2, 3])


if __name__ == "__main__":
    unittest.main()