# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the plain-PyTorch greedy draft verification.

These fallbacks run branchless on CPU tensors; the tests pin the accept /
correct / bonus semantics per request, the uniform vs cumulative draft-count
paths, the degenerate empty cases and the trace-replay kernel dispatch.
"""

import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend._310p.worker.v2.sample import rejection_greedy as rg
from vllm_ascend.worker.v2.sample import trace_replay as tr


class TestRejectionGreedySpecLen1(unittest.TestCase):
    def test_accepted_rows_take_bonus_and_all_rows_take_argmax(self):
        output = torch.full((2, 2), -1, dtype=torch.int32)
        draft = torch.tensor([5, 7], dtype=torch.int32)
        argmax = torch.tensor([5, 9], dtype=torch.int32)
        bonus = torch.tensor([[11], [12]], dtype=torch.int32)
        rg.rejection_greedy_sample_spec_len_1_pytorch(output, draft, argmax, bonus)
        # Row 0 matches its draft: bonus replaces column 1. Row 1 mismatches:
        # column 0 still takes the corrected target token, column 1 stays.
        expected = torch.tensor([[5, 11], [9, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_all_mismatch_keeps_second_column(self):
        output = torch.full((1, 2), -1, dtype=torch.int32)
        rg.rejection_greedy_sample_spec_len_1_pytorch(
            output,
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([6], dtype=torch.int32),
            torch.tensor([[11]], dtype=torch.int32),
        )
        expected = torch.tensor([[6, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_batch_and_token_counts_must_agree(self):
        with self.assertRaises(AssertionError):
            rg.rejection_greedy_sample_spec_len_1_pytorch(
                torch.full((2, 2), -1, dtype=torch.int32),
                torch.tensor([5], dtype=torch.int32),
                torch.tensor([5], dtype=torch.int32),
                torch.tensor([[1], [2]], dtype=torch.int32),
            )


class TestRejectionGreedy(unittest.TestCase):
    def _run(self, *, batch_size, max_spec_len, cu, draft, argmax, bonus, counts_list, is_greedy=None):
        output = torch.full((batch_size, max_spec_len + 1), -1, dtype=torch.int32)
        rg.rejection_greedy_sample_pytorch(
            output,
            torch.tensor(cu, dtype=torch.int32),
            torch.tensor(draft, dtype=torch.int32),
            torch.tensor(argmax, dtype=torch.int32),
            torch.tensor(bonus, dtype=torch.int32),
            counts_list,
            max_spec_len,
            is_greedy,
        )
        return output

    def test_uniform_counts_mix_accept_correction_and_bonus(self):
        output = self._run(
            batch_size=2,
            max_spec_len=2,
            cu=[2, 4],
            draft=[5, 6, 7, 8],
            argmax=[5, 6, 7, 9],
            bonus=[11, 12],
            counts_list=[2, 2],
        )
        expected = torch.tensor([[5, 6, 11], [7, 9, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_cumulative_counts_derive_per_request_drafts(self):
        # counts_list is not uniform: per-request counts come from the cu diff.
        output = self._run(
            batch_size=2,
            max_spec_len=3,
            cu=[1, 4],
            draft=[5, 7, 7, 8],
            argmax=[5, 7, 9, 8],
            bonus=[11, 12],
            counts_list=[1, 3],
        )
        expected = torch.tensor([[5, 11, -1, -1], [7, 9, -1, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_non_greedy_requests_keep_placeholder_output(self):
        output = self._run(
            batch_size=2,
            max_spec_len=2,
            cu=[2, 4],
            draft=[5, 6, 7, 8],
            argmax=[5, 6, 7, 9],
            bonus=[11, 12],
            counts_list=[2, 2],
            is_greedy=torch.tensor([False, True]),
        )
        expected = torch.tensor([[-1, -1, -1], [7, 9, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_all_match_writes_bonus_at_the_draft_boundary(self):
        output = self._run(
            batch_size=1,
            max_spec_len=3,
            cu=[2],
            draft=[5, 6],
            argmax=[5, 6],
            bonus=[11],
            counts_list=[2],
        )
        # Two matched tokens plus the bonus at column 2; column 3 untouched.
        expected = torch.tensor([[5, 6, 11, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_zero_draft_tokens_still_receives_the_bonus(self):
        output = self._run(
            batch_size=1,
            max_spec_len=2,
            cu=[0],
            draft=[],
            argmax=[],
            bonus=[11],
            counts_list=[0],
        )
        expected = torch.tensor([[11, -1, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_zero_max_spec_len_copies_only_the_first_token(self):
        output = self._run(
            batch_size=1,
            max_spec_len=0,
            cu=[2],
            draft=[5, 6],
            argmax=[5, 9],
            bonus=[11],
            counts_list=[2],
        )
        # No mismatch can be located, so only the corrected first token lands;
        # the bonus condition (0 >= 2) never fires.
        expected = torch.tensor([[5]], dtype=torch.int32)
        self.assertTrue(torch.equal(output, expected))

    def test_empty_batch_is_a_no_op(self):
        output = self._run(
            batch_size=0,
            max_spec_len=2,
            cu=[],
            draft=[],
            argmax=[],
            bonus=[],
            counts_list=[],
        )
        self.assertEqual(output.shape, (0, 3))

    def test_int64_buffers_are_downcast_to_output_dtype(self):
        output = torch.full((1, 3), -1, dtype=torch.int64)
        rg.rejection_greedy_sample_pytorch(
            output,
            torch.tensor([2], dtype=torch.int64),
            torch.tensor([5, 6], dtype=torch.int64),
            torch.tensor([5, 6], dtype=torch.int64),
            torch.tensor([11], dtype=torch.int64),
            [2],
            2,
        )
        self.assertEqual(output.dtype, torch.int64)
        expected = torch.tensor([[5, 6, 11]], dtype=torch.int64)
        self.assertTrue(torch.equal(output, expected))


class TestApplyTraceTokens(unittest.TestCase):
    def test_dispatches_one_program_per_request(self):
        sampled = torch.zeros(2, 3, dtype=torch.int32)
        idx_mapping = torch.zeros(2, 4, dtype=torch.int32)
        trace_token_ids = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        kernel = MagicMock()
        with patch("vllm.v1.worker.gpu.sample.trace_replay._trace_replay_kernel", kernel):
            tr.apply_trace_tokens(sampled, idx_mapping, trace_token_ids, 2, 6, 4)
        kernel.__getitem__.assert_called_once_with((2,))
        args = kernel.__getitem__.return_value.call_args[0]
        self.assertIs(args[0], sampled)
        self.assertIs(args[1], idx_mapping)
        self.assertIs(args[2], trace_token_ids)
        # The row stride and the three length scalars follow the token tensor.
        self.assertEqual(args[3], trace_token_ids.stride(0))
        self.assertEqual(args[4:], (2, 6, 4))

    def test_empty_request_batch_skips_the_kernel(self):
        idx_mapping = torch.zeros(0, 4, dtype=torch.int32)
        kernel = MagicMock()
        with patch("vllm.v1.worker.gpu.sample.trace_replay._trace_replay_kernel", kernel):
            tr.apply_trace_tokens(torch.zeros(0, 3), idx_mapping, torch.zeros(0, 4), 0, 0, 0)
        kernel.__getitem__.assert_not_called()


if __name__ == "__main__":
    unittest.main()
