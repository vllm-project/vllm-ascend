# SPDX-License-Identifier: Apache-2.0
"""CPU checks for packed recurrent state ownership across scheduler steps."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops.batch_invariant import gdn


class TestRecurrentPrefill(unittest.TestCase):
    def setUp(self):
        # Model a padded state cache. Poison every slot to expose stale reads.
        self.state = torch.full((8, 3), -99.0)[:, :1]

        def gather(state, slots, valid):
            return torch.where(valid[:, None], state[slots], 0.0)

        def scatter(state, slots, values):
            state[slots] = values

        def recurrent(q, k, v, state, *, actual_seq_lengths, ssm_state_indices, **kwargs):
            # An additive recurrence makes both outputs and cache updates observable.
            lengths = actual_seq_lengths.tolist()
            self.assertEqual(lengths[0], 0)
            self.assertEqual(sum(lengths), len(v))
            self.assertEqual(ssm_state_indices.tolist(), [i for i, n in enumerate(lengths) for _ in range(n)])
            self.assertEqual(ssm_state_indices.dtype, torch.int32)
            result = torch.empty_like(v)
            for row, slot in enumerate(ssm_state_indices.tolist()):
                state[slot] += v[row]
                result[row] = state[slot]
            return result

        ops = patch.multiple(
            gdn, gather_ssm_states=gather, scatter_ssm_states_=scatter, recurrent_gated_delta_rule=recurrent
        )
        ops.start()
        self.addCleanup(ops.stop)

    def run_rows(self, values, starts, slots, valid):
        x = torch.tensor(values, dtype=torch.float32).reshape(1, -1, 1)
        return (
            gdn.recurrent_prefill(
                x, x, x, x, x, torch.tensor(starts), torch.tensor(slots), torch.tensor(valid), self.state
            )
            .flatten()
            .tolist()
        )

    def test_reordered_cache_hit_and_recomputed_request(self):
        self.state[5] = 10
        out = self.run_rows([1, 2, 3, 4, 5, 6], [0, 2, 5, 6], [5, 2, 7], [True, False, False])
        self.assertEqual(out, [11, 13, 3, 7, 12, 6])
        # Restore the second request into a new slot. Recompute the first in
        # its old slot with no valid state despite nonzero cache contents.
        self.state[3] = self.state[2]
        out = self.run_rows([8, 1, 2], [0, 1, 3], [3, 2], [True, False])
        self.assertEqual(out, [20, 1, 3])
        self.assertEqual(self.state.flatten().tolist(), [-99, -99, 3, 20, -99, 13, -99, 6])

    def test_chunk_boundaries_match_single_token_steps(self):
        values = list(range(1, 68))
        expected = [self.run_rows([v], [0, 1], [1], [i > 0])[0] for i, v in enumerate(values)]
        for split in (1, 31, 32, 33, 64):
            with self.subTest(split=split):
                first = self.run_rows(values[:split], [0, split], [6], [False])
                tail = self.run_rows(values[split:], [0, len(values) - split], [6], [True])
                self.assertEqual(first + tail, expected)

    def test_one_token_tail_resumes_the_exact_last_state(self):
        for length in (65, 129, 193):
            with self.subTest(length=length):
                values = list(range(1, length + 1))
                expected = self.run_rows(values, [0, length], [1], [False])
                prefix = self.run_rows(values[:-1], [0, length - 1], [6], [False])
                tail = self.run_rows(values[-1:], [0, 1], [6], [True])
                self.assertEqual(prefix + tail, expected)
                self.assertTrue(torch.equal(self.state[1], self.state[6]))

    def test_empty_and_malformed_suffix(self):
        self.assertEqual(self.run_rows([], [0], [], []), [])
        with self.assertRaisesRegex(ValueError, "one state slot"):
            self.run_rows([1], [0, 1], [3], [False, True])
        self.assertTrue(torch.all(self.state == -99))

    def test_prefill_op_does_not_replay_decode_prefix(self):
        self.state[3] = 7
        meta = SimpleNamespace(
            prefill_query_start_loc=torch.tensor([0, 3]),
            prefill_state_indices=torch.tensor([6]),
            prefill_has_initial_state=torch.tensor([False]),
        )
        values = torch.tensor([4, 5, 6], dtype=torch.bfloat16).reshape(1, 3, 1)
        out = gdn.recurrent_prefill_op(
            None,
            meta,
            values,
            values,
            values,
            values[0],
            values[0],
            self.state,
            recurrent_fusion_kwargs={"use_gate_in_kernel": True},
        )
        self.assertEqual(out.flatten().tolist(), [4, 9, 15])
        self.assertEqual(self.state[3].item(), 7)
        self.assertEqual(self.state[6].item(), 15)
