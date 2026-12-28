# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU behavior at DFly's tensor/native-operator boundary, without a fake JIT."""

import unittest

import torch

from vllm_ascend.models.hy_v4_flash.dfly_attention import dfly_physical_slots, mla_attention_probs
from vllm_ascend.ops.triton.step5.fused_add_rms_norm import rounded_add_rms_norm


class TestDFlyHostOps(unittest.TestCase):
    def test_shared_fusions_handle_empty_batches_and_reject_mismatched_shapes(self):
        hidden = torch.empty(0, 16, dtype=torch.bfloat16)
        weight = torch.ones(16, dtype=hidden.dtype)
        normalized, residual = rounded_add_rms_norm(hidden, hidden, weight, 1e-6)
        for result in (normalized, residual):
            self.assertEqual(result.shape, hidden.shape)
            self.assertEqual(result.dtype, hidden.dtype)
        with self.assertRaises(ValueError):
            rounded_add_rms_norm(hidden, hidden[:, :8], weight, 1e-6)

    def test_attention_mask_and_sink_include_empty_requests(self):
        torch.manual_seed(1024)
        query, latent = torch.randn(3, 2, 4), torch.randn(3, 5, 4)
        selected = torch.tensor([[0, -1, 2, -1, 4], [-1] * 5, [0, 1, 2, 3, 4]])
        sink = torch.tensor([-2.0, 2.0])
        actual = mla_attention_probs(query, latent, selected, sink, 0.5)
        for request in range(3):
            valid = selected[request] >= 0
            logits = query[request] @ latent[request, valid].T * 0.5
            expected = torch.cat((logits, sink[:, None]), dim=-1).softmax(-1)[:, :-1]
            torch.testing.assert_close(actual[request, :, valid], expected)
            self.assertTrue(actual[request, :, ~valid].eq(0).all())
        # Masked cache bytes cannot affect attention, including the empty row.
        changed = latent.masked_fill((selected < 0)[..., None], 1000)
        torch.testing.assert_close(mla_attention_probs(query, changed, selected, sink, 0.5), actual)

    def test_dfly_slots_keep_causal_prefix_and_shared_history_separate(self):
        history = torch.tensor([[0, 5, -1], [-1, -1, -1]])
        local_offsets = torch.tensor([[[-1, 0], [1, 0]], [[-1, -1], [-1, -1]]])
        table = torch.tensor([[2, 1], [0, 0]], dtype=torch.int32)
        slots = dfly_physical_slots(history, local_offsets, table, block_size=4)
        self.assertEqual(slots.dtype, torch.int32)
        self.assertEqual(slots[0, :, 0, :2].tolist(), [[-1, 0], [1, 0]])
        self.assertEqual(slots[0, :, 0, -3:].tolist(), [[8, 5, -1]] * 2)
        self.assertTrue(slots[0, :, 0, 2:-3].eq(-1).all())
        self.assertTrue(slots[1].eq(-1).all())


if __name__ == "__main__":
    unittest.main()
