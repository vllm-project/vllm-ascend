# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU behavior at DFly's tensor/native-operator boundary, without a fake JIT."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash import draft_c8_attention as attention_ops
from vllm_ascend.ops.triton.hy_v4_flash.head_bmm import head_bmm
from vllm_ascend.ops.triton.hy_v4_flash.mla_attention_probs import mla_attention_probs
from vllm_ascend.ops.triton.hy_v4_flash.rounded_add_rms_norm import draft_add_rms_norm


class TestDFlyHostOps(unittest.TestCase):
    def test_residual_fallback_preserves_inputs_and_rounding(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(1024)
                hidden, residual = (torch.randn(3, 32).to(dtype)[:, ::2] for _ in range(2))
                norm = torch.nn.RMSNorm(16, eps=1e-6, dtype=dtype)
                before = hidden.clone(), residual.clone()
                expected = (hidden.float() + residual.float()).to(dtype)
                normalized, updated = draft_add_rms_norm(hidden, residual, norm)
                torch.testing.assert_close(updated, expected, rtol=0, atol=0)
                torch.testing.assert_close(normalized, norm(expected))
                self.assertNotEqual(updated.data_ptr(), hidden.data_ptr())
                for actual, original in zip((hidden, residual), before):
                    torch.testing.assert_close(actual, original, rtol=0, atol=0)

    def test_head_bmm_strided_tensor_matches_per_head_matmul(self):
        torch.manual_seed(1024)
        tokens = torch.randn(7, 3, 16)[..., ::2]
        weight = torch.randn(3, 8, 5)
        expected = torch.stack([tokens[:, head] @ weight[head] for head in range(3)], dim=1)
        torch.testing.assert_close(head_bmm(tokens, weight), expected)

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

    def test_gathered_c8_layouts_keep_padding_and_inactive_queries(self):
        batch, queries, candidates = 2, 3, 7
        query = torch.arange(batch * queries * 512).bfloat16().reshape(-1, 1, 512)
        selected = torch.zeros(batch, queries, candidates, dtype=torch.int32)
        indices = torch.zeros(batch * queries, 1, 1, candidates, dtype=torch.int32)
        lengths = torch.full((batch * queries,), candidates, dtype=torch.int32)
        active = torch.tensor([True, False, True, False, True, True])
        for block_size in (None, 4):
            with self.subTest(block_size=block_size):
                packed_batch = batch * queries if block_size is None else batch
                rows = torch.arange(packed_batch * candidates * C8_ROW_BYTES).remainder(256).byte()
                rows = rows.reshape(packed_batch, candidates, C8_ROW_BYTES)
                original = rows.clone()

                def attend(q, kv, idx, sink, scale, *, expected_rows=rows, expected_block_size=block_size, **layout):
                    self.assertEqual(layout["layout_query"], "BSND")
                    torch.testing.assert_close(layout["actual_seq_lengths_kv"], lengths)
                    torch.testing.assert_close(idx, indices)
                    if expected_block_size is None:
                        self.assertEqual(layout["layout_kv"], "BSND")
                        self.assertIsNone(layout["block_table"])
                        torch.testing.assert_close(kv.view(torch.uint8).flatten(), expected_rows.flatten())
                    else:
                        self.assertEqual(layout["layout_kv"], "PA_BSND")
                        expected_table = torch.tensor([[0, 1]] * queries + [[2, 3]] * queries, dtype=torch.int32)
                        torch.testing.assert_close(layout["block_table"], expected_table)
                        padded = kv.view(torch.uint8).reshape(batch, 8, C8_ROW_BYTES)
                        torch.testing.assert_close(padded[:, :candidates], expected_rows)
                        self.assertTrue(padded[:, candidates:].eq(0).all())
                    return q.clone()

                # Only the native compaction/attention boundaries are replaced;
                # padding, page tables, layout conversion and masking run on CPU.
                host_triton = SimpleNamespace(cdiv=lambda size, block: (size + block - 1) // block)
                with (
                    patch.object(attention_ops, "triton", host_triton),
                    patch.object(attention_ops, "compact_draft_c8_rows", return_value=(rows, indices, lengths, active)),
                    patch.object(attention_ops, "c8_sparse_attention", side_effect=attend),
                ):
                    actual = attention_ops.draft_c8_attention(
                        query, rows, selected, torch.zeros(1), 0.5, block_size=block_size
                    )
                torch.testing.assert_close(actual, query.masked_fill(~active[:, None, None], 0), rtol=0, atol=0)
                torch.testing.assert_close(rows, original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
