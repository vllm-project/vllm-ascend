# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU host contracts; compiled iHC arithmetic is tested by the NPU E2E suite."""

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import ihc


class TestIhc(TestCase):
    def test_first_ihc_allocations_and_strided_post(self):
        embedding = torch.zeros(5, 3072, dtype=torch.bfloat16)
        ids, gates = torch.arange(5), torch.zeros(9, 8)

        def pre(*args, **options):
            args[3].fill_(3)
            args[4].fill_(2)
            self.assertEqual(args[5:], (5, 8, 3072, 4, 1024, 4, True))
            self.assertIs(options["enable_fp_fusion"], False)

        with patch.object(ihc, "_hy4_first_ihc_pre") as kernel:
            kernel.__getitem__.return_value.side_effect = pre
            reduced, post = ihc.first_ihc_pre(embedding, ids, gates)
            kernel.__getitem__.assert_called_once_with((2, 3))
        self.assertEqual(reduced.dtype, embedding.dtype)
        self.assertEqual(post.shape, (5, 4))
        self.assertEqual(post.dtype, torch.float32)
        self.assertTrue(reduced.eq(3).all() and post.eq(2).all())
        self.assertFalse(embedding.any())
        hidden = torch.zeros(5, 6144, dtype=torch.bfloat16)[:, ::2]

        def write_post(*args, **options):
            self.assertEqual(args[4:], (5, 3072, 4, 6144, 2, 1024, 4, True))
            self.assertIs(options["enable_fp_fusion"], False)
            args[3].fill_(7)

        with patch.object(ihc, "_hy4_first_ihc_post") as kernel:
            kernel.__getitem__.return_value.side_effect = write_post
            output = ihc.first_ihc_post(hidden, embedding, post)
        self.assertEqual(output.shape, (5, 4, 3072))
        self.assertEqual(output.dtype, hidden.dtype)
        self.assertTrue(output.eq(7).all())
        self.assertNotEqual(output.data_ptr(), hidden.data_ptr())

    def test_decode_tail_keeps_native_sigmoid_sum_and_output_rounding(self):
        hidden = torch.zeros(2, 4, 3072, dtype=torch.bfloat16)
        probabilities = torch.tensor([-1.0, 0.0, 1.0, 2.0]).expand(2, -1)

        def logits(*args, **options):
            args[4].copy_(probabilities)
            args[5].fill_(0.5)
            self.assertIs(options["enable_fp_fusion"], False)

        def weighted(*args, **options):
            torch.testing.assert_close(args[1], probabilities.sigmoid(), rtol=0, atol=0)
            torch.testing.assert_close(args[2], torch.full((2, 4), 0.5).sigmoid(), rtol=0, atol=0)
            args[3].copy_(torch.arange(4).reshape(1, 4, 1).expand_as(hidden))
            args[4].fill_(7)
            self.assertEqual(args[8:10], (2.0, 1e-6))
            self.assertIs(options["enable_fp_fusion"], False)

        with (
            patch.object(ihc, "_ihc_pre_gate_logits_kernel") as gate_kernel,
            patch.object(ihc, "_ihc_pre_weighted_channels_kernel") as weight_kernel,
        ):
            gate_kernel.__getitem__.return_value.side_effect = logits
            weight_kernel.__getitem__.return_value.side_effect = weighted
            output, gates = ihc.fused_ihc_pre_tail(
                hidden, torch.zeros(2, 8), torch.ones(2, 1), torch.ones(2), torch.zeros(8), 2.0, 1e-6
            )
        self.assertEqual(output.shape, (2, 3072))
        self.assertEqual(output.dtype, hidden.dtype)
        self.assertTrue(output.eq(6).all() and gates.eq(7).all())
        with patch.object(ihc, "_ihc_post_kernel") as kernel:
            kernel.__getitem__.return_value.side_effect = lambda *a, **kw: a[3].fill_(9)
            residual = ihc.fused_ihc_post(output, hidden, gates)
            kernel.__getitem__.assert_called_once_with((2, 4, 3))
        self.assertEqual(residual.shape, hidden.shape)
        self.assertEqual(residual.dtype, hidden.dtype)
        self.assertTrue(residual.eq(9).all())
        self.assertFalse(hidden.any())

    def test_precise_mean_preserves_unselected_rows_and_stream_dependencies(self):
        for contiguous, count, supplied in [(True, 6, True), (True, 192, False), (False, 6, True), (False, 192, True)]:
            with self.subTest(contiguous=contiguous, count=count, supplied=supplied):
                squares = torch.arange(200 * 64, dtype=torch.float32).reshape(200, 64)[:, ::2]
                if contiguous:
                    squares = squares.contiguous()
                rows = list(range(count - 2)) + [198, 199]
                means = torch.full((200, 1), -17.0) if supplied else None
                workers, main = tuple(Mock() for _ in range(3)), Mock()
                with (
                    patch.object(ihc.torch_npu.npu, "current_stream", return_value=main),
                    patch.object(ihc.torch_npu.npu, "stream", side_effect=lambda stream: nullcontext()),
                ):
                    result = ihc.precise_row_mean(squares, means, rows, workers)
                expected = torch.stack([squares[row].mean() for row in rows]).unsqueeze(-1)
                torch.testing.assert_close(result[rows], expected, rtol=0, atol=0)
                if supplied:
                    self.assertIs(result, means)
                    self.assertTrue(result[count - 2 : 198].eq(-17).all())
                active = () if contiguous else workers[:1] if count < 18 else workers
                for worker in active:
                    worker.wait_stream.assert_called_once_with(main)
                self.assertEqual(main.wait_stream.call_count, len(active))

    def test_mean_workers_are_reused_only_on_the_same_device(self):
        ihc.decode_mean_workers.cache_clear()
        try:
            with patch.object(ihc.torch_npu.npu, "Stream", side_effect=lambda **kw: object()) as stream:
                first = ihc.decode_mean_workers(0)
                self.assertIs(ihc.decode_mean_workers(0), first)
                other = ihc.decode_mean_workers(1)
                self.assertEqual(len(first), 3)
                self.assertEqual(len(other), 3)
                self.assertTrue(set(first).isdisjoint(other))
                self.assertEqual(stream.call_count, 6)
        finally:
            ihc.decode_mean_workers.cache_clear()
