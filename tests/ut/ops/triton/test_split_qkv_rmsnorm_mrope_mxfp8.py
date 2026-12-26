# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the packed MXFP8 dispatch and output contracts."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.linearnorm import split_qkv_rmsnorm_mrope_mxfp8 as op


class TestPackedPrefill(unittest.TestCase):
    def setUp(self):
        self.n = 1024
        self.x = torch.empty(self.n, 2560, dtype=torch.bfloat16)
        self.weight = torch.empty(256, dtype=torch.bfloat16)
        self.slots = torch.arange(self.n)
        self.table = torch.empty(self.n, 64, dtype=torch.bfloat16)
        self.inv = torch.ones(256)
        self.cache = self.make_cache(270336)
        self.buffers = (
            torch.empty(self.n + 1, 4, 256, dtype=torch.float8_e4m3fn),
            torch.empty(self.n + 1, 4, 4, 2, dtype=torch.uint8),
            torch.empty(self.n + 1, 1024, dtype=torch.bfloat16),
        )
        for buf in self.buffers:
            buf.view(torch.uint8).fill_(19)
        stack = ExitStack()
        self.addCleanup(stack.close)
        kernel = stack.enter_context(patch.object(op, "_split_qkv_rmsnorm_mrope_mxfp8_kernel"))
        self.launch = kernel.__getitem__.return_value
        stack.enter_context(patch.object(op, "get_vectorcore_num", return_value=8))

    @staticmethod
    def make_cache(pitch):
        def view(shape, dtype):
            strides = torch.empty(shape, device="meta").stride()
            return torch.empty_strided((2, *shape), (pitch, *strides), dtype=dtype)

        return (
            view((1, 8, 512, 32), torch.float8_e4m3fn),
            view((1, 32, 4, 16, 2), torch.uint8),
            view((1, 8, 512, 32), torch.float8_e4m3fn),
            view((1, 16, 8, 16, 2), torch.uint8),
        )

    def prepare(self, out=None):
        return op.triton_split_qkv_rmsnorm_mrope_mxfp8(
            self.x,
            self.weight,
            self.weight,
            self.slots,
            self.table,
            self.inv,
            self.slots,
            self.cache,
            hq=4,
            hk=1,
            eps=1e-6,
            sections=(11, 11, 10),
            out=out,
        )

    def test_allocated_outputs_and_runtime_pitch(self):
        for pitch in (270336, 270592):
            self.cache = self.make_cache(pitch)
            q, scales, gate = self.prepare()
            self.assertEqual((q.shape, scales.shape, gate.shape), ((1024, 4, 256), (1024, 4, 4, 2), (1024, 1024)))
            self.assertEqual((q.dtype, scales.dtype, gate.dtype), (torch.float8_e4m3fn, torch.uint8, torch.bfloat16))
            self.assertEqual(self.launch.call_args.kwargs["pitch"], pitch)

    def test_only_live_rows_are_passed_to_kernel(self):
        def write_outputs(*, q_out, scale_out, gate_out, **kwargs):
            for buf in (q_out, scale_out, gate_out):
                buf.view(torch.uint8).fill_(7)

        self.launch.side_effect = write_outputs
        live = self.prepare(self.buffers)
        for output, buf in zip(live, self.buffers, strict=True):
            self.assertEqual(output.data_ptr(), buf.data_ptr())
            self.assertEqual(output.shape[0], self.n)
            self.assertTrue(torch.all(output.view(torch.uint8) == 7))
            self.assertTrue(torch.all(buf[-1].view(torch.uint8) == 19))

    def test_invalid_output_rejected_before_cache_write(self):
        q, scales, gate = self.buffers
        for name, out in (
            ("missing", (q, scales)),
            ("short", (q[:-2], scales, gate)),
            ("dtype", (q.view(torch.uint8), scales, gate)),
            ("stride", (q, scales.transpose(1, 2), gate)),
            ("device", (q, scales, gate.to("meta"))),
            ("shape", (q, scales, gate.view(self.n + 1, 4, 256))),
            ("input alias", (q, scales, self.x.flatten()[: self.n * 1024].view(self.n, 1024))),
            ("output alias", (q, q.view(torch.uint8).flatten()[: self.n * 32].view(self.n, 4, 4, 2), gate)),
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.prepare(out))
                self.launch.assert_not_called()

    def test_invalid_packet_declines_with_or_without_buffers(self):
        k, scales, v, v_scales = self.cache
        for packet in ((k, scales, v), (k, scales, v, None), (k, scales.transpose(2, 3), v, v_scales)):
            self.cache = packet
            for buffers in (None, self.buffers):
                with self.subTest(preallocated=buffers is not None):
                    self.assertIsNone(self.prepare(buffers))
                    self.launch.assert_not_called()

    def test_output_gate_declines_short_destination(self):
        with patch.object(op, "_qfa_sigmoid_mul_kernel") as kernel:
            with self.assertRaises(ValueError):
                op.triton_qfa_sigmoid_mul(
                    self.x[:, :1024].contiguous().view(self.n, 4, 256),
                    self.buffers[2][:-1],
                    torch.empty(self.n - 1, 4, 256, dtype=torch.bfloat16),
                )
            kernel.__getitem__.assert_not_called()
