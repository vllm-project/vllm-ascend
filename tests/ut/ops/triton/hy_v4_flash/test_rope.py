# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-visible RoPE rounding, ownership and eligibility contracts."""

import unittest
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import rope


class TestRopeWrappers(unittest.TestCase):
    def test_packed_result_uses_projection_dtype_without_mutating_views(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                storage = torch.arange(48 * 128).reshape(48, 128).to(dtype)
                nope = storage[:, :64]
                rotary = torch.linspace(-3, 3, 48 * 64).reshape(48, 64)
                before = storage.clone()
                output = rope.pack_indexpool_rope_output(nope, rotary)
                expected = torch.cat((nope, rotary.to(dtype)), -1)
                self.assertTrue(torch.equal(output, expected))
                self.assertEqual(output.dtype, dtype)
                self.assertTrue(output.is_contiguous())
                self.assertNotEqual(output.data_ptr(), storage.data_ptr())
                self.assertTrue(torch.equal(storage, before))

    def test_cpu_rotary_views_do_not_launch_npu_kernels(self):
        query = torch.randn(48, 32, 128, dtype=torch.bfloat16)[..., 64:]
        key = torch.randn(48, 576, dtype=torch.bfloat16)[:, 512:]
        q_before, k_before = query.clone(), key.clone()
        with patch.object(rope, "_pack_decode_rotary_inputs") as kernel:
            self.assertIsNone(rope.pack_decode_rotary_inputs(query, key))
            kernel.__getitem__.assert_not_called()
        self.assertTrue(torch.equal(query, q_before))
        self.assertTrue(torch.equal(key, k_before))

    def test_mrope_axis_selection_matches_checkpoint_sections(self):
        height, width = rope.mrope_channel_bits((12, 10, 10))
        self.assertEqual([i for i in range(32) if height & (1 << i)], [1, 4, 7, 10, 13, 16, 19, 22, 25, 28])
        self.assertEqual([i for i in range(32) if width & (1 << i)], [2, 5, 8, 11, 14, 17, 20, 23, 26, 29])
        self.assertEqual(height & width, 0)


if __name__ == "__main__":
    unittest.main()
