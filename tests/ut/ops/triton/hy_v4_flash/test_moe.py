# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import moe


class TestLocalExpertMask(TestCase):
    def test_output_dtype_and_ownership_follow_the_combine_contract(self):
        ids = torch.zeros(513, 16, dtype=torch.int32)
        weights, expert_map = torch.ones(ids.shape), torch.arange(512, dtype=torch.int32)
        for dtype in (None, torch.bfloat16):
            with self.subTest(dtype=dtype):
                with patch.object(moe, "_mask_local_experts") as kernel:
                    kernel.__getitem__.return_value.side_effect = lambda *args: args[3].zero_()
                    output = moe.mask_local_experts(expert_map, ids, weights, dtype=dtype)
                    kernel.__getitem__.assert_called_once_with((9,))
                    args = kernel.__getitem__.return_value.call_args.args
                    self.assertEqual(args[4:], (513 * 16, 512, 1024))
                self.assertEqual(output.dtype, dtype or weights.dtype)
                self.assertEqual(output.shape, weights.shape)
                self.assertFalse(output.any())
                self.assertTrue(weights.eq(1).all())
                self.assertNotEqual(output.data_ptr(), weights.data_ptr())
