# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

import torch

from vllm_ascend.models.quarot_utils import process_weight
from vllm_ascend.quantization.quarot import rotate_blocks


class TestQuaRotBlocks(unittest.TestCase):
    def test_weight_and_activation_use_the_same_block_order(self):
        rotation = torch.tensor([[0.6, -0.8], [0.8, 0.6]])
        # A strided view like one half of the packed MTP output.
        hidden = torch.arange(24, dtype=torch.float32).reshape(3, 8)[:, :4]
        expected = hidden @ torch.block_diag(rotation, rotation)

        torch.testing.assert_close(rotate_blocks(hidden, rotation), expected)
        torch.testing.assert_close(process_weight(hidden.bfloat16(), rotation), expected.bfloat16())

    def test_blocks_cannot_span_tokens(self):
        # Six elements can be reshaped into pairs, but each token has width three.
        with self.assertRaisesRegex(ValueError, "Input width"):
            rotate_blocks(torch.ones(2, 3), torch.eye(2))

    def test_invalid_rotation(self):
        for shape in ((0, 0), (2, 3), (2,)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "square rotation"):
                rotate_blocks(torch.ones(2, 4), torch.ones(shape))
