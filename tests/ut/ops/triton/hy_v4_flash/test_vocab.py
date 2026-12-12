# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import vocab


class TestVocabIndices(TestCase):
    def test_optional_zero_row_replaces_the_mask_without_changing_tokens(self):
        shard = SimpleNamespace(
            org_vocab_start_index=100,
            org_vocab_end_index=200,
            num_org_vocab_padding=28,
            added_vocab_start_index=1000,
            added_vocab_end_index=1008,
        )
        tokens = torch.arange(513, dtype=torch.int32)
        for padding_index in (None, 256):
            with self.subTest(padding_index=padding_index):

                def launch(*args, padding_index=padding_index):
                    args[1].fill_(17)
                    if args[2] is not None:
                        args[2].fill_(True)
                    self.assertEqual(
                        args[3:], (513, 100, 200, 1000, 1008, 128, padding_index or 0, 512, padding_index is None)
                    )

                with patch.object(vocab, "_hy4_vocab_indices") as kernel:
                    kernel.__getitem__.return_value.side_effect = launch
                    indices, mask = vocab.vocab_indices(tokens, shard, padding_index=padding_index)
                    kernel.__getitem__.assert_called_once_with((2,))
                self.assertEqual(indices.shape, tokens.shape)
                self.assertEqual(indices.dtype, torch.int64 if padding_index is None else torch.int32)
                self.assertTrue(indices.eq(17).all())
                if padding_index is None:
                    self.assertEqual(mask.dtype, torch.bool)
                    self.assertTrue(mask.all())
                else:
                    self.assertIsNone(mask)
                self.assertTrue(torch.equal(tokens, torch.arange(513, dtype=torch.int32)))
