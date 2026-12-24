# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend._310p.ops import vocab_parallel_embedding as vocab


def _layer(cls, weight):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.weight = weight
    layer.quant_method = vocab.AscendUnquantizedEmbeddingMethod310()
    return layer


class TestVocabWeights310(unittest.TestCase):
    def setUp(self):
        self.original = torch.arange(32 * 48, dtype=torch.float16).view(32, 48)
        weight = torch.nn.Parameter(self.original, requires_grad=False)
        self.embedding = _layer(vocab.AscendVocabParallelEmbedding310, weight)
        self.head = _layer(vocab.AscendParallelLMHead310, weight)
        self.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=self.embedding), lm_head=self.head)
        # Emulate the physical tile order of an NZ matrix on CPU.
        self.nz = self.original.view(32, 3, 16).transpose(0, 1).contiguous().view_as(self.original)
        self.head.weight_nz = self.nz

    def test_only_standard_embedding_skips_conversion(self):
        class CustomEmbedding(vocab.AscendVocabParallelEmbedding310):
            pass

        custom = _layer(CustomEmbedding, self.embedding.weight)
        with patch.object(vocab, "maybe_trans_nz", return_value=self.nz) as convert:
            self.embedding.quant_method.process_weights_after_loading(self.embedding)
            convert.assert_not_called()
            for layer in (custom, self.head):
                layer.quant_method.process_weights_after_loading(layer)
                self.assertIs(layer.weight_nz, self.nz)

    @patch.object(vocab, "_is_npu_nz", return_value=True)
    def test_tied_lookup(self, _):
        with patch.object(vocab, "torch_npu") as npu:
            npu._C._construct_NPU_Tensor_From_Storage_And_Metadata.side_effect = (
                lambda meta, storage: self.nz.as_strided(meta["size"], meta["stride"])
            )
            released = vocab.compact_vocab_weights(SimpleNamespace(language_model=self.model))
        self.assertEqual(released, self.original.nbytes - 3 * 4)
        self.assertIs(self.embedding.weight, self.head.weight)
        self.assertEqual(self.head.weight.data_ptr(), self.nz.data_ptr())
        self.assertEqual(vocab.compact_vocab_weights(self.model), 0)
        for ids in (torch.tensor([31]), torch.tensor([[0, 16], [31, 16]], dtype=torch.int32)):
            torch.testing.assert_close(self.embedding.quant_method.embedding(self.embedding, ids), self.original[ids])

    @patch.object(vocab, "_is_npu_nz", return_value=True)
    def test_storage_ownership(self, _):
        with patch.object(vocab, "_make_nz_lookup", return_value=None):
            self.assertEqual(vocab.compact_vocab_weights(self.model), 0)
        self.head.weight = torch.nn.Parameter(self.original, requires_grad=False)
        self.assertEqual(vocab.compact_vocab_weights(self.model), 0)
        self.head.weight = torch.nn.Parameter(self.original.clone(), requires_grad=False)
        self.assertEqual(vocab.compact_vocab_weights(self.model), self.original.nbytes)
        self.assertEqual(self.head.weight.data_ptr(), self.nz.data_ptr())
        self.assertEqual(self.embedding.weight.data_ptr(), self.original.data_ptr())
        self.assertFalse(hasattr(self.embedding, "_nz_lookup"))
