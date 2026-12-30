# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState


class TestPagedKVViews(unittest.TestCase):
    def setUp(self):
        self.backend = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
        self.backend.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_layout="NHD"))
        self.backend._paged_kv_views = None

    def test_decode_reuses_views_and_reads_current_metadata(self):
        storage = torch.zeros(5, 2, 4, 2, 8, dtype=torch.bfloat16)
        key, value = storage.unbind(1)
        self.backend.key_cache, self.backend.value_cache = key, value
        metadata = SimpleNamespace(
            attn_state=AscendAttentionState.DecodeOnly,
            block_tables=torch.tensor([[0, 3]], dtype=torch.int32),
            seq_lens_list=[8],
        )
        first = self.backend._get_fia_params(None, None, metadata)
        storage[3, 1, 0].fill_(7)
        metadata.block_tables = torch.tensor([[3, 1]], dtype=torch.int32)
        metadata.seq_lens_list = [6]
        second = self.backend._get_fia_params(None, None, metadata)

        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        self.assertEqual(second[0].stride(), (key.stride(0), 16, 1))
        self.assertEqual(second[1].data_ptr(), value.data_ptr())
        torch.testing.assert_close(second[1][3, 0], torch.full((16,), 7, dtype=value.dtype))
        self.assertIs(second[3], metadata.block_tables)
        self.assertEqual(second[4], [6])

    def test_rebind_either_cache_refreshes_views(self):
        key, value = torch.zeros(5, 2, 4, 2, 8, dtype=torch.float16).unbind(1)
        self.backend._get_kv_cache_view(key, value)
        new_key, new_value = torch.ones(5, 2, 4, 2, 8, dtype=torch.float16).unbind(1)
        for k, v in ((new_key, value), (new_key, new_value)):
            with self.subTest(key_replaced=k is new_key, value_replaced=v is new_value):
                k_view, v_view, size = self.backend._get_kv_cache_view(k, v)
                self.assertEqual(size, 4)
                self.assertEqual(k_view.data_ptr(), k.data_ptr())
                self.assertEqual(v_view.data_ptr(), v.data_ptr())

    def test_head_major_cache_keeps_original_shape(self):
        self.backend.vllm_config.cache_config.kv_cache_layout = "HND"
        key, value = torch.empty(5, 2, 2, 4, 8, dtype=torch.float16).unbind(1)
        k_view, v_view, size = self.backend._get_kv_cache_view(key, value)
        self.assertIs(k_view, key)
        self.assertIs(v_view, value)
        self.assertEqual(size, 4)
