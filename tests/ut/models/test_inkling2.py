# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.models.inkling2.configs", reason="Inkling 2 is unavailable on this vLLM release")
sconv = import_module("vllm_ascend.models.inkling2.sconv")


class TestInkling2(unittest.TestCase):
    def test_evicted_attention_pages_are_independent_of_conv_history(self):
        key = torch.arange(8).view(4, 2, 1, 1)
        owner = SimpleNamespace(
            kv_cache=(key, key + 10), impl=SimpleNamespace(use_bnsd_kv_cache=False), sliding_window=3
        )
        md = SimpleNamespace(block_tables=torch.tensor([[99, 99, 2, 0]]), slot_mapping=torch.tensor([0]))
        state = SimpleNamespace(
            cache_block_size=2,
            sliding_window=4,
            kv_cache=torch.arange(32).view(4, 1, 2, 4),
            stream_ranges=[(i, 1) for i in range(4)],
            num_kv_heads=1,
        )
        conv_md = SimpleNamespace(block_table=torch.tensor([[99, 1, 3, 2]]), slot_mapping=torch.tensor([4]))
        cache = sconv.SplitVisitCache(owner, md, state, conv_md, request=0, start=0, end=1, offset=6)
        self.assertEqual(cache["key"].flatten().tolist(), [4, 5])
        self.assertEqual(cache["value"].flatten().tolist(), [14, 15])
        self.assertEqual(cache["attn.k_sconv"].flatten().tolist(), [12, 24, 28])
