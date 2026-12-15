# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("vllm.models.inkling2.configs", reason="Inkling 2 is unavailable on this vLLM release")
sconv = import_module("vllm_ascend.models.inkling2.sconv")
attention = import_module("vllm_ascend.models.inkling2.attention")


class TestInkling2(unittest.TestCase):
    def test_tiled_attention_keeps_absolute_positions_and_sink(self):
        generator = torch.Generator().manual_seed(13)
        q, k, v, r, projection, sink = [
            torch.randn(shape, generator=generator)
            for shape in ((5, 4, 4), (8, 2, 4), (8, 2, 4), (5, 4, 2), (2, 3), (5, 4))
        ]
        delta = torch.arange(7, 12)[:, None] - torch.arange(4, 12)
        bias = (r @ projection).bfloat16().float().transpose(0, 1).gather(-1, delta.clamp(0, 2).expand(4, -1, -1))
        scores = q.transpose(0, 1) @ k.repeat_interleave(2, 1).permute(1, 2, 0) / 2
        scores += bias.masked_fill(delta >= 3, 0)
        for local in (True, False):
            with self.subTest(local=local), patch.object(attention, "_MAX_SCORE_ELEMENTS", 64):
                layer = SimpleNamespace(is_local=local, cfg={"sliding_window_size": 4})
                masked = scores.masked_fill(delta < 0, -torch.inf)
                if local:
                    masked.masked_fill_(delta >= 4, -torch.inf)
                probs = torch.cat((masked, sink.T.unsqueeze(-1)), -1).softmax(-1)[:, :, :-1]
                expected = (probs @ v.repeat_interleave(2, 1).transpose(0, 1)).transpose(0, 1)
                actual = attention.AscendInkling2Attention._attend(layer, q, k, v, r, projection, sink, offset=7)
                torch.testing.assert_close(actual, expected)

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
