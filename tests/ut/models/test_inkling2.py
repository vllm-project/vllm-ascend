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
        indices = sconv.request_write_indices([md.slot_mapping, conv_md.slot_mapping], 0, 1)
        reads = sconv.request_read_indices(0, 6)
        cache = sconv.SplitVisitCache(owner, md, state, conv_md, reads, indices, offset=6)
        self.assertIs(reads(md.block_tables, 2, 4), reads(md.block_tables, 2, 4))
        self.assertEqual(cache["key"].flatten().tolist(), [4, 5])
        self.assertEqual(cache["value"].flatten().tolist(), [14, 15])
        self.assertEqual(cache["attn.k_sconv"].flatten().tolist(), [12, 24, 28])

    def test_write_indices_preserve_per_group_slots_and_skip_padding(self):
        kv = torch.tensor([99, 2, -1, 5, 99])
        conv = torch.tensor([99, -1, 6, 0, 99])
        empty = torch.full_like(kv, -1)
        indices = sconv.request_write_indices([kv, conv, kv, empty], 1, 4)
        self.assertIs(indices(kv, 2), indices(kv, 2))
        for mapping, rows, slots in ((kv, [0, 2], [2, 5]), (conv, [1, 2], [6, 0]), (empty, [], [])):
            for size in (2, 4):
                active, blocks, offsets = indices(mapping, size)
                self.assertEqual(active.tolist(), rows)
                self.assertEqual(blocks.tolist(), [slot // size for slot in slots])
                self.assertEqual(offsets.tolist(), [slot % size for slot in slots])
        other = sconv.request_write_indices([kv], 0, 1)
        self.assertEqual(other(kv, 2)[1].tolist(), [49])

    def test_piecewise_rebuilds_history_for_same_size_batches(self):
        from vllm.forward_context import override_forward_context

        from vllm_ascend.models.inkling2.loop import GraphRequest, _refresh_requests

        md = SimpleNamespace(
            slot_mapping=torch.arange(4), actual_seq_lengths_q=[2, 4], seq_lens_list=[2, 7], num_actual_tokens=4
        )
        requests: list[GraphRequest] = []
        indices = torch.empty(4, 3, dtype=torch.long)
        with override_forward_context(SimpleNamespace(attn_metadata={"kv": md})):
            _refresh_requests(("kv",), requests, indices)
            self.assertEqual(indices.tolist(), [[0, 5, 4], [1, 0, 5], [2, 7, 6], [3, 2, 7]])
            md.actual_seq_lengths_q = [3, 4]
            md.num_actual_tokens = 3
            md.seq_lens_list = [6]
            _refresh_requests(("kv",), requests, indices)
            self.assertEqual(indices.tolist(), [[0, 5, 4], [1, 0, 5], [2, 1, 0], [0, 0, 0]])
            self.assertEqual([request[2] for request in requests], [3])

    def test_piecewise_attention_writes_shared_prefix_before_reading(self):
        from vllm.forward_context import override_forward_context

        from vllm_ascend.models.inkling2.loop import _refresh_requests

        cfg = {"num_attention_heads": 1, "num_key_value_heads": 1}
        with patch.object(attention, "get_tp_group", return_value=SimpleNamespace(world_size=1)):
            layer = attention.AscendInkling2Attention(cfg, is_local=False)
        for order in ([0, 1], [1, 0]):
            with self.subTest(order=order):
                key = torch.zeros(2, 1, 1, 1)
                value = torch.full_like(key, -30)
                owner = SimpleNamespace(
                    layer_name="kv",
                    kv_cache=(key, value),
                    impl=SimpleNamespace(use_bnsd_kv_cache=False),
                    sliding_window=None,
                )
                state = SimpleNamespace(
                    prefix="conv",
                    kv_cache=torch.zeros(2, 1, 1, 4),
                    cache_block_size=1,
                    sliding_window=2,
                    num_kv_heads=1,
                )
                slots = torch.tensor(order)
                # Request 0 fills block 0, and request 1 uses it as its prefix.
                tables = torch.tensor([[0, 0], [0, 1]])[order]
                md = SimpleNamespace(
                    block_tables=tables,
                    slot_mapping=slots,
                    actual_seq_lengths_q=[1, 2],
                    seq_lens_list=[i + 1 for i in order],
                    num_actual_tokens=2,
                )
                conv_md = sconv.ConvMetadata(block_table=tables.clone(), slot_mapping=slots.clone())
                requests = []
                indices = torch.empty(2, 2, dtype=torch.long)
                with override_forward_context(SimpleNamespace(attn_metadata={"kv": md, "conv": conv_md})):
                    _refresh_requests(("kv", "conv"), requests, indices)
                    batch = sconv.GraphVisitCache(owner, state, requests, indices)
                    q = torch.zeros(2, 1, 1)
                    v = torch.tensor([6.0, 9.0])[order].view_as(q)
                    out = torch.empty_like(q)
                    layer._attend_batch(batch, q, q, v, q, torch.zeros(1, 1), q.squeeze(-1), out)
                torch.testing.assert_close(out.flatten(), torch.tensor([3.0, 5.0])[order])
