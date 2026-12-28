# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.forward_context import override_forward_context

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
        key = torch.arange(8).view(4, 2, 1, 1).float()
        owner = SimpleNamespace(
            layer_name="kv", kv_cache=(key, key + 10), impl=SimpleNamespace(use_bnsd_kv_cache=False), sliding_window=3
        )
        md = SimpleNamespace(
            block_tables=torch.tensor([[99, 99, 2, 0]]),
            slot_mapping=torch.tensor([0]),
            actual_seq_lengths_q=[1],
            seq_lens_list=[7],
            num_actual_tokens=1,
        )
        state = SimpleNamespace(
            prefix="conv",
            cache_block_size=2,
            sliding_window=4,
            kv_cache=torch.arange(32).view(4, 1, 2, 4).float(),
            stream_ranges=[(i, 1) for i in range(4)],
            num_kv_heads=1,
        )
        conv_md = sconv.ConvMetadata(block_table=torch.tensor([[99, 1, 3, 2]]), slot_mapping=torch.tensor([4]))
        positions = torch.tensor([6])
        ctx = SimpleNamespace(attn_metadata={"kv": md, "conv": conv_md}, additional_kwargs={})
        with override_forward_context(ctx):
            sconv.prepare_batch(("kv", "conv"), positions, False)
            cache = sconv.VisitCache(owner, state, positions)
            x = torch.tensor([[2.0]])
            actual = cache.conv(x, torch.ones(1, 4), "attn.k_sconv")
            torch.testing.assert_close(actual, torch.tensor([[(12 + 24 + 28 + 2 + 2) / 5**0.5]]))
            self.assertEqual(state.kv_cache[2, 0, 0].tolist(), [2, 17, 18, 19])
            q = torch.zeros(1, 1, 1)
            out = torch.empty_like(q)
            layer = SimpleNamespace(_attend=lambda q, k, v, *args: k.sum(0) + v.sum(0))
            attention.AscendInkling2Attention._attend_batch(layer, owner, q, q, q, q, None, q.squeeze(-1), out)
            self.assertEqual(out.item(), 4 + 5 + 14 + 15)

    def test_dynamic_conv_keeps_requests_separate_and_skips_padding(self):
        positions = torch.tensor([0, 1, 1, 0])
        md = SimpleNamespace(
            slot_mapping=torch.tensor([0, 1, 3]),
            actual_seq_lengths_q=[2, 3, 4],
            seq_lens_list=[2, 2],
            num_actual_tokens=3,
        )
        conv_md = sconv.ConvMetadata(block_table=torch.tensor([[0], [1]]), slot_mapping=torch.tensor([-1, 1, 3]))
        state = SimpleNamespace(
            prefix="conv",
            cache_block_size=2,
            sliding_window=2,
            num_kv_heads=1,
            kv_cache=torch.tensor([0.0, 0.0, 7.0, 0.0]).view(2, 1, 2, 1),
            stream_ranges=[(0, 1)],
        )
        x = torch.tensor([[2.0], [3.0], [5.0], [9.0]])
        delta = torch.tensor([[0.0, 1.0]]).repeat(4, 1)
        cache = sconv.VisitCache(SimpleNamespace(layer_name="kv"), state, positions)
        ctx = SimpleNamespace(attn_metadata={"kv": md, "conv": conv_md}, additional_kwargs={})
        with override_forward_context(ctx):
            sconv.prepare_batch(("kv", "conv"), positions, False)
            out = cache.conv(x, torch.zeros(2, 1), "attn.k_sconv", delta)
        torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 5.0, 12.0, 0.0]) / 5**0.5)
        self.assertEqual(state.kv_cache.flatten().tolist(), [0, 3, 7, 5])

    def test_write_indices_preserve_per_group_slots_and_skip_padding(self):
        kv = torch.tensor([2, -1, 5, 99])
        conv = torch.tensor([-1, 6, 0, 99])
        empty = torch.full_like(kv, -1)
        indices = sconv.batch_write_indices([kv, conv, kv, empty], 3)
        self.assertIs(indices(kv, 2), indices(kv, 2))
        for mapping, rows, slots in ((kv, [0, 2], [2, 5]), (conv, [1, 2], [6, 0]), (empty, [], [])):
            for size in (2, 4):
                active, blocks, offsets = indices(mapping, size)
                self.assertEqual(active.tolist(), rows)
                self.assertEqual(blocks.tolist(), [slot // size for slot in slots])
                self.assertEqual(offsets.tolist(), [slot % size for slot in slots])

    def test_piecewise_rebuilds_history_for_same_size_batches(self):
        md = SimpleNamespace(
            slot_mapping=torch.arange(4),
            actual_seq_lengths_q=[2, 4],
            seq_lens_list=[2, 7],
            num_actual_tokens=4,
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        ctx = SimpleNamespace(attn_metadata={"kv": md}, additional_kwargs={})
        with override_forward_context(ctx):
            positions = torch.tensor([0, 1, 5, 6])
            sconv.prepare_batch(("kv",), positions, True)
            batch = ctx.additional_kwargs["inkling2_batch"]
            self.assertEqual(batch.seq_idx.tolist(), [0, 0, 1, 1])
            self.assertEqual(batch.query_start.tolist(), [0, 0, 2, 2])
            md.actual_seq_lengths_q = [3, 4]
            md.query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
            md.num_actual_tokens = 3
            md.seq_lens_list = [6]
            sconv.prepare_batch(("kv",), positions, True)
            batch = ctx.additional_kwargs["inkling2_batch"]
            self.assertEqual(batch.seq_idx.tolist(), [0, 0, 0, -1])
            self.assertEqual([offset for _, offset, _ in batch.requests], [3])

    def test_piecewise_attention_writes_shared_prefix_before_reading(self):
        cfg = {"num_attention_heads": 1, "num_key_value_heads": 1}
        with patch.object(attention, "get_tp_group", return_value=SimpleNamespace(world_size=1)):
            layer = attention.AscendInkling2Attention(cfg, is_local=False)
        key = torch.zeros(2, 1, 1, 1)
        owner = SimpleNamespace(
            layer_name="kv",
            kv_cache=(key, torch.full_like(key, -30)),
            impl=SimpleNamespace(use_bnsd_kv_cache=False),
            sliding_window=None,
        )
        # The first row reads block 0, which the second row fills in this step.
        md = SimpleNamespace(
            block_tables=torch.tensor([[0, 1], [0, 0]]),
            slot_mapping=torch.tensor([1, 0]),
            actual_seq_lengths_q=[1, 2],
            seq_lens_list=[2, 1],
            num_actual_tokens=2,
        )
        q = torch.zeros(2, 1, 1)
        v = torch.tensor([9.0, 6.0]).view_as(q)
        out = torch.empty_like(q)
        with override_forward_context(SimpleNamespace(attn_metadata={"kv": md}, additional_kwargs={})):
            sconv.prepare_batch(("kv",), torch.tensor([1, 0]), False)
            layer._attend_batch(owner, q, q, v, q, torch.zeros(1, 1), q.squeeze(-1), out)
        torch.testing.assert_close(out.flatten(), torch.tensor([5.0, 3.0]))
