# SPDX-License-Identifier: Apache-2.0
"""Slot metadata regression tests."""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.models.glm54.metadata import split_batch


def _batch():
    # Three live rows with existing KV histories and one padding request.
    starts = torch.tensor([0, 1, 130, 133, 136], dtype=torch.int32)
    seq_lens = torch.tensor([8193, 257, 130, 0], dtype=torch.int32)
    positions = torch.cat((torch.tensor([8192]), torch.arange(128, 257), torch.arange(127, 130), torch.zeros(3)))
    positions = positions.long()
    cos = positions[:, None, None, None].float()

    def group(base):
        return SimpleNamespace(
            num_actual_tokens=133,
            num_decode_tokens=1,
            query_start_loc=starts,
            cum_query_lens=starts[1:],
            seq_lens=seq_lens,
            block_table=torch.arange(4 * 65).reshape(4, 65) + base,
            slot_mapping=torch.arange(136) + base * 128,
            sin=-cos,
            cos=cos,
        )

    main, window, indexer = (group(base) for base in (11, 23, 37))
    for item in (main, window):
        item.num_decodes = 1
        item.num_prefills = 3
        item.num_input_tokens = 136
        item.seq_lens_cpu = seq_lens.clone()
        item.pcp_slot_mapping = item.slot_mapping
        item.positions = positions
        item.max_seq_len = 8193
        item.max_query_len = 129
        item.kv_slots_i64 = (item.slot_mapping, item.slot_mapping.long())
    main.query_start_loc_cpu = starts.clone()
    indexer.num_decode_tokens = 0
    indexer.actual_seq_lengths_query = indexer.cum_query_lens
    indexer.actual_seq_lengths_key = seq_lens
    slots = indexer.slot_mapping
    indexer.cache_scatter_indices = torch.stack((slots // 128, slots % 128), dim=1)
    indexer.qli_inputs = object()
    return {"main": main, "shared": main, "window": window, "indexer": indexer}, positions.expand(3, -1)


class TestSplitBatch(unittest.TestCase):
    def test_group_specific_views_and_padding(self):
        batch, positions = _batch()
        (a, left), (b, right) = split_batch(batch, positions, 136)
        self.assertEqual((left, right), (slice(0, 1), slice(1, 133)))
        self.assertIs(b["main"], b["shared"])
        self.assertIsNot(a["main"], b["main"])
        for key, source in batch.items():
            self.assertEqual(a[key].cum_query_lens.tolist(), [1])
            self.assertEqual(b[key].query_start_loc.tolist(), [0, 129, 132])
            self.assertEqual(b[key].seq_lens.tolist(), [257, 130])
            torch.testing.assert_close(b[key].slot_mapping, source.slot_mapping[1:133])
            torch.testing.assert_close(b[key].block_table, source.block_table[1:3])
            torch.testing.assert_close(b[key].cos, source.cos[1:133])
            torch.testing.assert_close(b[key].sin, source.sin[1:133])
            self.assertEqual(source.query_start_loc.tolist(), [0, 1, 130, 133, 136])
        for key in ("main", "window"):
            main = b[key]
            self.assertEqual((main.num_actual_tokens, main.num_input_tokens), (132, 132))
            self.assertEqual((main.num_decodes, main.num_prefills, main.num_decode_tokens), (0, 2, 0))
            self.assertEqual((a[key].num_decodes, a[key].num_prefills, a[key].num_decode_tokens), (1, 0, 1))
            self.assertEqual((main.max_query_len, main.max_seq_len), (129, 257))
            self.assertEqual(main.seq_lens_cpu.tolist(), [257, 130])
            torch.testing.assert_close(main.pcp_slot_mapping, main.slot_mapping)
            torch.testing.assert_close(main.positions, positions[0, right])
            self.assertIsNone(main.kv_slots_i64)
        indexer = b["indexer"]
        self.assertEqual(a["indexer"].num_decode_tokens, 0)
        self.assertEqual(indexer.actual_seq_lengths_query.tolist(), [129, 132])
        self.assertEqual(indexer.actual_seq_lengths_key.tolist(), [257, 130])
        pages, offsets = indexer.cache_scatter_indices.unbind(-1)
        torch.testing.assert_close(128 * pages + offsets, indexer.slot_mapping)
        self.assertIsNone(indexer.qli_inputs)
        self.assertIsNotNone(batch["indexer"].qli_inputs)

    def test_single_request_and_dummy(self):
        batch, positions = _batch()
        for group in batch.values():
            group.num_actual_tokens = 1
        [(single, rows)] = split_batch(batch, positions[0], 136)
        self.assertEqual(rows, slice(0, 1))
        self.assertEqual(single["main"].query_start_loc_cpu.tolist(), [0, 1])
        for dummy in (None, {}, {"main": None}):
            self.assertEqual(split_batch(dummy, positions, 136), [(dummy, slice(0, 136))])

    def test_device_boundaries_require_host_view(self):
        # Meta tensors have no values to copy to CPU. A host read would fail.
        batch, positions = _batch()
        for group in batch.values():
            group.query_start_loc = group.query_start_loc.to("meta")
        (_, left), (b, right) = split_batch(batch, positions, 136)
        self.assertEqual((left.stop, right.stop), (1, 133))
        self.assertEqual(b["main"].query_start_loc_cpu.tolist(), [0, 129, 132])
        del batch["main"].query_start_loc_cpu
        with self.assertRaisesRegex(ValueError, "query_start_loc_cpu"):
            split_batch(batch, positions, 136)

    def test_reject_bad_layout(self):
        batch, positions = _batch()
        batch["main"].query_start_loc_cpu[3] = 134
        with self.assertRaisesRegex(ValueError, "boundary"):
            split_batch(batch, positions, 136)
        batch, positions = _batch()
        batch["indexer"].pcp_partitioned = True
        with self.assertRaisesRegex(ValueError, "context parallelism"):
            split_batch(batch, positions, 136)


if __name__ == "__main__":
    unittest.main()
