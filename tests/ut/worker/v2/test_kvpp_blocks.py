# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from vllm_ascend.worker.v2.kvpp import KVPPBlockTable, block_views


def batch(rows, history):
    return SimpleNamespace(num_reqs=len(rows), idx_mapping_np=np.array(rows), num_computed_tokens_np=np.array(history))


class TestKVPPBlockTable(TestCase):
    def setUp(self):
        self.table = KVPPBlockTable((3, 4), 128, 10, torch.device("cpu"), packed_blocks=4)
        self.table.update(0, 3, [7, 2, 9], True, False)
        self.table.update(2, 3, [7, 2, 5], True, False)

    def test_shared_prefix_partial_tail_and_padding(self):
        sample = batch([2, 0, 1], [257, 256, 999])
        sample.num_reqs = 2
        self.assertEqual(self.table.select(sample).tolist(), [2, 5, 7])
        self.assertEqual(self.table.select(batch([0, 2], [257, 257])).tolist(), [2, 5, 7, 9])
        self.assertEqual(self.table.select(batch([2, 0], [0, 1])).tolist(), [7])
        self.assertEqual(self.table.select(batch([0], [0])).numel(), 0)

    def test_reuse_until_boundary_or_slot_replacement(self):
        with patch.object(np, "unique", wraps=np.unique) as unique:
            for tokens in (1, 127, 128):
                self.assertEqual(self.table.select(batch([0], [tokens])).tolist(), [7])
            self.assertEqual(unique.call_count, 1)
            self.assertEqual(self.table.select(batch([0], [129])).tolist(), [2, 7])
            self.table.update(0, 2, [4, 1], True, False)
            self.assertEqual(self.table.select(batch([0], [129])).tolist(), [1, 4])
            self.table.update(0, 3, [6], False, False)
            self.assertEqual(self.table.select(batch([0], [257])).tolist(), [1, 4, 6])

    def test_reject_stale_null_and_invalid_history(self):
        self.table.update(0, 1, [8], True, False)
        self.table.update(1, 1, [3], True, True)
        self.table.update(2, 1, [10], True, False)
        for row, length in ((0, 129), (0, -1), (0, 513), (1, 1), (2, 1), (-1, 1), (3, 1)):
            with self.subTest(row=row, length=length), self.assertRaises(ValueError):
                self.table.select(batch([row], [length]))

    def test_workspace_limits_count_without_limiting_physical_ids(self):
        self.assertEqual(self.table.select(batch([0, 2], [257, 257])).tolist(), [2, 5, 7, 9])
        self.table.update(1, 1, [8], True, False)
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.table.select(batch([0, 1, 2], [257, 1, 257]))


class TestKVPPBlockViews(TestCase):
    def test_component_planes_and_page_local_components(self):
        raw = torch.arange(48, dtype=torch.int8)
        specs = {
            "main": SimpleNamespace(page_size_bytes=8, contiguous_cache_components=True),
            "index": SimpleNamespace(page_size_bytes=4, contiguous_cache_components=False),
        }
        # Two adjacent kernel slots per manager page in the indexer.
        index = raw[32:].view(8, 2)
        caches: dict[str, tuple[torch.Tensor, ...]] = {
            "main": (raw[:24].view(4, 6), raw[24:32].view(torch.float16)),
            "index": (index[:, :1], index[:, 1:]),
        }
        views = block_views(raw, tuple(specs), specs, caches, 4)
        self.assertEqual([view[2].tolist() for view in views], [list(range(12, 18)), [28, 29], [40, 41, 42, 43]])
        views[-1][2].fill_(0)
        self.assertEqual(raw[40:44].tolist(), [0] * 4)
        caches["index"] = (index[:, :1].contiguous(),)
        with self.assertRaisesRegex(ValueError, "offset"):
            block_views(raw, tuple(specs), specs, caches, 4)
