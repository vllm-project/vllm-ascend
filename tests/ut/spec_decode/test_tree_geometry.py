# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host contracts run without importing the NPU plugin."""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree"
TreeShape = runpy.run_path(str(ROOT / "shape.py"))["TreeShape"]
Batch = runpy.run_path(str(ROOT / "mixed_batch.py"))["TreeMixedBatch"]
LaneLayout = runpy.run_path(str(ROOT / "kv_layout.py"))["LaneLayout"]


class TestTreeGeometry(unittest.TestCase):
    def test_width(self):
        shape = TreeShape(7, 15, 8)
        self.assertEqual(shape.target_query_len, 16)
        self.assertEqual(shape.validate_selected_nodes(15), 15)
        with self.assertRaises(ValueError):
            shape.validate_selected_nodes(16)

    def test_mixed(self):
        batch = SimpleNamespace(
            num_reqs=3, num_tokens=1050, query_start_loc_np=[0, 16, 26, 1050], num_draft_tokens_per_req=[15, 9, 0]
        )
        self.assertTrue(Batch.from_batch(batch, 15).mixed)
        batch.num_draft_tokens_per_req[1] = 8
        with self.assertRaises(ValueError):
            Batch.from_batch(batch, 15)

    def test_tail_capacity(self):
        for rows in (64, 128, 256):
            for width in (2, 16, 17, 32, 33, 64):
                layout = LaneLayout(rows, width)
                addresses = set()
                for req in range(97):
                    page, start = layout.address(req)
                    self.assertLess(page, layout.pages(97))
                    self.assertLessEqual(start + width, rows)
                    addresses.update((page, start + i) for i in range(width))
                self.assertEqual(len(addresses), 97 * width)
        with self.assertRaises(ValueError):
            LaneLayout(32, 33)
