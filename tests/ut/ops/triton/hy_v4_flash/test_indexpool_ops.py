# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU launch contracts for paged IndexPool at multi-program batch sizes."""

import unittest
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import indexpool_ops as pool


class TestIndexPoolWrappers(unittest.TestCase):
    def test_page_layout_rejects_partial_and_unaligned_groups(self):
        for page, ratio, expected in (
            (63, 4, False),
            (64, 4, True),
            (128, 4, True),
            (65, 4, False),
            (96, 4, False),
            (4096, 4, True),
            (4160, 4, False),
        ):
            with self.subTest(page=page, ratio=ratio):
                self.assertEqual(pool.supports_c8_page_layout(page, ratio), expected)

    def test_length_grid_covers_batches_larger_than_one_program(self):
        for batch, grid, block in ((1, 1, 1), (8, 1, 8), (16, 1, 16), (32, 1, 32), (129, 2, 128)):
            with self.subTest(batch=batch), patch.object(pool, "_paged_indexer_lengths") as kernel:
                visible = torch.arange(batch * 12).reshape(batch, 12)[:, ::2]
                before = visible.clone()
                lengths, residual = pool.paged_indexer_lengths(visible)
                self.assertEqual(lengths.shape, (batch,))
                self.assertEqual(residual.dtype, torch.int32)
                self.assertNotEqual(lengths.data_ptr(), residual.data_ptr())
                self.assertTrue(torch.equal(visible, before))
                kernel.__getitem__.assert_called_once_with((grid,))
                args = kernel.__getitem__.return_value.call_args.args
                self.assertEqual(args[3:7], (batch, 6, 12, 2))
                self.assertEqual(args[-2:], (block, 8))

    def test_expansion_switches_kernel_without_changing_output_geometry(self):
        for rows, use_bulk in ((1, False), (48, False), (767, False), (768, True)):
            with (
                self.subTest(rows=rows),
                patch.object(pool, "_expand_group_rows") as bulk,
                patch.object(pool, "_expand_group_tile") as tile,
            ):
                groups, tail = torch.zeros(rows, 511, dtype=torch.int32), torch.zeros(rows, 4, dtype=torch.int32)
                output = pool.expand_sorted_group_ids(groups, 40000, tail)
                self.assertEqual(output.shape, (rows, 2048))
                self.assertEqual(output.dtype, torch.int32)
                selected, unused = (bulk, tile) if use_bulk else (tile, bulk)
                selected.__getitem__.assert_called_once_with(((rows + 7) // 8,))
                unused.__getitem__.assert_not_called()


if __name__ == "__main__":
    unittest.main()
