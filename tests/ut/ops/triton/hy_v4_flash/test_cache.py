# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of cache wrapper ownership and launch-boundary contracts."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import cache


class TestCacheWrappers(unittest.TestCase):
    def test_gather_validates_output_before_launch(self):
        data = torch.zeros(64, 1000, dtype=torch.uint8)
        positions, table = torch.tensor([[0, 1]]), torch.tensor([0])
        bad_outputs = (
            torch.zeros(1, 2, 512),
            torch.zeros(1, 2, 576, dtype=torch.bfloat16),
            torch.zeros(1, 2, 1152)[..., ::2],
        )
        with patch.object(cache, "_read_c8_rows") as kernel:
            for output in bad_outputs:
                with self.subTest(shape=output.shape, dtype=output.dtype, stride=output.stride()):
                    original = output.clone()
                    with self.assertRaisesRegex(ValueError, "contiguous FP32"):
                        cache.gather_c8_rows(data, table, 64, positions, output=output)
                    torch.testing.assert_close(output, original, rtol=0, atol=0)
            kernel.__getitem__.assert_not_called()

    def test_empty_gather_reuses_owned_output_without_launch(self):
        data = torch.zeros(0, 1000, dtype=torch.uint8)
        for shape in ((0, 2048), (6, 0)):
            with self.subTest(shape=shape), patch.object(cache, "_read_c8_rows") as kernel:
                positions = torch.empty(shape, dtype=torch.int64)
                output = torch.empty(*shape, 576)
                result = cache.gather_c8_rows(data, torch.empty(0, dtype=torch.int32), 64, positions, output=output)
                self.assertIs(result, output)
                self.assertEqual(result.shape, (*shape, 576))
                kernel.__getitem__.assert_not_called()

    def test_packed_outputs_reject_wrong_mask_or_values_without_writes(self):
        data, positions = torch.zeros(64, 1000, dtype=torch.uint8), torch.tensor([[0, -1]])
        good_values = torch.full((1, 2, 576), 17, dtype=torch.bfloat16)
        good_mask = torch.ones(1, 1, 1, 2, dtype=torch.bool)
        outputs = (
            cache.PackedC8KV(good_values.float(), good_mask),
            cache.PackedC8KV(good_values, good_mask.int()),
            cache.PackedC8KV(good_values, good_mask.flatten()),
            cache.PackedC8KV(torch.empty(1, 2, 1152, dtype=torch.bfloat16)[..., ::2], good_mask),
        )
        for output in outputs:
            with self.subTest(values=output.values.shape, mask=output.mask.shape):
                before = (output.values.clone(), output.mask.clone())
                with self.assertRaisesRegex(ValueError, "Packed C8 output"):
                    cache.gather_compact_c8_packed_rows(data, torch.tensor([0]), 64, positions, output=output)
                torch.testing.assert_close(output.values, before[0], rtol=0, atol=0, equal_nan=True)
                self.assertTrue(torch.equal(output.mask, before[1]))

    def test_writer_thresholds_keep_index_sidecar_and_norm_ownership(self):
        # These thresholds select different stores and previously risked
        # changing sidecar writes as Prefill/Decode batch sizes increased.
        cases = (
            (255, False, True, 4),
            (256, False, True, 16),
            (511, True, True, 16),
            (512, True, True, 32),
            (1023, True, False, 16),
            (1024, True, False, 32),
        )
        for tokens, prefill, has_indexer, tile_rows in cases:
            with self.subTest(tokens=tokens, prefill=prefill, indexer=has_indexer):
                small, segmented = MagicMock(), MagicMock()
                keys = torch.ones(tokens, 128, dtype=torch.bfloat16) if has_indexer else None
                positions = torch.arange(tokens).expand(3, -1) if has_indexer else None
                with patch.object(cache, "_write_c8_rows", small), patch.object(cache, "_write_c8_segments", segmented):
                    result = cache.write_c8_rows(
                        torch.zeros(tokens + 1, 1000, dtype=torch.uint8),
                        torch.arange(tokens),
                        torch.zeros(tokens, 512, dtype=torch.uint8),
                        torch.zeros(tokens, 64, dtype=torch.bfloat16),
                        torch.ones(tokens, 4),
                        keys,
                        positions,
                        prefill=prefill,
                        index_norm=(torch.ones(128), torch.ones(tokens)) if has_indexer else None,
                    )
                selected, unused = (segmented, small) if tile_rows == 32 else (small, segmented)
                unused.__getitem__.assert_not_called()
                selected.__getitem__.assert_called_once_with(((tokens + tile_rows - 1) // tile_rows,))
                args, kwargs = selected.__getitem__.return_value.call_args
                self.assertEqual(args[10:13], (has_indexer, 250, tile_rows))
                self.assertEqual(kwargs["enable_fp_fusion"], False)
                if has_indexer:
                    self.assertEqual(result.shape, keys.shape)
                    self.assertEqual(result.dtype, keys.dtype)
                    self.assertNotEqual(result.data_ptr(), keys.data_ptr())
                    self.assertIs(args[20], result)
                    self.assertTrue(args[21])
                else:
                    self.assertIsNone(result)
                    self.assertIsNone(args[5])
                    self.assertIsNone(args[6])


if __name__ == "__main__":
    unittest.main()
