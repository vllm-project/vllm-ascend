# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import TestCase
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton import pcp_kv_cache


@pytest.mark.parametrize(
    "num_tokens,block_cols,element_size,num_caches,ub_kib,expected",
    [
        (32, 1024, 1, 1, 192, 1),  # Keep small batches spread across cores.
        (128, 1024, 1, 1, 192, 2),
        (4096, 256, 2, 1, 192, 8),  # Retain the maximum when the tile fits.
        (4096, 1024, 1, 1, 192, 4),  # C8 includes address and cast temporaries.
        (4096, 512, 2, 2, 192, 4),  # Budget both latent and RoPE cache tiles.
        (4096, 1024, 1, 1, 128, 2),  # Smaller devices reduce row batching.
        (4096, 2048, 1, 1, 192, 2),  # Wider rows reduce row batching.
        (4096, 1024, 4, 1, 192, 2),  # Account for larger element sizes.
        (4096, 1024, 1, 1, 160, 2),  # Round down when the budget fits three rows.
        (4096, 8192, 1, 1, 192, 1),  # Preserve the baseline for very wide rows.
    ],
)
def test_pcp_kv_row_budget(num_tokens, block_cols, element_size, num_caches, ub_kib, expected):
    with patch("vllm_ascend.ops.triton.pcp_kv_cache.get_ub_size_bytes", return_value=ub_kib * 1024):
        assert pcp_kv_cache._get_pcp_kv_cache_rows(num_tokens, 48, block_cols, element_size, num_caches) == expected


class TestPCPKVCache(TestCase):
    def test_packed_and_split_cache_launch_preserves_slot_width_and_page_strides(self):
        # The CPU boundary records the launch. Negative addresses must reach
        # the kernel intact, including values outside the signed int32 range.
        for packed in (True, False):
            dtype = torch.int8 if packed else torch.bfloat16
            raw = torch.zeros((20, 32, 1, 656), dtype=dtype)
            cache = (raw.view(torch.float8_e4m3fn),) if packed else (raw[..., :512], raw[..., 512:576])
            for count, rows in ((0, None), (1, 1), (240, 4)):
                with (
                    self.subTest(packed=packed, tokens=count),
                    patch.object(pcp_kv_cache, "_copy_pcp_kv_cache_kernel") as kernel,
                    patch.multiple(
                        pcp_kv_cache,
                        init_device_properties_triton=lambda: None,
                        get_vectorcore_num=lambda: 48,
                        get_ub_size_bytes=lambda: 192 * 1024,
                    ),
                    patch.multiple(
                        pcp_kv_cache.triton,
                        create=True,
                        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
                        cdiv=lambda n, d: (n + d - 1) // d,
                    ),
                ):
                    slots = torch.arange(2 * count, dtype=torch.int64)[::2]
                    slots[::8] = -1
                    slots[4::8] = -(2**35)
                    result = pcp_kv_cache.copy_pcp_kv_cache(cache, slots)
                    self.assertEqual(result.shape, (count, 656 if packed else 576))
                    self.assertEqual(result.dtype, dtype)
                    self.assertTrue(result.is_contiguous())
                    if count == 0:
                        kernel.__getitem__.assert_not_called()
                        continue
                    kernel.__getitem__.assert_called_once_with((min(count, 48),))
                    key, rope, indices, output, *layout = kernel.__getitem__.return_value.call_args.args
                    self.assertIs(result, output)
                    self.assertTrue(indices.is_contiguous())
                    torch.testing.assert_close(indices, slots)
                    self.assertEqual(key.dtype, dtype)
                    self.assertEqual(key.data_ptr(), cache[0].data_ptr())
                    self.assertEqual(rope.data_ptr(), cache[-1].data_ptr())
                    self.assertEqual(layout[:8], [count, 32, 32 * 656, 656, 1, 32 * 656, 656, 1])
                    self.assertEqual(layout[8:], [656, 0, 1024, rows] if packed else [512, 64, 512, rows])
