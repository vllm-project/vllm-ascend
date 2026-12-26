# SPDX-License-Identifier: Apache-2.0
"""CPU checks for NOVA-KV input layouts before launching TileLang."""

import unittest

import torch

from vllm_ascend.ops.tilelang.nova_kv.cache_io import read_history, read_vector
from vllm_ascend.ops.tilelang.nova_kv.decode_bounds import compute_decode_bounds
from vllm_ascend.ops.tilelang.nova_kv.transform import transform


class TestNovaKVInputs(unittest.TestCase):
    def test_invalid_history_layout_rejected_before_launch(self):
        codes = torch.empty((1, 1, 64, 128), dtype=torch.uint8)
        scales = torch.empty((1, 1, 2, 128), dtype=torch.bfloat16)
        legacy = torch.empty((1, 1, 3, 128), dtype=torch.bfloat16)
        table = torch.zeros(1, dtype=torch.int32)
        centers = torch.empty((1, 64, 256, 4), dtype=torch.float16)
        for reader in (read_vector, read_history):
            with self.subTest(reader=reader.__name__):
                with self.assertRaisesRegex(ValueError, "history layout"):
                    reader(codes, legacy, table, centers, 0, 0, 128)
                for index in (-1, 2):
                    with self.assertRaisesRegex(ValueError, "history layout"):
                        reader(codes, scales, table, centers, index, 0, 128)
                with self.assertRaisesRegex(ValueError, "history layout"):
                    reader(codes, scales, table.float(), centers, 0, 0, 128)
                with self.assertRaisesRegex(ValueError, "history interval"):
                    reader(codes, scales, table, centers, 0, 0, 129)

    def test_decode_bounds_reject_strided_slots(self):
        lengths = torch.tensor([4, 9], dtype=torch.int32)
        slots = torch.tensor([3, -1, 8, -1])[::2]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            compute_decode_bounds(
                lengths, slots, torch.empty_like(lengths), torch.empty_like(lengths), slot_capacity=128
            )

    def test_transform_rejects_incomplete_or_strided_mean(self):
        x = torch.empty(1, 2, 256)
        weight = torch.empty(2, 256, 256)
        for bias in (torch.empty(1, 256), torch.empty(2, 512)[:, ::2]):
            with self.subTest(shape=bias.shape), self.assertRaisesRegex(ValueError, "mean vector"):
                transform(x, weight, correction=bias)
