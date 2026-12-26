# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks


def artifact(heads=2, dim=256):
    # Keep distinctly different centers per head and FP32 values between adjacent BF16 values.
    mean = torch.arange(heads).view(-1, 1).expand(heads, dim).float() + 0.0001
    matrix = torch.eye(dim).expand(heads, dim, dim) * 1.0001
    centers = torch.arange(heads).reshape(-1, 1, 1, 1).half().expand(heads, dim // 4, 256, 4)
    return dict(
        key_mean=mean,
        key_transform=matrix,
        key_inverse=matrix / (1.0001**2),
        value_transform=-matrix,
        key_codebooks=centers + 1.002,
        value_codebooks=centers - 3.002,
    )


class TestNovaCodebooks(unittest.TestCase):
    def test_direct_precision_and_shared_centers(self):
        data = artifact()
        for rank, tp, heads, start in ((0, 1, 2, 0), (1, 2, 1, 1), (2, 4, 1, 1), (3, 4, 1, 1)):
            with self.subTest(rank=rank, tp=tp):
                books = GQACodebooks.from_global_tensors(data, "cpu", rank, tp, heads, total_heads=2)
                for name, actual in (
                    ("key_mean", books.key.mean),
                    ("key_transform", books.key.transform),
                    ("key_inverse", books.key.inverse),
                    ("value_transform", books.value.transform),
                    ("key_codebooks", books.key.centers),
                    ("value_codebooks", books.value.centers),
                ):
                    expected = data[name][start : start + heads]
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual, expected), name)
                self.assertEqual(books.key.centers.data_ptr(), books.decode_books.data_ptr())
                self.assertEqual(books.value.centers.data_ptr(), books.decode_books[heads:].data_ptr())

    def test_global_geometry_before_tp_replication(self):
        # A local one-head shard alone cannot establish the model's global geometry.
        for heads, dim in ((1, 256), (2, 256), (4, 128)):
            with self.subTest(heads=heads, dim=dim), self.assertRaisesRegex(ValueError, "key_mean"):
                GQACodebooks.from_global_tensors(artifact(heads, dim), "cpu", 1, 4, 1, total_heads=4)

    def test_incompatible_fields_rejected_before_sharding(self):
        data = artifact()
        invalid = data["key_mean"].clone()
        invalid[1, 0] = torch.nan  # Rank zero would otherwise accept its own finite slice.
        for name, tensor in (
            ("key_mean", invalid),
            ("key_transform", data["key_transform"].bfloat16()),
            ("key_inverse", data["key_inverse"].double()),
            ("value_transform", data["value_transform"].half()),
            ("key_codebooks", data["key_codebooks"].float()),
            ("value_codebooks", data["value_codebooks"].bfloat16()),
            ("codebooks", data["key_codebooks"]),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                GQACodebooks.from_global_tensors({**data, name: tensor}, "cpu", 0, 2, 1, total_heads=2)
