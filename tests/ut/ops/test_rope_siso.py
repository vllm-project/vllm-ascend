# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU checks for SISO launch arguments; kernels are mocked."""

import unittest
from contextlib import ExitStack
from unittest.mock import call, patch

import torch

from vllm_ascend.ops.triton import rope


class TestRopeSiso(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.kernel = stack.enter_context(patch.object(rope, "_triton_rope_siso"))
        stack.enter_context(patch.object(rope, "get_vectorcore_num", return_value=40))
        self.padding = stack.enter_context(
            patch.object(
                rope.triton, "next_power_of_2", side_effect=lambda n: 1 << (max(n, 1) - 1).bit_length(), create=True
            )
        )
        self.qk = torch.empty(4, 2, 128, device="cpu")
        self.positions = torch.arange(4, device="cpu")

    def launch(self, **kwargs):
        self.padding.reset_mock()
        self.kernel.reset_mock()
        rope.rope_forward_triton_siso(self.qk, **kwargs)
        self.kernel.__getitem__.return_value.assert_called_once()
        self.assertNotIn(call(-1), self.padding.call_args_list)
        return self.kernel.__getitem__.return_value.call_args

    def test_default_dimension_uses_reshaped_row_width(self):
        cos = torch.empty(4, 2, 24, device="cpu")
        for kwargs in ({}, {"rope_dim": -1}):
            with self.subTest(**kwargs):
                launch = self.launch(cos=cos, sin=cos, **kwargs)
                self.assertEqual((launch.args[12], launch.args[14]), (96, 128))

    def test_complete_cache_pair_takes_precedence(self):
        cache = torch.empty(8, 64, device="cpu")
        cos = torch.empty(4, 80, device="cpu")
        for kwargs, expected_dim in (({}, 64), ({"rope_dim": -1}, 64), ({"rope_dim": 32}, 32)):
            with self.subTest(**kwargs):
                launch = self.launch(cos=cos, sin=cos, cos_sin_cache=cache, positions=self.positions, **kwargs)
                self.assertTrue(launch.kwargs["USE_COS_SIN"])
                self.assertIs(launch.args[6], cache)
                self.assertIs(launch.args[8], self.positions)
                self.assertEqual((launch.args[12], launch.args[14]), (expected_dim, expected_dim))

    def test_explicit_separate_dimension_with_incomplete_cache_pair(self):
        cos = torch.empty(4, 64, device="cpu")
        cache = torch.empty(8, 96, device="cpu")
        for partial_cache in ({"cos_sin_cache": cache}, {"positions": self.positions}):
            with self.subTest(supplied=list(partial_cache)):
                launch = self.launch(cos=cos, sin=cos, rope_dim=64, **partial_cache)
                self.assertFalse(launch.kwargs["USE_COS_SIN"])
                self.assertEqual((launch.args[12], launch.args[14]), (64, 64))

    def assert_dimension_rejected(self, dimension, **kwargs):
        self.kernel.reset_mock()
        self.padding.reset_mock()
        with self.assertRaises(ValueError):
            rope.rope_forward_triton_siso(self.qk, **kwargs)
        self.assertNotIn(call(dimension), self.padding.call_args_list)
        self.assertNotIn(call(-1), self.padding.call_args_list)
        self.kernel.__getitem__.assert_not_called()

    def test_invalid_inferred_dimensions(self):
        for dimension in (0, 63, 160):
            cache = torch.empty(8, dimension, device="cpu")
            inputs = [{"cos_sin_cache": cache, "positions": self.positions}]
            if dimension % 2 == 0:
                cos = torch.empty(4, dimension // 2, device="cpu")
                inputs.append({"cos": cos, "sin": cos})
            for tables in inputs:
                for kwargs in ({}, {"rope_dim": -1}):
                    with self.subTest(tables=list(tables), dimension=dimension, **kwargs):
                        self.assert_dimension_rejected(dimension, **tables, **kwargs)

    def test_invalid_explicit_dimensions(self):
        cos = torch.empty(4, 80, device="cpu")
        cache = torch.empty(8, 160, device="cpu")
        for tables in ({"cos": cos, "sin": cos}, {"cos_sin_cache": cache, "positions": self.positions}):
            for dimension in (0, -2, 63, 160):
                with self.subTest(tables=list(tables), dimension=dimension):
                    self.assert_dimension_rejected(dimension, rope_dim=dimension, **tables)

    def test_coefficient_rows_must_cover_the_rotation(self):
        wide = torch.empty(4, 48, device="cpu")
        narrow = torch.empty(4, 32, device="cpu")
        cache = torch.empty(8, 64, device="cpu")
        for case, kwargs in (
            ("short sine, omitted dimension", {"cos": wide, "sin": narrow}),
            ("short sine, sentinel", {"cos": wide, "sin": narrow, "rope_dim": -1}),
            ("short sine, explicit dimension", {"cos": wide, "sin": narrow, "rope_dim": 96}),
            ("short cosine", {"cos": narrow, "sin": wide, "rope_dim": 96}),
            ("short packed cache", {"cos_sin_cache": cache, "positions": self.positions, "rope_dim": 96}),
        ):
            with self.subTest(case=case):
                self.assert_dimension_rejected(96, **kwargs)

    def test_coefficient_columns_require_unit_stride(self):
        storage = torch.empty(4, 128, device="cpu")
        padded = storage[:, :64]
        strided = storage[:, ::2]
        for name, tables in (
            ("cos", {"cos": strided, "sin": padded}),
            ("sin", {"cos": padded, "sin": strided}),
            ("cache", {"cos_sin_cache": strided, "positions": self.positions}),
        ):
            with self.subTest(table=name), self.assertRaisesRegex(ValueError, "stride"):
                rope.rope_forward_triton_siso(self.qk, **tables)
        self.kernel.__getitem__.assert_not_called()

    def test_token_counts_must_match(self):
        cos = torch.empty(4, 32, device="cpu")
        cache = torch.empty(8, 64, device="cpu")
        for case, tables in (
            ("positions", {"cos_sin_cache": cache, "positions": self.positions[:2]}),
            ("cos", {"cos": cos[:2], "sin": cos}),
            ("sin", {"cos": cos, "sin": cos[:2]}),
        ):
            with self.subTest(case=case):
                self.assert_dimension_rejected(64, rope_dim=64, **tables)

    def test_one_position_per_token(self):
        cache = torch.empty(8, 64, device="cpu")
        positions = torch.tensor([[7, 6], [1, 5], [4, 3], [0, 2]], device="cpu")
        for valid in (positions[:, 0], positions[:, :1]):
            launch = self.launch(cos_sin_cache=cache, positions=valid)
            self.assertEqual(launch.args[8].reshape(-1).tolist(), [7, 1, 4, 0])
        for invalid in (positions, positions[:2], positions[0, 0]):
            with self.subTest(shape=invalid.shape):
                self.assert_dimension_rejected(64, cos_sin_cache=cache, positions=invalid)

    def test_incomplete_pairs_are_rejected(self):
        with self.assertRaises(ValueError):
            rope.rope_forward_triton_siso(self.qk, cos=self.qk, positions=self.positions)
        self.kernel.__getitem__.assert_not_called()
