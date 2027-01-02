# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import patch

import torch

from vllm_ascend.distributed.eplb.tensor_ops import make_allgather_mask


class TestSourceMask(unittest.TestCase):
    def test_capacity_buffer_uses_local_rows_without_padding(self):
        # The draft runner reuses the same buffer across phases.
        padding = torch.tensor([False, True, True, False, True, False, False, False, True, False])
        enabled = torch.tensor(True)
        for rank in range(3):
            with self.subTest(rank=rank):
                with patch("torch.nn.functional.pad", side_effect=AssertionError("unexpected TP-wide copy")):
                    result = make_allgather_mask(
                        3, torch.tensor(4), enabled, is_padding=padding, tp_size=3, tp_rank=rank
                    )
                torch.testing.assert_close(result, ~padding[rank * 3 : rank * 3 + 3])
        padding.fill_(True)
        padding[3] = False
        args = (3, torch.tensor(1), enabled)
        kwargs = dict(is_padding=padding, tp_size=3, tp_rank=1)
        torch.testing.assert_close(make_allgather_mask(*args, **kwargs), torch.tensor([True, False, False]))
        enabled.fill_(False)
        self.assertFalse(make_allgather_mask(*args, **kwargs).any())

    def test_padding_boundaries(self):
        for size in (0, 2, 3, 4, 5, 6, 7):
            with self.subTest(size=size):
                padding = torch.arange(size) % 2 == 0
                original = padding.clone()
                result = make_allgather_mask(
                    3, torch.tensor(2), torch.tensor(True), is_padding=padding, tp_size=2, tp_rank=1
                )
                # A local mask is already sliced even on a nonzero rank.
                start = 0 if size == 3 else 3
                expected = [i < size and not bool(padding[i]) for i in range(start, start + 3)]
                torch.testing.assert_close(result, torch.tensor(expected))
                torch.testing.assert_close(padding, original)
