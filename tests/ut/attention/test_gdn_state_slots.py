#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the GDN recurrent-slot masking and token-index helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import vllm_ascend.attention.gdn as gdn
from vllm_ascend.attention.gdn import (
    _bound_gdn_state_slots,
    _stable_token_index,
    _token_index_capacity,
)


class TestGDNHelpers(unittest.TestCase):
    def test_bound_gdn_state_slots_masks_out_of_range_in_place(self):
        index = torch.tensor([[0, 3, 255, 256, -1, 7]], dtype=torch.int32)
        address = index.data_ptr()

        result = _bound_gdn_state_slots(index, num_slots=256)

        self.assertIs(result, index)
        self.assertEqual(result.data_ptr(), address)
        self.assertIs(result.dtype, torch.int32)
        self.assertEqual(result.tolist(), [[0, 3, 255, 0, 0, 7]])

    def test_bound_gdn_state_slots_passes_through_disabled_inputs(self):
        self.assertIsNone(_bound_gdn_state_slots(None, num_slots=256))
        empty = torch.empty(0, dtype=torch.int64)
        self.assertIs(_bound_gdn_state_slots(empty, num_slots=256), empty)
        index = torch.tensor([7, 4096], dtype=torch.int64)
        self.assertEqual(_bound_gdn_state_slots(index, num_slots=0).tolist(), [7, 4096])

    def test_token_index_capacity(self):
        for max_batched, n, expected in (
            (None, 3, 8192),
            (None, 9000, 9000),
            (16384, 3, 16384),
            (16384, 32768, 32768),
        ):
            config = (
                None
                if max_batched is None
                else SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched))
            )
            with self.subTest(max_batched=max_batched, n=n), patch.object(
                gdn, "get_current_vllm_config_or_none", return_value=config
            ):
                self.assertEqual(_token_index_capacity(n), expected)

    def test_stable_token_index_keeps_address_and_refreshes_content(self):
        owner = torch.nn.Module()
        with patch.object(gdn, "get_current_vllm_config_or_none", return_value=None):
            first = _stable_token_index(owner, torch.tensor([3, 1, 2], dtype=torch.int64), "_buf")
            address = first.data_ptr()
            second = _stable_token_index(owner, torch.tensor([0, 2], dtype=torch.int64), "_buf")

        self.assertEqual(second.data_ptr(), address)
        self.assertEqual(second.tolist(), [0, 2])
        self.assertEqual(first[:2].tolist(), [0, 2])
