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
"""Unit tests for the GDN recurrent-slot masking helper.

The helper runs on the metadata tensors handed to the GDN kernels, so the
contracts worth pinning are: out-of-range slots are replaced by
``NULL_BLOCK_ID``, valid slots are untouched, the write happens in place (the
piecewise replays rely on a stable address) and non-index arguments pass
through unchanged.
"""

import torch

from vllm_ascend.attention.gdn import _bound_gdn_state_slots


def test_out_of_range_slots_map_to_null_block_id():
    index = torch.tensor([0, 3, 255, 256, -1, 7], dtype=torch.int64)

    result = _bound_gdn_state_slots(index, num_slots=256)

    assert result.tolist() == [0, 3, 255, 0, 0, 7]


def test_masking_is_in_place_and_keeps_the_address():
    index = torch.tensor([[0, 300], [4, 5]], dtype=torch.int32)
    address = index.data_ptr()

    result = _bound_gdn_state_slots(index, num_slots=256)

    assert result is index
    assert result.data_ptr() == address
    assert result.dtype is torch.int32
    assert result.tolist() == [[0, 0], [4, 5]]


def test_none_and_empty_inputs_pass_through():
    assert _bound_gdn_state_slots(None, num_slots=256) is None
    empty = torch.empty(0, dtype=torch.int64)
    assert _bound_gdn_state_slots(empty, num_slots=256) is empty


def test_zero_slots_disables_masking():
    index = torch.tensor([7, 4096], dtype=torch.int64)
    assert _bound_gdn_state_slots(index, num_slots=0).tolist() == [7, 4096]
