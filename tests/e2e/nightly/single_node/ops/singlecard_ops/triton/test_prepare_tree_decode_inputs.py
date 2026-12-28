# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import prepare_tree_decode_inputs


@pytest.mark.parametrize("sampled", [0, 1])
def test_decode_inputs_with_reordered_requests_and_short_logits(sampled):
    mapping = torch.tensor([2, 0], dtype=torch.int64, device="npu")
    positions = torch.full((10,), -1, dtype=torch.int64, device="npu")
    kv_positions = torch.full_like(positions, -1)
    seq_lens = i32([-1] * 4)
    inputs = i32([-1] * 10)
    drafts = torch.tensor([[10, 11, 12, 13, 14], [-1] * 5, [30, 31, 32, 33, 34]], dtype=torch.int64, device="npu")
    # Row 2 has two pairs of siblings. Row 0 only requests its last two logits.
    depths = i32([[1, 1, 2, 2, 3], [-1] * 5, [1, 1, 2, 2, 3]])
    expanded, local, logits = prepare_tree_decode_inputs(
        mapping,
        i32([0, 5, 7]),
        i32([0, 5, 8]),
        i32([3, 0, 9]),
        i32([3, 0, 8]),
        torch.tensor([[7], [8], [9]], dtype=torch.int64, device="npu"),
        drafts,
        depths,
        positions,
        kv_positions,
        seq_lens,
        inputs,
        total_num_logits=7,
        num_new_sampled_tokens=sampled,
        block_t=4,
    )
    assert positions.cpu().tolist() == [9, 10, 10, 11, 11, 3, 4, 4, -1, -1]
    assert kv_positions.cpu().tolist() == [9, 10, 11, 12, 13, 3, 4, 5, -1, -1]
    assert seq_lens.cpu().tolist() == [14, 6, 0, 0]
    assert expanded.cpu().tolist() == [2] * 5 + [0] * 2
    assert local.cpu().tolist() == [0, 1, 2, 3, 4, 0, 1]
    assert logits.cpu().tolist() == [0, 1, 2, 3, 4, 6, 7]
    first = [9, 30, 31, 32, 33] if sampled else [30, 31, 32, 33, 34]
    second = [7, 10] if sampled else [10, 11]
    assert inputs.cpu().tolist() == first + [-1] + second + [-1, -1]
