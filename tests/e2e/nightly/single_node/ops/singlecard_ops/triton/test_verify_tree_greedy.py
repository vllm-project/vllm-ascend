# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import verify_tree_greedy


def test_tree_path_with_truncated_sibling_and_inactive_row():
    sampled = torch.empty((3, 3), dtype=torch.int64, device="npu")
    paths = torch.empty((3, 2), dtype=torch.int32, device="npu")
    counts = i32([-1] * 3)
    last = torch.empty_like(counts)
    # Root children are 2 then 1. In row 1, node 2 was truncated before verification.
    verify_tree_greedy(
        i32([[10, 20, 30]] * 3),
        i32([[2, 3, -1, -1]] * 3),
        i32([[-1, -1, 1, -1]] * 3),
        i32([10, 30, 0, 40, 20, 99]),
        i32([0, 4, 6, 6]),
        i32([3, 1, 0]),
        sampled,
        paths,
        counts,
        last,
        i32([1, 1, 0]),
    )
    assert sampled.cpu().tolist() == [[10, 30, 40], [20, -1, -1], [-1, -1, -1]]
    assert paths.cpu().tolist() == [[1, 3], [-1, -1], [-1, -1]]
    assert counts.cpu().tolist() == [3, 1, 0]
    assert last.cpu().tolist() == [3, 0, 0]
