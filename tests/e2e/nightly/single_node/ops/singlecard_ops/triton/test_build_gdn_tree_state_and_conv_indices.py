# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import build_gdn_tree_state_and_conv_indices


@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_history_and_ancestor_windows_for_tree_and_linear_rows(width):
    # Row 0 follows a previous root -> 2 -> 3 path. Row 1 has no accepted
    # history and treats its three draft slots as a linear chain.
    columns, windows, prefix = build_gdn_tree_state_and_conv_indices(
        parents=i32([[0, 0, 1], [-1, -1, -1]]),
        num_nodes=i32([3, 0]),
        depths=i32([[1, 1, 2], [0, 0, 0]]),
        accepted=i32([4, 0]),
        previous_path=i32([[2, 3, -1], [-1, -1, -1]]),
        sampled=i32([3, 0]),
        width=width,
    )
    assert columns.cpu().tolist() == [[3, 0, 0, 1], [0, 0, 1, 2]]
    history = width - 1
    old = list(range(history))
    # Cache columns store history first, then the root and all draft slots.
    assert prefix.cpu().tolist() == [(old + [history, history + 2, history + 3])[-history:], old]

    # The convolution reads the two history blocks followed by all new tokens.
    paths = [[0], [0, 1], [0, 2], [0, 1, 3]]
    linear = [list(range(i + 1)) for i in range(4)]
    expected = []
    for row, branches in enumerate((paths, linear)):
        prior = list(range(row * history, (row + 1) * history))
        base = 2 * history + row * 4
        for path in branches:
            expected.append((prior + [base + slot for slot in path])[-width:])
    assert windows.cpu().tolist() == expected
