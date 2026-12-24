# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import update_tree_acceptance_history_


def test_history_skips_padding_and_clears_linear_rows():
    paths = i32([[1, 3], [-1, -1], [1, 2]])
    counts = i32([3, 1, 3])
    history = i32([[7, 7, 7]] * 3)
    previous_counts = i32([7, 7, 7])
    update_tree_acceptance_history_(history, previous_counts, i32([2, 0, -1]), paths, counts, i32([1, 0, 0]))
    assert previous_counts.cpu().tolist() == [0, 7, 3]
    assert history.cpu().tolist() == [[-1, -1, 7], [7, 7, 7], [1, 3, 7]]

    # A prefill step supplies no path. Invalidate the count without overwriting the path.
    update_tree_acceptance_history_(history, previous_counts, i32([2]))
    assert previous_counts.cpu().tolist() == [0, 7, 0]
    assert history[2].cpu().tolist() == [1, 3, 7]
