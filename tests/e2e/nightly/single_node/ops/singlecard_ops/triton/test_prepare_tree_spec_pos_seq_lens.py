# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import prepare_tree_spec_pos_seq_lens


def test_mixed_prefill_tree_positions_and_graph_padding():
    pos = torch.full((9,), -1, dtype=torch.int64, device="npu")
    kv = torch.full_like(pos, -1)
    lengths = i32([-1] * 5)
    prepare_tree_spec_pos_seq_lens(
        torch.tensor([1, 2, 0], dtype=torch.int64, device="npu"),
        i32([0, 3, 7, 8]),
        torch.tensor([True, False, False], dtype=torch.bool, device="npu"),
        i32([2, 5, 10]),
        i32([[1, 2, 3], [1, 1, 1], [1, 1, 2]]),
        pos,
        kv,
        lengths,
    )
    # Linear prompt, branching decode, root-only decode, then untouched padding.
    assert pos.cpu().tolist() == [5, 6, 7, 10, 11, 11, 12, 2, -1]
    assert kv.cpu().tolist() == [5, 6, 7, 10, 11, 12, 13, 2, -1]
    assert lengths.cpu().tolist() == [8, 14, 3, 0, 0]
