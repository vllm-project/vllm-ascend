# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.input_batch import prepare_pos_seq_lens

from tests.e2e.pull_request.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs


@pytest.mark.parametrize("width", [4, 8, 16, 32, 64])
def test_tree_visibility_includes_high_nodes_and_clears_siblings(width):
    chain = i32([-1, *range(width - 1)]).view(1, width)
    tree = AscendSpecTreeInputs(chain, SimpleNamespace(), track_visibility=True)
    start = 2**20
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_draft_tokens=width - 1,
        idx_mapping=torch.tensor([0], dtype=torch.int64, device="npu"),
        query_start_loc=i32([0, width]),
        cu_num_logits=i32([0, width]),
        positions=torch.arange(start, start + width, device="npu"),
    )
    tree.apply(batch, dummy_run=False)
    expected = torch.ones((width - 1, width - 1), dtype=torch.bool).tril()
    torch.testing.assert_close(batch.spec_tree_visibility[0].cpu(), expected)
    # Cross the 32-bit boundary on W64, reusing the same visibility buffer.
    parent = width // 2 - 1
    chain[0, -1] = parent
    tree.apply(batch, dummy_run=False)
    expected[-1, parent:-1] = False
    torch.testing.assert_close(batch.spec_tree_visibility[0].cpu(), expected)
    assert batch.positions.cpu().tolist() == [*range(start, start + width - 1), start + parent + 1]


def test_mixed_prefill_tree_positions_and_graph_padding():
    positions = torch.full((9,), -1, dtype=torch.int64, device="npu")
    lengths = i32([-1] * 5)
    mapping = torch.tensor([1, 2, 0], dtype=torch.int64, device="npu")
    query_starts = i32([0, 3, 7, 8, 8, 8])
    logit_starts = i32([0, 1, 5, 6])
    computed = i32([2, 1021, 999_996])
    chain = [-1, *range(15)]
    parents = i32(chain).repeat(5, 1)
    parents[:3, :4] = i32([[-1, 0, 0, 2]] * 3)
    tree = AscendSpecTreeInputs(parents, SimpleNamespace(), track_visibility=True)
    batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=5,
        num_draft_tokens=3,
        idx_mapping=mapping,
        query_start_loc=query_starts,
        cu_num_logits=logit_starts,
        positions=positions,
    )

    prepare_pos_seq_lens(mapping, query_starts, computed, positions, lengths)
    tree.apply(batch, dummy_run=False)

    # Linear prompt, branching decode, root-only decode, then untouched padding.
    assert positions.cpu().tolist() == [1021, 1022, 1023, 999_996, 999_997, 999_997, 999_998, 2, -1]
    assert lengths.cpu().tolist() == [1024, 1_000_000, 3, 0, 0]
    assert batch.spec_tree_parents.cpu().tolist() == [chain, [-1, 0, 0, 2, *chain[4:]], chain, chain, chain]
    expected_visibility = torch.zeros((3, 15, 15), dtype=torch.bool)
    expected_visibility[1, :3, :3] = torch.tensor([[True, False, False], [False, True, False], [False, True, True]])
    torch.testing.assert_close(batch.spec_tree_visibility.cpu(), expected_visibility)

    # Replay with fewer verified nodes and the same query shape. Node 2
    # gains an ancestor, and the old mask for node 3 must be cleared.
    visibility_ptr = batch.spec_tree_visibility.data_ptr()
    parents[2, 2] = 1
    batch.cu_num_logits = i32([0, 1, 4, 5])
    batch.num_draft_tokens = 2
    prepare_pos_seq_lens(mapping, query_starts, computed, positions, lengths)
    tree.apply(batch, dummy_run=False)
    expected_visibility[1, 1, 0] = True
    expected_visibility[1, 2, :3] = False
    assert batch.spec_tree_visibility.data_ptr() == visibility_ptr
    torch.testing.assert_close(batch.spec_tree_visibility.cpu(), expected_visibility)
