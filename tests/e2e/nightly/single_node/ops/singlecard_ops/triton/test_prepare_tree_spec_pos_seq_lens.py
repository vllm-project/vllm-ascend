# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.worker.v2.input_batch import AscendSpecTreeInputs


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("drafts", [0, 2, 3])
def test_linear_slot_mapping_before_tree_rope(prefill, drafts):
    """Reorder request slots, truncate a proposal and leave prompt and padding untouched."""
    mapping = torch.tensor([1, 2, 0], dtype=torch.int64, device="npu")
    prompt = [51, 52, 53] if prefill else [8]
    start = len(prompt)
    end = start + drafts + 1
    qsl = i32([0, start, end, end + 1])
    cu = i32([0, 1, drafts + 2, drafts + 3])
    parents = i32([[0, 1, 1], [0, 0, 0], [0, 0, 1]])
    tree = AscendSpecTreeInputs(parents, i32([3, 3, 3]))
    pos = torch.full((end + 2,), -1, dtype=torch.int64, device="npu")
    lengths = i32([-1] * 5)
    ids = i32(prompt + [-1] * (drafts + 3))
    prepare_pos_seq_lens(mapping, qsl, i32([2, 5, 10]), pos, lengths)
    expanded, local = expand_idx_mapping(mapping, drafts + 3, cu, 4)
    logits = combine_sampled_and_draft_tokens(
        ids,
        mapping,
        i32([7, 8, 9]),
        qsl,
        lengths,
        i32([1, 8 if prefill else 3, 8]),
        i32([[10, 11, 12], [20, 21, 22], [30, 31, 32]]),
        cu,
        drafts + 3,
    )
    # A single physical block per request makes the slot computation explicit.
    slots = 128 + pos[start:end]
    batch = SimpleNamespace(
        num_reqs=3,
        idx_mapping=mapping,
        query_start_loc=qsl,
        cu_num_logits=cu,
        positions=pos,
        num_draft_tokens=drafts,
    )
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin") as refresh:
        tree.apply(batch, dummy_run=False)
        refresh.assert_called_once_with(pos)
    assert slots.cpu().tolist() == list(range(138, 139 + drafts))
    assert pos.cpu().tolist() == list(range(5, 5 + start)) + [10, 11, 11, 12][: drafts + 1] + [2, -1]
    assert ids.cpu().tolist() == prompt + [9, 30, 31, 32][: drafts + 1] + [7, -1]
    assert expanded.cpu().tolist() == [1] + [2] * (drafts + 1) + [0]
    assert local.cpu().tolist() == [0, *range(drafts + 1), 0]
    assert logits.cpu().tolist() == list(range(start - 1, end + 1))
    assert lengths.cpu().tolist() == [5 + start, 11 + drafts, 3, 0, 0]
    assert batch.spec_tree_num_nodes.cpu().tolist() == [0, drafts, 0]
    if drafts:
        assert batch.spec_tree_parents[1, :drafts].cpu().tolist() == [0, 0, 1][:drafts]


def test_short_proposal_and_dummy_do_not_reuse_stale_parents():
    tree = AscendSpecTreeInputs(i32([[0, 0, 0, 0]]), i32([2]))
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([0], dtype=torch.int64, device="npu"),
        query_start_loc=i32([0, 5]),
        cu_num_logits=i32([0, 5]),
        positions=torch.arange(20, 25, dtype=torch.int64, device="npu"),
        num_draft_tokens=4,
        spec_tree_parents=None,
    )
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin") as refresh:
        tree.apply(batch, dummy_run=True)
        assert batch.spec_tree_parents is None
        refresh.assert_not_called()
        tree.apply(batch, dummy_run=False)
        refresh.assert_called_once_with(batch.positions)
    assert batch.spec_tree_num_nodes.cpu().tolist() == [2]
    assert batch.spec_tree_parents.cpu().tolist() == [[0, 0, 2, 3]]
    assert batch.spec_tree_depths.cpu().tolist() == [[1, 1, 3, 4]]
    assert batch.positions.cpu().tolist() == [20, 21, 21, 23, 24]
