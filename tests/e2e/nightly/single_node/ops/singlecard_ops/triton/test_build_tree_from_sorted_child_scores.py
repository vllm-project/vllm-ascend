# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import (
    assert_tree_row,
    empty_layout,
    reference_tree,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores


@pytest.fixture(scope="module")
def sorted_candidates():
    requests, depth, candidates = 2, 15, 64
    ids = torch.arange(requests * depth * candidates, dtype=torch.int32).view(requests, depth, candidates)
    ranks = torch.arange(candidates).view(1, 1, 1, candidates)
    # Distinct parent-slot offsets per request keep the two rows' rankings
    # from tying, so the smallest-parent tie rule is exercised by the walk.
    parent_slots = torch.arange(candidates).view(1, 1, candidates, 1) + torch.tensor(
        [0, 7]
    ).view(2, 1, 1, 1)
    levels = torch.arange(depth).view(1, depth, 1, 1)
    # Sorted negative edge scores keep cumulative scores exact in FP32.
    scores = (-1024 * (ranks + 1) - 8 * parent_slots - levels).float().expand(requests, depth, candidates, candidates)
    slots = (candidates - 1 - ranks).expand(requests, depth, candidates, candidates).int().contiguous()
    return (
        ids.tolist(),
        scores.tolist(),
        slots.tolist(),
        ids.npu(),
        scores.npu(),
        slots.npu(),
    )


@pytest.mark.parametrize("budget", range(1, 129))
def test_best_first_tree_matches_heap_reference(budget, sorted_candidates):
    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    tokens, parents = empty_layout(len(ids), budget)
    build_tree_from_sorted_child_scores(
        device_ids,
        device_scores[..., :child_count].contiguous(),
        device_slots[..., :child_count].contiguous(),
        tokens,
        parents,
    )

    # Slice the innermost (ranked children) axis to match the device call.
    sliced_scores = [
        [[row[:child_count] for row in depth_rows] for depth_rows in request_rows]
        for request_rows in scores
    ]
    sliced_slots = [
        [[row[:child_count] for row in depth_rows] for depth_rows in request_rows]
        for request_rows in slots
    ]
    for row in range(len(ids)):
        expected = reference_tree(ids[row], sliced_scores[row], sliced_slots[row], budget, child_count)
        assert_tree_row(tokens, parents, row, expected)


def test_best_first_tree_clamps_nan_and_inf_scores(sorted_candidates):
    """NaN and -inf edge scores fall to the -FLT_MAX floor, never the output."""
    ids, _, _, device_ids, device_scores, device_slots = sorted_candidates
    budget, child_count = 7, 32
    device_scores = device_scores[..., :child_count].contiguous().clone()
    device_slots = device_slots[..., :child_count].contiguous()
    # Poison the root's best edge with NaN and a deeper edge with -inf: the
    # walk must clamp both to the _add_edge floor exactly like the reference.
    device_scores[0, 0, 0, 0] = float("nan")
    device_scores[0, 1, 2, 3] = float("-inf")
    tokens, parents = empty_layout(len(ids), budget)
    build_tree_from_sorted_child_scores(device_ids, device_scores, device_slots, tokens, parents)

    poisoned_scores = device_scores.cpu().tolist()
    poisoned_slots = device_slots.cpu().tolist()
    for row in range(len(ids)):
        expected = reference_tree(ids[row], poisoned_scores[row], poisoned_slots[row], budget, child_count)
        assert_tree_row(tokens, parents, row, expected)
