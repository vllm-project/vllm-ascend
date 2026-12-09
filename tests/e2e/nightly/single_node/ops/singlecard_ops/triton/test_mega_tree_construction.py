# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from heapq import heappop, heappush

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout


@pytest.fixture(scope="module")
def sorted_candidates():
    depth, candidates = 15, 64
    ids = torch.arange(depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    ranks = torch.arange(candidates).view(1, 1, 1, candidates)
    parent_slots = torch.arange(candidates).view(1, 1, candidates, 1)
    levels = torch.arange(depth).view(1, depth, 1, 1)
    # Sorted negative edge scores keep cumulative scores exact in FP32.
    scores = (-1024 * (ranks + 1) - 8 * parent_slots - levels).float()
    slots = (candidates - 1 - ranks).expand_as(scores).int().contiguous()
    return ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], ids.npu(), scores.npu(), slots.npu()


def _reference_tree(ids, scores, slots, budget, child_count):
    pending = []

    def expand(parent, depth, slot, score):
        if depth < len(ids):
            for rank in range(child_count):
                child_score = score + scores[depth][slot][rank]
                heappush(pending, (-child_score, parent, rank, depth, slots[depth][slot][rank]))

    expand(0, 0, 0, 0.0)
    tokens, depths, parents = [], [], []
    children = [[] for _ in range(budget + 1)]
    for node in range(1, budget + 1):
        neg_score, parent, _, depth, slot = heappop(pending)
        tokens.append(ids[depth][slot])
        depths.append(depth + 1)
        parents.append(parent)
        children[parent].append(node)
        expand(node, depth + 1, slot, -neg_score)

    visibility = torch.eye(budget, dtype=torch.bool)
    for row, parent in enumerate(parents):
        while parent:
            visibility[row, parent - 1] = True
            parent = parents[parent - 1]
    first = [siblings[-1] if siblings else -1 for siblings in children]
    sibling = [-1] * (budget + 1)
    for siblings in children:
        for previous, current in zip(siblings, siblings[1:]):
            sibling[current] = previous
    return tokens, depths, parents, visibility, first, sibling


@pytest.mark.parametrize("budget", range(1, 129))
def test_best_first_tree_matches_heap_reference(budget, sorted_candidates):
    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    layout = TreeLayout(
        tokens=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        depths=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        parents=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        num_nodes=torch.empty(1, dtype=torch.int32, device="npu"),
        visibility=torch.empty((1, budget, budget), dtype=torch.bool, device="npu"),
        first_child=torch.empty((1, budget + 1), dtype=torch.int32, device="npu"),
        next_sibling=torch.empty((1, budget + 1), dtype=torch.int32, device="npu"),
    )
    result = build_tree_from_sorted_child_scores(
        device_ids,
        device_scores[..., :child_count].contiguous(),
        device_slots[..., :child_count].contiguous(),
        layout,
    )

    expected = _reference_tree(ids, scores, slots, budget, child_count)
    for actual, reference in zip(
        (result.tokens, result.depths, result.parents, result.visibility, result.first_child, result.next_sibling),
        expected,
    ):
        reference = torch.as_tensor(reference, dtype=actual.dtype)
        torch.testing.assert_close(actual[0].cpu(), reference, rtol=0, atol=0)
    assert result.num_nodes.cpu().tolist() == [budget]
