# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from heapq import heappop, heappush

import torch

from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout


def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="npu")


def empty_layout(rows, budget):
    return TreeLayout(
        tokens=torch.empty((rows, budget), dtype=torch.int32, device="npu"),
        depths=torch.empty((rows, budget), dtype=torch.int32, device="npu"),
        parents=torch.empty((rows, budget), dtype=torch.int32, device="npu"),
        num_nodes=torch.empty(rows, dtype=torch.int32, device="npu"),
        visibility=torch.empty((rows, budget, budget), dtype=torch.bool, device="npu"),
        first_child=torch.empty((rows, budget + 1), dtype=torch.int32, device="npu"),
        next_sibling=torch.empty((rows, budget + 1), dtype=torch.int32, device="npu"),
    )


def reference_tree(ids, scores, slots, budget, child_count):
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


def assert_tree_row(layout, row, expected):
    fields = (layout.tokens, layout.depths, layout.parents, layout.visibility, layout.first_child, layout.next_sibling)
    for actual, reference in zip(fields, expected, strict=True):
        torch.testing.assert_close(actual[row].cpu(), torch.as_tensor(reference, dtype=actual.dtype), atol=0, rtol=0)
