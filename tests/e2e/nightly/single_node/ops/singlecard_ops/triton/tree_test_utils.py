# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from heapq import heappop, heappush

import torch

from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeProposal


def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="npu")


def empty_layout(rows, budget):
    return TreeProposal.for_tokens(torch.empty((rows, budget), dtype=torch.int32, device="npu"))


def reference_tree(ids, scores, slots, budget, child_count):
    pending = []

    def expand(parent, depth, slot, score):
        if depth < len(ids):
            for rank in range(child_count):
                child_score = score + scores[depth][slot][rank]
                heappush(pending, (-child_score, parent, rank, depth, slots[depth][slot][rank]))

    expand(0, 0, 0, 0.0)
    tokens, parents = [], []
    for node in range(1, budget + 1):
        neg_score, parent, _, depth, slot = heappop(pending)
        tokens.append(ids[depth][slot])
        parents.append(parent)
        expand(node, depth + 1, slot, -neg_score)

    return tokens, parents


def assert_tree_row(layout, row, expected):
    assert layout.num_nodes[row].item() == len(expected[0])
    fields = (layout.tokens, layout.parents)
    for actual, reference in zip(fields, expected, strict=True):
        torch.testing.assert_close(actual[row].cpu(), torch.as_tensor(reference, dtype=actual.dtype), atol=0, rtol=0)
