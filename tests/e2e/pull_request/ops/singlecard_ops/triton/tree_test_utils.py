# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from heapq import heappop, heappush

import torch


def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="npu")


def empty_tree(rows, budget):
    tokens = torch.empty((rows, budget), dtype=torch.int32, device="npu")
    parents = torch.full((rows, budget + 1), -1, dtype=torch.int32, device="npu")
    return tokens, parents


def reference_tree(ids, scores, slots, budget, child_count):
    pending = []

    def expand(parent, depth, slot, score):
        if depth < len(ids):
            for rank in range(child_count):
                child_score = score + scores[depth][slot][rank]
                heappush(pending, (-child_score, parent, rank, depth, slots[depth][slot][rank]))

    expand(0, 0, 0, 0.0)
    tokens, parents = [], [-1]
    for node in range(1, budget + 1):
        neg_score, parent, _, depth, slot = heappop(pending)
        tokens.append(ids[depth][slot])
        parents.append(parent)
        expand(node, depth + 1, slot, -neg_score)
    return tokens, parents
