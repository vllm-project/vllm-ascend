# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared test helpers and FP32 heap oracles for DSV4.1 A5 MegaTree Triton tests."""

from __future__ import annotations

from heapq import heappop, heappush
import math

import numpy as np
import torch

from vllm_ascend.worker.v2.spec_decode.tree.node_pool import allocate_layout

FP32_MIN_FINITE = float(np.float32(-3.4028234663852886e38))
MAX_A5_BUDGET = 63
MAX_GENERIC_BUDGET = 128


def i32(values, device="npu"):
    return torch.tensor(values, dtype=torch.int32, device=device)


def i64(values, device="npu"):
    return torch.tensor(values, dtype=torch.int64, device=device)


def empty_layout(rows, budget, device="npu"):
    """Allocate a target-ABI TreeLayout (int64 tokens, int32 topology/counts)."""
    return allocate_layout(rows, budget, device)


def add_edge_fp32(prefix, edge):
    """Emulate MegaTree ``_add_edge`` in FP32, including NaN and -inf saturation."""
    score = np.float32(np.float32(prefix) + np.float32(edge))
    value = float(score)
    if math.isnan(value) or value < FP32_MIN_FINITE:
        return FP32_MIN_FINITE
    return value


def reference_tree(ids, scores, slots, budget, child_count=None, *, child_counts=None, return_depths=False):
    """Exact best-first FP32 heap oracle matching ``_build_tree_best_first_kernel``.

    Tie-breaking order is: highest cumulative FP32 score, smallest parent node ID,
    then smallest ranked-child index within that parent row.
    """
    pending = []
    num_depths = len(ids)

    def expand(parent, depth, slot, score):
        if depth >= num_depths:
            return
        if child_counts is not None:
            valid_children = int(child_counts[depth][slot])
        elif child_count is not None:
            valid_children = int(child_count)
        else:
            valid_children = len(scores[depth][slot])
        for rank in range(valid_children):
            child_score = add_edge_fp32(score, scores[depth][slot][rank])
            heappush(pending, (-child_score, parent, rank, depth, int(slots[depth][slot][rank])))

    expand(0, 0, 0, 0.0)
    tokens, parents, depths = [], [], []
    for node in range(1, budget + 1):
        if not pending:
            break
        neg_score, parent, _, depth, slot = heappop(pending)
        tokens.append(int(ids[depth][slot]))
        parents.append(int(parent))
        depths.append(depth + 1)
        expand(node, depth + 1, slot, -neg_score)

    if return_depths:
        return tokens, parents, depths
    return tokens, parents


def reference_tree_from_parent_rows(candidate_ids, edge_scores, next_slots, budget, *, child_counts=None):
    """Unrestricted FP32 heap oracle for parent-conditioned DSpark rows [D, P, K]."""
    pending = []
    num_depths = len(candidate_ids)

    def expand(parent, depth, parent_slot, score):
        if depth >= num_depths or parent_slot < 0:
            return
        row_scores = edge_scores[depth][parent_slot]
        row_ids = candidate_ids[depth][parent_slot]
        row_slots = next_slots[depth][parent_slot]
        limit = len(row_scores) if child_counts is None else int(child_counts[depth][parent_slot])
        for rank in range(limit):
            nxt = int(row_slots[rank])
            edge = float(row_scores[rank])
            if math.isinf(edge) and edge < 0:
                continue
            child_score = add_edge_fp32(score, edge)
            heappush(pending, (-child_score, parent, rank, depth, int(row_ids[rank]), nxt))

    expand(0, 0, 0, 0.0)
    tokens, parents, depths = [], [], []
    for node in range(1, budget + 1):
        if not pending:
            break
        neg_score, parent, _, depth, token_id, nxt_slot = heappop(pending)
        tokens.append(token_id)
        parents.append(int(parent))
        depths.append(depth + 1)
        expand(node, depth + 1, nxt_slot, -neg_score)

    return tokens, parents, depths


def bounded_depth_capacities(budget, topk, max_depth):
    """Compute static per-depth upper bounds P_d from the operator merge plan."""
    capacities = []
    for depth in range(1, max_depth + 1):
        limit = topk**depth
        best = 0
        for count in range(1, min(limit, budget) + 1):
            ancestors = sum((count + (topk**h) - 1) // (topk**h) for h in range(depth))
            if ancestors <= budget:
                best = count
            else:
                break
        capacities.append(best)
    return capacities


def pack_bounded_markov_table(
    depth_parent_ids,
    depth_parent_scores,
    depth_parent_next_slots,
    budget,
    topk,
    capacity=None,
):
    """Pack parent-conditioned transitions into path-specific slots for MegaTree.

    Follows section 2.3 of ``design_reports/02_operator_plan.md``:
    keep up to ``P_d`` cumulative-score winners per depth, assign each retained
    path its own candidate slot, and pack ranked parent rows with ``child_counts``.
    """
    max_depth = len(depth_parent_scores)
    p_caps = bounded_depth_capacities(budget, topk, max_depth)
    if capacity is None:
        capacity = max(p_caps)

    candidate_ids = np.zeros((max_depth, capacity), dtype=np.int32)
    sorted_scores = np.full((max_depth, capacity, topk), -np.inf, dtype=np.float32)
    sorted_slots = np.zeros((max_depth, capacity, topk), dtype=np.int32)
    child_counts = np.zeros((max_depth, capacity), dtype=np.int32)

    # Track (orig_parent_slot, cumulative_score) for each retained path slot.
    active = {0: (0, np.float32(0.0))}
    for depth in range(max_depth):
        cap_d = p_caps[depth]
        candidates = []
        for path_slot, (orig_parent_slot, parent_score) in sorted(active.items()):
            if orig_parent_slot < 0:
                continue
            row_scores = depth_parent_scores[depth][orig_parent_slot]
            row_ids = depth_parent_ids[depth][orig_parent_slot]
            row_next = depth_parent_next_slots[depth][orig_parent_slot]
            for rank in range(min(topk, len(row_scores))):
                edge = float(row_scores[rank])
                if math.isinf(edge) and edge < 0:
                    continue
                cum_score = add_edge_fp32(parent_score, edge)
                candidates.append(
                    (-cum_score, path_slot, rank, int(row_ids[rank]), np.float32(edge), int(row_next[rank]))
                )

        candidates.sort()
        retained = candidates[:cap_d]
        next_active = {}
        parent_rank_counter = {}
        for slot_idx, (neg_cum, path_slot, _, token_id, edge, orig_next_slot) in enumerate(retained):
            candidate_ids[depth, slot_idx] = token_id
            rank_out = parent_rank_counter.get(path_slot, 0)
            parent_rank_counter[path_slot] = rank_out + 1
            sorted_scores[depth, path_slot, rank_out] = edge
            sorted_slots[depth, path_slot, rank_out] = slot_idx
            child_counts[depth, path_slot] = rank_out + 1
            next_active[slot_idx] = (orig_next_slot, np.float32(-neg_cum))
        active = next_active

    return candidate_ids, sorted_scores, sorted_slots, child_counts


def assert_tree_row(layout, row, expected, *, check_depths=False):
    """Assert exact topology equality for one request row against a host oracle."""
    count = len(expected[0])
    assert int(layout.num_nodes[row].item()) == count
    fields = [layout.tokens, layout.parents]
    if check_depths or len(expected) == 3:
        fields.append(layout.depths)
    assert len(fields) == len(expected)
    for actual, reference in zip(fields, expected):
        slice_actual = actual[row, :count].cpu()
        torch.testing.assert_close(slice_actual, torch.as_tensor(reference, dtype=actual.dtype), atol=0, rtol=0)
