# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card Triton tests for DSV4.1 A5 MegaTree best-first construction."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import (
    FP32_MIN_FINITE,
    MAX_A5_BUDGET,
    assert_tree_row,
    bounded_depth_capacities,
    empty_layout,
    pack_bounded_markov_table,
    reference_tree,
    reference_tree_from_parent_rows,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores
from vllm_ascend.tree_config import TreeSpecDecodeConfig


def _assert_topological_invariants(layout, row, count):
    parents = layout.parents[row, :count].cpu().tolist()
    depths = layout.depths[row, :count].cpu().tolist()
    for idx, (parent, depth) in enumerate(zip(parents, depths), start=1):
        assert 0 <= parent < idx
        expected_depth = 1 if parent == 0 else depths[parent - 1] + 1
        assert depth == expected_depth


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


@pytest.mark.parametrize("budget", range(1, 129))
def test_best_first_tree_matches_heap_reference(budget, sorted_candidates):
    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(
        device_ids,
        device_scores[..., :child_count].contiguous(),
        device_slots[..., :child_count].contiguous(),
        layout,
    )

    assert result.tokens.dtype == torch.int64
    assert result.parents.dtype == torch.int32
    assert result.depths.dtype == torch.int32
    assert result.num_nodes.dtype == torch.int32

    expected = reference_tree(ids, scores, slots, budget, child_count, return_depths=True)
    assert_tree_row(result, 0, expected, check_depths=True)
    assert result.num_nodes.cpu().tolist() == [budget]
    _assert_topological_invariants(result, 0, budget)


@pytest.mark.parametrize("budget", [1, 7, 15, 23, 31, 32, MAX_A5_BUDGET])
def test_integrated_a5_layout_budget_bounds(budget, sorted_candidates):
    topk = 8 if budget <= 56 else 16
    cfg = TreeSpecDecodeConfig(enabled=True, budget=budget, topk=topk)
    assert cfg.budget <= MAX_A5_BUDGET
    with pytest.raises(ValueError, match="budget"):
        TreeSpecDecodeConfig(enabled=True, budget=MAX_A5_BUDGET + 1, topk=topk)

    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    layout = empty_layout(2, budget)
    result = build_tree_from_sorted_child_scores(
        device_ids.expand(2, -1, -1).contiguous(),
        device_scores[..., :child_count].expand(2, -1, -1, -1).contiguous(),
        device_slots[..., :child_count].expand(2, -1, -1, -1).contiguous(),
        layout,
    )
    expected = reference_tree(ids, scores, slots, budget, child_count, return_depths=True)
    for row in range(2):
        assert_tree_row(result, row, expected, check_depths=True)


def test_dspark_synthetic_beam_recovery_differential():
    """Verify Best-First recovers depth-2 nodes lost by width-8 per-depth beam pruning."""
    budget, topk, depth, capacity = 15, 8, 7, 16
    assert bounded_depth_capacities(budget, topk, depth) == [8, 13, 12, 11, 10, 9, 8]

    # Build a synthetic transition table where root's top-2 children each have 7
    # strong depth-2 continuations (14 total; 13 survive at depth 2 with root's 2).
    scores = np.full((depth, capacity, topk), -100.0, dtype=np.float32)
    ids = np.zeros((depth, capacity, topk), dtype=np.int32)
    next_slots = np.full((depth, capacity, topk), -1, dtype=np.int32)

    # Depth 0 (root slot 0): two strong edges, six weaker edges.
    for rank in range(topk):
        ids[0, 0, rank] = 100 + rank
        next_slots[0, 0, rank] = rank
        scores[0, 0, rank] = -0.1 * (rank + 1) if rank < 2 else -5.0 - rank

    # Depth 1 (parent slots 0 and 1): 7 strong children each -> cumulative -0.2..-1.55.
    slot_cursor = 0
    for p in range(2):
        for rank in range(topk):
            ids[1, p, rank] = 1000 + p * 100 + rank
            next_slots[1, p, rank] = slot_cursor % capacity
            scores[1, p, rank] = -0.1 * (rank + 1) if rank < 7 else -9.0
            slot_cursor += 1

    # Depth 2+: weaker edges so exact Best-First chooses [2, 13, 0].
    for d in range(2, depth):
        for p in range(capacity):
            for rank in range(topk):
                ids[d, p, rank] = (d + 1) * 1000 + p * 10 + rank
                next_slots[d, p, rank] = (p + rank) % capacity
                scores[d, p, rank] = -4.0 - 0.1 * rank

    unrestricted = reference_tree_from_parent_rows(ids, scores, next_slots, budget)
    depth_hist = [sum(1 for d in unrestricted[2] if d == level) for level in (1, 2, 3)]
    assert depth_hist == [2, 13, 0]

    # Map parent-conditioned tokens into bounded path-specific candidate slots.
    packed_ids, packed_scores, packed_slots, packed_counts = pack_bounded_markov_table(
        ids, scores, next_slots, budget, topk, capacity=capacity
    )
    packed_oracle = reference_tree(
        packed_ids.tolist(),
        packed_scores.tolist(),
        packed_slots.tolist(),
        budget,
        child_counts=packed_counts.tolist(),
        return_depths=True,
    )
    assert packed_oracle == unrestricted

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(
        torch.from_numpy(packed_ids).unsqueeze(0).npu(),
        torch.from_numpy(packed_scores).unsqueeze(0).npu(),
        torch.from_numpy(packed_slots).unsqueeze(0).npu(),
        layout,
        child_counts=torch.from_numpy(packed_counts).unsqueeze(0).npu(),
    )
    assert_tree_row(result, 0, packed_oracle, check_depths=True)


@pytest.mark.parametrize(
    ("budget", "topk", "depth"),
    [(10, 6, 7), (15, 8, 7), (23, 8, 7), (31, 8, 7), (23, 12, 7)],
)
def test_bounded_markov_table_matches_unrestricted_oracle(budget, topk, depth):
    """Randomized parent-conditioned DSpark tables match unrestricted FP32 heap."""
    rng = np.random.default_rng(1000 + budget * 17 + topk)
    caps = bounded_depth_capacities(budget, topk, depth)
    capacity = max(caps)
    ids = rng.integers(1, 50000, size=(depth, capacity, topk), dtype=np.int32)
    raw = -rng.exponential(scale=1.5, size=(depth, capacity, topk)).astype(np.float32)
    # Force exact ties on a subset of rows to validate deterministic ordering.
    raw[:, ::3, :2] = -0.5
    scores = np.sort(raw, axis=-1)[:, :, ::-1].copy()
    next_slots = rng.integers(0, capacity, size=(depth, capacity, topk), dtype=np.int32)

    oracle = reference_tree_from_parent_rows(ids, scores, next_slots, budget)
    packed_ids, packed_scores, packed_slots, packed_counts = pack_bounded_markov_table(
        ids, scores, next_slots, budget, topk, capacity=capacity
    )
    packed_oracle = reference_tree(
        packed_ids.tolist(),
        packed_scores.tolist(),
        packed_slots.tolist(),
        budget,
        child_counts=packed_counts.tolist(),
        return_depths=True,
    )
    assert packed_oracle == oracle


@pytest.mark.parametrize(
    ("budget", "topk", "depth", "expected_caps", "expected_scored_rows"),
    [
        (31, 8, 7, [8, 27, 26, 25, 24, 24, 23], 135),
        (23, 12, 7, [12, 21, 20, 19, 18, 17, 16], 108),
    ],
)
def test_large_budget_dspark_matches_unrestricted_oracle(
    budget, topk, depth, expected_caps, expected_scored_rows
):
    """Verify B31/K8/D7 and B23/K12/D7 packed C=32 tables match unrestricted FP32 heap on NPU."""
    from types import SimpleNamespace

    cfg = TreeSpecDecodeConfig(enabled=True, budget=budget, topk=topk, tree_builder_mode="best-first")
    cfg.validate_backend(SimpleNamespace(method="dspark", num_speculative_tokens=depth))

    caps = bounded_depth_capacities(budget, topk, depth)
    assert caps == expected_caps
    assert 1 + sum(caps[:-1]) == expected_scored_rows
    capacity = 32  # Power-of-two table width for both B31/K8 and B23/K12.
    assert max(caps) <= capacity

    rng = np.random.default_rng(4200 + budget * 31 + topk)
    ids = rng.integers(1, 129280, size=(depth, capacity, topk), dtype=np.int32)
    raw = -rng.exponential(scale=1.2, size=(depth, capacity, topk)).astype(np.float32)
    raw[:, ::4, :2] = -0.375
    scores = np.sort(raw, axis=-1)[:, :, ::-1].copy()
    next_slots = rng.integers(0, capacity, size=(depth, capacity, topk), dtype=np.int32)

    oracle = reference_tree_from_parent_rows(ids, scores, next_slots, budget)
    packed_ids, packed_scores, packed_slots, packed_counts = pack_bounded_markov_table(
        ids, scores, next_slots, budget, topk, capacity=capacity
    )
    packed_oracle = reference_tree(
        packed_ids.tolist(),
        packed_scores.tolist(),
        packed_slots.tolist(),
        budget,
        child_counts=packed_counts.tolist(),
        return_depths=True,
    )
    assert packed_oracle == oracle

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(
        torch.from_numpy(packed_ids).unsqueeze(0).npu(),
        torch.from_numpy(packed_scores).unsqueeze(0).npu(),
        torch.from_numpy(packed_slots).unsqueeze(0).npu(),
        layout,
        child_counts=torch.from_numpy(packed_counts).unsqueeze(0).npu(),
    )
    assert_tree_row(result, 0, oracle, check_depths=True)
    _assert_topological_invariants(result, 0, budget)


def test_exact_ties_favor_min_parent_then_earliest_rank():
    depth, candidates, child_count, budget = 4, 8, 4, 12
    ids = torch.arange(100, 100 + depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    # All edges equal -0.5 so every tie resolves by (parent_id, rank).
    scores = torch.full((1, depth, candidates, child_count), -0.5, dtype=torch.float32)
    slots = torch.arange(child_count, dtype=torch.int32).view(1, 1, 1, child_count).expand_as(scores).contiguous()

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(ids.npu(), scores.npu(), slots.npu(), layout)
    expected = reference_tree(ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], budget, child_count, return_depths=True)
    assert_tree_row(result, 0, expected, check_depths=True)


def test_nonfinite_inputs_and_edge_saturation():
    depth, candidates, child_count, budget = 4, 8, 4, 8
    ids = torch.arange(10, 10 + depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    scores = torch.full((1, depth, candidates, child_count), -float("inf"), dtype=torch.float32)
    slots = torch.arange(child_count, dtype=torch.int32).view(1, 1, 1, child_count).expand_as(scores).contiguous()

    # Mix finite scores, extreme FP32 floor, NaN and -inf entries.
    scores[0, 0, 0] = torch.tensor([-0.25, -1.5, float("nan"), float("-inf")], dtype=torch.float32)
    scores[0, 1, 0] = torch.tensor([-0.5, FP32_MIN_FINITE, float("-inf"), float("-inf")], dtype=torch.float32)
    scores[0, 1, 1] = torch.tensor([-0.1, -0.2, float("nan"), float("-inf")], dtype=torch.float32)
    scores[0, 2, 0] = torch.tensor([-0.3, -2.0, float("-inf"), float("-inf")], dtype=torch.float32)

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(ids.npu(), scores.npu(), slots.npu(), layout)
    expected = reference_tree(ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], budget, child_count, return_depths=True)
    assert_tree_row(result, 0, expected, check_depths=True)


@pytest.mark.parametrize("budget", [1, 4, 7, 15])
def test_single_child_k1_chain(budget):
    depth, candidates = budget, 4
    ids = torch.arange(1, 1 + depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    scores = torch.full((1, depth, candidates, 1), -0.5, dtype=torch.float32)
    slots = torch.zeros((1, depth, candidates, 1), dtype=torch.int32)

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(ids.npu(), scores.npu(), slots.npu(), layout)
    expected = reference_tree(ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], budget, 1, return_depths=True)
    assert expected[1] == list(range(budget))
    assert expected[2] == list(range(1, budget + 1))
    assert_tree_row(result, 0, expected, check_depths=True)


def test_padded_token_stride_and_multiple_requests():
    rows, budget, padded_width = 4, 15, 24
    depth, candidates, child_count = 7, 16, 8
    gen = torch.Generator().manual_seed(2026)
    ids = torch.randint(10, 1000, (rows, depth, candidates), generator=gen, dtype=torch.int32)
    raw = -torch.rand((rows, depth, candidates, child_count), generator=gen, dtype=torch.float32) * 3.0
    scores, order = torch.sort(raw, dim=-1, descending=True)
    slots = order.to(torch.int32).contiguous()

    layout = empty_layout(rows, budget)
    backing_tokens = torch.full((rows, padded_width), -777, dtype=torch.int64, device="npu")
    layout.tokens = backing_tokens[:, :budget]
    assert layout.tokens.stride(0) == padded_width

    result = build_tree_from_sorted_child_scores(ids.npu(), scores.npu(), slots.npu(), layout)
    for req in range(rows):
        expected = reference_tree(
            ids[req].tolist(), scores[req].tolist(), slots[req].tolist(), budget, child_count, return_depths=True
        )
        assert_tree_row(result, req, expected, check_depths=True)
    assert torch.all(backing_tokens[:, budget:] == -777)


def test_variable_child_counts_masking():
    depth, candidates, child_count, budget = 3, 4, 4, 10
    ids = torch.arange(1, 1 + depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    scores = torch.full((1, depth, candidates, child_count), -0.5, dtype=torch.float32)
    # Place artificially high scores behind child_counts to verify masking happens after _add_edge.
    scores[0, 0, 0, 2:] = 0.0
    scores[0, 1, 0, 1:] = 0.0
    slots = torch.arange(child_count, dtype=torch.int32).view(1, 1, 1, child_count).expand_as(scores).contiguous()
    counts = torch.zeros((1, depth, candidates), dtype=torch.int32)
    counts[0, 0, 0] = 2  # root has 2 valid children (depth 1: slots 0, 1)
    counts[0, 1, 0] = 1  # depth-1 slot 0 has 1 valid child (depth 2: slot 0)
    counts[0, 1, 1] = 0  # depth-1 slot 1 is a leaf

    layout = empty_layout(1, budget)
    result = build_tree_from_sorted_child_scores(
        ids.npu(), scores.npu(), slots.npu(), layout, child_counts=counts.npu()
    )
    expected = reference_tree(
        ids.tolist()[0],
        scores.tolist()[0],
        slots.tolist()[0],
        budget,
        child_counts=counts.tolist()[0],
        return_depths=True,
    )
    assert len(expected[0]) == 3  # depth1(2) + depth2(1) = 3 < budget(10)
    assert_tree_row(result, 0, expected, check_depths=True)
    # Exhausted tail entries must not emit fabricated nodes.
    assert result.tokens[0, 3:].cpu().tolist() == [-1] * (budget - 3)
    assert result.parents[0, 3:].cpu().tolist() == [-1] * (budget - 3)
    assert result.depths[0, 3:].cpu().tolist() == [0] * (budget - 3)
