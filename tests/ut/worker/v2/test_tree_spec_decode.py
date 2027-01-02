# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.tree import (
    D_MAX,
    T_MAX,
    ancestor_table,
    chain,
    comb_tree,
    greedy_accept_tree,
    greedy_accept_tree_device,
    plan_batch_trees,
    select_tile_budget,
    top2_then_chains,
    validate_tree,
)


def _run_accept(parents: list[list[int]], drafts: list[list[int]], targets: list[list[int]]):
    lens = [len(p) for p in parents]
    qsl = torch.tensor([0] + list(torch.tensor(lens, dtype=torch.int32).cumsum(0)), dtype=torch.int32)
    parent = torch.tensor(sum(parents, []), dtype=torch.int32)
    d_t = torch.tensor(sum(drafts, []), dtype=torch.long)
    t_t = torch.tensor(sum(targets, []), dtype=torch.long)
    ref = greedy_accept_tree(d_t, parent, t_t, qsl)
    dev = greedy_accept_tree_device(d_t, parent, t_t, qsl)
    for a, b in zip(ref, dev):
        assert torch.equal(a, b)
    return ref


def _sequential_accept(drafts: list[int], targets: list[int]) -> tuple[int, int]:
    n = 1
    while n < len(drafts) and drafts[n] == targets[n - 1]:
        n += 1
    return n, targets[n - 1]


def test_tree_validation_and_error_paths():
    assert chain(0) == []
    assert chain(1) == [-1]
    assert chain(4) == [-1, 0, 1, 2]

    with pytest.raises(ValueError, match="non-negative"):
        chain(-1)
    with pytest.raises(ValueError, match="depth must be >= 1"):
        top2_then_chains(0)

    # Exceeding T_MAX
    too_long = torch.tensor(chain(T_MAX + 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="exceeds"):
        validate_tree(too_long, torch.tensor([0, T_MAX + 1], dtype=torch.int32))

    # Invalid root parent
    with pytest.raises(ValueError, match="root"):
        validate_tree(torch.tensor([0, 0], dtype=torch.int32), torch.tensor([0, 2], dtype=torch.int32))

    # Non-DFS ordering (parent >= child index)
    with pytest.raises(ValueError, match="before children"):
        validate_tree(torch.tensor([-1, 2, 0], dtype=torch.int32), torch.tensor([0, 3], dtype=torch.int32))

    # Exceeding max depth (D_MAX levels -> max depth index is D_MAX - 1)
    too_deep = torch.tensor(chain(D_MAX + 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="depth"):
        validate_tree(too_deep, torch.tensor([0, D_MAX + 1], dtype=torch.int32))


def test_comb_tree_shapes_and_ancestors():
    # Strict DFS pre-order: side branches emitted from deepest spine node back to root.
    assert comb_tree(2, (1, 1)) == [-1, 0, 1, 1, 0]

    c11 = comb_tree(5, (2, 2, 1, 0))
    assert len(c11) == 11
    validate_tree(torch.tensor(c11, dtype=torch.int32), torch.tensor([0, 11], dtype=torch.int32))
    assert c11 == [-1, 0, 1, 2, 3, 4, 2, 1, 7, 0, 9]

    c16 = comb_tree(5, (3, 3, 2, 2))
    assert len(c16) == 16
    p16 = torch.tensor(c16, dtype=torch.int32)
    q16 = torch.tensor([0, 16], dtype=torch.int32)
    validate_tree(p16, q16)
    assert c16[6] == 3 and c16[8] == 2 and c16[10] == 1 and c16[13] == 0

    ancestors, depth = ancestor_table(p16, q16)
    assert depth.tolist() == [0, 1, 2, 3, 4, 5, 4, 5, 3, 4, 2, 3, 4, 1, 2, 3]
    # Node 7 is the 2nd token of the depth-3 side branch: 0 -> 1 -> 2 -> 3 -> 6 -> 7
    assert ancestors[7].tolist() == [0, 1, 2, 3, 6, 7]

    with pytest.raises(ValueError, match="t_max"):
        comb_tree(5, (4, 4, 4, 4))
    with pytest.raises(ValueError, match="side branch depth"):
        comb_tree(2, (1, 1, 1))
    with pytest.raises(ValueError, match="non-negative"):
        comb_tree(5, (-1,))


def test_select_tile_budget_bands_and_bounds():
    assert select_tile_budget(0) == 0
    assert select_tile_budget(1) == 16
    assert select_tile_budget(8) == 56
    assert select_tile_budget(16) == 108
    assert select_tile_budget(32) == 192
    # Respects max_spec_tokens clamp
    assert select_tile_budget(1, max_spec_tokens=5) == 6
    assert select_tile_budget(8, budget_override=64) == 64
    with pytest.raises(ValueError, match="non-negative"):
        select_tile_budget(-1)


def test_chain_accept_matches_sequential_rule():
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        drafts = torch.randint(0, 3, (6,), generator=g).tolist()
        targets = torch.randint(0, 3, (6,), generator=g).tolist()
        pos, n, bonus = _run_accept([chain(6)], [drafts], [targets])
        want_n, want_bonus = _sequential_accept(drafts, targets)
        assert int(n[0]) == want_n
        assert pos[0, :want_n].tolist() == list(range(want_n))
        assert int(bonus[0]) == want_bonus


def test_tree_accept_branches_ties_and_edge_cases():
    # Second branch wins
    drafts = [0, 50, 51, 52, 53, 54, 60, 61, 62, 63, 64]
    targets = [60, 0, 0, 0, 0, 0, 61, 99, 0, 0, 0]
    pos, n, bonus = _run_accept([top2_then_chains()], [drafts], [targets])
    assert pos[0, :3].tolist() == [0, 6, 7]
    assert int(n[0]) == 3
    assert int(bonus[0]) == 99

    # Equal-depth tie goes to earliest DFS branch
    dup_d = [0, 7, 1, 2, 3, 4, 7, 1, 2, 3, 4]
    dup_t = [7, 1, 9, 0, 0, 0, 1, 9, 0, 0, 0]
    pos, n, _ = _run_accept([top2_then_chains()], [dup_d], [dup_t])
    assert pos[0, :3].tolist() == [0, 1, 2]
    assert int(n[0]) == 3

    # Nothing accepted (root only + bonus)
    pos, n, bonus = _run_accept([top2_then_chains()], [drafts], [[33] + [0] * 10])
    assert int(n[0]) == 1
    assert pos[0].tolist() == [0, -1, -1, -1, -1, -1]
    assert int(bonus[0]) == 33

    # Ragged batch mixing branched tree, single-token request, and chain
    pos, n, bonus = _run_accept(
        [top2_then_chains(), chain(1), chain(6)],
        [drafts, [5], [0, 1, 2, 3, 4, 5]],
        [targets, [8], [1, 2, 7, 0, 0, 0]],
    )
    assert n.tolist() == [3, 1, 3]
    assert bonus.tolist() == [99, 8, 7]
    assert pos[1, :1].tolist() == [0]
    assert pos[2, :3].tolist() == [0, 1, 2]

    # Empty request inside batch + completely empty batch
    pos, n, _ = _run_accept([chain(3), []], [[0, 1, 2], []], [[1, 9, 0], []])
    assert n.tolist() == [2, 0]
    assert pos[1].tolist() == [-1] * D_MAX

    pos_e, n_e, b_e = greedy_accept_tree_device(
        torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.long),
        torch.zeros((1,), dtype=torch.int32),
    )
    assert pos_e.shape == (0, D_MAX) and n_e.shape == (0,) and b_e.shape == (0,)

    # Empty ancestor_table preserves 2D shape (0, D_MAX)
    ancestors_e, depth_e = ancestor_table(torch.empty((0,), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32))
    assert ancestors_e.shape == (0, D_MAX) and depth_e.shape == (0,)

    # Non-CPU device without precomputed ancestors/depth raises ValueError to prevent silent host sync
    with pytest.raises(ValueError, match="non-CPU"):
        greedy_accept_tree_device(
            torch.empty((2,), dtype=torch.long, device="meta"),
            torch.empty((2,), dtype=torch.int32, device="meta"),
            torch.empty((2,), dtype=torch.long, device="meta"),
            torch.empty((2,), dtype=torch.int32, device="meta"),
        )


def test_batch_global_zero_extra_token_reallocation_and_errors():
    # Empty batch returns empty plan cleanly
    empty = plan_batch_trees([], [], m_budget=0)
    assert empty.draft_tokens.numel() == 0
    assert empty.query_start_loc.tolist() == [0]

    with pytest.raises(ValueError, match="m_budget"):
        plan_batch_trees([1, 2], [[], []], m_budget=1)
    with pytest.raises(ValueError, match="candidates_per_req length"):
        plan_batch_trees([1, 2], [[]], m_budget=4)

    # Req 0: uncertain at depth 0 (two high-prob branches); Req 1: confident early, dead tail later.
    cands_0 = [
        (0.50, 10, 1, 0),
        (0.42, 11, 2, 1),
        (0.35, 12, 3, 2),
        (0.28, 13, 4, 3),
        (0.22, 14, 5, 4),
        (0.45, 20, 6, 0),  # rank-2 branch B at depth 0
        (0.38, 21, 7, 6),
        (0.30, 22, 8, 7),
    ]
    cands_1 = [
        (0.95, 30, 1, 0),
        (0.90, 31, 2, 1),
        (0.15, 32, 3, 2),  # low-prob tail -> yields slots to req 0's branch B
        (0.05, 33, 4, 3),
        (0.02, 34, 5, 4),
    ]
    plan = plan_batch_trees([100, 200], [cands_0, cands_1], m_budget=12)
    assert plan.draft_tokens.numel() == 12
    lens = (plan.query_start_loc[1:] - plan.query_start_loc[:-1]).tolist()
    assert lens == [9, 3]
    assert plan.is_branched.tolist() == [True, False]
    assert plan.depth[:9].tolist() == [0, 1, 2, 3, 4, 5, 1, 2, 3]

    # Verify tree mask allows only ancestors & self
    assert plan.tree_mask_i8[6, :9].tolist() == [1, 0, 0, 0, 0, 0, 1, 0, 0]
    assert plan.tree_mask_i8[8, :9].tolist() == [1, 0, 0, 0, 0, 0, 1, 1, 1]

    # Verify vectorized accept selects branch B on req 0 and chain on req 1
    tgt = torch.zeros(12, dtype=torch.long)
    tgt[0], tgt[6], tgt[7], tgt[8] = 20, 21, 22, 999
    tgt[9], tgt[10], tgt[11] = 30, 31, 888
    pos_d, n_d, bon_d = greedy_accept_tree_device(
        plan.draft_tokens, plan.parent, tgt, plan.query_start_loc, ancestors=plan.ancestors, depth=plan.depth
    )
    pos_r, n_r, bon_r = greedy_accept_tree(plan.draft_tokens, plan.parent, tgt, plan.query_start_loc)
    assert torch.equal(pos_d, pos_r) and torch.equal(n_d, n_r) and torch.equal(bon_d, bon_r)
    assert n_d.tolist() == [4, 3]
    assert pos_d[0, :4].tolist() == [0, 6, 7, 8]
    assert bon_d.tolist() == [999, 888]


def test_custom_max_depth_and_duplicate_cand_ids():
    # Custom max_depth=3 plan passed directly into greedy_accept_tree_device
    plan3 = plan_batch_trees(
        [100],
        [[(0.9, 10, 1, 0), (0.8, 11, 2, 1)]],
        m_budget=3,
        max_depth=3,
    )
    assert plan3.ancestors.shape == (3, 3)
    tgt3 = torch.tensor([10, 11, 777], dtype=torch.long)
    pos_d, n_d, bon_d = greedy_accept_tree_device(
        plan3.draft_tokens,
        plan3.parent,
        tgt3,
        plan3.query_start_loc,
        ancestors=plan3.ancestors,
        depth=plan3.depth,
    )
    pos_r, n_r, bon_r = greedy_accept_tree(
        plan3.draft_tokens,
        plan3.parent,
        tgt3,
        plan3.query_start_loc,
        max_depth=3,
    )
    assert pos_d.shape == (1, 3)
    assert torch.equal(pos_d, pos_r) and torch.equal(n_d, n_r) and torch.equal(bon_d, bon_r)
    assert n_d.tolist() == [3] and bon_d.tolist() == [777]

    # Duplicate candidate IDs within a request must be rejected before packing
    with pytest.raises(ValueError, match="duplicate cand_id"):
        plan_batch_trees(
            [100],
            [[(0.9, 10, 1, 0), (0.8, 11, 1, 0), (0.7, 12, 2, 1)]],
            m_budget=4,
        )


def test_planner_skips_over_depth_candidates_and_reallocates():
    # Request 0 has a 6-node chain (cand_id=6 is at depth 6 >= max_depth=6).
    # Request 1 has a depth-1 branch that should receive the remaining budget.
    cands_r0 = [(0.95 - 0.05 * i, 10 + i, i + 1, i) for i in range(6)]
    cands_r1 = [(0.50, 200, 1, 0)]
    plan = plan_batch_trees([100, 101], [cands_r0, cands_r1], m_budget=8, max_depth=6)
    assert plan.depth.max().item() < 6
    assert plan.query_start_loc.tolist() == [0, 6, 8]
    assert 200 in plan.draft_tokens[6:8].tolist()
