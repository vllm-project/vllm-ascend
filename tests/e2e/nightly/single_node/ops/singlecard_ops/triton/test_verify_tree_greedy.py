# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card Triton tests for DSV4.1 A5 ``greedy_tree_reject`` and ``TreeAcceptance``."""

from __future__ import annotations

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import empty_layout, i32
from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance
from vllm_ascend.worker.v2.spec_decode.tree.layout import finalize_tree_layout_torch
from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import (
    greedy_tree_reject,
    greedy_tree_reject_torch,
)


def _alloc_acceptance(rows, spec_len, device="npu"):
    return TreeAcceptance(
        path_node_ids=torch.empty((rows, spec_len), dtype=torch.int64, device=device),
        num_sampled=torch.empty((rows,), dtype=torch.int32, device=device),
        num_accepted=torch.empty((rows,), dtype=torch.int32, device=device),
        endpoint_node=torch.empty((rows,), dtype=torch.int64, device=device),
        active=torch.zeros((rows,), dtype=torch.bool, device=device),
    )


def _make_layout(tokens_rows, parents_rows, depths_rows, num_nodes_rows, device="npu"):
    rows, budget = len(tokens_rows), len(tokens_rows[0])
    layout = empty_layout(rows, budget, device=device)
    tokens = torch.tensor(tokens_rows, dtype=torch.int64, device=device)
    parents = torch.tensor(parents_rows, dtype=torch.int32, device=device)
    depths = torch.tensor(depths_rows, dtype=torch.int32, device=device)
    finalize_tree_layout_torch(layout, tokens, depths, parents, budget)
    layout.num_nodes.copy_(torch.tensor(num_nodes_rows, dtype=torch.int32, device=device))
    return layout


@pytest.mark.parametrize("fused", [False, True])
def test_tree_path_with_truncated_sibling_and_inactive_row(fused):
    """Preserve exact sampled, path, count, endpoint and rejected semantics."""
    # Root children are 2 then 1 (newest-first). In row 1, node 2 is truncated.
    tree = _make_layout(
        [[10, 20, 30]] * 3,
        [[0, 0, 1]] * 3,
        [[1, 1, 2]] * 3,
        [3, 1, 0],
    )
    target_ids = i32([10, 30, 0, 40, 20, 99])
    cu_logits = i32([0, 4, 6, 6])
    query_cu = i32([0, 4, 6, 7])
    is_chunked = torch.tensor([False, False, True], dtype=torch.bool, device="npu")
    sampled = torch.empty((3, 3), dtype=torch.int64, device="npu")
    acceptance = _alloc_acceptance(3, 2)

    if fused:
        num_rejected = torch.full((3,), -7, dtype=torch.int32, device="npu")
        counts = (query_cu, tree.num_nodes.contiguous(), is_chunked, num_rejected)
        verified_nodes = None
    else:
        acceptance.active.copy_(torch.tensor([True, True, False], dtype=torch.bool, device="npu"))
        verified_nodes = tree.verified_node_counts(query_cu, cu_logits)
        counts = None
        num_rejected = None

    greedy_tree_reject(tree, target_ids, cu_logits, verified_nodes, sampled, acceptance, counts=counts)

    assert sampled.cpu().tolist() == [[10, 30, 40], [20, -1, -1], [-1, -1, -1]]
    assert acceptance.path_node_ids.cpu().tolist() == [[1, 3], [-1, -1], [-1, -1]]
    assert acceptance.num_sampled.cpu().tolist() == [3, 1, 0]
    assert acceptance.num_accepted.cpu().tolist() == [2, 0, 0]
    assert acceptance.endpoint_node.cpu().tolist() == [3, 0, 0]
    assert acceptance.active.cpu().tolist() == [True, True, False]
    if fused:
        assert num_rejected.cpu().tolist() == [1, 1, 0]

    # Cross-check against the device-independent Torch reference on CPU.
    ref_tree = _make_layout(
        [[10, 20, 30]] * 3,
        [[0, 0, 1]] * 3,
        [[1, 1, 2]] * 3,
        [3, 1, 0],
        device="cpu",
    )
    ref_sampled = torch.empty((3, 3), dtype=torch.int64)
    ref_acc = _alloc_acceptance(3, 2, device="cpu")
    ref_acc.active.copy_(torch.tensor([True, True, False], dtype=torch.bool))
    greedy_tree_reject_torch(
        ref_tree,
        target_ids.cpu(),
        cu_logits.cpu(),
        ref_tree.verified_node_counts(query_cu.cpu(), cu_logits.cpu()),
        ref_sampled,
        ref_acc,
    )
    torch.testing.assert_close(sampled.cpu(), ref_sampled, atol=0, rtol=0)
    torch.testing.assert_close(acceptance.path_node_ids.cpu(), ref_acc.path_node_ids, atol=0, rtol=0)
    torch.testing.assert_close(acceptance.num_sampled.cpu(), ref_acc.num_sampled, atol=0, rtol=0)
    torch.testing.assert_close(acceptance.num_accepted.cpu(), ref_acc.num_accepted, atol=0, rtol=0)
    torch.testing.assert_close(acceptance.endpoint_node.cpu(), ref_acc.endpoint_node, atol=0, rtol=0)


def test_depth_limit_bonus_stops_at_spec_len():
    # Chain of 3 drafts, but spec_len=2 forces stopping after node 2 and emitting bonus.
    tree = _make_layout([[11, 22, 33]], [[0, 1, 2]], [[1, 2, 3]], [3])
    target_ids = i32([11, 22, 33, 44])
    cu_logits = i32([0, 4])
    query_cu = i32([0, 4])
    is_chunked = torch.tensor([False], dtype=torch.bool, device="npu")
    sampled = torch.empty((1, 3), dtype=torch.int64, device="npu")
    acceptance = _alloc_acceptance(1, 2)
    num_rejected = torch.empty((1,), dtype=torch.int32, device="npu")

    greedy_tree_reject(
        tree,
        target_ids,
        cu_logits,
        None,
        sampled,
        acceptance,
        counts=(query_cu, tree.num_nodes.contiguous(), is_chunked, num_rejected),
    )
    assert sampled.cpu().tolist() == [[11, 22, 33]]
    assert acceptance.path_node_ids.cpu().tolist() == [[1, 2]]
    assert acceptance.num_sampled.cpu().tolist() == [3]
    assert acceptance.num_accepted.cpu().tolist() == [2]
    assert acceptance.endpoint_node.cpu().tolist() == [2]
    assert num_rejected.cpu().tolist() == [1]


def test_duplicate_siblings_pick_greatest_eligible_child_id():
    # Nodes 1 and 2 are both children of root with token 77; newest-first visits 2 before 1.
    tree = _make_layout(
        [[77, 77, 111, 222], [77, 77, 111, 222]],
        [[0, 0, 1, 2], [0, 0, 1, 2]],
        [[1, 1, 2, 2], [1, 1, 2, 2]],
        [4, 1],
    )
    target_ids = i32([77, 0, 222, 0, 999, 77, 888])
    cu_logits = i32([0, 5, 7])
    query_cu = i32([0, 5, 7])
    is_chunked = torch.tensor([False, False], dtype=torch.bool, device="npu")
    sampled = torch.empty((2, 3), dtype=torch.int64, device="npu")
    acceptance = _alloc_acceptance(2, 2)
    num_rejected = torch.empty((2,), dtype=torch.int32, device="npu")

    greedy_tree_reject(
        tree,
        target_ids,
        cu_logits,
        None,
        sampled,
        acceptance,
        counts=(query_cu, tree.num_nodes.contiguous(), is_chunked, num_rejected),
    )
    # Row 0 picks child 2 -> grandchild 4 -> bonus 999.
    # Row 1 truncates node 2, so it falls back to child 1 -> mismatch 888.
    assert sampled.cpu().tolist() == [[77, 222, 999], [77, 888, -1]]
    assert acceptance.path_node_ids.cpu().tolist() == [[2, 4], [1, -1]]
    assert acceptance.num_sampled.cpu().tolist() == [3, 2]
    assert acceptance.num_accepted.cpu().tolist() == [2, 1]
    assert acceptance.endpoint_node.cpu().tolist() == [4, 1]
    assert num_rejected.cpu().tolist() == [2, 0]


def test_inactive_zero_logits_chunked_and_root_only():
    tree = _make_layout(
        [[10, 20]] * 4,
        [[0, 1]] * 4,
        [[1, 2]] * 4,
        [2, 2, 0, 2],
    )
    target_ids = i32([55, 66])
    cu_logits = i32([0, 0, 0, 1, 2])
    query_cu = i32([0, 1, 1, 2, 3])
    is_chunked = torch.tensor([False, False, False, True], dtype=torch.bool, device="npu")
    sampled = torch.empty((4, 3), dtype=torch.int64, device="npu")
    acceptance = _alloc_acceptance(4, 2)
    num_rejected = torch.full((4,), -1, dtype=torch.int32, device="npu")

    greedy_tree_reject(
        tree,
        target_ids,
        cu_logits,
        None,
        sampled,
        acceptance,
        counts=(query_cu, tree.num_nodes.contiguous(), is_chunked, num_rejected),
    )
    assert sampled.cpu().tolist() == [[-1, -1, -1], [-1, -1, -1], [55, -1, -1], [-1, -1, -1]]
    assert acceptance.path_node_ids.cpu().tolist() == [[-1, -1], [-1, -1], [-1, -1], [-1, -1]]
    assert acceptance.num_sampled.cpu().tolist() == [0, 0, 1, 0]
    assert acceptance.num_accepted.cpu().tolist() == [0, 0, 0, 0]
    assert acceptance.endpoint_node.cpu().tolist() == [0, 0, 0, 0]
    assert acceptance.active.cpu().tolist() == [False, False, True, False]
    assert num_rejected.cpu().tolist() == [0, 0, 0, 0]


def test_tree_acceptance_from_path_and_select_rows():
    # Non-monotonic node IDs: final valid position is 2 (node 1), not max value (node 5).
    paths = torch.tensor([[5, 1, -1], [-1, -1, -1], [3, -1, -1]], dtype=torch.int64, device="npu")
    num_sampled = torch.tensor([3, 1, 0], dtype=torch.int32, device="npu")
    acc = TreeAcceptance.from_path(paths, num_sampled)
    assert acc.active.cpu().tolist() == [True, True, False]
    assert acc.num_accepted.cpu().tolist() == [2, 0, 0]
    assert acc.endpoint_node.cpu().tolist() == [1, 0, 0]

    sub = acc.select_rows(torch.tensor([2, 0], dtype=torch.int64, device="npu"))
    assert sub.path_node_ids.cpu().tolist() == [[3, -1, -1], [5, 1, -1]]
    assert sub.endpoint_node.cpu().tolist() == [0, 1]
    assert sub.num_sampled.cpu().tolist() == [0, 3]
    assert sub.active.cpu().tolist() == [False, True]
