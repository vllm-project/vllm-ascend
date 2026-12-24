# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import build_tree_visit_order


def _host_preorder(parents):
    """Chain-first preorder DFS reference: subtree of slot 0 first, then any
    slots unreachable from the root appended in slot order (the kernel's tail
    fallback, which the verify kernel's live mask ignores)."""
    slots = len(parents)
    children: dict = {}
    for slot in range(1, slots):
        parent = parents[slot]
        if 0 <= parent < slots:
            children.setdefault(parent, []).append(slot)
    order, stack = [0], list(reversed(children.get(0, [])))
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(reversed(children.get(node, [])))
    if len(order) < slots:
        seen = set(order)
        order.extend(slot for slot in range(slots) if slot not in seen)
    return order


def _host_branch_table(parents, cap):
    """Compact branch table: slot -> rank among >=2-children slots, else -1."""
    slots = len(parents)
    counts = {}
    for c in range(1, slots):
        p = parents[c]
        if p >= 0:
            counts[p] = counts.get(p, 0) + 1
    out, rank = [-1] * slots, 0
    for s in range(slots):
        if counts.get(s, 0) >= 2:
            if rank < cap:
                out[s] = rank
            rank += 1
    return out


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_preorder_includes_unreachable_slots_and_padding():
    device = torch.device("npu")
    # Fixed shapes: branching, a mid-row second root (breakpoint forest) and
    # an all-dead padded row that must fold back to the identity order.
    fixed = [
        [-1, 0, 0, 1, 0, 2],
        [-1, 0, -1, 2, 2, 1],
        [-1] * 6,
    ]
    table = torch.tensor(fixed, dtype=torch.int32, device=device)
    orders = build_tree_visit_order(table)
    assert orders.cpu().tolist() == [_host_preorder(row) for row in fixed]
    assert orders[2].cpu().tolist() == list(range(6))

    # Random forests: parents strictly below the slot id (the numbering
    # invariant), with dead slots and second roots sprinkled in.
    torch.manual_seed(20261129)
    for _ in range(8):
        slots = int(torch.randint(2, 33, (1,)).item())
        parents = [-1] + [int(torch.randint(-1, slot, (1,)).item()) for slot in range(1, slots)]
        got = build_tree_visit_order(torch.tensor([parents], dtype=torch.int32, device=device))
        assert got[0].cpu().tolist() == _host_preorder(parents), parents


@pytest.mark.parametrize("capacity", [2, 8])
def test_branch_ranks_follow_slot_order_up_to_capacity(capacity):
    rows = [
        [-1, 0, 0, 0, 1, 1, 2, 2],
        [-1, 0, 0, 1, 1, 3, 3, 4],
        [-1, 0, 1, 2, 3, 4, 5, 6],
        [-1] * 8,
    ]
    parents = torch.tensor(rows, dtype=torch.int32, device="npu")
    ranks = torch.empty_like(parents)
    order = build_tree_visit_order(parents, branch_idx=ranks, branches_cap=capacity)
    assert order.cpu().tolist() == [_host_preorder(row) for row in rows]
    assert ranks.cpu().tolist() == [_host_branch_table(row, capacity) for row in rows]
