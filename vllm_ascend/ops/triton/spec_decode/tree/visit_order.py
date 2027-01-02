# SPDX-License-Identifier: Apache-2.0
"""Device-side preorder schedules for RecoverSSM verify.

Dual-state DFS uses cumulative offsets to restrict each tree to its live
prefix. It visits the most demanding child last and places each fork by the
largest demand among the other children. Its order and placement tables
must be passed to the dual-state verify specialization together.

"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

DUAL_MAX_SLOTS = 33
# N(r) >= 2**(r+1)-1. At most four live parents, one of them on chip.
DUAL_SNAPSHOT_BRANCHES = 3


@triton.jit
def _dual_visit_order_kernel(
    parent_ptr,
    query_start_ptr,
    order_ptr,
    branch_ptr,
    stride_parent,
    stride_order,
    stride_branch,
    S: tl.constexpr,
    BS: tl.constexpr,
):
    """One program per row. Parent indices precede children, even for non-DFS trees."""
    row = tl.program_id(0)
    offs = tl.arange(0, BS)
    n = tl.load(query_start_ptr + row + 1) - tl.load(query_start_ptr + row)
    n = tl.maximum(0, tl.minimum(n, S)).to(tl.int32)
    live = offs < n
    parent = tl.load(parent_ptr + row * stride_parent + offs, mask=live, other=-1).to(tl.int32)
    need = tl.zeros([BS], tl.int32)
    size = tl.zeros([BS], tl.int32)
    last = tl.full([BS], 0, tl.int32)
    branch = tl.full([BS], -1, tl.int32)
    # A non-last child shares the budget with its parent. The last child
    # consumes the parent before using its own slots, so it can be the largest.
    for step in range(0, n):
        i = n - 1 - step
        children = live & (parent == i)
        largest = tl.max(tl.where(children, need, -1), axis=0)
        tail = tl.min(tl.where(children & (need == largest), offs, BS), axis=0)
        side = tl.max(tl.where(children & (offs != tail), need, -1), axis=0)
        count = 1 + tl.sum(tl.where(children, size, 0), axis=0)
        size = tl.where(offs == i, count, size)
        need = tl.where(offs == i, tl.maximum(largest, side + 1), need)
        last = tl.where(offs == tail, 1, last)
        # Only the side subtrees are alive while we hold this parent.
        code = tl.where(side < 0, -1, tl.where(side == 0, -2, side - 1))
        branch = tl.where(offs == i, code, branch)
    tl.store(branch_ptr + row * stride_branch + offs, branch, mask=offs < S)

    # Each child's DFS interval starts after its parent and all preceding
    # sibling intervals. Propagate offsets in original parent-before-child
    # order. No host sync, recursive stack or data-dependent vector gather.
    positions = tl.zeros([BS], tl.int32)
    order = tl.full([BS], -1, tl.int32)
    order = tl.where(live & (offs == 0), 0, order)
    for i in range(1, n):
        p = tl.load(parent_ptr + row * stride_parent + i).to(tl.int32)
        is_last = tl.sum(tl.where(offs == i, last, 0), axis=0)
        before = (parent == p) & (last == 0) & ((offs < i) | (is_last == 1))
        pos = 1 + tl.sum(tl.where(offs == p, positions, tl.where(before, size, 0)), axis=0)
        positions = tl.where(offs == i, pos, positions)
        order = tl.where(offs == pos, i, order)
    tl.store(order_ptr + row * stride_order + offs, order, mask=offs < S)


def build_dual_tree_visit_order(
    parent_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    visit_order: torch.Tensor,
    branch_index: torch.Tensor,
) -> None:
    """Fill graph-stable order[step] and branch_index[original_slot] in place."""
    rows, slots = parent_slots.shape
    if not 1 <= slots <= DUAL_MAX_SLOTS or query_start_loc.shape != (rows + 1,):
        raise ValueError("dual-state scheduling requires 1..33 slots and [rows+1] offsets")
    for table in (parent_slots, visit_order, branch_index):
        if table.shape != (rows, slots) or table.dtype != torch.int32 or table.stride(1) != 1:
            raise ValueError("dual-state tree tables must be int32 [rows, slots] with unit column stride")
        if table.device != parent_slots.device:
            raise ValueError("dual-state tree tables must share a device")
    if query_start_loc.dtype not in (torch.int32, torch.int64):
        raise ValueError("query_start_loc must contain integer offsets")
    if query_start_loc.device != parent_slots.device or not query_start_loc.is_contiguous():
        raise ValueError("query_start_loc must be contiguous on the tree device")
    if rows:
        _dual_visit_order_kernel[(rows,)](
            parent_slots,
            query_start_loc,
            visit_order,
            branch_index,
            parent_slots.stride(0),
            visit_order.stride(0),
            branch_index.stride(0),
            S=slots,
            BS=triton.next_power_of_2(slots),
            num_warps=1,
        )
