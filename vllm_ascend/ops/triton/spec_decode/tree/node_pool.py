# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-only ancestor addressing for a flat tree node pool."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _ancestors_kernel(
    Parents,
    Depths,
    Counts,
    Req,
    Qsl,
    Ancestors,
    Visible,
    NodeDepth,
    Hidden,
    Parent,
    PWIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    node = tl.program_id(0)
    req = tl.load(Req + node)
    root = tl.load(Qsl + req)
    end = tl.load(Qsl + req + 1)
    local = node - root
    count = tl.minimum(tl.load(Counts + req), end - root - 1)
    live = (local > 0) & (local <= count)
    slot = tl.minimum(tl.maximum(local - 1, 0), PWIDTH - 1)
    depth = tl.load(Depths + req * PWIDTH + slot)
    depth = tl.where(live, tl.minimum(tl.minimum(tl.maximum(depth, 1), MAX_DEPTH), local), 0)
    parent = tl.load(Parents + req * PWIDTH + slot)
    parent = tl.where(live, tl.minimum(tl.maximum(parent, 0), tl.maximum(local - 1, 0)), 0)
    tl.store(NodeDepth + node, depth)
    tl.store(Hidden + node, tl.where(live, node, root))
    tl.store(Parent + node, root + parent)
    cols = tl.arange(0, BLOCK)
    ancestors = tl.full((BLOCK,), root, tl.int32)
    cursor = tl.where(live, local, 0)
    for offset in range(MAX_DEPTH):
        column = tl.maximum(depth - offset, 0)
        ancestors = tl.where((cols == column) & (column > 0), root + cursor, ancestors)
        p = tl.load(Parents + req * PWIDTH + tl.minimum(tl.maximum(cursor - 1, 0), PWIDTH - 1))
        cursor = tl.where(column > 0, tl.minimum(tl.maximum(p, 0), tl.maximum(cursor - 1, 0)), 0)
    dst = node * (MAX_DEPTH + 1) + tl.where(cols <= MAX_DEPTH, cols, 0)
    tl.store(Ancestors + dst, ancestors, cols <= MAX_DEPTH)
    tl.store(Visible + dst, cols <= depth, cols <= MAX_DEPTH)


@triton.jit
def _ancestor_rows_kernel(
    Parents,
    Depths,
    Counts,
    Req,
    Qsl,
    Ancestors,
    Visible,
    NodeDepth,
    Hidden,
    Parent,
    PWIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    index = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = index < N
    node = tl.where(valid, index, 0)
    req = tl.load(Req + node).to(tl.int32)
    root = tl.load(Qsl + req).to(tl.int32)
    end = tl.load(Qsl + req + 1).to(tl.int32)
    local = node - root
    count = tl.minimum(tl.load(Counts + req), end - root - 1)
    live = (local > 0) & (local <= count)
    base = req * PWIDTH
    slot = tl.minimum(tl.maximum(local - 1, 0), PWIDTH - 1)
    depth = tl.load(Depths + base + slot)
    depth = tl.where(live, tl.minimum(tl.minimum(tl.maximum(depth, 1), MAX_DEPTH), local), 0).to(tl.int32)
    p = tl.load(Parents + base + slot)
    parent = tl.where(live, tl.minimum(tl.maximum(p, 0), tl.maximum(local - 1, 0)), 0).to(tl.int32)
    tl.store(NodeDepth + node, depth, valid)
    tl.store(Hidden + node, tl.where(live, node, root), valid)
    tl.store(Parent + node, root + parent, valid)

    # Seed the diagonal and reuse the already loaded parent for the
    # next column. Only intermediate hops need further parent gathers.
    cols = tl.arange(0, BLOCK)
    diagonal = (cols[None, :] == depth[:, None]) & (depth[:, None] > 0)
    ancestors = tl.where(diagonal, node[:, None], root[:, None])
    cursor = parent
    for offset in range(1, MAX_DEPTH):
        column = depth - offset
        match = (cols[None, :] == column[:, None]) & (column[:, None] > 0)
        ancestors = tl.where(match, (root + cursor)[:, None], ancestors)
        if offset + 1 < MAX_DEPTH:
            slot = tl.minimum(tl.maximum(cursor - 1, 0), PWIDTH - 1)
            p = tl.load(Parents + base + slot)
            cursor = tl.minimum(tl.maximum(p, 0), tl.maximum(cursor - 1, 0)).to(tl.int32)

    dst = node[:, None] * (MAX_DEPTH + 1) + tl.where(cols <= MAX_DEPTH, cols, 0)[None, :]
    mask = valid[:, None] & (cols[None, :] <= MAX_DEPTH)
    tl.store(Ancestors + dst, ancestors, mask)
    tl.store(Visible + dst, cols[None, :] <= depth[:, None], mask)


def build_ancestors(parents, depths, counts, req_ids, qsl, max_depth):
    """Return device ancestor IDs and validity; host supplies only capacities.

    Each row contains the root followed by its ancestors through the node.
    Padding uses a safe root address and a false visibility bit.
    """
    n = req_ids.numel()
    ancestors = torch.empty((n, max_depth + 1), dtype=torch.long, device=parents.device)
    visible = torch.empty_like(ancestors, dtype=torch.bool)
    node_depth = torch.empty((n,), dtype=torch.long, device=parents.device)
    hidden = torch.empty_like(node_depth)
    parent = torch.empty_like(node_depth)
    args = (
        parents,
        depths,
        counts,
        req_ids,
        qsl,
        ancestors,
        visible,
        node_depth,
        hidden,
        parent,
        parents.shape[1],
        max_depth,
        n,
        triton.next_power_of_2(max_depth + 1),
    )
    if n:
        if parents.shape[1] and max_depth <= 8:
            rows = 8
            _ancestor_rows_kernel[(triton.cdiv(n, rows),)](*args, ROWS=rows)
        else:
            _ancestors_kernel[(n,)](*args)
    return ancestors, visible, node_depth, hidden, parent
