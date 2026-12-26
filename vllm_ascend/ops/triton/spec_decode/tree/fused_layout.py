# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative tree ops. All outputs are caller-owned views."""

import torch

try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl


@triton.jit
def _stable_top(scores, valid, N: tl.constexpr, K: tl.constexpr, P: tl.constexpr, RETURN_RANKS: tl.constexpr = False):
    idx = tl.arange(0, N)
    lane = tl.arange(0, P)
    bits = scores.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    key = tl.where(bits < 0, -mag, mag)
    key = tl.where(mag > 0x7F800000, 0x7FFFFFFF, key)
    keys = tl.where(valid, key, -2147483647)
    picks = tl.full((P,), -1, tl.int32)
    if RETURN_RANKS:
        ranks = tl.full((N,), -1, tl.int32)
    for i in tl.range(0, K):
        high = tl.max(keys, axis=0)
        winner = tl.min(tl.where(keys == high, idx, N), axis=0)
        picks = tl.where(lane == i, winner, picks)
        if RETURN_RANKS:
            ranks = tl.where(idx == winner, i, ranks)
        keys = tl.where(idx == winner, -2147483647, keys)
    if RETURN_RANKS:
        return picks, ranks
    else:
        return picks


@triton.jit
def _layout(
    Priority,
    Tokens,
    Depths,
    Parents,
    OT,
    OD,
    OP,
    FC,
    NS,
    Vis,
    sp,
    st,
    sd,
    sa,
    sot,
    sod,
    sop,
    sf,
    ss,
    sv,
    sr,
    C: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
):
    r = tl.program_id(0)
    idx = tl.arange(0, N)
    ok = idx < C
    scores = tl.load(Priority + r * sp + tl.where(ok, idx, 0), ok, other=0).to(tl.float32)
    picks = _stable_top(scores, ok, N, K, P)
    x = tl.arange(0, P)
    active = x < K
    smaller = (picks[None, :] < picks[:, None]) & active[None, :]
    rank = tl.sum(smaller.to(tl.int32), axis=1)
    match = (x[:, None] == rank[None, :]) & active[None, :]
    old = tl.max(tl.where(match, picks[None, :] + 1, 0), axis=1)
    src = tl.where(active, old - 1, 0)
    token = tl.load(Tokens + r * st + src, active, other=-1)
    depth = tl.load(Depths + r * sd + src, active, other=0)
    par = tl.load(Parents + r * sa + tl.where(active, old, 0), active, other=0).to(tl.int32)
    node = x + 1
    found = (par[:, None] == old[None, :]) & active[None, :]
    parent = tl.max(tl.where(found, node[None, :], 0), axis=1)
    parent = tl.where(active, parent, -1)
    write = x < B
    dst = tl.where(write, x, 0)
    tl.store(OT + r * sot + dst, token, write)
    tl.store(OD + r * sod + dst, depth, write)
    tl.store(OP + r * sop + dst, parent, write)
    _write_links(parent, active, FC + r * sf, NS + r * ss, Vis + r * sv, sr, B, P)


@triton.jit
def _write_links(parent, active, FC, NS, Vis, sr, B: tl.constexpr, P: tl.constexpr):
    x = tl.arange(0, P)
    node = x + 1
    write = x < B
    children = x[:, None] == parent[None, :]
    first = tl.max(tl.where(children, node[None, :], -1), axis=1)
    previous = (parent[:, None] == parent[None, :]) & (x[None, :] < x[:, None])
    sibling = tl.max(tl.where(previous & active[:, None], node[None, :], -1), axis=1)
    tl.store(FC + tl.where(x <= B, x, 0), first, x <= B)
    tl.store(NS + tl.where(write, node, 0), sibling, write)
    tl.store(NS, -1)

    visible = (x[:, None] == x[None, :]) & active[:, None]
    up = tl.where((parent > 0) & (parent < node), parent, 0)
    cursor = up
    while tl.max(cursor, axis=0) > 0:
        hit = cursor[:, None] == node[None, :]
        visible = visible | hit
        cursor = tl.max(tl.where(hit, up[None, :], 0), axis=1)
    mask = write[:, None] & write[None, :]
    off = x[:, None] * sr + x[None, :]
    tl.store(Vis + tl.where(mask, off, 0), visible.to(tl.int8), mask)


@triton.jit
def _selected_layout(Parents, Counts, FC, NS, Vis, sp, sf, ss, sv, sr, B: tl.constexpr, P: tl.constexpr):
    r = tl.program_id(0)
    x = tl.arange(0, P)
    active = (x < B) & (x < tl.load(Counts + r))
    parent = tl.load(Parents + r * sp + tl.where(active, x, 0), active, other=-1).to(tl.int32)
    _write_links(parent, active, FC + r * sf, NS + r * ss, Vis + r * sv, sr, B, P)


def finalize_selected_tree_layout_triton(out) -> None:
    """Link an already topological selection, including per-request short rows."""
    requests, budget = out.parents.shape
    if requests:
        vis = out.visibility.view(torch.int8) if out.visibility.dtype == torch.bool else out.visibility
        _selected_layout[(requests,)](
            out.parents,
            out.num_nodes,
            out.first_child,
            out.next_sibling,
            vis,
            out.parents.stride(0),
            out.first_child.stride(0),
            out.next_sibling.stride(0),
            vis.stride(0),
            vis.stride(1),
            B=budget,
            P=triton.next_power_of_2(budget + 1),
        )


def prune_and_finalize_tree_layout_triton(
    priority,
    tokens,
    depths,
    parents,
    out_tokens,
    out_depths,
    out_parents,
    first_child,
    next_sibling,
    visibility,
    num_nodes: int,
) -> None:
    requests, candidates = priority.shape
    budget = out_tokens.shape[1]
    if not (0 <= num_nodes <= min(budget, candidates) and 1 <= budget <= 63 and candidates <= 256):
        raise ValueError("unsupported tree layout dimensions")
    if not requests:
        return
    vis = visibility.view(torch.int8) if visibility.dtype == torch.bool else visibility
    buffers = (priority, tokens, depths, parents, out_tokens, out_depths, out_parents, first_child, next_sibling, vis)
    _layout[(requests,)](
        *buffers,
        *(t.stride(0) for t in buffers),
        vis.stride(1),
        C=candidates,
        N=triton.next_power_of_2(max(1, candidates)),
        K=num_nodes,
        B=budget,
        P=triton.next_power_of_2(budget + 1),
    )


@triton.jit(do_not_specialize=["live", "count", "depth"])
def _expand(
    TS,
    IDs,
    Path,
    Frontier,
    Tokens,
    Depths,
    Parents,
    Scratch,
    live,
    count,
    depth,
    tsr,
    tsj,
    tsk,
    ir,
    ij,
    ik,
    ps,
    fr,
    fj,
    st,
    sd,
    sa,
    ss,
    W: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
):
    r = tl.program_id(0)
    flat = tl.arange(0, N)
    valid = flat < W * W
    j = flat // W
    k = flat - j * W
    use = valid & (j < live)
    pid = tl.load(Frontier + r * fr + tl.where(use, j * fj, 0), use, other=0).to(tl.int32)
    base = tl.load(Path + r * ps + tl.where(use, pid, 0), use, other=0).to(tl.float32)
    edge = tl.load(TS + r * tsr + tl.where(use, j * tsj + k * tsk, 0), use, other=0).to(tl.float32)
    scores = tl.where(use, base + edge, -float("inf"))
    best = _stable_top(scores, valid, N, W, P)
    x = tl.arange(0, P)
    keep = x < W
    row = best // W
    col = best - row * W
    parent = tl.load(Frontier + r * fr + tl.where(keep, row * fj, 0), keep, other=0).to(tl.int32)
    tok = tl.load(IDs + r * ir + tl.where(keep, row * ij + col * ik, 0), keep, other=0)
    live_pick = keep & (row < live)
    path = tl.load(Path + r * ps + tl.where(live_pick, parent, 0), live_pick, other=0).to(tl.float32)
    inc = tl.load(TS + r * tsr + tl.where(live_pick, row * tsj + col * tsk, 0), live_pick, other=0).to(tl.float32)
    value = tl.where(live_pick, path + inc, -float("inf"))
    slot = tl.where(keep, count + x, 0)
    node = tl.where(keep, count + 1 + x, 0)
    tl.store(Scratch + r * ss + tl.where(keep, x, 0), best, keep)
    tl.store(Tokens + r * st + slot, tok, keep)
    tl.store(Depths + r * sd + slot, depth, keep)
    tl.store(Parents + r * sa + node, parent, keep)
    tl.store(Path + r * ps + node, value, keep)


def expand_tree_level_fast(
    top_scores,
    cand_ids,
    path_scores,
    frontier,
    tokens,
    depths,
    parents,
    selection_scratch,
    live: int,
    num_nodes: int,
    child_depth: int,
) -> None:
    requests, width, cols = top_scores.shape
    if not (
        1 <= width == cols <= 32
        and cand_ids.shape == top_scores.shape
        and frontier.shape[1] >= width
        and 0 <= live <= width
    ):
        raise ValueError("expected square candidate layers and full frontier")
    if requests:
        _expand[(requests,)](
            top_scores,
            cand_ids,
            path_scores,
            frontier,
            tokens,
            depths,
            parents,
            selection_scratch,
            live,
            num_nodes,
            child_depth,
            *top_scores.stride(),
            *cand_ids.stride(),
            path_scores.stride(0),
            *frontier.stride(),
            tokens.stride(0),
            depths.stride(0),
            parents.stride(0),
            selection_scratch.stride(0),
            W=width,
            N=triton.next_power_of_2(width * width),
            P=triton.next_power_of_2(width),
        )
