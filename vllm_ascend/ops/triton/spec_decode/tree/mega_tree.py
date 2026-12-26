# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded parent-conditioned transitions and global best-first tree selection."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.tree.fused_layout import _stable_top


@triton.jit
def _add_edge(prefix, edge):
    score = prefix + edge
    low = -3.4028234663852886e38
    return tl.where(score == score, tl.maximum(score, low), low)


@triton.jit
def _pack_level(
    Scores,
    Tokens,
    Prefix,
    Ids,
    Paths,
    Values,
    Slots,
    Counts,
    sr,
    sp,
    sk,
    tr,
    tp,
    tk,
    stride,
    ROOT: tl.constexpr,
    PARENTS: tl.constexpr,
    KEEP: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    PAD_K: tl.constexpr,
):
    # One rectangular level per request. The largest tile is 64 * 16,
    # independent of vocabulary size and the number of draft depths.
    r = tl.program_id(0)
    flat = tl.arange(0, C * PAD_K)
    row = flat // PAD_K
    rank = flat % PAD_K
    valid = (row < PARENTS) & (rank < K)
    edge = tl.load(Scores + r * sr + tl.where(valid, row * sp + rank * sk, 0), valid, other=-float("inf"))
    if ROOT:
        prefix = tl.full((C * PAD_K,), 0.0, tl.float32)
    else:
        prefix = tl.load(Prefix + r * stride + row)
    live = valid & (prefix > -float("inf")) & (edge > -float("inf"))
    scores = tl.where(live, _add_edge(prefix, edge.to(tl.float32)), -float("inf"))

    # Parents are already ordered by selection within their depth. Stable
    # row-major ties therefore reproduce (parent node ID, child rank).
    picks, slots = _stable_top(scores, valid, C * PAD_K, KEEP, C, True)
    x = tl.arange(0, C)
    pick = tl.where(x < KEEP, picks, 0)
    path = tl.gather(scores, pick, 0)
    selected = (x < KEEP) & (path > -float("inf"))
    src = (pick // PAD_K) * tp + (pick % PAD_K) * tk
    token = tl.load(Tokens + r * tr + tl.where(selected, src, 0), selected, other=0)
    offset = r * stride + x
    # Padding is embedded at the next step, so it needs a safe vocabulary ID.
    tl.store(Ids + offset, token)
    tl.store(Paths + offset, tl.where(selected, path, -float("inf")))

    # Adding a common prefix preserves sibling order, even on rounded ties.
    # Each retained parent row is thus a prefix of its original ranked edges.
    kept = live & (slots >= 0)
    count = tl.sum(tl.reshape(kept.to(tl.int32), (C, PAD_K)), axis=1)
    dst = r * stride * K + row * K + tl.where(rank < K, rank, 0)
    tl.store(Values + dst, tl.where(kept, edge, -float("inf")), rank < K)
    tl.store(Slots + dst, tl.where(kept, slots, -1), rank < K)
    tl.store(Counts + offset, count)


def pack_best_first_level(table, depth, scores, tokens):
    """Consume a scorer result before its stream-local TopK buffers are reused."""
    requests, parents, k = scores.shape
    _pack_level[(requests,)](
        scores,
        tokens,
        table.paths[:, max(0, depth - 1)],
        table.ids[:, depth],
        table.paths[:, depth],
        table.values[:, depth],
        table.slots[:, depth],
        table.child_counts[:, depth],
        *scores.stride(),
        *tokens.stride(),
        table.ids.stride(0),
        ROOT=depth == 0,
        PARENTS=parents,
        KEEP=table.capacities[depth],
        C=table.ids.shape[-1],
        K=k,
        PAD_K=triton.next_power_of_2(k),
        enable_auto_bind_sub_block=False,
    )


@triton.jit
def _pending(values, slot_ids, counts, cursor, prefix, ROWS: tl.constexpr, C: tl.constexpr, K: tl.constexpr):
    row = cursor // K
    valid = row < ROWS
    if counts is not None:
        valid = valid & (cursor % K < tl.load(counts + tl.minimum(row, ROWS - 1)))
    safe = tl.where(valid, cursor, 0)
    edge = tl.load(values + safe).to(tl.float32)
    slot = tl.load(slot_ids + safe)
    valid = valid & (slot >= 0) & (slot < C)
    if counts is not None:
        valid = valid & (edge > -float("inf"))
    # Saturate FP32 overflow on real edges only. An empty row must stay
    # exhausted even though _add_edge maps -inf to the finite FP32 floor.
    return tl.where(valid, _add_edge(prefix, edge), -float("inf"))


@triton.jit(do_not_specialize=["budget", "token_stride", "parent_stride", "depth_stride"])
def _build_tree_best_first_kernel(
    ids,
    values,
    slot_ids,
    child_counts,
    out_tokens,
    out_parents,
    out_depths,
    out_num_nodes_ptr,
    budget,
    token_stride,
    parent_stride,
    depth_stride,
    D: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    LANES: tl.constexpr,
    ID_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * D * C
    values += req * D * C * K
    slot_ids += req * D * C * K
    if child_counts is not None:
        child_counts += req * D * C
    lane = tl.arange(0, LANES)
    root = _pending(values, slot_ids, child_counts, 0, 0.0, D * C, C, K)
    pending = tl.where(lane == 0, root, -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    descriptor = tl.full((LANES,), -1, tl.int32)
    for node in tl.range(1, budget + 1):
        best = tl.max(pending, 0)
        parent = tl.min(tl.where(pending == best, lane, LANES), 0)
        live = (best > -float("inf")) & (parent < LANES)
        own = (lane == parent) & live
        cursor = tl.sum(tl.where(own, cursors, 0), 0)
        prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
        slot = tl.where(live, tl.load(slot_ids + cursor).to(tl.int32), 0)
        depth = cursor // (C * K)
        child = ((depth + 1) * C + slot) * K
        sibling_score = _pending(values, slot_ids, child_counts, cursor + 1, prefix, D * C, C, K)
        child_score = _pending(values, slot_ids, child_counts, child, best, D * C, C, K)
        sibling_score = tl.where(cursor % K < K - 1, sibling_score, -float("inf"))
        child_score = tl.where(live, child_score, -float("inf"))
        pending = tl.where(lane == node, child_score, tl.where(own, sibling_score, pending))
        cursors = tl.where(lane == node, child, tl.where(own, cursor + 1, cursors))
        prefixes = tl.where(lane == node, best, prefixes)
        record = depth * C + slot + ID_BLOCK * parent
        descriptor = tl.where((lane == node - 1) & live, record, descriptor)

    # Gather only winning IDs so even deep tables stay in global memory.
    valid = descriptor >= 0
    token_index = tl.where(valid, descriptor % ID_BLOCK, 0)
    token = tl.load(ids + token_index, valid, other=-1).to(tl.int64)
    write = lane < budget
    tl.store(out_tokens + req * token_stride + lane, token, write)
    tl.store(out_parents + req * parent_stride + lane, tl.where(valid, descriptor // ID_BLOCK, -1), write)
    tl.store(out_depths + req * depth_stride + lane, tl.where(valid, token_index // C + 1, 0), write)
    tl.store(out_num_nodes_ptr + req, tl.sum(valid.to(tl.int32), 0))


def build_tree_from_sorted_child_scores(
    candidate_token_ids, sorted_child_log_probs, sorted_child_candidate_slots, layout, child_counts=None
):
    """Write tokens, parents, depths and counts from [R,D,C] IDs and [R,D,C,K] edges.

    Counted rows mask padding and -inf. Dense rows retain the original
    saturation semantics for all K ranks, including exceptional scores.
    A selected slot identifies both its token and the next depth's parent row.
    TreeBuilder finalizes links and visibility for A5 layouts (B <= 63).
    """
    requests, depth, candidates = candidate_token_ids.shape
    k = sorted_child_log_probs.shape[-1]
    budget = layout.tokens.shape[1]
    if not (1 <= budget <= 128 and depth > 0 and candidates > 0 and k > 0):
        raise ValueError("unsupported best-first tree dimensions")
    if (
        sorted_child_log_probs.shape != (requests, depth, candidates, k)
        or sorted_child_candidate_slots.shape != sorted_child_log_probs.shape
        or (child_counts is not None and child_counts.shape != candidate_token_ids.shape)
        or layout.tokens.shape[0] != requests
    ):
        raise ValueError("inconsistent best-first transition shapes")
    inputs = (candidate_token_ids, sorted_child_log_probs, sorted_child_candidate_slots, child_counts)
    if any(t is not None and not t.is_contiguous() for t in inputs):
        raise ValueError("best-first transition tables must be contiguous")
    if not requests:
        return layout
    _build_tree_best_first_kernel[(requests,)](
        candidate_token_ids,
        sorted_child_log_probs,
        sorted_child_candidate_slots,
        child_counts,
        layout.tokens,
        layout.parents,
        layout.depths,
        layout.num_nodes,
        budget,
        layout.tokens.stride(0),
        layout.parents.stride(0),
        layout.depths.stride(0),
        depth,
        candidates,
        k,
        max(32, triton.next_power_of_2(budget)),
        triton.next_power_of_2(depth * candidates),
        enable_auto_bind_sub_block=False,
    )
    return layout
