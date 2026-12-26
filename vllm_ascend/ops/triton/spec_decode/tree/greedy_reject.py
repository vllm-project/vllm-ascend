# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.triton_utils import tl, triton


@triton.jit
def _parents_from_links(first_ptr, sibling_ptr, budget, BLOCK_TREE: tl.constexpr, STEPS: tl.constexpr):
    # Older callers supply only newest-first lists. Invert each sibling
    # link, then jump to the head of every list in parallel. Include heads
    # beyond the verified prefix so truncated rows retain older siblings.
    node = tl.arange(0, BLOCK_TREE)
    first = tl.load(first_ptr + node, node <= budget, other=-1)
    sibling = tl.load(sibling_ptr + node, node <= budget, other=-1)
    newer = tl.max(tl.where(node[:, None] == sibling[None, :], node[None, :], 0), 1)
    head = tl.maximum(node, newer)
    for _ in tl.static_range(STEPS):
        head = tl.gather(head, head, 0)
    return tl.max(tl.where(head[:, None] == first[None, :], node[None, :], -1), 1)


@triton.jit(do_not_specialize=["num_reqs", "budget", "spec_len"])
def greedy_tree_reject_kernel(
    tokens_ptr,
    parents_ptr,
    first_child_ptr,
    next_sibling_ptr,
    target_ids_ptr,
    logits_cu_ptr,
    verified_nodes_ptr,
    sampled_ptr,
    path_ptr,
    num_sampled_ptr,
    num_accepted_ptr,
    endpoint_ptr,
    active_ptr,
    query_cu_ptr,
    nodes_ptr,
    chunked_ptr,
    rejected_ptr,
    num_reqs,
    budget,
    spec_len,
    stride_tokens_r,
    stride_parents_r,
    stride_fc_r,
    stride_ns_r,
    stride_sampled_r,
    stride_path_r,
    BLOCK_OUT: tl.constexpr,
    BLOCK_TREE: tl.constexpr,
    STEPS: tl.constexpr,
    FUSE_COUNTS: tl.constexpr,
):
    # One request per program. Read its topology and tokens once.
    req = tl.program_id(0)
    if req >= num_reqs:
        return
    columns = tl.arange(0, BLOCK_OUT)
    sample_col = tl.where(columns <= spec_len, columns, 0)
    path_col = tl.where(columns < spec_len, columns, 0)
    tl.store(sampled_ptr + req * stride_sampled_r + sample_col, -1, columns <= spec_len)
    tl.store(path_ptr + req * stride_path_r + path_col, -1, columns < spec_len)
    start = tl.load(logits_cu_ptr + req).to(tl.int64)
    if FUSE_COUNTS:
        # Same root exclusion and truncation as TreeLayout.verified_node_counts.
        logits = tl.load(logits_cu_ptr + req + 1).to(tl.int64) - start
        queries = tl.load(query_cu_ptr + req + 1) - tl.load(query_cu_ptr + req)
        nodes = tl.load(nodes_ptr + req).to(tl.int32)
        limit = tl.minimum(queries.to(tl.int32), logits.to(tl.int32)) - 1
        verified = tl.maximum(0, tl.minimum(budget, tl.minimum(nodes, limit)))
        active = (tl.load(chunked_ptr + req) == 0) & (logits > 0) & (queries > 0)
        tl.store(active_ptr + req, active)
        alive = active
    else:
        verified = tl.load(verified_nodes_ptr + req)
        alive = tl.load(active_ptr + req) != 0
    node = tl.arange(0, BLOCK_TREE)
    eligible = (node > 0) & (node <= budget) & (node <= verified) & alive
    column = tl.where(eligible, node - 1, 0)
    tokens = tl.load(tokens_ptr + req * stride_tokens_r + column, eligible, other=-1)
    if parents_ptr is not None:
        parents = tl.load(parents_ptr + req * stride_parents_r + column, eligible, other=-1)
    else:
        parents = _parents_from_links(
            first_child_ptr + req * stride_fc_r, next_sibling_ptr + req * stride_ns_r, budget, BLOCK_TREE, STEPS
        )
    current = tl.full((), 0, tl.int64)
    accepted = tl.full((), 0, tl.int32)
    sampled = tl.full((), 0, tl.int32)
    while alive & (accepted < spec_len):
        target = tl.load(target_ids_ptr + start + current)
        tl.store(sampled_ptr + req * stride_sampled_r + accepted, target)
        sampled += 1
        # Newest-first traversal picks the largest eligible matching node.
        match = eligible & (parents == current) & (tokens == target)
        found = tl.max(tl.where(match, node, -1), 0).to(tl.int64)
        alive = found > 0
        if alive:
            tl.store(path_ptr + req * stride_path_r + accepted, found)
            current = found
            accepted += 1
    if alive:
        target = tl.load(target_ids_ptr + start + current)
        tl.store(sampled_ptr + req * stride_sampled_r + spec_len, target)
        sampled += 1
    tl.store(num_sampled_ptr + req, sampled)
    tl.store(num_accepted_ptr + req, accepted)
    tl.store(endpoint_ptr + req, current)
    if FUSE_COUNTS:
        tl.store(rejected_ptr + req, tl.where(active, logits - sampled, 0))


def greedy_tree_reject_triton(
    tokens,
    first_child,
    next_sibling,
    target_token_ids,
    cu_num_logits,
    verified_nodes,
    sampled_token_ids,
    path_out,
    num_sampled,
    num_accepted,
    endpoint_node,
    active,
    *,
    counts=None,
    parents=None,
) -> None:
    """Pass parents for direct matching or retain the original link-only ABI."""
    query_cu, nodes, chunked, rejected = counts if counts is not None else (None,) * 4
    num_reqs, budget = tokens.shape
    spec_len = path_out.shape[1]
    greedy_tree_reject_kernel[(max(num_reqs, 1),)](
        tokens,
        parents,
        first_child,
        next_sibling,
        target_token_ids,
        cu_num_logits,
        verified_nodes,
        sampled_token_ids,
        path_out,
        num_sampled,
        num_accepted,
        endpoint_node,
        active,
        query_cu,
        nodes,
        chunked,
        rejected,
        num_reqs,
        budget,
        spec_len,
        tokens.stride(0),
        parents.stride(0) if parents is not None else 0,
        first_child.stride(0),
        next_sibling.stride(0),
        sampled_token_ids.stride(0),
        path_out.stride(0),
        triton.next_power_of_2(spec_len + 1),
        max(32, triton.next_power_of_2(budget + 1)),
        max(0, (budget - 1).bit_length()),
        counts is not None,
    )
