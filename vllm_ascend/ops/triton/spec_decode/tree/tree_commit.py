# SPDX-License-Identifier: Apache-2.0
"""Greedy tree verification and accepted-path commits."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_reqs", "budget", "max_draft_depth"])
def _verify_tree_greedy_kernel(
    input_ids_ptr,
    parents_ptr,
    query_start_loc_ptr,
    target_ids_ptr,
    logits_cu_ptr,
    num_verifiable_draft_nodes_ptr,
    sampled_ptr,
    path_ptr,
    num_sampled_ptr,
    active_ptr,
    num_reqs,
    budget,
    max_draft_depth,
    stride_parents_r,
    stride_sampled_r,
    stride_path_r,
    BLOCK_TREE: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # Read the packed drafts once. The root occupies the first logit row,
    # even when the query also contains a prompt prefix.
    req = tl.program_id(0)
    if req >= num_reqs:
        return
    columns = tl.arange(0, BLOCK_OUT)
    tl.store(sampled_ptr + req * stride_sampled_r + columns, -1, columns <= max_draft_depth)
    tl.store(path_ptr + req * stride_path_r + columns, -1, columns < max_draft_depth)
    start = tl.load(logits_cu_ptr + req).to(tl.int64)
    width = tl.load(logits_cu_ptr + req + 1) - start
    root = tl.load(query_start_loc_ptr + req + 1) - width
    verified = tl.load(num_verifiable_draft_nodes_ptr + req)
    nodes = tl.arange(0, BLOCK_TREE) + 1
    valid = (nodes <= verified) & (nodes <= budget)
    parents = tl.load(parents_ptr + req * stride_parents_r + nodes - 1, valid, other=-1)
    tokens = tl.load(input_ids_ptr + root + nodes, valid, other=-1)
    alive = tl.load(active_ptr + req) != 0
    current = tl.full((), 0, tl.int64)
    accepted = tl.full((), 0, tl.int32)
    sampled = tl.full((), 0, tl.int32)
    while alive & (accepted < max_draft_depth):
        target = tl.load(target_ids_ptr + start + current)
        tl.store(sampled_ptr + req * stride_sampled_r + accepted, target)
        sampled += 1
        # The former sibling lists visited the newest child first.
        match = valid & (parents == current) & (tokens == target)
        found = tl.max(tl.where(match, nodes, -1), 0).to(tl.int64)
        alive = found > 0
        if alive:
            tl.store(path_ptr + req * stride_path_r + accepted, found)
            current = found
            accepted += 1
    if alive:
        target = tl.load(target_ids_ptr + start + current)
        tl.store(sampled_ptr + req * stride_sampled_r + max_draft_depth, target)
        sampled += 1
    tl.store(num_sampled_ptr + req, sampled)


def verify_tree_greedy(
    input_ids,
    parents,
    query_start_loc,
    target_token_ids,
    cu_num_logits,
    num_verifiable_draft_nodes,
    sampled_token_ids,
    accepted_path_node_ids,
    num_sampled,
    active,
) -> None:
    """Follow target samples down batch-ordered parents and write accepted node IDs."""
    num_reqs, budget = parents.shape
    max_draft_depth = accepted_path_node_ids.shape[1]
    _verify_tree_greedy_kernel[(max(num_reqs, 1),)](
        input_ids,
        parents,
        query_start_loc,
        target_token_ids,
        cu_num_logits,
        num_verifiable_draft_nodes,
        sampled_token_ids,
        accepted_path_node_ids,
        num_sampled,
        active,
        num_reqs,
        budget,
        max_draft_depth,
        parents.stride(0),
        sampled_token_ids.stride(0),
        accepted_path_node_ids.stride(0),
        max(32, triton.next_power_of_2(budget)),
        triton.next_power_of_2(max_draft_depth + 1),
    )


# One fused Triton kernel for the tree step's accepted-path commit and prep.
#
# Replaces the eager op soup of ⑦ KV compaction, ⑥ recurrent-state
# bookkeeping and ① query-row compaction with a single launch. The
# gather-then-scatter pattern runs inside one program per (request, slot,
# chunk): every source row of the [K]-node set is loaded into registers
# before any destination store, so overlapping in-place rows move correctly
# without scratch buffers or a global dedup sort. Requests own disjoint
# block-table pages and disjoint query intervals, so programs never race.
#
# Row moves use one-dimensional loads with per-row scalar addresses: the
# [K, BLOCK] tile pattern compiles to scalarized code on triton-ascend, so
# each program unrolls tl.static_range(K) rows of BLOCK-wide vector loads.
#
# Grid: (num_reqs, L + T + 1, C).
# - axis 1 slot s < L: ⑦ moves request r's accepted KV rows for layer s.
# - L <= s < L + T:   ① moves request r's accepted rows of query tensor
#   s - L (the target FULL graph's persistent outputs); slot L also
#   rewrites the accepted query positions.
# - s == L + T:       ⑥ writes request r's num_accepted and tree history.
# - axis 2 chunk c: BLOCK elements of each row; row kinds with no chunk c
#   left exit early.
@triton.jit(do_not_specialize=["num_reqs", "last_row", "do_queries"])
def _fused_tree_commit_kernel(
    idx_mapping_ptr,  # [R] int32: batch row -> req-state slot (-1 skips)
    path_ptr,  # [R, K] int64: accepted node IDs, -1 padding
    path_stride_r,
    path_stride_c,
    num_sampled_ptr,  # [R] int32
    cu_logits_ptr,  # [R+1] scheduled root and draft counts before rejection
    num_computed_ptr,  # [states] int32: pre-increment prefix lengths
    qsl_ptr,  # [R+1]: query row offsets of this step
    positions_ptr,  # [tokens] int64
    kv_bases_ptr,  # [L] int64 layer cache base addresses
    kv_stride0_ptr,  # [L] int64 page strides (elements)
    kv_stride1_ptr,  # [L] int64 slot strides (elements)
    kv_row_elems_ptr,  # [L] int32 payload elements per row
    kv_capacity_ptr,  # [L] int32 page capacity per layer
    kv_group_ptr,  # [L] int32 layer -> block-table group
    bt_ptrs_ptr,  # [G] int64 block-table base addresses
    bt_stride_ptr,  # [G] int64 block-table row stride
    bt_block_size_ptr,  # [G] int32
    bt_kernel_block_size_ptr,  # [G] int32
    bt_width_ptr,  # [G] int32 block-table columns
    q_bases_ptr,  # [T] int64 query tensor base addresses
    q_stride0_ptr,  # [T] int64 row strides
    q_row_elems_ptr,  # [T] int32 row width
    num_accepted_ptr,  # [states] int32
    prev_path_ptr,  # [states, W] int32
    prev_path_stride_r,
    prev_sampled_ptr,  # [states] int32
    num_reqs,
    num_states,
    max_pos,
    last_row,
    do_queries,
    K: tl.constexpr,
    W: tl.constexpr,
    L: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    r = tl.program_id(0)
    s = tl.program_id(1)
    c = tl.program_id(2)
    if r >= num_reqs:
        return

    if s < L:
        # ⑦: move the accepted-path KV rows of layer s onto the prefix.
        idx = tl.load(idx_mapping_ptr + r).to(tl.int64)
        if (idx < 0) | (idx >= num_states):
            return
        group = tl.load(kv_group_ptr + s).to(tl.int64)
        block_size = tl.load(bt_block_size_ptr + group).to(tl.int64)
        kernel_block_size = tl.load(bt_kernel_block_size_ptr + group).to(tl.int64)
        kernel_blocks_per_block = block_size // kernel_block_size
        width = tl.load(bt_width_ptr + group).to(tl.int64)
        bt = tl.load(bt_ptrs_ptr + group).to(tl.pointer_type(tl.int32))
        bt_row = bt + idx * tl.load(bt_stride_ptr + group)
        row_elems = tl.load(kv_row_elems_ptr + s).to(tl.int64)
        capacity = tl.load(kv_capacity_ptr + s).to(tl.int64)
        base = tl.load(kv_bases_ptr + s).to(tl.pointer_type(DTYPE))
        stride0 = tl.load(kv_stride0_ptr + s)
        stride1 = tl.load(kv_stride1_ptr + s)
        prefix = tl.load(num_computed_ptr + idx).to(tl.int64)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        mask_off = offs < row_elems
        active = tl.load(num_sampled_ptr + r) > 0
        # Gather every source row before the first destination store:
        # accepted nodes move onto overlapping slots.
        rows = ()
        for j in tl.static_range(K):
            node = tl.load(path_ptr + r * path_stride_r + j * path_stride_c)
            valid = (node >= 0) & active
            src_pos = prefix + tl.maximum(node, 0)
            dst_pos = prefix + (j + 1)
            valid &= (src_pos <= max_pos) & (dst_pos <= max_pos)
            src_bi = src_pos // block_size
            dst_bi = dst_pos // block_size
            valid &= (src_bi < width) & (dst_bi < width)
            src_block = tl.load(bt_row + src_bi, mask=valid, other=0).to(tl.int64)
            dst_block = tl.load(bt_row + dst_bi, mask=valid, other=0).to(tl.int64)
            valid &= (src_block > 0) & (dst_block > 0)
            src_block = src_block * kernel_blocks_per_block + (src_pos % block_size) // kernel_block_size
            dst_block = dst_block * kernel_blocks_per_block + (dst_pos % block_size) // kernel_block_size
            valid &= (src_block < capacity) & (dst_block < capacity)
            src_addr = base + src_block * stride0 + (src_pos % kernel_block_size) * stride1
            dst_off = dst_block * stride0 + (dst_pos % kernel_block_size) * stride1
            rows = rows + ((tl.load(src_addr + offs, mask=valid & mask_off, other=0), dst_off, valid),)
        for j in tl.static_range(K):
            val, dst_off, valid = rows[j]
            tl.store(base + dst_off + offs, val, mask=valid & mask_off)
    elif s < L + T:
        # ①: move the accepted query rows of tensor s - L onto the prefix.
        if do_queries == 0:
            return
        t = s - L
        row_elems = tl.load(q_row_elems_ptr + t).to(tl.int64)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        mask_off = offs < row_elems
        active = tl.load(num_sampled_ptr + r) > 0
        qsl_r = tl.load(qsl_ptr + r).to(tl.int64)
        end_r = tl.load(qsl_ptr + r + 1).to(tl.int64)
        base = tl.load(q_bases_ptr + t).to(tl.pointer_type(DTYPE))
        row_stride = tl.load(q_stride0_ptr + t)
        rows = ()
        for j in tl.static_range(K):
            node = tl.load(path_ptr + r * path_stride_r + j * path_stride_c)
            valid = (node >= 0) & active
            src = qsl_r + tl.maximum(node, 0)
            dst = qsl_r + (j + 1)
            valid &= (src < end_r) & (dst < end_r)
            valid &= (src <= last_row) & (dst <= last_row)
            rows = rows + ((tl.load(base + src * row_stride + offs, mask=valid & mask_off, other=0), dst, valid),)
        for j in tl.static_range(K):
            val, dst, valid = rows[j]
            tl.store(base + dst * row_stride + offs, val, mask=valid & mask_off)
        if c == 0:
            if t == 0:
                # Positions of the accepted prefix; the root row keeps its
                # value, rejected rows keep their packed positions.
                base_pos = tl.load(positions_ptr + qsl_r)
                for j in tl.static_range(K):
                    val, dst, valid = rows[j]
                    tl.store(positions_ptr + dst, base_pos + (j + 1), mask=valid)
    else:
        # ⑥: request r's accepted count and tree history.
        if c > 0:
            return
        idx = tl.load(idx_mapping_ptr + r).to(tl.int64)
        if (idx < 0) | (idx >= num_states):
            return
        num_sampled = tl.load(num_sampled_ptr + r)
        # The path excludes the root and the final bonus token.
        last = tl.load(
            path_ptr + r * path_stride_r + tl.maximum(0, num_sampled - 2) * path_stride_c,
            mask=num_sampled > 1,
            other=0,
        )
        tl.store(num_accepted_ptr + idx, (last + 1).to(tl.int32))
        tree_row = tl.load(cu_logits_ptr + r + 1) - tl.load(cu_logits_ptr + r) > 1
        count = tl.where(tree_row, num_sampled, 0)
        tl.store(prev_sampled_ptr + idx, count)
        cols = tl.arange(0, W)
        col_mask = cols < K
        values = tl.load(path_ptr + r * path_stride_r + cols * path_stride_c, mask=col_mask, other=0).to(tl.int32)
        tl.store(prev_path_ptr + idx * prev_path_stride_r + cols, values, mask=col_mask)


def fused_tree_commit(
    idx_mapping,
    path,
    num_sampled,
    cu_num_logits,
    num_computed,
    max_model_len,
    kv,
    query,
    qsl,
    positions,
    last_row,
    cursor,
    prev_path,
    prev_sampled,
) -> None:
    """Move accepted KV and FULL graph outputs and publish the next GDN cursors in place."""
    num_reqs = path.shape[0]
    if not num_reqs:
        return
    block = 256
    if query is not None:
        q_bases, q_strides, q_widths = query["bases"], query["strides"], query["widths"]
        max_row = max(kv["max_row"], query["max_row"])
    else:
        # No query programs run for eager steps. Reuse same-typed arguments.
        q_bases, q_strides, q_widths = kv["bases"][:0], kv["stride0"][:0], kv["widths"][:0]
        max_row = kv["max_row"]
    num_states = num_computed.shape[0]
    num_tensors = q_bases.shape[0]
    grid = (
        num_reqs,
        kv["layers"] + num_tensors + 1,
        max(1, triton.cdiv(max_row, block)),
    )
    _fused_tree_commit_kernel[grid](
        idx_mapping,
        path,
        path.stride(0),
        path.stride(1),
        num_sampled,
        cu_num_logits,
        num_computed,
        qsl,
        positions,
        kv["bases"],
        kv["stride0"],
        kv["stride1"],
        kv["widths"],
        kv["capacity"],
        kv["group"],
        kv["bt_bases"],
        kv["bt_strides"],
        kv["bt_block_size"],
        kv["bt_kernel_block_size"],
        kv["bt_width"],
        q_bases,
        q_strides,
        q_widths,
        cursor,
        prev_path,
        prev_path.stride(0),
        prev_sampled,
        num_reqs,
        num_states,
        max_model_len - 1,
        last_row,
        int(query is not None),
        K=path.shape[1],
        W=triton.next_power_of_2(path.shape[1]),
        L=kv["layers"],
        T=num_tensors,
        BLOCK=block,
        DTYPE=kv["triton_dtype"],
    )


# Fixed-shape accepted-path bookkeeping for Qwen GDN tree state.
@triton.jit
def _commit_tree_snapshot_kernel(
    mapping,
    path,
    sampled,
    tree_rows,
    previous_path,
    previous_sampled,
    mapping_stride: tl.constexpr,
    path_stride_r: tl.constexpr,
    path_stride_c: tl.constexpr,
    sampled_stride: tl.constexpr,
    tree_row_stride: tl.constexpr,
    previous_path_stride_r: tl.constexpr,
    previous_path_stride_c: tl.constexpr,
    previous_sampled_stride: tl.constexpr,
    CAPACITY: tl.constexpr,
    PATH_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_PATH: tl.constexpr,
    HAS_TREE_ROWS: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(mapping + row * mapping_stride).to(tl.int64)
    live = (request >= 0) & (request < CAPACITY)
    count = tl.full((), 0, tl.int32)
    if HAS_PATH:
        columns = tl.arange(0, BLOCK)
        values = tl.load(
            path + row * path_stride_r + columns * path_stride_c,
            mask=columns < PATH_WIDTH,
            other=0,
        ).to(tl.int32)
        tl.store(
            previous_path + request * previous_path_stride_r + columns * previous_path_stride_c,
            values,
            mask=live & (columns < PATH_WIDTH),
        )
        count = tl.load(sampled + row * sampled_stride).to(tl.int32)
        if HAS_TREE_ROWS:
            is_tree = tl.load(tree_rows + row * tree_row_stride).to(tl.int1)
            count = tl.where(is_tree, count, 0)
    tl.store(previous_sampled + request * previous_sampled_stride, count, mask=live)


def update_tree_acceptance_history_(
    previous_path,
    previous_sampled,
    idx_mapping,
    path=None,
    num_sampled=None,
    is_tree_row=None,
):
    """Commit all rows without materializing a device-dependent row count.

    Negative request IDs are padding and never write a request slot. A valid
    linear/prefill row clears its saved sampled count, so stale tree history
    cannot survive a step which did not verify a tree. The upstream state
    postprocessor still owns the accepted recurrent-state cursor.
    """
    if idx_mapping.ndim != 1 or previous_path.ndim != 2 or previous_sampled.ndim != 1:
        raise ValueError("Tree snapshot bookkeeping requires vector IDs/counts and a path matrix")
    rows = idx_mapping.shape[0]
    if previous_path.shape[0] != previous_sampled.shape[0]:
        raise ValueError("Tree snapshot path/count capacities differ")
    has_path = path is not None and num_sampled is not None
    if has_path and path.ndim != 2:
        raise ValueError("Accepted tree paths must be a matrix")
    width = path.shape[1] if has_path else 0
    if has_path and (
        path.shape[0] != rows or num_sampled.ndim != 1 or num_sampled.shape[0] != rows or width > previous_path.shape[1]
    ):
        raise ValueError("Accepted tree path/count shape exceeds the snapshot buffers")
    if is_tree_row is not None and (is_tree_row.ndim != 1 or is_tree_row.shape[0] != rows):
        raise ValueError("Tree-row flags must match the request batch")
    if rows == 0:
        return
    path_input = path if has_path else previous_path
    sampled_input = num_sampled if has_path else previous_sampled
    tree_input = is_tree_row if is_tree_row is not None else previous_sampled
    _commit_tree_snapshot_kernel[(rows,)](
        idx_mapping,
        path_input,
        sampled_input,
        tree_input,
        previous_path,
        previous_sampled,
        idx_mapping.stride(0),
        path_input.stride(0),
        path_input.stride(1),
        sampled_input.stride(0),
        tree_input.stride(0),
        previous_path.stride(0),
        previous_path.stride(1),
        previous_sampled.stride(0),
        CAPACITY=previous_sampled.shape[0],
        PATH_WIDTH=width,
        BLOCK=triton.next_power_of_2(max(width, 1)),
        HAS_PATH=has_path,
        HAS_TREE_ROWS=is_tree_row is not None,
        num_warps=1,
    )
