# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy tree verification and accepted-path commits."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_reqs", "budget", "max_draft_depth"])
def _verify_tree_greedy_kernel(
    tokens_ptr,
    first_child_ptr,
    next_sibling_ptr,
    target_ids_ptr,
    logits_cu_ptr,
    num_verifiable_draft_nodes_ptr,
    sampled_ptr,
    path_ptr,
    num_sampled_ptr,
    endpoint_ptr,
    active_ptr,
    num_reqs,
    budget,
    max_draft_depth,
    stride_tokens_r,
    stride_fc_r,
    stride_ns_r,
    stride_sampled_r,
    stride_path_r,
    BLOCK_OUT: tl.constexpr,
):
    # One request per program. Dynamic loops terminate as soon as a branch
    # rejects or its sibling list ends; they do not unroll budget * depth.
    req = tl.program_id(0)
    if req >= num_reqs:
        return
    columns = tl.arange(0, BLOCK_OUT)
    tl.store(sampled_ptr + req * stride_sampled_r + columns, -1, columns <= max_draft_depth)
    tl.store(path_ptr + req * stride_path_r + columns, -1, columns < max_draft_depth)
    start = tl.load(logits_cu_ptr + req).to(tl.int64)
    verified = tl.load(num_verifiable_draft_nodes_ptr + req)
    alive = tl.load(active_ptr + req) != 0
    current = tl.full((), 0, tl.int64)
    accepted = tl.full((), 0, tl.int32)
    sampled = tl.full((), 0, tl.int32)
    while alive & (accepted < max_draft_depth):
        target = tl.load(target_ids_ptr + start + current)
        tl.store(sampled_ptr + req * stride_sampled_r + accepted, target)
        sampled += 1
        child = tl.load(first_child_ptr + req * stride_fc_r + current).to(tl.int64)
        found = tl.full((), -1, tl.int64)
        visited = tl.full((), 0, tl.int32)
        while (child > 0) & (child <= budget) & (found < 0) & (visited < budget):
            eligible = child <= verified
            token = tl.load(tokens_ptr + req * stride_tokens_r + child - 1, mask=eligible, other=-1)
            found = tl.where(eligible & (token == target), child, found)
            child = tl.load(next_sibling_ptr + req * stride_ns_r + child).to(tl.int64)
            visited += 1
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
    tl.store(endpoint_ptr + req, current)


def verify_tree_greedy(
    tokens,
    first_child,
    next_sibling,
    target_token_ids,
    cu_num_logits,
    num_verifiable_draft_nodes,
    sampled_token_ids,
    accepted_path_node_ids,
    num_sampled,
    last_accepted_node_id,
    active,
) -> None:
    num_reqs, budget = tokens.shape
    max_draft_depth = accepted_path_node_ids.shape[1]
    _verify_tree_greedy_kernel[(max(num_reqs, 1),)](
        tokens,
        first_child,
        next_sibling,
        target_token_ids,
        cu_num_logits,
        num_verifiable_draft_nodes,
        sampled_token_ids,
        accepted_path_node_ids,
        num_sampled,
        last_accepted_node_id,
        active,
        num_reqs,
        budget,
        max_draft_depth,
        tokens.stride(0),
        first_child.stride(0),
        next_sibling.stride(0),
        sampled_token_ids.stride(0),
        accepted_path_node_ids.stride(0),
        triton.next_power_of_2(max_draft_depth + 1),
    )


# Gather all source rows before writing an overlapping destination. Each
# request owns disjoint query rows and cache slots. Assign one program per
# cache record and split wide hidden-state rows into additional tiles.
@triton.jit(do_not_specialize=["num_reqs", "last_row", "do_queries"])
def _fused_tree_commit_kernel(
    idx_mapping_ptr,  # [R] int32: batch row -> req-state slot (-1 skips)
    path_ptr,  # [R, K] int64: accepted node IDs, -1 padding
    path_stride_r,
    path_stride_c,
    active_ptr,  # [R] bool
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
    q_row_elems_ptr,  # [T] row width (int64 in the packed GLM table)
    num_reqs,
    num_states,
    max_pos,
    last_row,
    do_queries,
    K: tl.constexpr,
    L: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    QUERY_TILES: tl.constexpr = 0,
):
    r = tl.program_id(0)
    s = tl.program_id(1)
    c = tl.program_id(2)
    if QUERY_TILES > 0:
        # Packed GLM has no recurrent state and every KV record fits in one
        # BLOCK. Leave IDs [0,L) intact; the remainder covers (tensor,tile).
        tile = tl.maximum(0, s - L)
        c = tile % QUERY_TILES
        s = tl.minimum(s, L) + tile // QUERY_TILES
    if r >= num_reqs:
        return

    if s < L:
        # Move the accepted-path KV rows of layer s onto the prefix.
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
        active = tl.load(active_ptr + r).to(tl.int1)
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
        # Move the accepted query rows of tensor s - L onto the prefix.
        if do_queries == 0:
            return
        t = s - L
        row_elems = tl.load(q_row_elems_ptr + t).to(tl.int64)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        mask_off = offs < row_elems
        active = tl.load(active_ptr + r).to(tl.int1)
        qsl_r = tl.load(qsl_ptr + r).to(tl.int64)
        end_r = tl.load(qsl_ptr + r + 1).to(tl.int64)
        if (active == 0) | (qsl_r < 0) | (qsl_r >= end_r) | (qsl_r > last_row):
            return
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
