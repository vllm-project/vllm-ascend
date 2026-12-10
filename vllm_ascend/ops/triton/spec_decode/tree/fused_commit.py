# SPDX-License-Identifier: Apache-2.0
"""One fused Triton kernel for the tree step's accepted-path commit and prep.

Replaces the eager op soup of ⑦ KV compaction, ⑥ recurrent-state
bookkeeping and ① query-row compaction with a single launch. The
gather-then-scatter pattern runs inside one program per (request, slot,
chunk): every source row of the [K]-node set is loaded into registers
before any destination store, so overlapping in-place rows move correctly
without scratch buffers or a global dedup sort. Requests own disjoint
block-table pages and disjoint query intervals, so programs never race.

Row moves use one-dimensional loads with per-row scalar addresses: the
[K, BLOCK] tile pattern compiles to scalarized code on triton-ascend, so
each program unrolls tl.static_range(K) rows of BLOCK-wide vector loads.

Grid: (num_reqs, L + T + 1, C).
- axis 1 slot s < L: ⑦ moves request r's accepted KV rows for layer s.
- L <= s < L + T:   ① moves request r's accepted rows of query tensor
  s - L (the target FULL graph's persistent outputs); slot L also
  rewrites the accepted query positions.
- s == L + T:       ⑥ writes request r's num_accepted and tree history.
- axis 2 chunk c: BLOCK elements of each row; row kinds with no chunk c
  left exit early.
"""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_reqs", "last_row", "do_queries"])
def _fused_tree_commit_kernel(
    idx_mapping_ptr,  # [R] int32: batch row -> req-state slot (-1 skips)
    path_ptr,  # [R, K] int64: accepted node IDs, -1 padding
    path_stride_r,
    path_stride_c,
    active_ptr,  # [R] bool
    num_sampled_ptr,  # [R] int32
    num_rejected_ptr,  # [R] int32
    last_accepted_ptr,  # [R] int64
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
        # ①: move the accepted query rows of tensor s - L onto the prefix.
        if do_queries == 0:
            return
        t = s - L
        row_elems = tl.load(q_row_elems_ptr + t).to(tl.int64)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        mask_off = offs < row_elems
        active = tl.load(active_ptr + r).to(tl.int1)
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
        cursor = (tl.load(last_accepted_ptr + r) + 1).to(tl.int32)
        tl.store(num_accepted_ptr + idx, tl.maximum(cursor, 1))
        num_sampled = tl.load(num_sampled_ptr + r)
        tree_row = (num_sampled + tl.load(num_rejected_ptr + r)) > 1
        count = tl.where(tree_row, num_sampled, 0)
        tl.store(prev_sampled_ptr + idx, count)
        cols = tl.arange(0, W)
        col_mask = cols < K
        values = tl.load(path_ptr + r * path_stride_r + cols * path_stride_c, mask=col_mask, other=0).to(tl.int32)
        tl.store(prev_path_ptr + idx * prev_path_stride_r + cols, values, mask=col_mask)
