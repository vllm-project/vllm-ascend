# Adapted from vllm/v1/worker/mamba_utils.py.
# SPDX-License-Identifier: Apache-2.0

from vllm.triton_utils import tl, triton


@triton.jit
def _copy_ds_conv_state(
    src_block_addr,
    dst_addr,
    dim_rows,
    row_stride,
    bias_bytes,
    per_row_bytes,
    COPY_BLOCK_SIZE: tl.constexpr,
):
    """Vectorized DS-layout conv state copy ([dim_rows, conv_width]).

    Fast paths coalesce 12K+ row copies into 8 KiB contiguous MTE bursts:
    1) Zero-bias full block copy (bias_bytes == 0 and per_row_bytes == row_stride).
    2) Contiguous 4xBF16/FP16 DS shift (row_stride == 8, 2-byte aligned bias/len),
       matching GLM-5.3-Flash / KDA / Mamba2 d_conv=4 with bitwise lane masking.
    3) General 2D [64, 16] tiled byte copy for arbitrary strides/widths.
    """
    dim_rows_i32 = dim_rows.to(tl.int32)
    row_stride_i32 = row_stride.to(tl.int32)
    per_row_i32 = per_row_bytes.to(tl.int32)
    bias_i32 = bias_bytes.to(tl.int32)

    is_fast_full = (bias_i32 == 0) & (per_row_i32 == row_stride_i32)
    is_fast_u16_4 = (
        (row_stride_i32 == 8)
        & (bias_i32 >= 0)
        & ((bias_i32 & 1) == 0)
        & ((per_row_i32 & 1) == 0)
        & (per_row_i32 > 0)
        & (bias_i32 + per_row_i32 <= 8)
        & (((src_block_addr | dst_addr) & 1) == 0)
    )

    if is_fast_full:
        total_bytes = dim_rows.to(tl.int64) * row_stride.to(tl.int64)
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        if ((src_block_addr | dst_addr) & 7) == 0:
            total_u64 = total_bytes // 8
            src_u64 = src_block_addr.to(tl.pointer_type(tl.uint64))
            dst_u64 = dst_addr.to(tl.pointer_type(tl.uint64))
            for off in range(0, total_u64, COPY_BLOCK_SIZE):
                mask = (off + offsets) < total_u64
                tl.store(dst_u64 + off + offsets, tl.load(src_u64 + off + offsets, mask=mask), mask=mask)
            tail_start = total_u64 * 8
            tail_offs = tl.arange(0, 8)
            tail_mask = tail_offs < (total_bytes - tail_start)
            src_tail = (src_block_addr + tail_start).to(tl.pointer_type(tl.uint8))
            dst_tail = (dst_addr + tail_start).to(tl.pointer_type(tl.uint8))
            tl.store(dst_tail + tail_offs, tl.load(src_tail + tail_offs, mask=tail_mask), mask=tail_mask)
        else:
            src_u8 = src_block_addr.to(tl.pointer_type(tl.uint8))
            dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
            for off in range(0, total_bytes, COPY_BLOCK_SIZE):
                mask = (off + offsets) < total_bytes
                tl.store(dst_u8 + off + offsets, tl.load(src_u8 + off + offsets, mask=mask), mask=mask)
    elif is_fast_u16_4:
        TILE_U16: tl.constexpr = 4096
        total_u16 = dim_rows_i32 * 4
        bias_u16 = bias_i32 >> 1
        keep_u16 = per_row_i32 >> 1
        src_u16 = src_block_addr.to(tl.pointer_type(tl.uint16))
        dst_u16 = dst_addr.to(tl.pointer_type(tl.uint16))
        lane = tl.arange(0, TILE_U16)
        keep_mask = (lane & 3) < keep_u16
        # Blend unchanged tail lanes in registers so both load and store keep
        # a contiguous prefix mask (in_dst) for 8 KiB MTE bursts on Ascend.
        for base in range(0, total_u16, TILE_U16):
            idx = base + lane
            in_dst = idx < total_u16
            src_idx = idx + bias_u16
            s_val = tl.load(src_u16 + src_idx, mask=src_idx < total_u16, other=0)
            d_val = tl.load(dst_u16 + idx, mask=in_dst, other=0)
            tl.store(dst_u16 + idx, tl.where(keep_mask, s_val, d_val), mask=in_dst)
    else:
        DS_ROW_TILE: tl.constexpr = 64
        DS_COL_TILE: tl.constexpr = 16
        src_u8 = (src_block_addr + bias_bytes).to(tl.pointer_type(tl.uint8))
        dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
        row_offs = tl.arange(0, DS_ROW_TILE)
        col_offs = tl.arange(0, DS_COL_TILE)
        for row_base in range(0, dim_rows_i32, DS_ROW_TILE):
            r = row_base + row_offs
            r_mask = r < dim_rows_i32
            r_byte_base = r[:, None] * row_stride_i32
            for col_base in range(0, per_row_i32, DS_COL_TILE):
                c = col_base + col_offs
                mask_2d = r_mask[:, None] & (c[None, :] < per_row_i32)
                off_2d = r_byte_base + c[None, :]
                data = tl.load(src_u8 + off_2d, mask=mask_2d)
                tl.store(dst_u8 + off_2d, data, mask=mask_2d)


@triton.jit
def _copy_mamba_state_block(
    state_idx,
    bt_row_idx,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
):
    """Copy one Mamba state block without casting pointers in copy loops.

    triton-ascend's AxisInfo analysis can abort on
    ``(integer_address + loop_offset).to(pointer_type)``. Cast the base
    addresses once and use pointer arithmetic inside the loops instead.
    """
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_typed = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table_base = block_table_typed + bt_row_idx * block_table_stride_req

    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dest_block_id * state_block_stride

    is_conv_state = conv_width > 0
    if CONV_STATE_DIM_FIRST and is_conv_state:
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        dim_rows = tl.load(state_dim_row_count_ptr + state_idx)
        row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
        per_row_bytes = (conv_width - token_bias).to(tl.int64) * state_elem_size
        bias_bytes = token_bias.to(tl.int64) * state_elem_size
        src_block_addr = state_base_addr + src_block_id * state_block_stride
        _copy_ds_conv_state(
            src_block_addr,
            dst_addr,
            dim_rows,
            row_stride,
            bias_bytes,
            per_row_bytes,
            COPY_BLOCK_SIZE,
        )
        return

    if is_conv_state:
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        src_offset = token_bias.to(tl.int64) * state_inner_size * state_elem_size
        src_addr = state_base_addr + src_block_id * state_block_stride + src_offset
        copy_size = (conv_width - token_bias).to(tl.int64) * state_inner_size * state_elem_size
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        src_ptr = src_addr.to(tl.pointer_type(tl.uint8))
        dst_ptr = dst_addr.to(tl.pointer_type(tl.uint8))
        for offset in range(0, copy_size, COPY_BLOCK_SIZE):
            mask = offset + offsets < copy_size
            data = tl.load(src_ptr + offset + offsets, mask=mask)
            tl.store(dst_ptr + offset + offsets, data, mask=mask)
        return

    actual_src_block_id = tl.load(block_table_base + src_col + token_bias).to(tl.int64)
    src_addr = state_base_addr + actual_src_block_id * state_block_stride
    copy_size = state_inner_size * state_elem_size
    copy_size_u64 = copy_size // 8
    src_u64 = src_addr.to(tl.pointer_type(tl.uint64))
    dst_u64 = dst_addr.to(tl.pointer_type(tl.uint64))

    work_per_tile = tl.cdiv(copy_size_u64, TEMPORAL_TILES)
    tile_start = tile_idx.to(tl.int64) * work_per_tile
    tile_end = tl.minimum(tile_start + work_per_tile, copy_size_u64)
    offsets = tl.arange(0, COPY_BLOCK_SIZE)
    for offset in range(tile_start, tile_end, COPY_BLOCK_SIZE):
        mask = offset + offsets < tile_end
        data = tl.load(src_u64 + offset + offsets, mask=mask)
        tl.store(dst_u64 + offset + offsets, data, mask=mask)

    if tile_idx == 0:
        tail_start = copy_size_u64 * 8
        tail_bytes = copy_size - tail_start
        tail_offsets = tl.arange(0, 8)
        tail_src = (src_addr + tail_start).to(tl.pointer_type(tl.uint8))
        tail_dst = (dst_addr + tail_start).to(tl.pointer_type(tl.uint8))
        tail_mask = tail_offsets < tail_bytes
        tail_data = tl.load(tail_src + tail_offsets, mask=tail_mask)
        tl.store(tail_dst + tail_offsets, tail_data, mask=tail_mask)


@triton.jit
def precopy_mamba_align_fused_kernel(
    mamba_state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr = True,
    ZERO_TEMPORAL_TOKEN_BIAS: tl.constexpr = False,
    TEMPORAL_TILES: tl.constexpr = 1,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)

    if batch_idx >= num_reqs:
        return

    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping_ptr + batch_idx)

        if req_idx < 0:
            return
    else:
        req_idx = batch_idx

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(mamba_state_idx_ptr + req_idx)

    if src_col < 0 or src_col == dst_col:
        return

    token_bias = tl.load(token_bias_ptr + req_idx)
    if ZERO_TEMPORAL_TOKEN_BIAS:
        conv_width = tl.load(state_conv_widths_ptr + state_idx)
        token_bias = tl.where(conv_width > 0, token_bias, 0)

    _copy_mamba_state_block(
        state_idx,
        req_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES,
    )
