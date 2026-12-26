# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

# Half-widths up to 8192 fit in a single UB-resident pass on 192 KB UB Ascend NPUs
# (multibuffer enabled up to 4096; single-buffered 1-pass for 4097..8192).
# Wider inputs (>8192, e.g., 12288) fall back to the UB-safe 2-pass tiled kernel.
_MAX_1PASS_HALF_COLS = 8192
_MAX_1PASS_MULTIBUFFER_COLS = 4096
_TWO_PASS_COL_BLOCK = 2048


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@triton.jit
def _compute_row_range(
    group_list_ptr,
    group_list_stride,
    num_rows,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_ALIGN: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
):
    if GROUP_LIST_TYPE == 0:  # cumsum
        last_offset = tl.cast(NUM_EXPERTS - 1, tl.int64) * group_list_stride
        total_rows = tl.load(group_list_ptr + last_offset).to(tl.int32)
    else:
        gl_offsets = tl.arange(0, NUM_EXPERTS_ALIGN)
        gl_mask = gl_offsets < NUM_EXPERTS
        group_list = tl.load(
            group_list_ptr + gl_offsets.to(tl.int64) * group_list_stride,
            gl_mask,
            other=0,
        ).to(tl.int32)
        total_rows = tl.sum(group_list)

    valid_rows = tl.maximum(tl.minimum(total_rows, num_rows), 0)
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    base_rows = valid_rows // num_cores
    rem_rows = valid_rows % num_cores
    row_begin = pid * base_rows + tl.minimum(pid, rem_rows)
    row_count = base_rows + tl.where(pid < rem_rows, 1, 0)
    return row_begin, row_begin + row_count


@triton.jit(do_not_specialize=("group_list_stride", "num_rows"))
def _swiglu_quant_1pass_kernel(
    x_ptr,
    group_list_ptr,
    out_ptr,
    scale_ptr,
    group_list_stride,
    num_rows,
    TOTAL_COLS: tl.constexpr,
    HALF_COLS: tl.constexpr,
    COL_ALIGNED: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_ALIGN: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    SCALE: tl.constexpr,
):
    row_begin, row_end = _compute_row_range(
        group_list_ptr,
        group_list_stride,
        num_rows,
        NUM_EXPERTS=NUM_EXPERTS,
        NUM_EXPERTS_ALIGN=NUM_EXPERTS_ALIGN,
        GROUP_LIST_TYPE=GROUP_LIST_TYPE,
    )
    if row_begin >= row_end:
        return

    col_off = tl.arange(0, COL_ALIGNED)
    col_mask = col_off < HALF_COLS

    for row_idx in range(row_begin, row_end):
        row_idx_i64 = tl.cast(row_idx, tl.int64)
        row_base = row_idx_i64 * TOTAL_COLS
        x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
        out = x1 * tl.sigmoid(x1) * x2

        o_offsets = row_idx_i64 * HALF_COLS + col_off
        if SCALE:
            row_max = tl.max(tl.abs(out), axis=0)
            scale = row_max / DTYPE_MAX
            inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
            tl.store(scale_ptr + row_idx_i64, scale.to(scale_ptr.dtype.element_ty))
            q_out = (out * inv_scale).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
            tl.store(out_ptr + o_offsets, q_out, mask=col_mask)
        else:
            tl.store(out_ptr + o_offsets, out.to(out_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=("group_list_stride", "num_rows"))
def _swiglu_quant_2pass_kernel(
    x_ptr,
    group_list_ptr,
    out_ptr,
    scale_ptr,
    group_list_stride,
    num_rows,
    TOTAL_COLS: tl.constexpr,
    HALF_COLS: tl.constexpr,
    COL_BLOCK_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_ALIGN: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    SCALE: tl.constexpr,
):
    row_begin, row_end = _compute_row_range(
        group_list_ptr,
        group_list_stride,
        num_rows,
        NUM_EXPERTS=NUM_EXPERTS,
        NUM_EXPERTS_ALIGN=NUM_EXPERTS_ALIGN,
        GROUP_LIST_TYPE=GROUP_LIST_TYPE,
    )
    if row_begin >= row_end:
        return

    blk_arange = tl.arange(0, COL_BLOCK_SIZE)
    for row_idx in range(row_begin, row_end):
        row_idx_i64 = tl.cast(row_idx, tl.int64)
        row_base = row_idx_i64 * TOTAL_COLS
        out_base = row_idx_i64 * HALF_COLS
        if SCALE:
            row_max = 0.0
            for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                col_off = col_start + blk_arange
                col_mask = col_off < HALF_COLS
                x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                out = x1 * tl.sigmoid(x1) * x2
                row_max = tl.maximum(row_max, tl.max(tl.abs(out), axis=0))

            scale = row_max / DTYPE_MAX
            inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
            tl.store(scale_ptr + row_idx_i64, scale.to(scale_ptr.dtype.element_ty))

            for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                col_off = col_start + blk_arange
                col_mask = col_off < HALF_COLS
                x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                out = x1 * tl.sigmoid(x1) * x2
                q_out = (out * inv_scale).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
                tl.store(out_ptr + out_base + col_off, q_out, mask=col_mask)
        else:
            for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                col_off = col_start + blk_arange
                col_mask = col_off < HALF_COLS
                x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                out = x1 * tl.sigmoid(x1) * x2
                tl.store(out_ptr + out_base + col_off, out.to(out_ptr.dtype.element_ty), mask=col_mask)


def swiglu_quant(x, group_list, group_list_type, need_quant=True):
    # group_list_type must be 0 cumsum or 1 count
    if group_list_type not in (0, 1):
        raise ValueError(f"swiglu_quant: group_list_type must be 0 or 1, but got {group_list_type}")
    if x.ndim != 2 or x.shape[1] % 2 != 0:
        raise ValueError(f"swiglu_quant: x must be 2D with an even last dimension, but got shape {tuple(x.shape)}")
    if group_list.ndim != 1 or group_list.numel() == 0:
        raise ValueError(
            f"swiglu_quant: group_list must be a non-empty 1D tensor, but got shape {tuple(group_list.shape)}"
        )
    if group_list.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"swiglu_quant: group_list dtype must be torch.int32 or torch.int64, but got {group_list.dtype}"
        )

    s, h = x.shape
    half_cols = h // 2
    out_dtype = torch.int8 if need_quant else x.dtype
    out = torch.empty((s, half_cols), dtype=out_dtype, device=x.device)
    scale = torch.empty((s,), dtype=torch.float32, device=x.device)
    if s == 0 or half_cols == 0:
        return out, scale

    if not x.is_contiguous():
        x = x.contiguous()

    num_experts = group_list.shape[0]
    group_list_stride = group_list.stride(0)
    num_experts_align = _next_power_of_2(max(16, num_experts))
    num_vectorcore = get_vectorcore_num()
    grid_size = min(num_vectorcore, s)

    if half_cols <= _MAX_1PASS_HALF_COLS:
        col_aligned = ((half_cols + 15) // 16) * 16
        _swiglu_quant_1pass_kernel[(grid_size,)](
            x,
            group_list,
            out,
            scale,
            group_list_stride,
            s,
            TOTAL_COLS=h,
            HALF_COLS=half_cols,
            COL_ALIGNED=col_aligned,
            NUM_EXPERTS=num_experts,
            NUM_EXPERTS_ALIGN=num_experts_align,
            GROUP_LIST_TYPE=group_list_type,
            DTYPE_MAX=127,
            SCALE=need_quant,
            multibuffer=half_cols <= _MAX_1PASS_MULTIBUFFER_COLS,
        )
    else:
        _swiglu_quant_2pass_kernel[(grid_size,)](
            x,
            group_list,
            out,
            scale,
            group_list_stride,
            s,
            TOTAL_COLS=h,
            HALF_COLS=half_cols,
            COL_BLOCK_SIZE=_TWO_PASS_COL_BLOCK,
            NUM_EXPERTS=num_experts,
            NUM_EXPERTS_ALIGN=num_experts_align,
            GROUP_LIST_TYPE=group_list_type,
            DTYPE_MAX=127,
            SCALE=need_quant,
            multibuffer=True,
        )
    return out, scale
