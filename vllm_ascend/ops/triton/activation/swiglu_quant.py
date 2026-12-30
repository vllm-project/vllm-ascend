# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_MAX_SINGLE_PASS_HALF_COLS = 2048


@triton.jit(do_not_specialize=["swiglu_limit"])
def _swiglu_quant_single_pass_kernel(
    x_ptr,
    group_list_ptr,
    out_ptr,
    scale_ptr,
    swiglu_limit,
    TOTAL_COLS: tl.constexpr,
    HALF_COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_ALIGN: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    NUM_CORES: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
):
    if GROUP_LIST_TYPE == 0:  # cumsum
        total_rows = tl.load(group_list_ptr + NUM_EXPERTS - 1).to(tl.int32)
    else:
        gl_offsets = tl.arange(0, NUM_EXPERTS_ALIGN)
        gl_mask = gl_offsets < NUM_EXPERTS
        total_rows = tl.sum(tl.load(group_list_ptr + gl_offsets, mask=gl_mask, other=0).to(tl.int32))

    if total_rows <= 0:
        return

    pid = tl.program_id(0)
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < HALF_COLS
    inv_dmax: tl.constexpr = 1.0 / DTYPE_MAX

    for row_idx in range(pid, total_rows, NUM_CORES):
        row_idx_i64 = tl.cast(row_idx, tl.int64)
        row_x_ptr = x_ptr + row_idx_i64 * TOTAL_COLS
        x1 = tl.load(row_x_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        x2 = tl.load(row_x_ptr + HALF_COLS + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            x1 = tl.minimum(x1, swiglu_limit)
            x2 = tl.clamp(x2, -swiglu_limit, swiglu_limit)
        out = x1 * tl.sigmoid(x1) * x2

        row_out_ptr = out_ptr + row_idx_i64 * HALF_COLS
        if SCALE:
            abs_max = tl.max(tl.abs(out), axis=0)
            scale = abs_max * inv_dmax
            tl.store(scale_ptr + row_idx_i64, scale.to(scale_ptr.dtype.element_ty))
            safe_inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
            q = (out * safe_inv).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
            tl.store(row_out_ptr + c_offs, q.to(out_ptr.dtype.element_ty), mask=c_mask)
        else:
            tl.store(row_out_ptr + c_offs, out.to(out_ptr.dtype.element_ty), mask=c_mask)


@triton.jit(do_not_specialize=["swiglu_limit"])
def _swiglu_quant_tiled_kernel(
    x_ptr,
    group_list_ptr,
    out_ptr,
    scale_ptr,
    swiglu_limit,
    TOTAL_COLS: tl.constexpr,
    HALF_COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_ALIGN: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    NUM_CORES: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
):
    if GROUP_LIST_TYPE == 0:
        total_rows = tl.load(group_list_ptr + NUM_EXPERTS - 1).to(tl.int32)
    else:
        gl_offsets = tl.arange(0, NUM_EXPERTS_ALIGN)
        gl_mask = gl_offsets < NUM_EXPERTS
        total_rows = tl.sum(tl.load(group_list_ptr + gl_offsets, mask=gl_mask, other=0).to(tl.int32))

    if total_rows <= 0:
        return

    pid = tl.program_id(0)
    base_offs = tl.arange(0, BLOCK_C)
    inv_dmax: tl.constexpr = 1.0 / DTYPE_MAX

    for row_idx in range(pid, total_rows, NUM_CORES):
        row_idx_i64 = tl.cast(row_idx, tl.int64)
        row_x_ptr = x_ptr + row_idx_i64 * TOTAL_COLS
        row_out_ptr = out_ptr + row_idx_i64 * HALF_COLS
        if SCALE:
            abs_max = 0.0
            for c_start in range(0, HALF_COLS, BLOCK_C):
                c_offs = c_start + base_offs
                c_mask = c_offs < HALF_COLS
                x1 = tl.load(row_x_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                x2 = tl.load(row_x_ptr + HALF_COLS + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                if HAS_LIMIT:
                    x1 = tl.minimum(x1, swiglu_limit)
                    x2 = tl.clamp(x2, -swiglu_limit, swiglu_limit)
                out = x1 * tl.sigmoid(x1) * x2
                tile_max = tl.max(tl.abs(out), axis=0)
                abs_max = tl.maximum(abs_max, tile_max)
            scale = abs_max * inv_dmax
            tl.store(scale_ptr + row_idx_i64, scale.to(scale_ptr.dtype.element_ty))
            safe_inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
            for c_start in range(0, HALF_COLS, BLOCK_C):
                c_offs = c_start + base_offs
                c_mask = c_offs < HALF_COLS
                x1 = tl.load(row_x_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                x2 = tl.load(row_x_ptr + HALF_COLS + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                if HAS_LIMIT:
                    x1 = tl.minimum(x1, swiglu_limit)
                    x2 = tl.clamp(x2, -swiglu_limit, swiglu_limit)
                out = x1 * tl.sigmoid(x1) * x2
                q = (out * safe_inv).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
                tl.store(row_out_ptr + c_offs, q.to(out_ptr.dtype.element_ty), mask=c_mask)
        else:
            for c_start in range(0, HALF_COLS, BLOCK_C):
                c_offs = c_start + base_offs
                c_mask = c_offs < HALF_COLS
                x1 = tl.load(row_x_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                x2 = tl.load(row_x_ptr + HALF_COLS + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                if HAS_LIMIT:
                    x1 = tl.minimum(x1, swiglu_limit)
                    x2 = tl.clamp(x2, -swiglu_limit, swiglu_limit)
                out = x1 * tl.sigmoid(x1) * x2
                tl.store(row_out_ptr + c_offs, out.to(out_ptr.dtype.element_ty), mask=c_mask)


def swiglu_quant(x, group_list, group_list_type, need_quant=True, swiglu_limit: float = 0.0):
    """Fused (optionally clipped) SwiGLU activation + per-token symmetric INT8 quantization."""
    # group_list_type must be 0 cumsum or 1 count
    if group_list_type not in [0, 1]:
        raise ValueError(f"swiglu_quant: group_list_type must be 0 or 1, but got {group_list_type}")
    s, h = x.shape
    if h % 2:
        raise ValueError(f"swiglu_quant: expected an even input width for gate and up, got {h}")
    half_cols = h // 2
    out_dtype = torch.int8 if need_quant else x.dtype
    out = torch.empty((s, half_cols), dtype=out_dtype, device=x.device)
    scale = torch.empty((s,), dtype=torch.float32, device=x.device)
    if s == 0 or half_cols == 0:
        return out, scale

    num_experts = group_list.shape[0]
    if group_list.dtype == torch.int64:
        num_experts_align = (num_experts + 7) // 8 * 8
    elif group_list.dtype == torch.int32:
        num_experts_align = (num_experts + 15) // 16 * 16
    else:
        raise ValueError(
            f"swiglu_quant: group_list dtype must be torch.int32 or torch.int64, but got {group_list.dtype}"
        )

    x_c = x if x.is_contiguous() else x.contiguous()
    num_vectorcore = get_vectorcore_num()
    has_limit = swiglu_limit is not None and float(swiglu_limit) > 0.0
    limit_val = float(swiglu_limit) if has_limit else 0.0

    if half_cols <= _MAX_SINGLE_PASS_HALF_COLS:
        block_c = triton.next_power_of_2(half_cols)
        _swiglu_quant_single_pass_kernel[(num_vectorcore,)](
            x_c,
            group_list,
            out,
            scale,
            limit_val,
            TOTAL_COLS=h,
            HALF_COLS=half_cols,
            BLOCK_C=block_c,
            NUM_EXPERTS=num_experts,
            NUM_EXPERTS_ALIGN=num_experts_align,
            GROUP_LIST_TYPE=group_list_type,
            NUM_CORES=num_vectorcore,
            DTYPE_MAX=127.0,
            SCALE=need_quant,
            HAS_LIMIT=has_limit,
        )
    else:
        _swiglu_quant_tiled_kernel[(num_vectorcore,)](
            x_c,
            group_list,
            out,
            scale,
            limit_val,
            TOTAL_COLS=h,
            HALF_COLS=half_cols,
            BLOCK_C=2048,
            NUM_EXPERTS=num_experts,
            NUM_EXPERTS_ALIGN=num_experts_align,
            GROUP_LIST_TYPE=group_list_type,
            NUM_CORES=num_vectorcore,
            DTYPE_MAX=127.0,
            SCALE=need_quant,
            HAS_LIMIT=has_limit,
        )
    return out, scale
