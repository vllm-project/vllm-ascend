# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# mypy: ignore-errors
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
)

MAX_ROWS_PER_ITER = 32
_UB_BUDGET_DIVISOR = 4
_TARGET_TASKS_PER_CORE = 3
_MIN_CACHELINE_BYTES = 32


def _prev_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _select_qkvzba_tiling(
    total_rows: int,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk_block: int,
    v_dim_block: int,
    v_heads_block: int,
    qkvz_elem_size: int,
    ba_elem_size: int,
    num_vectorcore: int,
    ub_bytes: int,
) -> tuple[int, int, int]:
    """Choose balanced (grid_size, rows_per_iter, total_tasks) for Ascend UB & vector cores.

    Each task handles one (row_tile, head_id) slice for Q/K/V/Z, while head_id == 0
    owns all B/A heads for its row tile so different cores never race on sub-32B
    slices of the same B/A output cache line. UB sizing uses the padded power-of-two
    block widths actually allocated by the kernel.
    """
    peak_row_bytes = max(
        max(head_qk_block, v_dim_block) * qkvz_elem_size,
        v_heads_block * ba_elem_size,
    )
    # Reserve 1/_UB_BUDGET_DIVISOR of UB per active tile to leave headroom for
    # double-buffering (multibuffer=True) and address/mask temporaries.
    ub_budget = max(1, ub_bytes // _UB_BUDGET_DIVISOR)
    rows_by_ub = _prev_power_of_2(max(1, ub_budget // max(1, peak_row_bytes)))
    # Target >= _TARGET_TASKS_PER_CORE tasks per core when enough (row, head) work exists
    # to minimize tail waves while keeping row tiles large enough for coalesced bursts.
    rows_by_occ = _prev_power_of_2(
        max(1, (total_rows * num_heads_qk) // max(1, num_vectorcore * _TARGET_TASKS_PER_CORE))
    )
    # Ensure each row tile owns >= 32 bytes of contiguous B/A output across row tiles
    # when num_heads_v * ba_elem_size < 32 bytes.
    ba_row_bytes = max(1, num_heads_v * ba_elem_size)
    min_rows_for_ba = triton.next_power_of_2(triton.cdiv(_MIN_CACHELINE_BYTES, ba_row_bytes))
    rows_per_iter = max(rows_by_occ, min_rows_for_ba)
    rows_per_iter = min(rows_by_ub, rows_per_iter, triton.next_power_of_2(total_rows), MAX_ROWS_PER_ITER)
    num_row_tiles = triton.cdiv(total_rows, rows_per_iter)
    total_tasks = num_row_tiles * num_heads_qk
    grid_size = min(num_vectorcore, total_tasks)
    return grid_size, rows_per_iter, total_tasks


@triton.jit(do_not_specialize=["total_rows", "total_tasks", "qkvz_row_stride", "ba_row_stride"])
def fused_qkvzba_split_reshape_cat_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
    total_rows,
    total_tasks,
    qkvz_row_stride,
    ba_row_stride,
    ROWS_PER_ITER: tl.constexpr,
    HEAD_QK_BLOCK: tl.constexpr,
    V_DIM_BLOCK: tl.constexpr,
    V_HEADS_BLOCK: tl.constexpr,
):
    """
    Fused kernel to split and reshape mixed QKVZ and BA tensors.

    This kernel performs the following transformations:
    - Input mixed_qkvz: [num_tokens, num_heads_qk * (Q + K + V + Z)] where each
      head block contains [Q(HEAD_QK), K(HEAD_QK), V(V_DIM_PER_QK), Z(V_DIM_PER_QK)]
    - Input mixed_ba: [num_tokens, num_heads_qk * (B + A)] where each head block
      contains [B(V_HEADS_PER_QK), A(V_HEADS_PER_QK)]
    - Output mixed_qkv: [num_tokens, Q_all | K_all | V_all] concatenated by type
    - Output z: [num_tokens, num_heads_v, head_v]
    - Output b, a: [num_tokens, num_heads_v]
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    V_HEADS_PER_QK: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK
    V_DIM_PER_QK: tl.constexpr = V_HEADS_PER_QK * HEAD_V
    QKVZ_DIM_T: tl.constexpr = HEAD_QK * 2 + V_DIM_PER_QK * 2
    BA_DIM_T: tl.constexpr = V_HEADS_PER_QK * 2

    Q_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    K_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    QKV_ROW_STRIDE: tl.constexpr = Q_TOTAL + K_TOTAL + NUM_HEADS_V * HEAD_V
    Z_ROW_STRIDE: tl.constexpr = NUM_HEADS_V * HEAD_V
    BA_OUT_ROW_STRIDE: tl.constexpr = NUM_HEADS_V

    HAS_QK_MASK: tl.constexpr = HEAD_QK != HEAD_QK_BLOCK
    HAS_V_MASK: tl.constexpr = V_DIM_PER_QK != V_DIM_BLOCK
    HAS_BA_MASK: tl.constexpr = V_HEADS_PER_QK != V_HEADS_BLOCK

    # Balanced contiguous range of (row_tile, head_id) tasks per core preserves
    # L2 locality across heads of the same row tile while saturating all cores.
    base_tasks = total_tasks // num_progs
    rem_tasks = total_tasks % num_progs
    task_start = pid * base_tasks + tl.minimum(pid, rem_tasks)
    task_count = base_tasks + tl.where(pid < rem_tasks, 1, 0)

    r_range = tl.arange(0, ROWS_PER_ITER)
    r_range_i64 = r_range.to(tl.int64)
    q_range = tl.arange(0, HEAD_QK_BLOCK)
    v_range = tl.arange(0, V_DIM_BLOCK)
    b_range = tl.arange(0, V_HEADS_BLOCK)

    qkvz_stride_i64 = qkvz_row_stride.to(tl.int64)
    ba_stride_i64 = ba_row_stride.to(tl.int64)
    r_qkvz = r_range_i64[:, None] * qkvz_stride_i64
    r_qkv = r_range_i64[:, None] * QKV_ROW_STRIDE
    r_z = r_range_i64[:, None] * Z_ROW_STRIDE
    r_ba_in = r_range_i64[:, None] * ba_stride_i64
    r_ba_out = r_range_i64[:, None] * BA_OUT_ROW_STRIDE

    for idx in tl.range(task_count):
        task_id = task_start + idx
        row_tile = task_id // NUM_HEADS_QK
        head_id = task_id % NUM_HEADS_QK

        row_start = row_tile * ROWS_PER_ITER
        row_mask = (row_start + r_range) < total_rows

        # 64-bit scalar base row offset prevents int32 overflow on long prefills
        # and large row-strided views.
        row_start_i64 = row_start.to(tl.int64)
        src_qkvz_base = mixed_qkvz + row_start_i64 * qkvz_stride_i64 + head_id * QKVZ_DIM_T
        dst_qkv_base = mixed_qkv + row_start_i64 * QKV_ROW_STRIDE
        dst_z_base = z + row_start_i64 * Z_ROW_STRIDE + head_id * V_DIM_PER_QK

        # ----- Q and K Extraction (mask scoped to Q/K to minimize live UB) -----
        if HAS_QK_MASK:
            q_mask = row_mask[:, None] & (q_range[None, :] < HEAD_QK)
        else:
            q_mask = row_mask[:, None]
        q_data = tl.load(src_qkvz_base + r_qkvz + q_range[None, :], mask=q_mask)
        tl.store(dst_qkv_base + r_qkv + head_id * HEAD_QK + q_range[None, :], q_data, mask=q_mask)

        k_data = tl.load(src_qkvz_base + r_qkvz + HEAD_QK + q_range[None, :], mask=q_mask)
        tl.store(dst_qkv_base + r_qkv + Q_TOTAL + head_id * HEAD_QK + q_range[None, :], k_data, mask=q_mask)

        # ----- V and Z Extraction (mask scoped to V/Z) -----
        if HAS_V_MASK:
            v_mask = row_mask[:, None] & (v_range[None, :] < V_DIM_PER_QK)
        else:
            v_mask = row_mask[:, None]
        v_data = tl.load(src_qkvz_base + r_qkvz + HEAD_QK * 2 + v_range[None, :], mask=v_mask)
        tl.store(
            dst_qkv_base + r_qkv + Q_TOTAL + K_TOTAL + head_id * V_DIM_PER_QK + v_range[None, :],
            v_data,
            mask=v_mask,
        )

        z_data = tl.load(src_qkvz_base + r_qkvz + HEAD_QK * 2 + V_DIM_PER_QK + v_range[None, :], mask=v_mask)
        tl.store(dst_z_base + r_z + v_range[None, :], z_data, mask=v_mask)

        # ----- B and A Extraction -----
        # Only head_id == 0 writes the full row tile's B/A outputs so neighboring
        # cores never concurrently write sub-32B slices into the same cache line.
        if head_id == 0:
            if HAS_BA_MASK:
                ba_mask = row_mask[:, None] & (b_range[None, :] < V_HEADS_PER_QK)
            else:
                ba_mask = row_mask[:, None]
            src_ba_row = mixed_ba + row_start_i64 * ba_stride_i64
            dst_b_row = b + row_start_i64 * BA_OUT_ROW_STRIDE
            dst_a_row = a + row_start_i64 * BA_OUT_ROW_STRIDE
            for h_ba in range(NUM_HEADS_QK):
                src_ba_h = src_ba_row + h_ba * BA_DIM_T
                b_data = tl.load(src_ba_h + r_ba_in + b_range[None, :], mask=ba_mask)
                tl.store(dst_b_row + h_ba * V_HEADS_PER_QK + r_ba_out + b_range[None, :], b_data, mask=ba_mask)

                a_data = tl.load(src_ba_h + V_HEADS_PER_QK + r_ba_in + b_range[None, :], mask=ba_mask)
                tl.store(dst_a_row + h_ba * V_HEADS_PER_QK + r_ba_out + b_range[None, :], a_data, mask=ba_mask)


def fused_qkvzba_split_reshape_cat(
    mixed_qkvz,
    mixed_ba,
    num_heads_qk,
    num_heads_v,
    head_qk,
    head_v,
):
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError(
            f"mixed_qkvz and mixed_ba must be 2D tensors, got shapes {tuple(mixed_qkvz.shape)} and "
            f"{tuple(mixed_ba.shape)}."
        )
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError(
            f"mixed_qkvz and mixed_ba row counts must match, got {mixed_qkvz.shape[0]} and {mixed_ba.shape[0]}."
        )
    if mixed_qkvz.device != mixed_ba.device:
        raise ValueError(
            f"mixed_qkvz and mixed_ba must be on the same device, got {mixed_qkvz.device} and {mixed_ba.device}."
        )
    if num_heads_qk <= 0 or num_heads_v <= 0 or head_qk <= 0 or head_v <= 0:
        raise ValueError(
            f"Head counts and dimensions must be positive, got num_heads_qk={num_heads_qk}, "
            f"num_heads_v={num_heads_v}, head_qk={head_qk}, head_v={head_v}."
        )
    if num_heads_v % num_heads_qk != 0:
        raise ValueError(f"num_heads_v ({num_heads_v}) must be divisible by num_heads_qk ({num_heads_qk}).")

    v_heads_per_qk = num_heads_v // num_heads_qk
    v_dim_per_qk = v_heads_per_qk * head_v
    expected_qkvz_dim = num_heads_qk * (head_qk * 2 + v_dim_per_qk * 2)
    expected_ba_dim = num_heads_v * 2
    if mixed_qkvz.shape[1] != expected_qkvz_dim:
        raise ValueError(f"mixed_qkvz last dimension must be {expected_qkvz_dim}, got {mixed_qkvz.shape[1]}.")
    if mixed_ba.shape[1] != expected_ba_dim:
        raise ValueError(f"mixed_ba last dimension must be {expected_ba_dim}, got {mixed_ba.shape[1]}.")

    if mixed_qkvz.stride(-1) != 1:
        mixed_qkvz = mixed_qkvz.contiguous()
    if mixed_ba.stride(-1) != 1:
        mixed_ba = mixed_ba.contiguous()

    total_rows = mixed_qkvz.shape[0]
    qkv_dim = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    mixed_qkv = torch.empty(
        [total_rows, qkv_dim],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    z = torch.empty(
        [total_rows, num_heads_v, head_v],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        [total_rows, num_heads_v],
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty(
        [total_rows, num_heads_v],
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )

    if total_rows == 0:
        return mixed_qkv, z, b, a

    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()
    ub_bytes = get_ub_size_bytes()

    head_qk_block = triton.next_power_of_2(head_qk)
    v_dim_block = triton.next_power_of_2(v_dim_per_qk)
    v_heads_block = triton.next_power_of_2(v_heads_per_qk)

    grid_size, rows_per_iter, total_tasks = _select_qkvzba_tiling(
        total_rows=total_rows,
        num_heads_qk=num_heads_qk,
        num_heads_v=num_heads_v,
        head_qk_block=head_qk_block,
        v_dim_block=v_dim_block,
        v_heads_block=v_heads_block,
        qkvz_elem_size=mixed_qkvz.element_size(),
        ba_elem_size=mixed_ba.element_size(),
        num_vectorcore=num_vectorcore,
        ub_bytes=ub_bytes,
    )

    # Use actual input row strides when the inner dimension is contiguous so
    # row-strided views avoid an unnecessary copy in the hot path.
    qkvz_row_stride = mixed_qkvz.stride(0)
    ba_row_stride = mixed_ba.stride(0)

    grid = (grid_size,)
    fused_qkvzba_split_reshape_cat_kernel[grid](
        mixed_qkv=mixed_qkv,
        z=z,
        b=b,
        a=a,
        mixed_qkvz=mixed_qkvz,
        mixed_ba=mixed_ba,
        NUM_HEADS_QK=num_heads_qk,
        NUM_HEADS_V=num_heads_v,
        HEAD_QK=head_qk,
        HEAD_V=head_v,
        total_rows=total_rows,
        total_tasks=total_tasks,
        qkvz_row_stride=qkvz_row_stride,
        ba_row_stride=ba_row_stride,
        ROWS_PER_ITER=rows_per_iter,
        HEAD_QK_BLOCK=head_qk_block,
        V_DIM_BLOCK=v_dim_block,
        V_HEADS_BLOCK=v_heads_block,
        multibuffer=True,
    )
    return mixed_qkv, z, b, a
