# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import math

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op, vllm_lib

from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Ascend NPU MTE2/MTE3 DMA burst alignment, BiSheng 3D UB inner-axis slice padding
# granularity, and global-memory cache-line write-ownership unit (bytes).
# Concurrent vector cores must never write to the same 32-byte global-memory line.
_ASCEND_DMA_ALIGN_BYTES = 32
# Cap the conservative 32-byte-padded QKVZ + BA UB working-set estimate at 3/4 of
# physical UB (144 KB on 192 KB Ascend 910B/A3 UB), leaving 1/4 UB (48 KB) headroom
# for row masks, pointer offsets, and BiSheng compiler temporaries.
_UB_SAFE_BUDGET_NUM = 3
_UB_SAFE_BUDGET_DEN = 4
# Empirical vector-core MTE throughput knee on Ascend 910B:
# 2-to-4-row full-row bursts achieve >1.0 TB/s effective bandwidth
# on tested large working sets while bounding tail-row mask padding.
_MAX_ROWS_PER_ITER = 4
# Small-batch head-splitting threshold (1..8 tokens, decode / speculative verify):
# attempts 32B-aligned head-chunk splitting to expose extra vector-core parallelism
# (e.g. >=4 programs on TP1/TP4 from 1 token; on TP8 with 4-row tiles, 2 programs
# for 1..4 tokens and 4 programs for 5..8 tokens) before full-row tiling takes over.
_SMALL_BATCH_HEAD_SPLIT_MAX_ROWS = 8
# Target minimum head-chunk split factor in the small-batch decode regime so single-
# token decode exposes at least 4 parallel tasks when num_heads_qk >= 4.
_MIN_DECODE_HEAD_CHUNKS = 4
# When QKVZ or BA inner slice offsets/sizes are not multiples of 32 bytes, BiSheng
# materializes unaligned shift/unpack scratch buffers in UB (~16-17x max padded Q/V
# sub-slice bytes measured across A2/A3 compiler targets).
_UNALIGNED_QKVZ_UB_MULTIPLIER = 18
_UNALIGNED_BA_UB_MULTIPLIER = 8


@triton.jit(do_not_specialize=["total_rows", "total_tasks"])
def fused_qkvzba_split_reshape_cat_kernel(
    mixed_qkv_ptr,
    z_ptr,
    b_ptr,
    a_ptr,
    mixed_qkvz_ptr,
    mixed_ba_ptr,
    total_rows,
    total_tasks,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
    HEAD_CHUNK: tl.constexpr,
    ROWS_PER_ITER: tl.constexpr,
    SPLIT_BA_BY_CHUNK: tl.constexpr,
):
    """Fused kernel to split and reshape interleaved GQA QKVZ and BA projections.

    De-interleaves chunks of ``HEAD_CHUNK`` QK head groups in Unified Buffer (UB)
    using ``extract_slice`` with immediate per-slice stores to bound live UB footprint,
    and promotes both row and column index arithmetic to ``int64`` so neither long
    sequences nor ultra-wide rows can overflow ``int32`` pointer offsets.
    """
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    total_rows_i64 = total_rows.to(tl.int64)
    total_tasks_i64 = total_tasks.to(tl.int64)

    V_HEADS_PER_QK: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK
    V_DIM_PER_QK: tl.constexpr = V_HEADS_PER_QK * HEAD_V
    QKVZ_HEAD_DIM: tl.constexpr = HEAD_QK * 2 + V_DIM_PER_QK * 2
    QKVZ_ROW_STRIDE: tl.constexpr = NUM_HEADS_QK * QKVZ_HEAD_DIM
    BA_ROW_STRIDE: tl.constexpr = NUM_HEADS_V * 2

    Q_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    K_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    V_TOTAL: tl.constexpr = NUM_HEADS_V * HEAD_V
    QKV_ROW_STRIDE: tl.constexpr = Q_TOTAL + K_TOTAL + V_TOTAL
    Z_ROW_STRIDE: tl.constexpr = V_TOTAL
    NUM_HEAD_CHUNKS: tl.constexpr = NUM_HEADS_QK // HEAD_CHUNK

    CHUNK_QKVZ_DIM: tl.constexpr = HEAD_CHUNK * QKVZ_HEAD_DIM
    CHUNK_Q_DIM: tl.constexpr = HEAD_CHUNK * HEAD_QK
    CHUNK_V_DIM: tl.constexpr = HEAD_CHUNK * V_DIM_PER_QK
    CHUNK_BA_IN_DIM: tl.constexpr = HEAD_CHUNK * 2 * V_HEADS_PER_QK
    CHUNK_BA_OUT_DIM: tl.constexpr = HEAD_CHUNK * V_HEADS_PER_QK

    tasks_per_prog = total_tasks_i64 // num_progs
    remainder = total_tasks_i64 % num_progs
    task_start = pid * tasks_per_prog + tl.minimum(pid, remainder)
    task_end = task_start + tasks_per_prog + tl.where(pid < remainder, 1, 0)

    row_arange = tl.arange(0, ROWS_PER_ITER).to(tl.int64)
    chunk_qkvz_arange = tl.arange(0, CHUNK_QKVZ_DIM)[None, :]
    chunk_q_arange = tl.arange(0, CHUNK_Q_DIM)[None, :]
    chunk_v_arange = tl.arange(0, CHUNK_V_DIM)[None, :]

    num_head_chunks_i64 = tl.full((), NUM_HEAD_CHUNKS, dtype=tl.int64)
    qkvz_stride_i64 = tl.full((), QKVZ_ROW_STRIDE, dtype=tl.int64)
    qkv_stride_i64 = tl.full((), QKV_ROW_STRIDE, dtype=tl.int64)
    z_stride_i64 = tl.full((), Z_ROW_STRIDE, dtype=tl.int64)
    ba_stride_i64 = tl.full((), BA_ROW_STRIDE, dtype=tl.int64)
    ba_out_stride_i64 = tl.full((), NUM_HEADS_V, dtype=tl.int64)
    q_total_i64 = tl.full((), Q_TOTAL, dtype=tl.int64)
    qk_total_i64 = tl.full((), Q_TOTAL + K_TOTAL, dtype=tl.int64)

    for task_id_i64 in tl.range(task_start, task_end):
        row_tile_id = task_id_i64 // num_head_chunks_i64
        chunk_id_i64 = task_id_i64 - row_tile_id * num_head_chunks_i64
        row_base = row_tile_id * ROWS_PER_ITER
        rows = row_base + row_arange
        row_mask = (rows < total_rows_i64)[:, None]

        src_col_base = chunk_id_i64 * CHUNK_QKVZ_DIM
        qkvz_tile = tl.load(
            mixed_qkvz_ptr + rows[:, None] * qkvz_stride_i64 + src_col_base + chunk_qkvz_arange,
            mask=row_mask,
        ).reshape(ROWS_PER_ITER, HEAD_CHUNK, QKVZ_HEAD_DIM)

        q_dst_base = chunk_id_i64 * CHUNK_Q_DIM
        v_dst_base = chunk_id_i64 * CHUNK_V_DIM
        qkv_row_offsets = rows[:, None] * qkv_stride_i64

        q_tile = extract_slice(
            qkvz_tile,
            offsets=(0, 0, 0),
            sizes=(ROWS_PER_ITER, HEAD_CHUNK, HEAD_QK),
            strides=(1, 1, 1),
        ).reshape(ROWS_PER_ITER, CHUNK_Q_DIM)
        tl.store(mixed_qkv_ptr + qkv_row_offsets + q_dst_base + chunk_q_arange, q_tile, mask=row_mask)

        k_tile = extract_slice(
            qkvz_tile,
            offsets=(0, 0, HEAD_QK),
            sizes=(ROWS_PER_ITER, HEAD_CHUNK, HEAD_QK),
            strides=(1, 1, 1),
        ).reshape(ROWS_PER_ITER, CHUNK_Q_DIM)
        tl.store(mixed_qkv_ptr + qkv_row_offsets + q_total_i64 + q_dst_base + chunk_q_arange, k_tile, mask=row_mask)

        v_tile = extract_slice(
            qkvz_tile,
            offsets=(0, 0, HEAD_QK * 2),
            sizes=(ROWS_PER_ITER, HEAD_CHUNK, V_DIM_PER_QK),
            strides=(1, 1, 1),
        ).reshape(ROWS_PER_ITER, CHUNK_V_DIM)
        tl.store(
            mixed_qkv_ptr + qkv_row_offsets + qk_total_i64 + v_dst_base + chunk_v_arange,
            v_tile,
            mask=row_mask,
        )

        z_tile = extract_slice(
            qkvz_tile,
            offsets=(0, 0, HEAD_QK * 2 + V_DIM_PER_QK),
            sizes=(ROWS_PER_ITER, HEAD_CHUNK, V_DIM_PER_QK),
            strides=(1, 1, 1),
        ).reshape(ROWS_PER_ITER, CHUNK_V_DIM)
        tl.store(z_ptr + rows[:, None] * z_stride_i64 + v_dst_base + chunk_v_arange, z_tile, mask=row_mask)

        if SPLIT_BA_BY_CHUNK:
            # Each head chunk owns a 32-byte-aligned slice of B and A; chunking BA
            # keeps UB bounded even when NUM_HEADS_QK is very large (e.g. 4096+).
            ba_chunk_in = tl.arange(0, CHUNK_BA_IN_DIM)[None, :]
            ba_chunk_out = tl.arange(0, CHUNK_BA_OUT_DIM)[None, :]
            ba_in_base = chunk_id_i64 * CHUNK_BA_IN_DIM
            ba_out_base = chunk_id_i64 * CHUNK_BA_OUT_DIM
            ba_tile = tl.load(
                mixed_ba_ptr + rows[:, None] * ba_stride_i64 + ba_in_base + ba_chunk_in,
                mask=row_mask,
            ).reshape(ROWS_PER_ITER, HEAD_CHUNK, 2 * V_HEADS_PER_QK)

            b_tile = extract_slice(
                ba_tile,
                offsets=(0, 0, 0),
                sizes=(ROWS_PER_ITER, HEAD_CHUNK, V_HEADS_PER_QK),
                strides=(1, 1, 1),
            ).reshape(ROWS_PER_ITER, CHUNK_BA_OUT_DIM)
            ba_out_offsets = rows[:, None] * ba_out_stride_i64 + ba_out_base + ba_chunk_out
            tl.store(b_ptr + ba_out_offsets, b_tile, mask=row_mask)

            a_tile = extract_slice(
                ba_tile,
                offsets=(0, 0, V_HEADS_PER_QK),
                sizes=(ROWS_PER_ITER, HEAD_CHUNK, V_HEADS_PER_QK),
                strides=(1, 1, 1),
            ).reshape(ROWS_PER_ITER, CHUNK_BA_OUT_DIM)
            tl.store(a_ptr + ba_out_offsets, a_tile, mask=row_mask)
        elif chunk_id_i64 == 0:
            # Single-owner coalesced load and UB de-interleave of the full BA row tile
            # for full-row tiles or head chunks whose BA slice is narrower than 32 bytes.
            ba_in_arange = tl.arange(0, BA_ROW_STRIDE)[None, :]
            ba_out_arange = tl.arange(0, NUM_HEADS_V)[None, :]
            ba_tile = tl.load(
                mixed_ba_ptr + rows[:, None] * ba_stride_i64 + ba_in_arange,
                mask=row_mask,
            ).reshape(ROWS_PER_ITER, NUM_HEADS_QK, 2 * V_HEADS_PER_QK)

            b_tile = extract_slice(
                ba_tile,
                offsets=(0, 0, 0),
                sizes=(ROWS_PER_ITER, NUM_HEADS_QK, V_HEADS_PER_QK),
                strides=(1, 1, 1),
            ).reshape(ROWS_PER_ITER, NUM_HEADS_V)
            ba_out_offsets = rows[:, None] * ba_out_stride_i64 + ba_out_arange
            tl.store(b_ptr + ba_out_offsets, b_tile, mask=row_mask)

            a_tile = extract_slice(
                ba_tile,
                offsets=(0, 0, V_HEADS_PER_QK),
                sizes=(ROWS_PER_ITER, NUM_HEADS_QK, V_HEADS_PER_QK),
                strides=(1, 1, 1),
            ).reshape(ROWS_PER_ITER, NUM_HEADS_V)
            tl.store(a_ptr + ba_out_offsets, a_tile, mask=row_mask)


def _align_up_32(num_bytes: int) -> int:
    return ((num_bytes + _ASCEND_DMA_ALIGN_BYTES - 1) // _ASCEND_DMA_ALIGN_BYTES) * _ASCEND_DMA_ALIGN_BYTES


def _aligned_row_multiple(row_bytes: int) -> int:
    return _ASCEND_DMA_ALIGN_BYTES // math.gcd(_ASCEND_DMA_ALIGN_BYTES, row_bytes)


def _estimate_tile_ub_bytes(
    rows_per_iter: int,
    head_chunk: int,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
    qkvz_elem_size: int,
    ba_elem_size: int,
    split_ba_by_chunk: bool,
) -> int:
    """Conservatively bound padded Unified Buffer usage for one kernel tile.

    When inner sub-slice dimensions are multiples of 32 bytes, BiSheng slices in
    place on 32-byte UB boundaries (source 3D tile + active extracted slice).
    When an inner sub-slice offset or width is not 32-byte aligned, BiSheng
    materializes unaligned shift/unpack staging buffers scaling with the largest
    padded sub-slice width.
    """
    v_heads_per_qk = num_heads_v // num_heads_qk
    v_dim_per_qk = v_heads_per_qk * head_v
    qkvz_head_dim = head_qk * 2 + v_dim_per_qk * 2

    q_raw_bytes = head_qk * qkvz_elem_size
    v_raw_bytes = v_dim_per_qk * qkvz_elem_size
    q_padded = _align_up_32(q_raw_bytes)
    v_padded = _align_up_32(v_raw_bytes)
    qkvz_src_padded = _align_up_32(qkvz_head_dim * qkvz_elem_size)

    if q_raw_bytes % _ASCEND_DMA_ALIGN_BYTES == 0 and v_raw_bytes % _ASCEND_DMA_ALIGN_BYTES == 0:
        qkvz_ub = rows_per_iter * head_chunk * (qkvz_src_padded + 2 * max(q_padded, v_padded))
    else:
        qkvz_ub = (
            rows_per_iter
            * head_chunk
            * max(_UNALIGNED_QKVZ_UB_MULTIPLIER * max(q_padded, v_padded), 4 * qkvz_src_padded)
        )

    ba_heads = head_chunk if split_ba_by_chunk else num_heads_qk
    ba_raw_bytes = v_heads_per_qk * ba_elem_size
    ba_padded = _align_up_32(ba_raw_bytes)
    if ba_raw_bytes % _ASCEND_DMA_ALIGN_BYTES == 0:
        ba_ub = rows_per_iter * ba_heads * (_align_up_32(2 * ba_raw_bytes) + 2 * ba_padded)
    else:
        ba_ub = rows_per_iter * ba_heads * (_UNALIGNED_BA_UB_MULTIPLIER * ba_padded)
    return qkvz_ub + ba_ub


def _select_qkvzba_tiling(
    total_rows: int,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
    qkvz_elem_size: int,
    ba_elem_size: int,
    ub_size_bytes: int,
    num_vectorcore: int,
) -> tuple[int, int, int, bool] | None:
    """Select ``(head_chunk, rows_per_iter, max_programs, split_ba_by_chunk)`` or ``None``.

    Returns ``None`` when no tile configuration satisfies both the conservative UB
    budget and 32-byte alignment rules, allowing the caller to fall back cleanly to
    PyTorch. Otherwise selects at most two tile configurations across dynamic token
    counts per model shape while isolating 32-byte GM write ownership across cores.
    """
    v_heads_per_qk = num_heads_v // num_heads_qk
    v_dim_per_qk = v_heads_per_qk * head_v

    qkv_row_bytes = (num_heads_qk * head_qk * 2 + num_heads_v * head_v) * qkvz_elem_size
    z_row_bytes = (num_heads_v * head_v) * qkvz_elem_size
    ba_out_row_bytes = num_heads_v * ba_elem_size

    ub_budget = max(_ASCEND_DMA_ALIGN_BYTES, (ub_size_bytes * _UB_SAFE_BUDGET_NUM) // _UB_SAFE_BUDGET_DEN)
    min_aligned_rows = max(
        _aligned_row_multiple(qkv_row_bytes),
        _aligned_row_multiple(z_row_bytes),
        _aligned_row_multiple(ba_out_row_bytes),
    )
    qkvz_sub_aligned = (head_qk * qkvz_elem_size) % _ASCEND_DMA_ALIGN_BYTES == 0 and (
        v_dim_per_qk * qkvz_elem_size
    ) % _ASCEND_DMA_ALIGN_BYTES == 0

    def _is_qkvz_chunk_32b_aligned(chunk_heads: int) -> bool:
        q_chunk_bytes = chunk_heads * head_qk * qkvz_elem_size
        v_chunk_bytes = chunk_heads * v_dim_per_qk * qkvz_elem_size
        return q_chunk_bytes % _ASCEND_DMA_ALIGN_BYTES == 0 and v_chunk_bytes % _ASCEND_DMA_ALIGN_BYTES == 0

    def _is_ba_chunk_32b_aligned(chunk_heads: int) -> bool:
        return (chunk_heads * v_heads_per_qk * ba_elem_size) % _ASCEND_DMA_ALIGN_BYTES == 0

    def _fits_ub(rows: int, chunk_heads: int, split_ba: bool) -> bool:
        return (
            _estimate_tile_ub_bytes(
                rows_per_iter=rows,
                head_chunk=chunk_heads,
                num_heads_qk=num_heads_qk,
                num_heads_v=num_heads_v,
                head_qk=head_qk,
                head_v=head_v,
                qkvz_elem_size=qkvz_elem_size,
                ba_elem_size=ba_elem_size,
                split_ba_by_chunk=split_ba,
            )
            <= ub_budget
        )

    single_full_row_ub = _estimate_tile_ub_bytes(
        rows_per_iter=1,
        head_chunk=num_heads_qk,
        num_heads_qk=num_heads_qk,
        num_heads_v=num_heads_v,
        head_qk=head_qk,
        head_v=head_v,
        qkvz_elem_size=qkvz_elem_size,
        ba_elem_size=ba_elem_size,
        split_ba_by_chunk=False,
    )

    if single_full_row_ub <= ub_budget:
        # Restrict multi-row tiling to <= _MAX_ROWS_PER_ITER and only when QKVZ
        # inner sub-slices are 32-byte aligned to avoid multi-row repack inflation.
        row_cap = _MAX_ROWS_PER_ITER if qkvz_sub_aligned else 1
        max_rows = min(row_cap, max(1, ub_budget // single_full_row_ub))
        if total_rows <= _SMALL_BATCH_HEAD_SPLIT_MAX_ROWS and num_heads_qk > 1 and min_aligned_rows <= max_rows:
            decode_rows = min_aligned_rows
            max_split_chunk = max(1, num_heads_qk // _MIN_DECODE_HEAD_CHUNKS)
            for cand in range(max_split_chunk, 0, -1):
                if cand < num_heads_qk and num_heads_qk % cand == 0 and _is_qkvz_chunk_32b_aligned(cand):
                    split_ba = _is_ba_chunk_32b_aligned(cand)
                    if _fits_ub(decode_rows, cand, split_ba):
                        return cand, decode_rows, num_vectorcore, split_ba

        pow2_rows = 1 << (max_rows.bit_length() - 1)
        if min_aligned_rows <= max_rows:
            return num_heads_qk, max(pow2_rows, min_aligned_rows), num_vectorcore, False
        # When row_cap / UB cannot hold enough rows to reach a 32-byte row boundary,
        # serialize multi-tile execution onto 1 program to prevent cross-core write races.
        max_progs = 1 if total_rows > pow2_rows else num_vectorcore
        return num_heads_qk, pow2_rows, max_progs, False

    # Wide row exceeding single-row UB budget: search 32B-aligned QK head chunks.
    for cand in range(num_heads_qk - 1, 0, -1):
        if num_heads_qk % cand == 0 and _is_qkvz_chunk_32b_aligned(cand):
            split_ba = _is_ba_chunk_32b_aligned(cand)
            if _fits_ub(1, cand, split_ba):
                max_progs = 1 if (total_rows > 1 and min_aligned_rows > 1 and not split_ba) else num_vectorcore
                return cand, 1, max_progs, split_ba

    return None


def _torch_qkvzba_split_reshape_cat(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch fallback returning fresh non-aliasing contiguous output tensors."""
    total_rows = mixed_qkvz.shape[0]
    v_heads_per_qk = num_heads_v // num_heads_qk
    v_dim_per_qk = v_heads_per_qk * head_v
    qkvz_head_dim = head_qk * 2 + v_dim_per_qk * 2

    qkvz_3d = mixed_qkvz.view(total_rows, num_heads_qk, qkvz_head_dim)
    ba_3d = mixed_ba.view(total_rows, num_heads_qk, v_heads_per_qk * 2)

    q = qkvz_3d[..., :head_qk].reshape(total_rows, num_heads_qk * head_qk)
    k = qkvz_3d[..., head_qk : 2 * head_qk].reshape(total_rows, num_heads_qk * head_qk)
    v = qkvz_3d[..., 2 * head_qk : 2 * head_qk + v_dim_per_qk].reshape(total_rows, num_heads_v * head_v)
    # Use .clone(memory_format=torch.contiguous_format) rather than .contiguous() so
    # single-row / single-head views never alias input storage under the CustomOp schema.
    z = (
        qkvz_3d[..., 2 * head_qk + v_dim_per_qk :]
        .reshape(total_rows, num_heads_v, head_v)
        .clone(memory_format=torch.contiguous_format)
    )
    b = ba_3d[..., :v_heads_per_qk].reshape(total_rows, num_heads_v).clone(memory_format=torch.contiguous_format)
    a = ba_3d[..., v_heads_per_qk:].reshape(total_rows, num_heads_v).clone(memory_format=torch.contiguous_format)
    mixed_qkv = torch.cat((q, k, v), dim=-1)
    return mixed_qkv, z, b, a


def _validate_qkvzba_inputs(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> None:
    if num_heads_qk <= 0 or num_heads_v <= 0 or num_heads_v % num_heads_qk != 0:
        raise ValueError(f"num_heads_v ({num_heads_v}) must be a positive multiple of num_heads_qk ({num_heads_qk}).")
    if head_qk <= 0 or head_v <= 0:
        raise ValueError(f"head_qk ({head_qk}) and head_v ({head_v}) must be positive.")
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError(f"mixed_qkvz and mixed_ba must be 2D tensors, got {mixed_qkvz.ndim}D and {mixed_ba.ndim}D.")
    if mixed_qkvz.device != mixed_ba.device:
        raise ValueError(
            f"mixed_qkvz ({mixed_qkvz.device}) and mixed_ba ({mixed_ba.device}) must be on the same device."
        )
    if mixed_qkvz.dtype not in _SUPPORTED_DTYPES or mixed_ba.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype(s): mixed_qkvz={mixed_qkvz.dtype}, mixed_ba={mixed_ba.dtype}; "
            f"expected one of {_SUPPORTED_DTYPES}."
        )

    v_heads_per_qk = num_heads_v // num_heads_qk
    expected_qkvz_cols = num_heads_qk * (head_qk * 2 + v_heads_per_qk * head_v * 2)
    expected_ba_cols = num_heads_v * 2
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError(
            f"Row count mismatch between mixed_qkvz ({mixed_qkvz.shape[0]}) and mixed_ba ({mixed_ba.shape[0]})."
        )
    if mixed_qkvz.shape[1] != expected_qkvz_cols:
        raise ValueError(f"Expected mixed_qkvz width {expected_qkvz_cols}, got {mixed_qkvz.shape[1]}.")
    if mixed_ba.shape[1] != expected_ba_cols:
        raise ValueError(f"Expected mixed_ba width {expected_ba_cols}, got {mixed_ba.shape[1]}.")


def _fused_qkvzba_split_reshape_cat_fake(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total_rows = mixed_qkvz.shape[0]
    qkv_dim_t = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    return (
        mixed_qkvz.new_empty((total_rows, qkv_dim_t)),
        mixed_qkvz.new_empty((total_rows, num_heads_v, head_v)),
        mixed_ba.new_empty((total_rows, num_heads_v)),
        mixed_ba.new_empty((total_rows, num_heads_v)),
    )


def _fused_qkvzba_split_reshape_cat_cpu(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not mixed_qkvz.is_contiguous():
        mixed_qkvz = mixed_qkvz.contiguous()
    if not mixed_ba.is_contiguous():
        mixed_ba = mixed_ba.contiguous()
    if mixed_qkvz.shape[0] == 0:
        return _fused_qkvzba_split_reshape_cat_fake(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)
    return _torch_qkvzba_split_reshape_cat(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)


def _fused_qkvzba_split_reshape_cat_npu(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not mixed_qkvz.is_contiguous():
        mixed_qkvz = mixed_qkvz.contiguous()
    if not mixed_ba.is_contiguous():
        mixed_ba = mixed_ba.contiguous()

    total_rows = mixed_qkvz.shape[0]
    if total_rows == 0:
        return _fused_qkvzba_split_reshape_cat_fake(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)

    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()
    ub_size_bytes = get_ub_size_bytes()

    tiling = _select_qkvzba_tiling(
        total_rows=total_rows,
        num_heads_qk=num_heads_qk,
        num_heads_v=num_heads_v,
        head_qk=head_qk,
        head_v=head_v,
        qkvz_elem_size=mixed_qkvz.element_size(),
        ba_elem_size=mixed_ba.element_size(),
        ub_size_bytes=ub_size_bytes,
        num_vectorcore=num_vectorcore,
    )
    if tiling is None:
        return _torch_qkvzba_split_reshape_cat(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)

    head_chunk, rows_per_iter, max_progs, split_ba_by_chunk = tiling
    mixed_qkv, z, b, a = _fused_qkvzba_split_reshape_cat_fake(
        mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
    )

    num_row_tiles = triton.cdiv(total_rows, rows_per_iter)
    num_head_chunks = num_heads_qk // head_chunk
    total_tasks = num_row_tiles * num_head_chunks
    grid = (min(max_progs, total_tasks),)

    fused_qkvzba_split_reshape_cat_kernel[grid](
        mixed_qkv,
        z,
        b,
        a,
        mixed_qkvz,
        mixed_ba,
        total_rows,
        total_tasks,
        NUM_HEADS_QK=num_heads_qk,
        NUM_HEADS_V=num_heads_v,
        HEAD_QK=head_qk,
        HEAD_V=head_v,
        HEAD_CHUNK=head_chunk,
        ROWS_PER_ITER=rows_per_iter,
        SPLIT_BA_BY_CHUNK=split_ba_by_chunk,
    )
    return mixed_qkv, z, b, a


direct_register_custom_op(
    op_name="ascend_fused_qkvzba_split_reshape_cat",
    op_func=_fused_qkvzba_split_reshape_cat_npu,
    fake_impl=_fused_qkvzba_split_reshape_cat_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
vllm_lib.impl(
    "ascend_fused_qkvzba_split_reshape_cat",
    _fused_qkvzba_split_reshape_cat_cpu,
    dispatch_key="CPU",
)


def fused_qkvzba_split_reshape_cat(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split and reshape interleaved GQA QKVZ and BA projections on Ascend NPU."""
    _validate_qkvzba_inputs(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)
    return torch.ops.vllm.ascend_fused_qkvzba_split_reshape_cat(
        mixed_qkvz,
        mixed_ba,
        num_heads_qk,
        num_heads_v,
        head_qk,
        head_v,
    )
