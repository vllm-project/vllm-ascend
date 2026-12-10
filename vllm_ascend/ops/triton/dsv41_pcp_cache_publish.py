# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental DSV4.1 PCP rank-major packet to native paged-cache publication.

Copies BF16 KV, INT8 K and FP16 scale without arithmetic or intermediate rows.
Uses distinct KV/Index slot maps and real cache page/row strides; negative slots
are skipped. One launch replaces restore, unpack clones and three scatters.
"""

import torch
from vllm.triton_utils import tl, triton

DEFAULT_PROGRAMS = 128


@triton.jit
def _publish_rows(
    packet_ptr,
    packet16_ptr,
    restore_ptr,
    kv_slots_ptr,
    k_slots_ptr,
    kv_ptr,
    key_ptr,
    scale_ptr,
    num_rows,
    gathered_rows,
    packet_stride,
    packet16_stride,
    kv_pages,
    kv_rows,
    key_pages,
    key_rows,
    scale_pages,
    scale_rows,
    kv_page_stride,
    kv_row_stride,
    key_page_stride,
    key_row_stride,
    scale_page_stride,
    scale_row_stride,
    HEAD_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_KEY: tl.constexpr,
):
    kv_cols = tl.arange(0, BLOCK_KV)
    key_cols = tl.arange(0, BLOCK_KEY)
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        source = tl.load(restore_ptr + row).to(tl.int64)
        source_valid = (source >= 0) & (source < gathered_rows)
        kv_page = tl.load(kv_slots_ptr + row * 2).to(tl.int64)
        kv_row = tl.load(kv_slots_ptr + row * 2 + 1).to(tl.int64)
        k_page = tl.load(k_slots_ptr + row * 2).to(tl.int64)
        k_row = tl.load(k_slots_ptr + row * 2 + 1).to(tl.int64)
        valid_kv = source_valid & (kv_page >= 0) & (kv_page < kv_pages) & (kv_row >= 0) & (kv_row < kv_rows)
        valid_key = source_valid & (k_page >= 0) & (k_page < key_pages) & (k_row >= 0) & (k_row < key_rows)
        valid_scale = source_valid & (k_page >= 0) & (k_page < scale_pages) & (k_row >= 0) & (k_row < scale_rows)
        kv = tl.load(packet16_ptr + source * packet16_stride + kv_cols, mask=valid_kv & (kv_cols < HEAD_DIM), other=0)
        key = tl.load(
            packet_ptr + source * packet_stride + HEAD_DIM * 2 + key_cols,
            mask=valid_key & (key_cols < INDEX_DIM),
            other=0,
        )
        scale_bits = tl.load(
            packet16_ptr + source * packet16_stride + HEAD_DIM + INDEX_DIM // 2, mask=valid_scale, other=0
        )
        scale = scale_bits.to(tl.uint16, bitcast=True).to(tl.float16, bitcast=True)
        tl.store(
            kv_ptr + kv_page * kv_page_stride + kv_row * kv_row_stride + kv_cols,
            kv,
            mask=valid_kv & (kv_cols < HEAD_DIM),
        )
        tl.store(
            key_ptr + k_page * key_page_stride + k_row * key_row_stride + key_cols,
            key.to(tl.int8, bitcast=True),
            mask=valid_key & (key_cols < INDEX_DIM),
        )
        tl.store(scale_ptr + k_page * scale_page_stride + k_row * scale_row_stride, scale, mask=valid_scale)


def publish_gathered_rows(packet, restore, kv_slots, index_slots, caches, *, programs=DEFAULT_PROGRAMS):
    """Read gathered rank-major packets and write three paged cache planes.

    Existing byte layout is preserved: BF16 KV, INT8 K, FP16 scale per row.
    Mutates caches only. Valid destination slots must be unique, as for scatter.
    No device values are copied to the host. This operator targets A2/A3.
    Valid slots must be unique; active cache planes and input must not overlap.
    """
    if len(caches) != 3:
        raise ValueError("Expected three cache planes")
    kv, key, scale = caches
    if any(value.ndim != 4 or value.shape[2] != 1 for value in caches):
        raise ValueError("Expected KV/K/scale caches [pages, rows, 1, width]")
    if (kv.dtype, key.dtype, scale.dtype) != (torch.bfloat16, torch.int8, torch.float16) or scale.shape[-1] != 1:
        raise ValueError("Only native BF16/INT8/FP16 cache layout is supported")
    head_dim, index_dim = kv.shape[-1], key.shape[-1]
    if index_dim % 2:
        raise ValueError("Experimental publisher requires an even Index K width")
    if packet.dtype != torch.uint8 or packet.ndim != 2 or not packet.is_contiguous():
        raise ValueError("Expected contiguous UINT8 gathered packet rows")
    if packet.shape[1] != head_dim * 2 + index_dim + 2:
        raise ValueError("Incompatible packet width")
    if restore.dtype != torch.int64 or restore.ndim != 1 or not restore.is_contiguous():
        raise ValueError("Expected contiguous INT64 restore map")
    for slots in (kv_slots, index_slots):
        if (
            slots.dtype not in (torch.int32, torch.int64)
            or slots.shape != (restore.numel(), 2)
            or not slots.is_contiguous()
        ):
            raise ValueError("Expected contiguous [global rows, 2] slots")
    if any(value.device != packet.device for value in (restore, kv_slots, index_slots, *caches)):
        raise ValueError("All inputs must be on the same device")
    if any(value.stride(-1) != 1 for value in caches) or programs < 1:
        raise ValueError("Expected dense feature dimensions and positive program count")
    if not restore.numel():
        return
    # A supported BF16 tensor view supplies 16-bit storage loads without numeric
    # conversion. Scale bits are reinterpreted inside the kernel, never cast.
    packet16 = packet.view(torch.bfloat16)
    _publish_rows[(min(programs, restore.numel()),)](
        packet,
        packet16,
        restore,
        kv_slots,
        index_slots,
        kv,
        key,
        scale,
        restore.numel(),
        packet.shape[0],
        packet.stride(0),
        packet16.stride(0),
        kv.shape[0],
        kv.shape[1],
        key.shape[0],
        key.shape[1],
        scale.shape[0],
        scale.shape[1],
        kv.stride(0),
        kv.stride(1),
        key.stride(0),
        key.stride(1),
        scale.stride(0),
        scale.stride(1),
        head_dim,
        index_dim,
        triton.next_power_of_2(head_dim),
        triton.next_power_of_2(index_dim),
    )
