# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Write A3 NoPE INT8 keys and their four FP32 scales directly into packed cache slots."""

from __future__ import annotations

import torch
import torch_npu
from vllm.triton_utils import tl, triton

# Each program scans later slots in 64-entry chunks for last-write-wins. Cap the
# quadratic scan at 16 chunks per row (1,023 later slots), with 64 live entries.
_MAX_STORE_NOPE_ROWS = 1024
_NOPE_KEY_DIM = 512
_NOPE_SCALE_BYTES = 16
_NOPE_PACKED_DIM = _NOPE_KEY_DIM + _NOPE_SCALE_BYTES
_ROW_MAJOR_FORMATS = (0, 2)  # ACL_FORMAT_NCHW, ACL_FORMAT_ND


@triton.jit(do_not_specialize=["num_rows", "cache_rows"])
def _store_nope(keys, scales, slots, cache, num_rows, cache_rows):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    if (slot >= 0) & (slot < cache_rows):
        # Preserve scatter_nd_update last-write-wins order if duplicate valid slots appear
        # anywhere in (row, num_rows), avoiding concurrent write races with zero host sync.
        offs = tl.arange(0, 64)
        dup_count = tl.sum(tl.zeros((64,), dtype=tl.int32), axis=0)
        base = row + 1
        while base < num_rows:
            idx = base + offs
            later_mask = idx < num_rows
            later_slots = tl.load(slots + idx, mask=later_mask, other=-1).to(tl.int64)
            dup_count = dup_count + tl.sum(((later_slots == slot) & later_mask).to(tl.int32), axis=0)
            base += 64
        if dup_count == 0:
            word = tl.arange(0, 256)
            key_word = tl.load(keys + row * 128 + tl.minimum(word, 127))
            scale_word = tl.load(scales + row * 4 + tl.minimum(tl.maximum(word - 128, 0), 3))
            packed = tl.where(word < 128, key_word, scale_word)
            tl.store(cache + slot * 132 + word, packed, mask=word < 132)


def try_store_nope_packed_c8(
    keys: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> bool:
    """Write complete packed rows, or let the caller use the stock scatter."""
    if torch.compiler.is_compiling():
        return False
    device = keys.device
    buffers = (keys, scales, cache)
    tensors = (*buffers, slots)
    if device.type != "npu" or any(t.device != device or not t.is_contiguous() for t in tensors):
        return False
    if (
        any(t.dtype != torch.int8 or t.ndim == 0 for t in buffers)
        or keys.shape[-1] != _NOPE_KEY_DIM
        or scales.shape[-1] != _NOPE_SCALE_BYTES
        or cache.numel() % _NOPE_PACKED_DIM
        or slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        return False

    rows = keys.numel() // _NOPE_KEY_DIM
    cache_rows = cache.numel() // _NOPE_PACKED_DIM
    if (
        not cache_rows
        or not 1 <= rows <= _MAX_STORE_NOPE_ROWS
        or scales.numel() != rows * _NOPE_SCALE_BYTES
        or slots.numel() < rows
    ):
        return False
    if any(torch_npu.get_npu_format(t) not in _ROW_MAJOR_FORMATS for t in tensors):
        return False

    spans = [(t.data_ptr(), t.numel() * t.element_size()) for t in tensors]
    if any(ptr % 4 or t.storage_offset() % 4 for (ptr, _), t in zip(spans, buffers)):
        return False
    cache_ptr, cache_bytes = spans[2]
    if any(ptr < cache_ptr + cache_bytes and cache_ptr < ptr + size for ptr, size in (*spans[:2], spans[3])):
        return False

    # Flatten first: contiguous singleton dimensions can have arbitrary outer strides.
    keys_i32, scales_i32, cache_i32 = (t.view(-1).view(torch.int32) for t in buffers)
    with torch_npu.npu.device(device):
        _store_nope[(rows,)](keys_i32, scales_i32, slots, cache_i32, rows, cache_rows)
    return True
