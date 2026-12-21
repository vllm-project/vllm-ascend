# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode private pair79 Host/UVA tables on Atlas A2."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.models.deepseek_v41.engram.pair79 import DICT_SIZE, MASK_OFFSET, PICK_OFFSET, ROW_BYTES
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_ROW_BYTES = tl.constexpr(ROW_BYTES)
_TABLE_ELEMENTS = tl.constexpr(2 * DICT_SIZE)
_MASK_OFFSET = tl.constexpr(MASK_OFFSET)
_PICK_OFFSET = tl.constexpr(PICK_OFFSET)


@triton.jit
def _fetch_row(
    ptrs, ids_ptr, row, start, end, STRIDE: tl.constexpr, FIRST: tl.constexpr, HEADS: tl.constexpr, PAD: tl.constexpr
):
    token = row // HEADS
    head = row % HEADS
    index = tl.load(ids_ptr + token * STRIDE + FIRST + head).to(tl.int64)
    owned = (index >= start) & (index < end)
    # A private HostUvaBuffer is one continuous mapping. Widen before
    # multiplying by the row size since a shard can exceed 4 GiB.
    local = tl.where(owned, index - start, 0)
    address = tl.load(ptrs) + local * _ROW_BYTES
    words = address.to(tl.pointer_type(tl.uint16))
    lane = tl.arange(0, 128)
    packed = tl.load(words + lane, mask=lane < _ROW_BYTES // 2, other=0).to(tl.int16, bitcast=True)
    return packed, owned, (token * PAD + head) * 256


@triton.jit
def _decode_row(table, output_ptr, packed, owned, offset, col, lane, mask, pick):
    # Pairs j and j+64 share a word. Bits 0..11 belong to j, bits
    # 12..15 hold the low nibble of j+64. The next 64 bytes supply
    # its middle eight bits. Both halves use the same high-bit plane.
    # Middle bytes, high bits and FP16 scales start at halfword
    # offsets 64, 96 and 104. The selectors align each byte or bit.
    word = tl.gather(packed, lane, axis=0)
    middle = tl.gather(packed, 64 + (lane >> 1), axis=0)
    mid = ((middle * pick) >> tl.full((), 4, tl.int16)) & 0xFF0
    top = tl.gather(packed, 96 + (col >> 5), axis=0)
    low = tl.where(col < 128, word & 0xFFF, ((word >> tl.full((), 12, tl.int16)) & 15) | mid)
    code = low | (((top * mask) >> tl.full((), 3, tl.int16)) & 0x1000)
    value = tl.gather(table, (code & 0x1FFF).to(tl.int32) * 2 + (col & 1), axis=0)
    scale = tl.gather(packed, 104 + (col >> 5), axis=0).to(tl.float16, bitcast=True)
    result = (value * scale).to(tl.float32).to(tl.bfloat16)
    tl.store(output_ptr + offset + col, tl.where(owned, result, 0.0))


@triton.jit(do_not_specialize=["rows"])
def _lookup_pair79_kernel(
    ptrs,
    lut_ptr,
    ids_ptr,
    output_ptr,
    rows,
    start,
    end,
    STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
    HEADS: tl.constexpr,
    PAD: tl.constexpr,
    CORES: tl.constexpr,
    UNROLL: tl.constexpr,
    SINGLE: tl.constexpr,
):
    # Reuse the on-chip dictionary and its two precomputed bit selectors.
    table = tl.load(lut_ptr + tl.arange(0, _TABLE_ELEMENTS))
    col = tl.arange(0, 256)
    lane = (col >> 1) & 63
    mask = tl.load(lut_ptr + _MASK_OFFSET + col).to(tl.int16, bitcast=True)
    pick = tl.load(lut_ptr + _PICK_OFFSET + col).to(tl.int16, bitcast=True)
    pid = tl.program_id(0)
    first_tail = 0
    if UNROLL > 1:
        first_tail = (rows // (CORES * UNROLL)) * (CORES * UNROLL)
        for group in range(pid, first_tail, CORES * UNROLL):
            # Issue the independent UVA loads before decoding this group.
            fetched = ()  # type: tuple[tuple[tl.tensor, tl.tensor, tl.tensor], ...]
            for j in tl.static_range(UNROLL):
                fetched += (_fetch_row(ptrs, ids_ptr, group + j * CORES, start, end, STRIDE, FIRST, HEADS, PAD),)
            for j in tl.static_range(UNROLL):
                packed, owned, offset = fetched[j]
                _decode_row(table, output_ptr, packed, owned, offset, col, lane, mask, pick)
    if SINGLE:
        packed, owned, offset = _fetch_row(ptrs, ids_ptr, pid, start, end, STRIDE, FIRST, HEADS, PAD)
        _decode_row(table, output_ptr, packed, owned, offset, col, lane, mask, pick)
    else:
        for row in range(first_tail + pid, rows, CORES):
            packed, owned, offset = _fetch_row(ptrs, ids_ptr, row, start, end, STRIDE, FIRST, HEADS, PAD)
            _decode_row(table, output_ptr, packed, owned, offset, col, lane, mask, pick)


def lookup_pair79(
    buf: HostUvaBuffer,
    lut: torch.Tensor,
    ids: torch.Tensor,
    *,
    head_start: int,
    local_heads: int,
    pad_heads: int,
    output: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """Write BF16 local heads in place. Out-of-shard IDs write +0, padding is untouched."""
    if ids.ndim != 2 or ids.stride(1) != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("pair79 expects 2-D INT32 or INT64 IDs with unit inner stride")
    if not (head_start >= 0 and 0 < local_heads <= pad_heads and head_start + local_heads <= ids.size(1)):
        raise ValueError("Invalid pair79 head slice")
    if not isinstance(buf, HostUvaBuffer) or buf.tensor is None or buf.ptrs is None:
        raise ValueError("pair79 requires a live private HostUvaBuffer")
    if (
        not 0 <= vocab_start < vocab_end
        or buf.tensor.shape != (vocab_end - vocab_start, ROW_BYTES)
        or buf.tensor.dtype != torch.uint8
        or not buf.tensor.is_contiguous()
    ):
        raise ValueError("Invalid pair79 host table or shard range")
    if ids.device.type != "npu" or not (ids.device == output.device == buf.ptrs.device == lut.device):
        raise ValueError("pair79 tensors must share an NPU")
    if lut.shape != (DICT_SIZE, 2) or lut.dtype != torch.float16 or not lut.is_contiguous():
        raise ValueError("Invalid pair79 dictionary")
    if output.shape != (ids.size(0) * pad_heads, 256) or output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("pair79 expects contiguous BF16 output of shape [tokens * pad_heads, 256]")
    if ids.size(0) * max(ids.stride(0), pad_heads * 256) >= 2**31:
        raise ValueError("pair79 ID or output offsets exceed the 32-bit kernel layout")
    rows = ids.size(0) * local_heads
    if rows == 0:
        return output
    init_device_properties_triton()
    cores = get_vectorcore_num()
    # Keep the A2 tuning threshold of three full six-row groups per core.
    unroll = 6 if rows >= cores * 6 * 3 else (4 if rows >= cores * 4 else 1)
    _lookup_pair79_kernel[(min(rows, cores),)](
        buf.ptrs,
        lut,
        ids,
        output,
        rows,
        vocab_start,
        vocab_end,
        STRIDE=ids.stride(0),
        FIRST=head_start,
        HEADS=local_heads,
        PAD=pad_heads,
        CORES=cores,
        UNROLL=unroll,
        SINGLE=rows <= cores,
        num_warps=4,
    )
    return output
