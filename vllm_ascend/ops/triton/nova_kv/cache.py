# SPDX-License-Identifier: Apache-2.0
"""Access planar vector codes and scales using the allocator's physical page stride."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _write_vector(
    CODES,
    RMS,
    SLOTS,
    CODE_ADDR,
    SCALE_ADDR,
    H: tl.constexpr,
    N: tl.constexpr,
    PAGE: tl.constexpr,
    CS: tl.constexpr,
    SS: tl.constexpr,
    S: tl.constexpr,
    INDEX: tl.constexpr,
    CLEAR_LAST: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + row).to(tl.int64)
    if slot >= 0:
        page, offset = slot // PAGE, (slot % PAGE).to(tl.int32)
        # Compute byte addresses in int64 before casting to avoid large-offset truncation.
        codes = (CODE_ADDR + page * CS).to(tl.pointer_type(tl.uint8))
        scales = (SCALE_ADDR + page * SS).to(tl.pointer_type(tl.bfloat16))
        g = tl.arange(0, N)
        tl.store(codes + (head * N + g) * PAGE + offset, tl.load(CODES + (row * H + head) * N + g))
        tl.store(scales + (head * S + INDEX) * PAGE + offset, tl.load(RMS + row * H + head))
        if CLEAR_LAST:
            tl.store(scales + (head * S + S - 1) * PAGE + offset, 0.0)


def write_vector(plane, scales, slots, codes, rms, index, *, clear_last=False):
    rows, heads, groups = codes.shape
    if slots.numel() != rows or not slots.is_contiguous() or rms.shape != (rows, heads):
        raise ValueError("Expected one contiguous slot per token and one RMS per vector")
    if plane.shape[1:3] != (heads, groups) or not 0 <= index < scales.shape[2] - int(clear_last):
        raise ValueError("Invalid NOVA-KV cache component")
    if rows:
        _write_vector[(rows, heads)](
            codes,
            rms,
            slots,
            plane.data_ptr(),
            scales.data_ptr(),
            heads,
            groups,
            plane.shape[-1],
            plane.stride(0),
            scales.stride(0) * 2,
            scales.shape[2],
            index,
            clear_last,
            compile_mode="simd",
            num_stages=1,
            enable_auto_bind_sub_block=False,
        )


@triton.jit
def _read_vector(
    CODE_ADDR,
    SCALE_ADDR,
    TABLE,
    BOOK,
    OUT,
    START,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    CS: tl.constexpr,
    SS: tl.constexpr,
    S: tl.constexpr,
    INDEX: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    pos = START + row
    page = tl.load(TABLE + pos // PAGE).to(tl.int64)
    lane = tl.arange(0, D)
    base = head * (D // 4) + lane // 4
    codes = (CODE_ADDR + page * CS).to(tl.pointer_type(tl.uint8))
    scales = (SCALE_ADDR + page * SS).to(tl.pointer_type(tl.bfloat16))
    code = tl.load(codes + base * PAGE + pos % PAGE).to(tl.int32)
    scale = tl.load(scales + (head * S + INDEX) * PAGE + pos % PAGE).to(tl.float32)
    value = tl.load(BOOK + (base * 256 + code) * 4 + lane % 4).to(tl.float32)
    tl.store(OUT + (row * H + head) * D + lane, value * scale)


def read_vector(plane, scales, table, centers, index, start, stop):
    """Decode only the requested prefix tile, in the transformed space."""
    _, heads, groups, page = plane.shape
    if table.ndim != 1 or start < 0 or stop <= start or stop > table.numel() * page:
        raise ValueError("Invalid NOVA-KV history interval")
    if centers.shape != (heads, groups, 256, 4) or not 0 <= index < scales.shape[2]:
        raise ValueError("Invalid NOVA-KV history layout")
    output = torch.empty((stop - start, heads, groups * 4), device=plane.device, dtype=torch.bfloat16)
    _read_vector[(stop - start, heads)](
        plane.data_ptr(),
        scales.data_ptr(),
        table.contiguous(),
        centers,
        output,
        start,
        heads,
        groups * 4,
        page,
        plane.stride(0),
        scales.stride(0) * 2,
        scales.shape[2],
        index,
        compile_mode="simd",
        num_stages=1,
        enable_auto_bind_sub_block=False,
    )
    return output
