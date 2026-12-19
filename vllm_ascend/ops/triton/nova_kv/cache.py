# SPDX-License-Identifier: Apache-2.0
"""Access planar vector codes and scales using the allocator's physical page stride."""

import torch
from vllm.triton_utils import tl, triton


def _validate_planes(plane, scales, index):
    """Validate the two views before passing raw page addresses to Triton."""
    if plane.ndim != 4 or scales.ndim != 4:
        raise ValueError("Invalid NOVA-KV history layout")
    pages, heads, groups, page = plane.shape
    channels = scales.shape[2]
    if (
        page < 1
        or groups not in (64, 128)
        or plane.dtype != torch.uint8
        or scales.dtype != torch.bfloat16
        or plane.device != scales.device
        or scales.shape != (pages, heads, channels, page)
        or not 0 <= index < channels
        or plane.stride()[1:] != (groups * page, page, 1)
        or scales.stride()[1:] != (channels * page, page, 1)
        or plane.stride(0) < heads * groups * page
        or scales.stride(0) < heads * channels * page
    ):
        raise ValueError("Invalid NOVA-KV history layout")


def _validate_history(plane, scales, table, centers, index, start, stop):
    _validate_planes(plane, scales, index)
    _, heads, groups, page = plane.shape
    if table.ndim != 1 or start < 0 or stop <= start or stop > table.numel() * page:
        raise ValueError("Invalid NOVA-KV history interval")
    if (
        table.dtype not in (torch.int32, torch.int64)
        or table.device != plane.device
        or centers.shape != (heads, groups, 256, 4)
        or centers.dtype != torch.float16
        or centers.device != plane.device
        or not centers.is_contiguous()
    ):
        raise ValueError("Invalid NOVA-KV history layout")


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
    _validate_planes(plane, scales, index)
    rows, heads, groups = codes.shape
    if (
        slots.numel() != rows
        or slots.dtype not in (torch.int32, torch.int64)
        or codes.dtype != torch.uint8
        or rms.dtype != torch.float32
        or rms.shape != (rows, heads)
        or any(t.device != plane.device or not t.is_contiguous() for t in (slots, codes, rms))
    ):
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
    _validate_history(plane, scales, table, centers, index, start, stop)
    _, heads, groups, page = plane.shape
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


@triton.jit
def _read_history(
    CODE_ADDR,
    SCALE_ADDR,
    TABLE,
    BOOK,
    OUT,
    START,
    COUNT,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    CS: tl.constexpr,
    SS: tl.constexpr,
    S: tl.constexpr,
    INDEX: tl.constexpr,
    BM: tl.constexpr,
    BG: tl.constexpr,
):
    # A program consumes contiguous indices from one physical page.
    t = tl.program_id(0) * BM
    head = tl.program_id(1)
    group = tl.program_id(2) * BG
    p = START + t
    page = tl.load(TABLE + p // PAGE).to(tl.int64)
    codes = (CODE_ADDR + page * CS).to(tl.pointer_type(tl.uint8))
    scales = (SCALE_ADDR + page * SS).to(tl.pointer_type(tl.bfloat16))
    m = tl.arange(0, BM)
    g = tl.arange(0, BG)
    offset = head * (D // 4) + group
    ids = tl.load(
        codes + (offset + g[:, None]) * PAGE + p % PAGE + m[None, :], mask=t + m[None, :] < COUNT, other=0
    ).to(tl.int32)
    rms = tl.load(scales + (head * S + INDEX) * PAGE + p % PAGE + m, mask=t + m < COUNT, other=0.0).to(tl.float32)
    # Gather from the resident FP16 centers instead of issuing scattered device loads.
    lut = tl.load(BOOK + offset * 1024 + tl.arange(0, BG * 1024))
    loc = tl.trans(ids + g[:, None] * 256)
    indices = tl.reshape(loc, (BM * BG, 1)) * 4 + tl.arange(0, 4)[None, :]
    vals = tl.gather(lut, tl.reshape(indices, (BM * BG * 4,)), 0)
    res = tl.reshape(vals, (BM, BG * 4)).to(tl.float32) * rms[:, None]
    tl.store(
        OUT + ((t + m[:, None]) * H + head) * D + group * 4 + tl.arange(0, BG * 4)[None, :],
        res,
        (t + m[:, None]) < COUNT,
    )


def read_history(plane, scales, table, centers, index, start, stop):
    """Gather a whole page at a time and emit contiguous TND for prefill FIA."""
    _validate_history(plane, scales, table, centers, index, start, stop)
    _, heads, groups, page = plane.shape
    if start % 128 or page % 128:
        return read_vector(plane, scales, table, centers, index, start, stop)
    count = stop - start
    output = torch.empty((count, heads, groups * 4), device=plane.device, dtype=torch.bfloat16)
    _read_history[(triton.cdiv(count, 128), heads, groups // 16)](
        plane.data_ptr(),
        scales.data_ptr(),
        table.contiguous(),
        centers,
        output,
        start,
        count,
        heads,
        groups * 4,
        page,
        plane.stride(0),
        scales.stride(0) * 2,
        scales.shape[2],
        index,
        128,
        16,
        compile_mode="simd",
        num_stages=1,
        enable_auto_bind_sub_block=False,
    )
    return output
