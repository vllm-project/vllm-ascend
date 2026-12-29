# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mark selected SFA rows and move DCP KV between paged storage and the wire."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_element,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

# Bound the table preload and candidate vectors within A3's 192 KiB UB.
_MAX_TABLE_TILE = 8192
_MARK_TILE = 1024
_MIN_TILE = 32
# Interleave distant runs of repeated hits to spread contended index_add_ writes.
_MARK_BATCH = 1 << 20
_STRIPED_BATCH = 1 << 22
_STRIPES = 8
_WINDOW = 1 << 15
_GROUP = 128


@triton.jit(do_not_specialize=["rows", "width", "row_stride", "table_stride", "table_rows", "table_cols", "num_pages"])
def _mark_hits_kernel(
    topk_ptr,
    requests_ptr,
    visible_ptr,
    table_ptr,
    output_ptr,
    rows,
    width,
    row_stride,
    table_stride,
    table_rows,
    table_cols,
    num_pages,
    PAGE_BITS: tl.constexpr,
    TILE: tl.constexpr,
    CHUNKS: tl.constexpr,
    TABLE_TILE: tl.constexpr,
):
    for task in range(tl.program_id(0), rows * CHUNKS, tl.num_programs(0)):
        row = task // CHUNKS
        lane = tl.arange(0, TILE)
        col = (task % CHUNKS) * TILE + lane
        request = tl.load(requests_ptr + row)
        in_range = (request >= 0) & (request < table_rows)
        request = tl.where(in_range, request, 0).to(tl.int64)
        visible = tl.load(visible_ptr + row)
        # Some SFA kernels read every candidate in the causal column prefix.
        # Its odd partner has an additional bound on the logical token itself.
        paired = (col == visible) & ((visible & 1) != 0)
        candidate = (col < width) & ((col < visible) | paired)
        logical = tl.load(topk_ptr + row.to(tl.int64) * row_stride + col, candidate, other=-1)
        page_col = logical >> PAGE_BITS
        valid = in_range & (logical >= 0) & (page_col < table_cols) & ((col < visible) | (logical < visible))
        table_row = table_ptr + request * table_stride
        lookup = tl.where(valid, page_col, 0)
        if TABLE_TILE:
            # Ascend's UB gather takes FP32. Keep every page-ID bit.
            columns = tl.arange(0, TABLE_TILE)
            pages = tl.load(table_row + columns, columns < table_cols, other=0)
            page = tl.gather(pages.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
        else:
            page = tl.load(table_row + lookup, valid, other=-1)
        valid = valid & (page >= 0) & (page < num_pages)
        slot = (page << PAGE_BITS) + (logical & ((1 << PAGE_BITS) - 1))
        tl.store(output_ptr + task * TILE + lane, tl.where(valid, slot, num_pages << PAGE_BITS))


def _add_hits(scratch: torch.Tensor, indices: torch.Tensor, ones: torch.Tensor) -> None:
    # Each index already includes its owner. Reorder complete windows only.
    stop = indices.numel() // _WINDOW * _WINDOW
    if stop:
        groups = _WINDOW // _GROUP
        if stop == _STRIPED_BATCH:
            runs = indices[:stop].view(_STRIPES, -1, groups // _STRIPES, _GROUP)
            ordered = runs.permute(1, 3, 0, 2)
        else:
            ordered = indices[:stop].view(-1, groups, _GROUP).transpose(1, 2)
        scratch.index_add_(0, ordered.contiguous().view(-1), ones[:stop])
    if stop < indices.numel():
        scratch.index_add_(0, indices[stop:], ones[stop : indices.numel()])


def mark_hits_into_scratch(
    topk: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    table: torch.Tensor,
    block_size: int,
    scratch: torch.Tensor,
) -> None:
    """Union TopK hits into a binary INT32 dictionary with one final sentinel."""
    if (
        not (topk.ndim == 2 or (topk.ndim == 3 and topk.shape[1] == 1))
        or not 1 <= topk.shape[-1] <= 4096
        or topk.stride(-1) != 1
        or table.ndim != 2
        or not table.numel()
        or table.stride(-1) != 1
        or requests.shape != (topk.shape[0],)
        or visible.shape != requests.shape
        or scratch.ndim != 1
        or block_size != 128
        or not 0 < scratch.numel() - 1 <= torch.iinfo(torch.int32).max
        or (scratch.numel() - 1) % block_size
        or any(x.dtype != torch.int32 or x.device != topk.device for x in (topk, requests, visible, table, scratch))
        or not all(x.is_contiguous() for x in (requests, visible, scratch))
    ):
        raise ValueError("Expected INT32 SFA TopK rows, metadata, table and whole pages plus a sentinel")
    rows, width = topk.shape[0], topk.shape[-1]
    if not rows:
        return
    init_device_properties_triton()
    tile = min(_MARK_TILE, max(_MIN_TILE, triton.next_power_of_2(width)))
    chunks = triton.cdiv(width, tile)
    cols = table.shape[1]
    table_tile = max(_MIN_TILE, triton.next_power_of_2(cols)) if cols <= _MAX_TABLE_TILE else 0
    padded = chunks * tile
    # Emit whole rows. Only the striped batch can exceed its target, by
    # 2048 entries when a row occupies 3072 lanes.
    batch = min(rows, _MARK_BATCH // padded)
    if rows * padded >= _STRIPED_BATCH:
        batch = triton.cdiv(_STRIPED_BATCH, padded)
    indices = scratch.new_empty((batch, padded))
    ones = scratch.new_ones((indices.numel(),))
    additions = 0
    for start in range(0, rows, batch):
        count = min(batch, rows - start)
        output = indices[:count]
        _mark_hits_kernel[(min(count * chunks, get_vectorcore_num()),)](
            topk[start:],
            requests[start:],
            visible[start:],
            table,
            output,
            count,
            width,
            topk.stride(0),
            table.stride(0),
            table.shape[0],
            cols,
            (scratch.numel() - 1) // block_size,
            block_size.bit_length() - 1,
            tile,
            chunks,
            table_tile,
        )
        # Even every lane hitting the same pre-existing bit must fit INT32.
        if additions + output.numel() >= torch.iinfo(torch.int32).max:
            scratch.clamp_max_(1)
            additions = 0
        _add_hits(scratch, output.view(-1), ones)
        additions += output.numel()
    scratch.clamp_max_(1)


@triton.jit
def _field_offset(slot, page_stride, row_stride):
    slot = slot.to(tl.int64)
    return (slot >> 7) * page_stride + (slot & 127) * row_stride


@triton.jit
def _copy_field(
    field_ptr,
    wire_ptr,
    slots,
    first,
    consecutive,
    capacity,
    page_stride,
    row_stride,
    WIRE_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    PACK: tl.constexpr,
):
    col = tl.arange(0, WIDTH)
    lane = tl.arange(0, TILE)[:, None]
    wire = wire_ptr + lane * WIRE_STRIDE + col[None, :]
    if consecutive:
        base = _field_offset(first, page_stride, row_stride)
        field = field_ptr + base + lane.to(tl.int64) * row_stride + col[None, :]
        if PACK:
            tl.store(wire, tl.load(field))
        else:
            tl.store(field, tl.load(wire))
    else:
        # Stage the contiguous side in UB, with a scalar address per indirect row.
        if PACK:
            data = tl.zeros((TILE, WIDTH), field_ptr.dtype.element_ty)
        else:
            data = tl.load(wire)
        for i in range(0, TILE):
            slot = get_element(slots, (i,))
            if (slot >= 0) & (slot < capacity):
                offset = _field_offset(slot, page_stride, row_stride)
                if PACK:
                    values = tl.load(field_ptr + offset + col)
                    data = insert_slice(data, values[None, :], (i, 0), (1, WIDTH), (1, 1))
                else:
                    values = extract_slice(data, (i, 0), (1, WIDTH), (1, 1))
                    tl.store(field_ptr + offset + col, tl.reshape(values, (WIDTH,)))
        if PACK:
            tl.store(wire, data)


@triton.jit
def _copy_row(field_ptr, wire_ptr, valid, WIDTH: tl.constexpr, PACK: tl.constexpr):
    PAD: tl.constexpr = triton.next_power_of_2(WIDTH) if WIDTH >= 32 else 32
    col = tl.arange(0, PAD)
    # Clamp speculative loads inside the final 656-byte C8 row.
    src_col = col if PAD == WIDTH else tl.minimum(col, WIDTH - 1)
    if PACK:
        values = tl.load(field_ptr + src_col, valid & (col < WIDTH), other=0)
        tl.store(wire_ptr + col, values, col < WIDTH)
    else:
        if valid:
            tl.store(field_ptr + col, tl.load(wire_ptr + src_col), col < WIDTH)


@triton.jit(do_not_specialize=["rows", "capacity", "main_page", "main_row", "rope_page", "rope_row"])
def _copy_kv_kernel(
    main_ptr,
    rope_ptr,
    slots_ptr,
    wire_ptr,
    rows,
    capacity,
    main_page,
    main_row,
    rope_page,
    rope_row,
    MAIN: tl.constexpr,
    ROPE: tl.constexpr,
    OWNERS: tl.constexpr,
    FIELD_MAJOR: tl.constexpr,
    TILE: tl.constexpr,
    PACK: tl.constexpr,
):
    WIDTH: tl.constexpr = MAIN + ROPE
    MAIN_STEP: tl.constexpr = MAIN if FIELD_MAJOR else WIDTH
    ROPE_STEP: tl.constexpr = ROPE if FIELD_MAJOR else WIDTH
    rope_start = rows.to(tl.int64) * MAIN if FIELD_MAJOR else MAIN
    tail = 0
    if TILE > 1:
        tiles = rows // TILE
        tail = tiles * TILE
        lane = tl.arange(0, TILE)
        for task in range(tl.program_id(0), tiles * OWNERS, tl.num_programs(0)):
            base = (task % OWNERS).to(tl.int64) * rows
            row = (task // OWNERS).to(tl.int64) * TILE
            slots = tl.load(slots_ptr + base + row + lane)
            first = get_element(slots, (0,))
            # Check every slot, including interior permutations. A page may
            # have a gap before its successor even when rows are dense.
            consecutive = (first >= 0) & (first <= capacity - TILE) & ((first & 127) <= 128 - TILE)
            first = tl.where(consecutive, first, 0)
            consecutive = consecutive & (tl.sum((slots == first + lane).to(tl.int32), 0) == TILE)
            owner_ptr = wire_ptr + base * WIDTH
            _copy_field(
                main_ptr,
                owner_ptr + row * MAIN_STEP,
                slots,
                first,
                consecutive,
                capacity,
                main_page,
                main_row,
                MAIN_STEP,
                MAIN,
                TILE,
                PACK,
            )
            if ROPE:
                _copy_field(
                    rope_ptr,
                    owner_ptr + rope_start + row * ROPE_STEP,
                    slots,
                    first,
                    consecutive,
                    capacity,
                    rope_page,
                    rope_row,
                    ROPE_STEP,
                    ROPE,
                    TILE,
                    PACK,
                )

    # Partial 2D copies can fault on A3. Each owner's final rows use
    # scalar addresses so a tile never reads into the next wire plane.
    for task in range(tl.program_id(0), (rows - tail) * OWNERS, tl.num_programs(0)):
        base = (task % OWNERS).to(tl.int64) * rows
        row = tail + (task // OWNERS).to(tl.int64)
        slot = tl.load(slots_ptr + base + row)
        valid = (slot >= 0) & (slot < capacity)
        slot = tl.where(valid, slot, 0)
        owner_ptr = wire_ptr + base * WIDTH
        main = _field_offset(slot, main_page, main_row)
        _copy_row(main_ptr + main, owner_ptr + row * MAIN_STEP, valid, MAIN, PACK)
        if ROPE:
            rope = _field_offset(slot, rope_page, rope_row)
            _copy_row(rope_ptr + rope, owner_ptr + rope_start + row * ROPE_STEP, valid, ROPE, PACK)


def copy_kv(
    fields: tuple[torch.Tensor, ...],
    slots: torch.Tensor,
    wire: torch.Tensor,
    *,
    pack: bool,
    field_major: bool,
    owners: int,
) -> None:
    """Pack into wire with zero padding, or scatter into fields preserving all other rows."""
    if (
        len(fields) not in (1, 2)
        or owners not in ((1,) if pack else (2, 4, 8))
        or slots.dtype != (torch.int64 if pack else torch.int32)
        or slots.device != wire.device
        or not slots.is_contiguous()
        or slots.numel() % owners
        or slots.numel() > torch.iinfo(torch.int32).max
        or wire.dtype not in (torch.int8, torch.uint8, torch.bfloat16, torch.float16)
        or not wire.is_contiguous()
        or any(
            x.ndim != 4
            or x.shape[:3] != (fields[0].shape[0], 128, 1)
            or not x.shape[0]
            or not 1 <= x.shape[-1] <= 1024
            or x.stride(-1) != 1
            or x.dtype != wire.dtype
            or x.device != wire.device
            for x in fields
        )
        or wire.shape != (slots.numel(), 1, sum(x.shape[-1] for x in fields))
    ):
        raise ValueError("Expected paged SFA fields, contiguous slot indices and matching DCP wire")
    if not slots.numel():
        return
    main = fields[0]
    rope = fields[1] if len(fields) == 2 else None
    init_device_properties_triton()
    cores = get_vectorcore_num()
    tile = 1
    if all(x.shape[-1] >= _MIN_TILE and x.shape[-1] & (x.shape[-1] - 1) == 0 for x in fields):
        # Leave space for staging, slice temporaries and compiler scratch.
        # Sixteen BF16 rows of 512 + 64 elements occupy 18 KiB.
        budget = get_ub_size_bytes() // (8 * wire.shape[-1] * wire.element_size())
        max_rows = min(slots.numel() // cores, budget)
        tile = 16 if max_rows >= 16 else 8 if max_rows >= 8 else 1
    storage = torch.uint8 if main.element_size() == 1 else torch.int16
    _copy_kv_kernel[(min(slots.numel(), cores),)](
        main.view(storage),
        None if rope is None else rope.view(storage),
        slots,
        wire.view(storage),
        slots.numel() // owners,
        main.shape[0] * main.shape[1],
        *main.stride()[:2],
        *((0, 0) if rope is None else rope.stride()[:2]),
        main.shape[-1],
        wire.shape[-1] - main.shape[-1],
        owners,
        field_major,
        tile,
        pack,
    )
