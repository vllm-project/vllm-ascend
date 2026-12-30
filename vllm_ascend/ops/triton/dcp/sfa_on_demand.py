# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan selected SFA rows and move DCP KV between paged storage and the wire."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    _resolve_triton_ascend_op,
    extract_slice,
    get_element,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

_sort = _resolve_triton_ascend_op("sort") if HAS_TRITON else None
_SCAN_TILE = 2048
_PAGE = 128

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


def _check_storage(outputs: tuple[torch.Tensor, ...], *inputs: torch.Tensor, empty: bool = False) -> None:
    from vllm_ascend.utils import is_internal_npu_format

    # Logical contiguity alone does not guarantee linear physical addressing.
    device = outputs[0].device
    if device.type != "npu" or any(x.device != device or is_internal_npu_format(x) for x in (*outputs, *inputs)):
        raise ValueError("Expected ordinary ND or NCHW storage on the same NPU")
    if empty:
        return
    # Use allocation bases so views with different offsets still alias.
    # Read-only inputs may share storage.
    storage = {x.untyped_storage().data_ptr() for x in outputs}
    if len(storage) != len(outputs) or any(x.untyped_storage().data_ptr() in storage for x in inputs):
        raise ValueError("SFA DCP outputs must have separate storage")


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
        or any(x.dtype != torch.int32 for x in (topk, requests, visible, table, scratch))
        or not all(x.is_contiguous() for x in (requests, visible, scratch))
    ):
        raise ValueError("Expected INT32 SFA TopK rows, metadata, table and whole pages plus a sentinel")
    rows, width = topk.shape[0], topk.shape[-1]
    _check_storage((scratch,), topk, requests, visible, table, empty=not rows)
    if not rows:
        return
    from vllm_ascend.ops.triton.dcp.sfa_dcp_mark import try_mark_hits

    init_device_properties_triton()
    if try_mark_hits(topk, requests, visible, table, scratch, get_vectorcore_num()):
        return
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


@triton.jit(do_not_specialize=["rows", "tiles"])
def _count_and_scan_kernel(mask_ptr, tile_ends_ptr, totals_ptr, rows, tiles, TILE: tl.constexpr, GROUP: tl.constexpr):
    # One program scans each owner. Reduce four tiles together, then use
    # a triangular mask to form inclusive ends with one carry per group.
    owner = tl.program_id(0)
    lane = tl.arange(0, GROUP)
    offsets = tl.arange(0, GROUP * TILE)
    inclusive = lane[:, None] >= lane[None, :]
    total = 0
    for first in range(0, tiles, GROUP):
        row = first * TILE + offsets
        values = tl.load(mask_ptr + owner * rows + row, row < rows, other=0)
        hits = (values > 0).to(tl.int32)
        counts = tl.sum(tl.reshape(hits, (GROUP, TILE)), axis=1)
        prefix = total + tl.sum(tl.where(inclusive, counts[None, :], 0), axis=1)
        tl.store(tile_ends_ptr + owner * tiles + first + lane, prefix, first + lane < tiles)
        total += tl.sum(counts, axis=0)
    tl.store(totals_ptr + owner, total)


def _check_plan(mask: torch.Tensor, tile_ends: torch.Tensor) -> None:
    if (
        mask.ndim != 2
        or mask.shape[0] not in (2, 4, 8)
        or not mask.shape[1]
        or mask.shape[1] % _PAGE
        or mask.numel() > torch.iinfo(torch.int32).max
        or mask.dtype != torch.int32
        or not mask.is_contiguous()
    ):
        raise ValueError("Expected mask [D,L] with 2, 4 or 8 owners and whole pages of 128 rows")
    if (
        tile_ends.shape != (mask.shape[0], triton.cdiv(mask.shape[1], _SCAN_TILE))
        or tile_ends.dtype != torch.int32
        or not tile_ends.is_contiguous()
    ):
        raise ValueError("Expected inclusive INT32 tile counts [D,ceil(L/2048)]")


def count_and_scan(mask: torch.Tensor, tile_ends: torch.Tensor, owner_totals: torch.Tensor) -> None:
    """Write inclusive 2048-row tile ends and one total per owner, counting each positive entry once."""
    _check_plan(mask, tile_ends)
    if owner_totals.shape != (mask.shape[0],) or owner_totals.dtype != torch.int32 or not owner_totals.is_contiguous():
        raise ValueError("Expected one contiguous INT32 total per owner")
    _check_storage((tile_ends, owner_totals), mask)
    _count_and_scan_kernel[(mask.shape[0],)](
        mask, tile_ends, owner_totals, mask.shape[1], tile_ends.shape[1], _SCAN_TILE, 4
    )


@triton.jit
def _local_slot_words(ids_ptr, first_page, pages, positions, TILE: tl.constexpr, WIDE: tl.constexpr):
    # A3 gathers FP32 in UB. Gather bitcast words of page * 128 separately
    # so even negative INT64 pages and addresses above 2**24 stay exact.
    PAGES: tl.constexpr = TILE // 128
    if WIDE:
        word = tl.arange(0, 2 * PAGES)
        pairs = tl.load(ids_ptr + 2 * first_page + word, word < 2 * pages, other=0)
        low, high = tl.split(tl.reshape(pairs, (PAGES, 2)))
    else:
        page = tl.arange(0, PAGES)
        low = tl.load(ids_ptr + first_page + page, page < pages, other=0)
        high = tl.where(low < 0, -1, 0)
    high = (high << 7) | ((low >> 25) & 127)
    low = low << 7
    # Unused sort keys are TILE. Keep *all* gather lanes in bounds.
    lookup = (positions >> 7) & (PAGES - 1)
    upper = tl.gather(high.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
    lower = tl.gather(low.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
    # The low seven bits are free, so adding the row cannot carry.
    return tl.reshape(tl.join(lower + (positions & 127), upper), (2 * TILE,))


@triton.jit(do_not_specialize=["tasks", "tiles", "rows", "capacity", "rank"])
def _build_slots_kernel(
    mask_ptr,
    tile_ends_ptr,
    ids_ptr,
    local_ptr,
    dest_ptr,
    tasks,
    tiles,
    rows,
    capacity,
    rank,
    TILE: tl.constexpr,
    WIDE: tl.constexpr,
):
    lane = tl.arange(0, TILE)
    word = tl.arange(0, 2 * TILE)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        owner = task // tiles
        row = (task % tiles) * TILE
        size = tl.minimum(rows - row, TILE)
        previous = tl.load(tile_ends_ptr + tl.maximum(task - 1, 0))
        begin = tl.where(row == 0, 0, previous)
        end = tl.load(tile_ends_ptr + task)
        # Only the last tile of an owner writes its suffix, even if empty.
        if (row + size == rows) & (end >= 0) & (end < capacity):
            for start in range(end, capacity, TILE):
                tl.store(dest_ptr + owner * capacity + start + lane, -1, lane < capacity - start)
                if owner == rank:
                    tl.store(local_ptr + 2 * start + word, -1, word < 2 * (capacity - start))
        # A stale prefix must never enlarge a store beyond the input tile
        # or address a negative output interval.
        bounded = (begin >= 0) & (begin < capacity) & (end <= rows)
        if bounded & (end > begin) & (end - begin <= size):
            offset = owner * rows + row
            positions = lane
            if end - begin < size:
                # Sorting relative lanes preserves row order and never casts
                # a physical or compact address to a floating-point number.
                values = tl.load(mask_ptr + offset + lane, lane < size, other=0)
                keys = tl.where(values > 0, lane, TILE).to(tl.float32)
                positions = _sort(keys, descending=False).to(tl.int32)
            live = tl.minimum(end, capacity) - begin
            tl.store(dest_ptr + owner * capacity + begin + lane, offset + positions, lane < live)
            if owner == rank:
                physical = _local_slot_words(ids_ptr, row >> 7, size >> 7, positions, TILE, WIDE)
                tl.store(local_ptr + 2 * begin + word, physical, word < 2 * live)


def build_slots(
    mask: torch.Tensor, tile_ends: torch.Tensor, ids: torch.Tensor, rank: int, local: torch.Tensor, dest: torch.Tensor
) -> None:
    """Compact positive rows into physical send slots and owner-major destinations, padding both with -1."""
    _check_plan(mask, tile_ends)
    owners, rows = mask.shape
    if ids.shape != (rows // _PAGE,) or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected INT32 or INT64 physical page IDs [L/128]")
    if (
        not 0 <= rank < owners
        or local.ndim != 1
        or not 0 < local.numel() <= rows
        or local.dtype != torch.int64
        or dest.shape != (owners * local.numel(),)
        or dest.dtype != torch.int32
        or any(not x.is_contiguous() for x in (ids, local, dest))
    ):
        raise ValueError("Expected rank in [0,D), contiguous INT64 local slots [R] and INT32 destinations [D*R]")
    _check_storage((local, dest), mask, tile_ends, ids)
    init_device_properties_triton()
    tasks = tile_ends.numel()
    _build_slots_kernel[(min(tasks, get_vectorcore_num()),)](
        mask,
        tile_ends,
        ids.view(torch.int32),
        local.view(torch.int32),
        dest,
        tasks,
        tile_ends.shape[1],
        rows,
        local.numel(),
        rank,
        _SCAN_TILE,
        ids.dtype == torch.int64,
    )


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


@triton.jit(do_not_specialize=["rows", "live", "capacity", "main_page", "main_row", "rope_page", "rope_row"])
def _copy_kv_kernel(
    main_ptr,
    rope_ptr,
    slots_ptr,
    wire_ptr,
    rows,
    live,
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
            if PACK:
                # The borrowed wire can contain data from a previous layer.
                # Force all padding rows to zero even with stale slot values.
                slots = tl.where(row + lane < live, slots, -1)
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
        if PACK:
            valid = valid & (row < live)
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
    live: int | None = None,
) -> None:
    """Pack up to live rows with zero padding, or scatter into fields preserving all other rows."""
    if (
        len(fields) not in (1, 2)
        or owners not in ((1,) if pack else (2, 4, 8))
        or (live is not None and (not pack or not 0 <= live <= slots.numel()))
        or slots.dtype != (torch.int64 if pack else torch.int32)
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
            for x in fields
        )
        or wire.shape != (slots.numel(), 1, sum(x.shape[-1] for x in fields))
    ):
        raise ValueError("Expected paged SFA fields, contiguous slot indices and matching DCP wire")
    empty = not slots.numel()
    if pack:
        _check_storage((wire,), slots, *fields, empty=empty)
    else:
        _check_storage(fields, slots, wire, empty=empty)
    if empty:
        return
    if not pack:
        for field in fields:
            if field.is_contiguous():
                continue
            page_stride, row_stride = field.stride()[:2]
            width = field.shape[-1]
            # A padded page ends at its last feature. No trailing row
            # padding is required between that feature and the next page.
            span = (_PAGE - 1) * row_stride + width
            if row_stride < width or (field.shape[0] > 1 and page_stride < span):
                raise ValueError("Scatter output rows and pages must not overlap")
    main = fields[0]
    rope = fields[1] if len(fields) == 2 else None
    init_device_properties_triton()
    cores = get_vectorcore_num()
    if field_major and rope is not None and main.shape[-1] == 512 and rope.shape[-1] == 64:
        from vllm_ascend.ops.triton.dcp.sfa_dcp_payload import try_copy_split

        if try_copy_split(fields, slots, wire, pack, owners, live, cores):
            return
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
        slots.numel() if live is None else live,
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
