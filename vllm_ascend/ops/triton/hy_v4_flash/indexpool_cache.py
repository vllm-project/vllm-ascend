# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 IndexPool cache addressing, transferable keys and local scoring pages."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM, RATIO
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import cache_slots
from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import _store_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import copy_paged_cache_lanes, supports_paged_cache_copy


@triton.jit
def pool_key_addresses(
    block_table,
    group,
    lane,
    live,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
):
    token = group * RATIO
    block = tl.load(block_table + token // BLOCK_SIZE, mask=live, other=0).to(tl.int64)
    slot = block * BLOCK_SIZE + token % BLOCK_SIZE
    # Spread each key across the spare lanes of its group's token rows.
    return (
        (slot[:, None] + lane[None, :] // LANES_PER_ROW) * ROW_WIDTH
        + ROW_WIDTH
        - LANES_PER_ROW
        + lane[None, :] % LANES_PER_ROW
    )


_GROUPS_PER_PROGRAM = 16
_READ_GROUPS_PER_PROGRAM = 64
_MIN_TILED_READ_GROUPS = 1024


@triton.jit(do_not_specialize=["first_group", "num_groups"])
def _copy_pool_keys(
    cache,
    block_table,
    keys,
    pages,
    scales,
    first_group,
    num_groups,
    end_group,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    WRITE: tl.constexpr,
    DEVICE_START: tl.constexpr,
    DEVICE_END: tl.constexpr,
    WRITE_C8: tl.constexpr,
    MIN_READ_GROUPS: tl.constexpr,
):
    row = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    lane = tl.arange(0, WIDTH)
    start = tl.load(first_group) if DEVICE_START else first_group
    group = row + start
    output = row < num_groups
    live = output
    if DEVICE_END:
        end = tl.load(end_group)
        live = live & (group < end)
        if MIN_READ_GROUPS > 0:
            # Initialize every row visible to LightningIndexer, including
            # its short-query padding. Leave the unused graph capacity alone.
            output = output & (row < tl.maximum(end, MIN_READ_GROUPS))
    address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, BLOCK_SIZE, RATIO, LANES_PER_ROW)
    key_address = row[:, None] * WIDTH + lane[None, :]
    mask = live[:, None]
    if WRITE:
        values = tl.load(keys + key_address, mask=mask, other=0)
        tl.store(cache + address, values, mask=mask)
        if WRITE_C8:
            page_groups = BLOCK_SIZE // RATIO
            block = tl.load(block_table + group // page_groups, live, 0).to(tl.int64)
            target = block * page_groups + group % page_groups
            _store_c8_rows(values, pages, scales, target, lane, live, WIDTH)
    else:
        values = tl.load(cache + address, mask=mask, other=0).to(tl.float32)
        tl.store(keys + key_address, values, mask=output[:, None])


@triton.jit(do_not_specialize=["capacity"])
def _read_packed_indexpool_tiles(
    cache,
    block_table,
    keys,
    end_group,
    capacity,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MIN_GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each group consists of 4 rows of 32 BF16 elements. One tile fits
    # in one page, so read the physical page index just once per tile.
    end = tl.load(end_group).to(tl.int32)
    limit = tl.minimum(capacity, tl.maximum(end, MIN_GROUPS))
    first = tl.program_id(0) * TILE
    if first < limit:
        token = first * 4
        page = tl.load(block_table + token // BLOCK_SIZE, mask=first < end, other=0).to(tl.int64)
        slot = page * BLOCK_SIZE + token % BLOCK_SIZE
        rows = tl.arange(0, TILE * 4)
        lanes = tl.arange(0, 32)
        index = (slot + rows[:, None]) * ROW_WIDTH + ROW_WIDTH - 32 + lanes[None, :]
        group = first + rows // 4
        values = tl.load(cache + index, mask=(group < end)[:, None], other=0)
        offset = (token + rows[:, None]) * 32 + lanes[None, :]
        tl.store(keys + offset, values, mask=(group < limit)[:, None])


def copy_pool_keys(
    cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None, c8_pages=None, min_read_groups=0
):
    if min_read_groups and (write or end_group is None or not isinstance(first_group, int) or first_group != 0):
        raise ValueError("Bounded IndexPool reads require a device end and a zero-based read")
    # The rounded E4M3 values have power-of-two row scales and fit exactly in BF16.
    cache = cache.view(torch.bfloat16)
    if (
        min_read_groups > 0
        and ratio == 4
        and block_size in (64, 128)
        and torch.bfloat16 == keys.dtype
        and keys.shape[-1] == INDEX_DIM
        and keys.is_contiguous()
        and cache.is_contiguous()
        and block_table.is_contiguous()
    ):
        tile = 16
        _read_packed_indexpool_tiles[(triton.cdiv(keys.shape[0], tile),)](
            cache,
            block_table,
            keys,
            end_group,
            keys.shape[0],
            cache.shape[-1],
            block_size,
            min_read_groups,
            tile,
            num_warps=1,
        )
        return
    pages, scales = c8_pages if c8_pages is not None else (None, None)
    groups_per_program = _GROUPS_PER_PROGRAM
    # Larger read tiles reduce long-pool scheduling overhead without changing
    # values or page-write ordering. Keep small reads and other devices unchanged.
    if not write and keys.shape[0] >= _MIN_TILED_READ_GROUPS and is_950():
        groups_per_program = _READ_GROUPS_PER_PROGRAM
    _copy_pool_keys[(triton.cdiv(keys.shape[0], groups_per_program),)](
        cache,
        block_table,
        keys,
        pages,
        scales,
        first_group,
        keys.shape[0],
        end_group,
        cache.shape[-1],
        block_size,
        ratio,
        INDEX_DIM // ratio,
        INDEX_DIM,
        groups_per_program,
        write,
        isinstance(first_group, torch.Tensor),
        end_group is not None,
        c8_pages is not None,
        min_read_groups,
        num_warps=1,
    )


def _pool_key_addresses(cache, block_table, groups, live, block_size, ratio):
    lanes_per_row = INDEX_DIM // ratio
    lane = torch.arange(INDEX_DIM, device=cache.device)
    token = (groups * ratio).masked_fill(~live, 0)
    slot = cache_slots(block_table, block_size, token)
    row_width = cache.shape[-1]
    row = slot[:, None] + lane[None, :] // lanes_per_row
    column = row_width - lanes_per_row + lane % lanes_per_row
    return row * row_width + column


def read_prefill_pool(cache, block_table, groups, block_size, ratio):
    """Read full IndexPool groups from the BF16 lanes at the end of each cache row."""
    lanes_per_row = INDEX_DIM // ratio
    groups_per_page = block_size // ratio
    if (
        ratio == 4
        and 0 < groups <= block_table.numel() * groups_per_page
        and supports_paged_cache_copy(cache, block_table, block_size)
    ):
        row_bytes = lanes_per_row * torch.bfloat16.itemsize
        packed = copy_paged_cache_lanes(cache, block_table, groups * ratio, cache.size(-1) - row_bytes, row_bytes)
        return packed.view(torch.bfloat16).view(groups, INDEX_DIM)
    cache = cache.view(torch.bfloat16)
    pages_to_read = (groups + groups_per_page - 1) // groups_per_page
    page_lanes = cache.view(-1, block_size, cache.shape[-1])[..., -lanes_per_row:]
    pages = page_lanes.index_select(0, block_table[:pages_to_read])
    return pages.reshape(-1, INDEX_DIM)[:groups]


def gather_pool_keys(cache, block_table, groups, live, block_size, ratio):
    """Gather the IndexPool lanes that are spread across each group's rows."""
    cache = cache.view(torch.bfloat16)
    addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
    addresses = addresses.masked_fill(~live[:, None], 0)
    values = cache.flatten().index_select(0, addresses.flatten()).view(-1, INDEX_DIM)
    return values.masked_fill(~live[:, None], 0)


def copy_prefill_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None):
    if not keys.shape[0]:
        return
    if (
        write
        and end_group is None
        and ratio == 4
        and isinstance(first_group, int)
        and first_group >= 0
        and (first_group + keys.shape[0]) * ratio <= block_table.numel() * block_size
        and keys.ndim == 2
        and keys.shape[1] == INDEX_DIM
        and keys.dtype in (torch.bfloat16, torch.float32)
        and keys.device == cache.device
        and supports_paged_cache_copy(cache, block_table, block_size, supported_block_sizes=(64, 128))
    ):
        # The writer uses the actual page size, unlike the fixed-page gather.
        # Avoid PTA IndexCopy on overlaid storage with a nonzero byte offset.
        copy_pool_keys(cache, block_table, keys.contiguous(), first_group, block_size, ratio, write=True)
        return
    groups = torch.arange(keys.shape[0], device=cache.device) + first_group
    live = groups >= 0 if end_group is None else (groups >= 0) & (groups < end_group)
    if write:
        cache = cache.view(torch.bfloat16)
        addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
        # Offset zero is outside the IndexPool lanes, even on a dummy page.
        addresses = addresses.masked_fill(~live[:, None], 0)
        flat = cache.flatten()
        values = torch.where(live[:, None], keys.bfloat16(), flat[:1])
        flat.index_copy_(0, addresses.flatten(), values.flatten())
    else:
        keys.copy_(gather_pool_keys(cache, block_table, groups, live, block_size, ratio))


COPY_GROUPS = 16


@triton.jit(do_not_specialize=["end_group"])
def _refresh_pages(
    cache,
    pages,
    scales,
    table,
    end_group,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    QUANTIZED: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    group = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    lane = tl.arange(0, WIDTH)
    live = group < end_group
    address = pool_key_addresses(table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    row = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    key = tl.load(cache + address, live[:, None], 0)
    if QUANTIZED:
        _store_c8_rows(key, pages, scales, row, lane, live, WIDTH)
    else:
        tl.store(pages + row[:, None] * WIDTH + lane[None, :], key, live[:, None])


@triton.jit(do_not_specialize=["count"])
def _write_pages(
    keys,
    pages,
    table,
    first,
    end,
    count,
    PAGE_SIZE: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    row = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    group = tl.load(first) + row
    live = (row < count) & (group < tl.load(end))
    lane = tl.arange(0, WIDTH)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    target = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    value = tl.load(keys + row[:, None] * WIDTH + lane[None, :], live[:, None], 0)
    tl.store(pages + target[:, None] * WIDTH + lane[None, :], value, live[:, None])


def supports_c8_page_layout(block_size, ratio):
    groups_per_page, remainder = divmod(block_size, ratio)
    # CANN paged QLI requires 16-aligned key pages measured in compressed groups.
    return remainder == 0 and 16 <= groups_per_page <= 1024 and groups_per_page % 16 == 0


def refresh_pages(cache, pages, table, block_size, sequence_length, *, scales=None, ratio=RATIO):
    """Seed local scoring pages from the authoritative, transferable IndexPool."""
    groups = sequence_length // ratio
    if groups:
        cache = cache.view(torch.bfloat16)
        _refresh_pages[(triton.cdiv(groups, COPY_GROUPS),)](
            cache,
            pages,
            scales,
            table,
            groups,
            cache.shape[-1],
            block_size,
            scales is not None,
            WIDTH=pages.shape[-1],
            RATIO=ratio,
            num_warps=1,
        )


def write_pages(keys, pages, table, first, end, block_size):
    count = keys.shape[0]
    if count:
        _write_pages[(triton.cdiv(count, COPY_GROUPS),)](keys, pages, table, first, end, count, block_size, num_warps=1)


@triton.jit(do_not_specialize=["first_token"])
def _read_index_history(
    cache,
    table,
    keys,
    positions,
    first_token,
    PAGE_ROWS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    KEY_WORDS: tl.constexpr,
):
    row = tl.program_id(0)
    token = first_token + row
    page = tl.load(table + token // PAGE_ROWS).to(tl.int64)
    slot = page * PAGE_ROWS + token % PAGE_ROWS
    source = cache + slot * ROW_WORDS + KEY_OFFSET
    key = tl.arange(0, KEY_WORDS)
    tl.store(keys + row * KEY_WORDS + key, tl.load(source + key))
    coord = tl.arange(0, 8)
    valid_coord = coord < 6
    coord_words = tl.load(source + KEY_WORDS + coord, valid_coord, other=0)
    tl.store(positions + row * 6 + coord, coord_words, valid_coord)


def read_index_history(cache, table, block_size, first_token, count, key_offset, position_ndim):
    keys = torch.empty((count, 128), dtype=torch.bfloat16, device=cache.device)
    positions = torch.empty((count, 3), dtype=torch.int64, device=cache.device)
    _read_index_history[(count,)](
        cache.view(torch.int32),
        table,
        keys.view(torch.int32),
        positions.view(torch.int32),
        first_token,
        block_size,
        cache.size(1) // 4,
        key_offset // 4,
        64,
    )
    return keys, positions[:, 0] if position_ndim == 1 else positions.T


@triton.jit(do_not_specialize=["First", "Past", "Current", "Rows", "Destination", "HistoryIndex"])
def _assemble_index_pool_groups(
    Keys,
    CacheKeys,
    CachePositions,
    BlockTable,
    Raw,
    GroupMap,
    HistoryPositions,
    First,
    Past,
    Current,
    Rows,
    Destination,
    HistoryIndex,
    PAGE_ROWS: tl.constexpr,
    KEY_ROW: tl.constexpr,
    POSITION_ROW: tl.constexpr,
    KEY_START: tl.constexpr,
    POSITION_START: tl.constexpr,
    AXES: tl.constexpr,
    WITH_HISTORY: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    if WITH_HISTORY and tile == 0:
        is_history = row < Past
        token = First + row
        page = tl.load(BlockTable + token // PAGE_ROWS, is_history, other=0).to(tl.int64)
        slot = page * PAGE_ROWS + token % PAGE_ROWS
        history = tl.load(
            CacheKeys + slot[:, None] * KEY_ROW + KEY_START + channel[None, :],
            is_history[:, None],
            other=0,
        )
        current = tl.load(
            Keys + (Current + row[:, None] - Past) * 128 + channel[None, :],
            ((row < Rows) & ~is_history)[:, None],
            other=0,
        )
        key = tl.where(is_history[:, None], history, current)
        first_page = tl.load(BlockTable + First // PAGE_ROWS).to(tl.int64)
        first_slot = first_page * PAGE_ROWS + First % PAGE_ROWS
        axis = tl.arange(0, 1 if AXES == 1 else 4)
        coordinate = tl.load(
            CachePositions + first_slot * POSITION_ROW + POSITION_START + axis,
            axis < AXES,
            other=0,
        )
        tl.store(HistoryPositions + HistoryIndex * AXES + axis, coordinate, axis < AXES)
    else:
        key = tl.load(
            Keys + (Current + row[:, None] - Past) * 128 + channel[None, :],
            row[:, None] < Rows,
            other=0,
        )
    tl.store(Raw + (Destination + row[:, None]) * 128 + channel[None, :], key.to(tl.float32), row[:, None] < Rows)

    group = tile * (TILE // 4) + tl.arange(0, TILE // 4)
    first_row = group * 4
    # Negative entries address the compact history instead of the current batch.
    source = tl.where(first_row < Past, -1 - HistoryIndex, Current + first_row - Past)
    tl.store(GroupMap + Destination // 4 + group, source, first_row < Rows)


def assemble_index_pool_groups(cache, block_table, block_size, key_offset, keys, positions_ndim, segments):
    axes = 1 if positions_ndim == 1 else 3
    total_rows = sum(rows for _, _, _, _, rows in segments)
    history_count = sum(past > 0 for _, _, past, _, _ in segments)
    raw = torch.empty((total_rows, 128), dtype=torch.float32, device=keys.device)
    group_map = torch.empty(total_rows // 4, dtype=torch.int32, device=keys.device)
    history = torch.empty((history_count, axes), dtype=torch.int64, device=keys.device)
    key_cache = cache.view(torch.bfloat16)
    position_cache = cache.view(torch.int64)
    tile = 32
    destination = history_index = 0
    for request, first_token, past, first_new, rows in segments:
        _assemble_index_pool_groups[(triton.cdiv(rows, tile),)](
            keys,
            key_cache,
            position_cache,
            block_table[request],
            raw,
            group_map,
            history,
            first_token,
            past,
            first_new,
            rows,
            destination,
            history_index,
            block_size,
            key_cache.stride(0),
            position_cache.stride(0),
            key_offset // 2,
            (key_offset + 256) // 8,
            axes,
            past > 0,
            tile,
        )
        destination += rows
        history_index += past > 0
    return raw, group_map, history[:, 0] if axes == 1 else history.T


@triton.jit
def _seed_history(
    cache,
    pages,
    tables,
    lengths,
    flags,
    STRIDE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    Q: tl.constexpr,
    R: tl.constexpr,
):
    req = tl.program_id(0)
    length = tl.load(lengths + req)
    end = tl.where(tl.load(flags + req) != 0, tl.maximum(length - Q, 0) // R, 0)
    table = tables + req * STRIDE
    lane = tl.arange(0, 128)
    for i in range(0, tl.cdiv(end, 16)):
        group = i * 16 + tl.arange(0, 16)
        live = group < end
        addr = pool_key_addresses(table, group, lane, live, ROW, BLOCK, R, 128 // R)
        block = tl.load(table + group // (BLOCK // R), live, 0).to(tl.int64)
        row = block * (BLOCK // R) + group % (BLOCK // R)
        values = tl.load(cache + addr, live[:, None], 0)
        tl.store(pages + row[:, None] * 128 + lane[None, :], values, live[:, None])


def seed_history(cache, pages, tables, lengths, flags, block_size, num_queries, ratio):
    """Seed only completed history. The regular decode update owns the tail."""
    cache = cache.view(torch.bfloat16)
    _seed_history[(lengths.shape[0],)](
        cache,
        pages,
        tables,
        lengths,
        flags,
        tables.stride(0),
        cache.shape[-1],
        block_size,
        num_queries,
        ratio,
        num_warps=1,
    )


@triton.jit
def _copy_pool_keys_batched(
    cache,
    tables,
    keys,
    pages,
    scales,
    first,
    end,
    BATCH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
):
    writer = tl.program_id(0)
    rows = tl.arange(0, TILE)
    requests = rows // GROUPS
    valid = requests < BATCH
    first_group = tl.load(first + requests, valid, 0)
    end_group = tl.load(end + requests, valid, 0)
    group = first_group + rows % GROUPS
    live = valid & (group < end_group)
    groups_per_page = BLOCK_SIZE // RATIO
    page = tl.load(tables + requests * TABLE_STRIDE + group // groups_per_page, live, 0)
    destinations = tl.where(live, page.to(tl.int64) * groups_per_page + group % groups_per_page, -1)

    # Different requests may reference the same physical group. The serial loop leaves
    # the last live writer there, even if a later request in the tile is inactive.
    target = tl.max(tl.where(rows == writer, destinations, -1), 0)
    winner = tl.max(tl.where(destinations == target, rows, -1), 0)
    write = (target >= 0) & (writer == winner)
    lanes = tl.arange(0, WIDTH)
    row = tl.arange(0, 1)
    values = tl.load(keys + (writer + row[:, None]) * WIDTH + lanes[None, :])
    lanes_per_slot = WIDTH // RATIO
    slots = target * RATIO + lanes // lanes_per_slot
    addresses = slots * ROW_WIDTH + ROW_WIDTH - lanes_per_slot + lanes % lanes_per_slot
    tl.store(cache + row[:, None] + addresses[None, :], values, mask=write)
    _store_c8_rows(values, pages, scales, target + row, lanes, (row == 0) & write, WIDTH)


def copy_pool_keys_batched(cache, tables, keys, first, end, block_size, ratio, pages, scales):
    cache = cache.view(torch.bfloat16)
    batch, groups, width = keys.shape
    _copy_pool_keys_batched[(batch * groups,)](
        cache,
        tables,
        keys,
        pages,
        scales,
        first,
        end,
        batch,
        groups,
        triton.next_power_of_2(batch * groups),
        tables.stride(0),
        cache.shape[-1],
        block_size,
        ratio,
        width,
        num_warps=1,
    )
