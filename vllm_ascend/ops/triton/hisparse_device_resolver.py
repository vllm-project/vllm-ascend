# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Translate C8 indices and compact sparse Host misses for the A3 resolver."""

from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import _resolve_triton_ascend_op

TILE = 128
_ADDRESS_TILE = 1024
_sort = _resolve_triton_ascend_op("sort") if HAS_TRITON else None


@triton.jit
def _gather_table_row(
    table,
    row,
    column,
    row_valid,
    NUM_ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PADDED: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    MISSING: tl.constexpr,
):
    # Use aligned vector reads for the dense row. Gather from UB afterward.
    # Bound row and gather indices even when the caller will mask their lanes.
    safe_row = tl.minimum(tl.maximum(row, 0), NUM_ROWS - 1)
    dense_column = tl.arange(0, PADDED)
    dense = tl.load(
        table + safe_row * ROW_STRIDE + dense_column * COL_STRIDE,
        row_valid & (dense_column < COLS),
        other=MISSING,
    )
    safe_column = tl.minimum(tl.maximum(column, 0), COLS - 1)
    # A3 tl.gather exposes FP32, not INT32. Bitcasts preserve exact page IDs.
    return tl.gather(dense.to(tl.float32, bitcast=True), safe_column, 0).to(tl.int32, bitcast=True)


@triton.jit
def _read_page_table(
    table,
    row,
    column,
    row_valid,
    valid,
    NUM_ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PADDED: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    MISSING: tl.constexpr,
):
    # Keep the page-table working set bounded for long-context deployments.
    if PADDED <= 2048:
        return _gather_table_row(
            table,
            row,
            column,
            row_valid,
            NUM_ROWS,
            COLS,
            PADDED,
            ROW_STRIDE,
            COL_STRIDE,
            MISSING,
        )
    safe_row = tl.minimum(tl.maximum(row, 0), NUM_ROWS - 1)
    safe_column = tl.minimum(tl.maximum(column, 0), COLS - 1)
    return tl.load(table + safe_row * ROW_STRIDE + safe_column * COL_STRIDE, valid, other=MISSING)


@triton.jit
def _translate_addresses(
    logical,
    requests,
    states,
    source,
    resident,
    live,
    translated,
    SOURCE_ROWS: tl.constexpr,
    SOURCE_COLS: tl.constexpr,
    RESIDENT_ROWS: tl.constexpr,
    RESIDENT_COLS: tl.constexpr,
    STATE_MAP_ROWS: tl.constexpr,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    HOST_ROWS: tl.constexpr,
    SOURCE_BLOCK: tl.constexpr,
    RESIDENT_BLOCK: tl.constexpr,
    NULL_BLOCK: tl.constexpr,
    LOGICAL_R: tl.constexpr,
    LOGICAL_C: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    SOURCE_R: tl.constexpr,
    SOURCE_C: tl.constexpr,
    RESIDENT_R: tl.constexpr,
    RESIDENT_C: tl.constexpr,
    SOURCE_PAD: tl.constexpr,
    RESIDENT_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    live_rows = tl.minimum(tl.maximum(tl.load(live), 0), ROWS)
    request = tl.load(requests + row * REQUEST_STRIDE, row < live_rows, other=-1)
    state = tl.load(states + request * STATE_STRIDE, (request >= 0) & (request < STATE_MAP_ROWS), other=-1)
    token = tl.load(logical + row * LOGICAL_R + col * LOGICAL_C, (col < TOPK) & (state >= 0), other=-1)
    logical_id = tl.maximum(token, 0)
    resident_col = logical_id // RESIDENT_BLOCK
    resident_offset = logical_id % RESIDENT_BLOCK
    resident_row_valid = (state >= 0) & (state < RESIDENT_ROWS)
    resident_valid = (token >= 0) & resident_row_valid & (resident_col < RESIDENT_COLS)
    resident_page = _read_page_table(
        resident,
        state,
        resident_col,
        resident_row_valid,
        resident_valid,
        RESIDENT_ROWS,
        RESIDENT_COLS,
        RESIDENT_PAD,
        RESIDENT_R,
        RESIDENT_C,
        -1,
    )
    hbm = resident_valid & (resident_page >= 0) & (resident_page != NULL_BLOCK)
    hbm &= resident_page <= (2147483647 - resident_offset) // RESIDENT_BLOCK
    source_col = logical_id // SOURCE_BLOCK
    source_offset = logical_id % SOURCE_BLOCK
    source_row_valid = (request >= 0) & (request < SOURCE_ROWS)
    source_valid = (token >= 0) & ~hbm & source_row_valid & (source_col < SOURCE_COLS)
    source_page = _read_page_table(
        source,
        request,
        source_col,
        source_row_valid,
        source_valid,
        SOURCE_ROWS,
        SOURCE_COLS,
        SOURCE_PAD,
        SOURCE_R,
        SOURCE_C,
        0,
    )
    source_valid &= (source_page > 0) & (source_page <= (HOST_ROWS - 1 - source_offset) // SOURCE_BLOCK)
    host = tl.where(source_valid, source_page, 0) * SOURCE_BLOCK + source_offset
    hbm_row = tl.where(hbm, resident_page, 0) * RESIDENT_BLOCK + resident_offset
    label = tl.where(hbm, hbm_row, tl.where(source_valid, -2 - host, -1))
    tl.store(translated + row * TOPK + col, label, col < TOPK)


@triton.jit
def _pack_misses(
    requests,
    states,
    owner_map,
    table,
    tags,
    reverse,
    live,
    translated,
    attention,
    hit_slots,
    miss_count,
    bad_count,
    miss_packets,
    plan,
    groups,
    row_owners,
    STATE_MAP_ROWS: tl.constexpr,
    TAG_ROWS: tl.constexpr,
    HOT: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
    ATTENTION_STRIDE: tl.constexpr,
    CAPACITY: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    TAG_R: tl.constexpr,
    TAG_C: tl.constexpr,
    TAG_PAD: tl.constexpr,
    TABLE_R: tl.constexpr,
    TABLE_C: tl.constexpr,
    PLAN_R: tl.constexpr,
    BITMAP_WORDS: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TABLE_PAD: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    lane = tl.arange(0, TILE)
    col = tile * TILE + lane
    valid_rows = tl.minimum(tl.maximum(tl.load(live), 0), ROWS)
    active = row < valid_rows
    request = tl.load(requests + row * REQUEST_STRIDE, active, other=-1)
    state = tl.load(states + request * STATE_STRIDE, (request >= 0) & (request < STATE_MAP_ROWS), other=-1)
    owner = tl.load(owner_map + state, (state >= 0) & (state < TAG_ROWS), other=-1)
    label = tl.load(translated + row * TOPK + col, (col < TOPK) & (owner >= 0), other=-1)
    hbm = label >= 0
    hbm_row = tl.maximum(label, 0)
    source_valid = label <= -2
    host = tl.maximum(-2 - label, 0)
    # CANN can lower the gather as scalar GM reads before selecting the
    # lane mask. Clamp each address component before forming the pointer.
    owner_ok = (owner >= 0) & (owner < OWNER_ROWS)
    safe_owner = tl.minimum(tl.maximum(owner, 0), OWNER_ROWS - 1)
    safe_key = tl.minimum(host, WIDTH - 1)
    slot = tl.load(
        reverse + safe_owner.to(tl.int64) * WIDTH + safe_key, owner_ok & source_valid & (host < WIDTH), other=-1
    ).to(tl.int32)
    slot_ok = source_valid & (slot >= 0) & (slot < HOT)
    safe_state = tl.minimum(tl.maximum(state, 0), TAG_ROWS - 1)
    safe_slot = tl.minimum(tl.maximum(slot, 0), HOT - 1)
    tag = _gather_table_row(
        tags,
        safe_state,
        safe_slot,
        owner_ok,
        TAG_ROWS,
        HOT,
        TAG_PAD,
        TAG_R,
        TAG_C,
        -1,
    )
    hit = slot_ok & (tag == host)
    block_column = safe_slot // HOT_BLOCK
    block_no = tl.arange(0, TABLE_PAD)
    safe_request = tl.minimum(tl.maximum(request, 0), TABLE_ROWS - 1)
    safe_block_no = tl.minimum(block_no, TABLE_COLS - 1)
    blocks = tl.load(
        table + safe_request * TABLE_R + safe_block_no * TABLE_C,
        (owner >= 0) & (request < TABLE_ROWS) & (block_no < TABLE_COLS),
        other=-1,
    )
    at_block = tl.minimum(block_column, TABLE_PAD - 1)
    block = tl.gather(blocks.to(tl.float32), at_block, 0).to(tl.int32)
    physical_hit = tl.maximum(block, 0) * ATTENTION_STRIDE + safe_slot % HOT_BLOCK
    physical_hbm = hbm_row // HOT_BLOCK * ATTENTION_STRIDE + hbm_row % HOT_BLOCK
    physical = tl.where(hbm, physical_hbm, physical_hit)
    mapped = (hbm | (hit & (block >= 0) & (block_column < TABLE_COLS))) & (physical < CAPACITY)
    is_miss = source_valid & ~hit
    tl.store(attention + row * TOPK + col, tl.where(mapped, physical, -1), col < TOPK)
    tl.store(hit_slots + row * TOPK + col, tl.where(hit, slot, -1), col < TOPK)
    tl.store(plan + row * PLAN_R + col, -1, col < TOPK)
    if tile == 0:
        tl.store(row_owners + row, tl.where(active, owner, -1))
        tl.store(plan + row * PLAN_R + TOPK + tl.arange(0, BITMAP_WORDS), 0)
        previous = tl.load(requests + tl.maximum(row - 1, 0) * REQUEST_STRIDE, (row > 0) & active, other=-1)
        leader = active & (request >= 0) & (request != previous)
        count_rows = 0
        if leader:
            candidates = tl.arange(0, ROWS_PAD)
            next_row = row + 1 + candidates
            following = tl.load(
                requests + tl.minimum(next_row, ROWS - 1) * REQUEST_STRIDE, next_row < valid_rows, other=-1
            )
            end = tl.min(tl.where(following != request, next_row, valid_rows), 0)
            count_rows = end - row
        field = tl.arange(0, 8)
        value = tl.where(
            field == 0,
            row,
            tl.where(
                field == 1,
                count_rows,
                tl.where(
                    field == 2,
                    state,
                    tl.where(field == 3, owner, tl.where(field == 4, request, tl.where(field == 5, 1, 0))),
                ),
            ),
        )
        tl.store(groups + row * 8 + field, tl.where(leader, value, 0))

    packet = row * tl.cdiv(TOPK, TILE) + tile
    marks = is_miss.to(tl.int32)
    count = tl.sum(marks, 0)
    invalid = active & (col < TOPK) & ~mapped & ~is_miss
    tl.store(miss_count + packet, count)
    tl.store(bad_count + packet, tl.sum(invalid.to(tl.int32), 0))
    if count != 0:
        order = _sort(tl.where(is_miss, lane.to(tl.float32), float("inf")), descending=False)
        at = tl.minimum(order, TILE - 1).to(tl.int32)
        sorted_host = tl.gather(host.to(tl.float32), at, 0).to(tl.int32)
        position = packet * TILE + lane
        # The Host row fits in 24 bits. Attach the 7-bit tile lane after the FP32 gather.
        packet_word = (sorted_host << 7) | at
        tl.store(miss_packets + position, packet_word, lane < count)


def build_device_resolve_packets(inputs, reverse, owners, translated, outputs, geometry):
    """Publish physical hits and Host miss packets in-place on the current stream."""
    logical, table, requests, states, source, resident, live, tags, _ = inputs
    attention, hit_slots, miss_count, bad_count, miss_packets, plan, groups, row_owners = outputs
    rows, topk = logical.shape
    host_rows, hot_block, source_block, resident_block, null, stride, _, capacity = geometry
    # Reuse each dense page-table read across more Top-K entries. Keep the
    # packing tile and the native miss-packet layout independent of this grid.
    address_grid = (rows, triton.cdiv(topk, _ADDRESS_TILE))
    _translate_addresses[address_grid](
        logical,
        requests,
        states,
        source,
        resident,
        live,
        translated,
        *source.shape,
        *resident.shape,
        states.numel(),
        rows,
        topk,
        _ADDRESS_TILE,
        host_rows,
        source_block,
        resident_block,
        null,
        *logical.stride(),
        requests.stride(0),
        states.stride(0),
        *source.stride(),
        *resident.stride(),
        max(_ADDRESS_TILE, triton.next_power_of_2(source.shape[1])),
        max(_ADDRESS_TILE, triton.next_power_of_2(resident.shape[1])),
        multibuffer=False,
    )
    packet_grid = (rows, triton.cdiv(topk, TILE))
    _pack_misses[packet_grid](
        requests,
        states,
        owners,
        table,
        tags,
        reverse,
        live,
        translated,
        attention,
        hit_slots,
        miss_count,
        bad_count,
        miss_packets,
        plan,
        groups,
        row_owners,
        states.numel(),
        *tags.shape,
        reverse.shape[1],
        topk,
        TILE,
        hot_block,
        stride,
        capacity,
        requests.stride(0),
        states.stride(0),
        *tags.stride(),
        triton.next_power_of_2(tags.shape[1]),
        *table.stride(),
        plan.stride(0),
        plan.size(1) - topk,
        triton.next_power_of_2(rows),
        rows,
        *table.shape,
        max(TILE, triton.next_power_of_2(table.shape[1])),
        reverse.shape[0],
        multibuffer=False,
    )
