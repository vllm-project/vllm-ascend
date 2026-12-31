# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare physical KV rows for DeepSeek V4.1 FlashMLA decode."""

import torch
from vllm.triton_utils import tl, triton

SLOT_ALIGNMENT = 64
MAX_MAPPING_PROGRAMS = 32


@triton.jit
def _map_row(
    indices,
    lengths,
    pages,
    output,
    row,
    owner,
    live,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Columns: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IndexRow: tl.constexpr,
    IndexCol: tl.constexpr,
    LengthStride: tl.constexpr,
    PageRow: tl.constexpr,
    PageCol: tl.constexpr,
    HasLengths: tl.constexpr,
):
    columns = tl.arange(0, Columns)
    valid = live & (columns < Width)
    if HasLengths:
        valid &= columns < tl.load(lengths + row * LengthStride, live, 0)
    logical = tl.load(indices + row * IndexRow + columns * IndexCol, valid, -1).to(tl.int32)
    logical_page = tl.maximum(logical, 0) // PageSize
    valid &= (logical >= 0) & (logical_page < PageCount)
    page = tl.load(pages + owner * PageRow + logical_page * PageCol, valid, 0)
    slot = tl.where(valid & (page > 0), page * PageSize + logical % PageSize, -1)
    tl.store(output + row * Padded + columns, slot, columns < Padded)


@triton.jit
def _flashmla_build_swa_rows(
    starts,
    slots,
    positions,
    indices,
    lengths,
    pages,
    physical,
    positions_i32,
    invalid,
    long_lengths,
    write_slots,
    tokens,
    requests,
    source_rows,
    slot_rows,
    StoreWriteSlots: tl.constexpr,
    ReqTile: tl.constexpr,
    LongTopK: tl.constexpr,
    StartStride: tl.constexpr,
    SlotStride: tl.constexpr,
    PosStride: tl.constexpr,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Columns: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IndexRow: tl.constexpr,
    IndexCol: tl.constexpr,
    LengthStride: tl.constexpr,
    PageRow: tl.constexpr,
    PageCol: tl.constexpr,
    HasLengths: tl.constexpr,
):
    req_ids = tl.arange(0, ReqTile)
    ends = tl.load(starts + (req_ids + 1) * StartStride, req_ids < requests, 0)
    last = tl.load(starts + requests * StartStride)
    for row in range(tl.program_id(0), tokens, tl.num_programs(0)):
        owner = tl.minimum(tl.sum(((req_ids < requests) & (row >= ends)).to(tl.int32), 0), requests - 1)
        slot = tl.load(slots + row * SlotStride, row < slot_rows, -1)
        if StoreWriteSlots:
            tl.store(write_slots + row, slot.to(tl.int32))
        live = (row < source_rows) & (row < last) & (slot >= 0)
        pos = tl.load(positions + row * PosStride, live, 0).to(tl.int32)
        tl.store(positions_i32 + row, pos)
        tl.store(invalid + row, ~live)
        tl.store(long_lengths + row, tl.where(live, LongTopK, 0))
        _map_row(
            indices,
            lengths,
            pages,
            physical,
            row,
            owner,
            live,
            Width,
            Padded,
            Columns,
            PageSize,
            PageCount,
            IndexRow,
            IndexCol,
            LengthStride,
            PageRow,
            PageCol,
            HasLengths,
        )


@triton.jit(do_not_specialize=["tokens"])
def _build_row_owner(
    starts, owners, tokens, requests, StartStride: tl.constexpr, Rows: tl.constexpr, Requests: tl.constexpr
):
    row = tl.program_id(0) * Rows + tl.arange(0, Rows)
    req = tl.arange(0, Requests)
    ends = tl.load(starts + (req + 1) * StartStride, req < requests, 0)
    last = tl.load(starts + requests * StartStride)
    owner = tl.sum(((req[None, :] < requests) & (row[:, None] >= ends[None, :])).to(tl.int32), 1)
    tl.store(owners + row, tl.where(row < last, owner, -1), row < tokens)


@triton.jit
def _flashmla_map_shared_long_rows(
    row_owner,
    seq_lens,
    indices,
    lengths,
    pages,
    physical,
    tokens,
    SeqStride: tl.constexpr,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Columns: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IndexRow: tl.constexpr,
    IndexCol: tl.constexpr,
    LengthStride: tl.constexpr,
    PageRow: tl.constexpr,
    PageCol: tl.constexpr,
    HasLengths: tl.constexpr,
):
    for row in range(tl.program_id(0), tokens, tl.num_programs(0)):
        owner = tl.load(row_owner + row)
        live = tl.load(seq_lens + owner * SeqStride, owner >= 0, 0) > 0
        _map_row(
            indices,
            lengths,
            pages,
            physical,
            row,
            owner,
            live,
            Width,
            Padded,
            Columns,
            PageSize,
            PageCount,
            IndexRow,
            IndexCol,
            LengthStride,
            PageRow,
            PageCol,
            HasLengths,
        )


def _geometry(indices, lengths, pages, page_size):
    indices = indices.flatten(1)
    lengths = lengths.reshape(-1) if lengths is not None else None
    width = indices.shape[1]
    padded = triton.cdiv(width, SLOT_ALIGNMENT) * SLOT_ALIGNMENT
    geometry = (
        width,
        padded,
        triton.next_power_of_2(padded),
        page_size,
        pages.shape[1],
        *indices.stride(),
        lengths.stride(0) if lengths is not None else 0,
        *pages.stride(),
        lengths is not None,
    )
    return indices, indices if lengths is None else lengths, geometry


def allocate_swa_rows(positions, width, capacity):
    padded = triton.cdiv(width, SLOT_ALIGNMENT) * SLOT_ALIGNMENT
    return (
        positions.new_empty((capacity, padded), dtype=torch.int32),
        positions.new_empty(capacity, dtype=torch.int32),
        positions.new_empty(capacity, dtype=torch.bool),
        positions.new_empty(capacity, dtype=torch.int32),
    )


def build_swa_rows(metadata, indices, lengths, positions, long_topk, rows, *, write_slots=None):
    """Publish SWA slots and native positions together, masking padded queries."""
    pages = metadata.block_table
    indices, lengths, geometry = _geometry(indices, lengths, pages, metadata.storage_block_size)
    tokens = rows[0].shape[0]
    requests = metadata.num_reqs
    slots = metadata.flat_slot_mapping
    if slots is None:
        # A decode-only PCP rank can have a peer with prefill. Global cache
        # writes own the slots, so use nonnegative local positions solely as
        # the read validity mask. Never publish them as physical write slots.
        assert write_slots is None
        slots = positions[: metadata.num_actual_tokens]
    source_rows = min(slots.numel(), positions.numel(), indices.shape[0], lengths.shape[0])
    _flashmla_build_swa_rows[(min(tokens, MAX_MAPPING_PROGRAMS),)](
        metadata.query_start_loc,
        slots,
        positions,
        indices,
        lengths,
        pages,
        *rows,
        slots if write_slots is None else write_slots,
        tokens,
        requests,
        source_rows,
        slots.numel(),
        write_slots is not None,
        triton.next_power_of_2(requests),
        long_topk,
        metadata.query_start_loc.stride(0),
        slots.stride(0),
        positions.stride(0),
        *geometry,
    )


def build_row_owner(query_start_loc, row_owner):
    """Refresh a persistent int32 owner vector before replay, with -1 for padded rows."""
    requests = query_start_loc.numel() - 1
    tokens = row_owner.numel()
    if tokens == 0:
        return
    if requests == 0:
        row_owner.fill_(-1)
        return
    rows = 16
    _build_row_owner[(triton.cdiv(tokens, rows),)](
        query_start_loc,
        row_owner,
        tokens,
        requests,
        query_start_loc.stride(0),
        rows,
        triton.next_power_of_2(requests),
    )


def map_long_rows(indices, lengths, metadata, page_size, tokens):
    pages = metadata.block_table
    indices, lengths, geometry = _geometry(indices[:tokens], lengths, pages, page_size)
    slots = indices.new_empty((tokens, geometry[1]), dtype=torch.int32)
    _flashmla_map_shared_long_rows[(min(tokens, MAX_MAPPING_PROGRAMS),)](
        metadata.flashmla_row_owner,
        metadata.seq_lens,
        indices,
        lengths,
        pages,
        slots,
        tokens,
        metadata.seq_lens.stride(0),
        *geometry,
    )
    return slots
