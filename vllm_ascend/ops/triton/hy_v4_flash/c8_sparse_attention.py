# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 packed-C8 attention and its candidate preparation/read stages."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import (
    _LATENT,
    _ROPE,
    _ROWS_PER_PROGRAM,
    PackedC8KV,
    _decode_e4m3fn,
    cache_slots,
    dequantize_c8_rows,
)
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import c8_sparse_attention as c8_sparse_attention

_MAX_COMPACT_CANDIDATES = 8192
_QK_HEAD_TILE = 16
_QK_CANDIDATE_TILE = 32


@triton.jit
def _prepare_c8_candidates(
    source,
    packed,
    mask,
    lengths,
    used_lengths,
    indices,
    WIDTH: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    QUERIES: tl.constexpr,
    WINDOW: tl.constexpr,
    COMPACT: tl.constexpr,
    BLOCK: tl.constexpr,
    PRESERVE_GAPS: tl.constexpr = False,
):
    """Share visibility, stable packing and CANN lengths without extra launches.

    Optional outputs and the input mode are compile-time choices; each caller
    retains its tile size and launch options. Wide rows use bounded scans.
    """
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    if WINDOW:
        position = tl.load(source + row // QUERIES * ROW_STRIDE + row % QUERIES * COLUMN_STRIDE).to(tl.int64)
        length = tl.minimum(tl.maximum(position + 1, 0), WIDTH).to(tl.int32)
        start = tl.maximum(position + 1 - WIDTH, 0)
        value = tl.where(lane < length, start + lane, -1)
        tl.store(packed + row * WIDTH + lane, value, lane < WIDTH)
    elif BLOCK > 2048:
        # Bound scans at 2048 entries to retain the A5 UB limit at K8192.
        length = 0
        for tile in range(tl.cdiv(WIDTH, 2048)):
            column = tile * 2048 + tl.arange(0, 2048)
            value = tl.load(source + row * ROW_STRIDE + column * COLUMN_STRIDE, column < WIDTH, -1)
            live = (column < WIDTH) & (value >= 0)
            if COMPACT:
                destination = length + tl.cumsum(live.to(tl.int32), 0) - 1
                tl.store(packed + row * WIDTH + destination, value, live)
            length += tl.sum(live.to(tl.int32), 0)
        if COMPACT:
            tl.store(packed + row * WIDTH + lane, -1, (lane < WIDTH) & (lane >= length))
    else:
        value = tl.load(source + row * ROW_STRIDE + lane * COLUMN_STRIDE, lane < WIDTH, -1)
        live = value >= 0
        if COMPACT:
            live &= lane < WIDTH
        length = tl.sum(live.to(tl.int32), 0)
        if COMPACT:
            destination = tl.cumsum(live.to(tl.int32), 0) - 1
            tl.store(packed + row * WIDTH + lane, -1, (lane < WIDTH) & (lane >= length))
            tl.store(packed + row * WIDTH + destination, value, live)
    if mask is not None:
        tl.store(mask + row * WIDTH + lane, lane >= length, lane < WIDTH)
    if lengths is not None:
        tl.store(lengths + row, length)
        if PRESERVE_GAPS:
            tl.static_assert(not WINDOW and BLOCK <= 2048)
            # A sparse history list may contain holes before its current-group tail.
            # Indices address physical rows in the staging tensor.
            tl.store(used_lengths + row, tl.where(length > 0, WIDTH, 1))
            tl.store(indices + row * WIDTH + lane, tl.where(value >= 0, lane, -1), lane < WIDTH)
        else:
            tl.store(used_lengths + row, tl.maximum(length, 1))
            tl.store(indices + row * WIDTH + lane, lane, lane < WIDTH)


def _empty_c8_metadata(rows, width, device):
    lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    return lengths, torch.empty_like(lengths), torch.empty((rows, 1, 1, width), dtype=torch.int32, device=device)


def compact_c8_metadata(selected, *, preserve_gaps=False):
    """Prepare CANN lengths and indices for packed candidates."""
    rows, width = selected.shape
    metadata = _empty_c8_metadata(rows, width, selected.device)
    _prepare_c8_candidates[(rows,)](
        selected,
        None,
        None,
        *metadata,
        width,
        *selected.stride(),
        1,
        False,
        False,
        triton.next_power_of_2(width),
        PRESERVE_GAPS=preserve_gaps,
        num_warps=4,
    )
    return metadata


def window_c8_selection(logical, window):
    """Prepare consecutive window candidates and CANN metadata in one launch."""
    batch, queries = logical.shape
    selected = torch.empty((batch, queries, window), dtype=torch.int64, device=logical.device)
    metadata = _empty_c8_metadata(batch * queries, window, logical.device)
    _prepare_c8_candidates[(batch * queries,)](
        logical,
        selected,
        None,
        *metadata,
        window,
        *logical.stride(),
        queries,
        True,
        False,
        triton.next_power_of_2(window),
        num_warps=4,
    )
    return selected, metadata


@triton.jit(do_not_specialize=["count"])
def _read_c8_rows(
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    output,
    count,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    ROWS: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr = 0,
    TABLE_COLUMN_STRIDE: tl.constexpr = 1,
    POSITIONS_PER_REQUEST: tl.constexpr = 1,
    value_output=None,
    output_slots=None,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_bounds = i < count
    if positions is None:
        position = i
        live = in_bounds
    else:
        position = tl.load(positions + i, in_bounds, -1)
        live = in_bounds & (position >= 0)
    # Hot FlashMLA slots have no history to import. Mixed tiles keep the row masks.
    needs_copy = True
    if output_slots is not None:
        needs_copy = tl.sum(live.to(tl.int32), 0) > 0
    if needs_copy:
        table_offset = (position // PAGE_SIZE) * TABLE_COLUMN_STRIDE
        if TABLE_ROW_STRIDE:
            table_offset += (i // POSITIONS_PER_REQUEST) * TABLE_ROW_STRIDE
        page = tl.load(block_table + table_offset, live, 0).to(tl.int64)
        slot = page * PAGE_SIZE + position % PAGE_SIZE
        lane = tl.arange(0, LATENT)
        bits = tl.load(cache + slot[:, None] * ROW_BYTES + lane[None, :], live[:, None], 0)
        groups = tl.arange(0, LATENT // SCALE_TILE)
        scale = tl.load(
            scale_cache + slot[:, None] * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + groups[None, :],
            live[:, None],
            0.0,
        )
        # Read each scale once and broadcast it in the vector buffer to its 128 values.
        value = _decode_e4m3fn(bits).reshape((ROWS, LATENT // SCALE_TILE, SCALE_TILE))
        latent = (value * scale[:, :, None]).reshape((ROWS, LATENT))
        if value_output is not None:
            latent = latent.to(output.dtype.element_ty)
        output_live = in_bounds
        dst_row = i
        if output_slots is not None:
            dst_row = tl.load(output_slots + i, live, -1)
            output_live = live & (dst_row >= 0)
        dst = dst_row[:, None] * (LATENT + ROPE)
        tl.store(output + dst + lane[None, :], latent, output_live[:, None])
        if value_output is not None:
            tl.store(value_output + i[:, None] * LATENT + lane[None, :], latent, in_bounds[:, None])
        r = tl.arange(0, ROPE)
        rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + r[None, :], live[:, None], 0.0)
        if value_output is None:
            rope = rope.to(tl.float32)
        tl.store(output + dst + LATENT + r[None, :], rope, output_live[:, None])


def copy_c8_rows_to_bf16(cache, block_table, block_size, positions, output_slots, output):
    """Restore selected C8 rows directly into persistent BF16 ring slots.

    Negative positions/slots leave the destination unchanged. Reuse the common
    FP32 dequantizer, rounding once at its BF16 store, without a dense scratch KV.
    """
    if not (
        cache.device.type == "npu"
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= C8_ROW_BYTES
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_size in (64, 128)
        and positions.ndim == 2
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and output_slots.shape == positions.shape
        and output_slots.is_contiguous()
        and output_slots.dtype in (torch.int32, torch.int64)
        and block_table.ndim == 2
        and block_table.shape[0] == positions.shape[0]
        and block_table.dtype in (torch.int32, torch.int64)
        and output.ndim == 2
        and output.shape[-1] == _LATENT + _ROPE
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and all(t.device == cache.device for t in (block_table, positions, output_slots, output))
    ):
        raise ValueError("C8 ring copy requires paged NPU C8 rows, batched indices and contiguous BF16 output")
    if positions.numel():
        _read_c8_rows[(triton.cdiv(positions.numel(), _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            positions,
            output,
            positions.numel(),
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            block_table.stride(0),
            block_table.stride(1),
            positions.shape[1],
            output_slots=output_slots,
            num_warps=1,
            enable_fp_fusion=False,
            enable_graph_optimize=False,
        )


def gather_c8_rows(cache, block_table, block_size, positions, *, output=None):
    shape = (*positions.shape, _LATENT + _ROPE)
    if output is None:
        output = torch.empty(shape, dtype=torch.float32, device=cache.device)
    elif (
        output.shape != shape
        or output.dtype != torch.float32
        or output.device != cache.device
        or not output.is_contiguous()
    ):
        raise ValueError("C8 output must be contiguous FP32 with the requested shape and device")
    count = positions.numel()
    if count:
        _read_c8_rows[(triton.cdiv(count, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            positions.contiguous(),
            output,
            count,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            num_warps=1,
        )
    return output


def read_c8_banded(cache, block_table, block_size, rows):
    """Read contiguous BF16 K/V through the common C8 dequantizing reader."""
    key = torch.empty((rows, _LATENT + _ROPE), device=cache.device, dtype=torch.bfloat16)
    value = torch.empty((rows, _LATENT), device=cache.device, dtype=torch.bfloat16)
    if rows:
        _read_c8_rows[(triton.cdiv(rows, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            None,
            key,
            rows,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            value_output=value,
            num_warps=1,
        )
    return key, value


def gather_c8_rows_torch(cache, block_table, block_size, positions, *, padding_mask=None):
    """Read selected C8 rows through the page table, zeroing padded positions."""
    if not positions.numel():
        return cache.new_empty((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    if not block_table.numel() or not cache.shape[0]:
        return cache.new_zeros((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    logical = positions.clamp_min(0).long().flatten()
    slots = cache_slots(block_table, block_size, logical)
    if padding_mask is None:
        padding_mask = positions < 0
    else:
        # An all-padding Decode row can have a stale first block-table entry.
        slots.masked_fill_(padding_mask.flatten(), 0)
    packed = cache.index_select(0, slots)[:, :C8_ROW_BYTES].contiguous()
    rows = dequantize_c8_rows(packed).view(*positions.shape, _LATENT + _ROPE)
    return rows.masked_fill(padding_mask[..., None], 0)


def gather_prefill_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK scores and the selected 512-wide latent values."""
    rows = gather_c8_rows_torch(cache, block_table, block_size, positions)
    scores = torch.bmm(query.float(), rows.transpose(1, 2))
    return scores, rows[..., :_LATENT].contiguous()


def empty_packed_c8_rows(queries, candidates, device):
    return PackedC8KV(
        torch.empty((queries, candidates, _LATENT + _ROPE), dtype=torch.bfloat16, device=device),
        torch.empty((queries, 1, 1, candidates), dtype=torch.bool, device=device),
    )


def gather_compact_c8_packed_rows(cache, block_table, block_size, positions, *, output=None, queries_per_request=None):
    """Stable-pack BF16 KV from one page table or a batch of request tables.

    ``queries_per_request`` selects rank-wide tables, with adjacent query rows
    belonging to the same request. Both layouts use the same two launches.
    """
    queries, candidates = positions.shape
    batched = queries_per_request is not None
    if batched:
        if queries_per_request <= 0 or queries % queries_per_request or block_table.ndim != 2:
            raise ValueError("Batched C8 rows require equal query counts and a rank-wide page table")
        if block_table.shape[0] != queries // queries_per_request:
            raise ValueError("Batched C8 page table does not match the query batch")
    if output is None:
        output = empty_packed_c8_rows(queries, candidates, cache.device)
    values, mask = output
    if (
        values.shape != (queries, candidates, _LATENT + _ROPE)
        or mask.shape != (queries, 1, 1, candidates)
        or values.dtype != torch.bfloat16
        or mask.dtype != torch.bool
        or values.device != cache.device
        or mask.device != cache.device
        or not values.is_contiguous()
        or not mask.is_contiguous()
    ):
        raise ValueError("Packed C8 output must be contiguous BF16 KV and a matching boolean mask")
    use_direct_layout = (
        cache.device.type == "npu"
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= _LATENT + 2 * _ROPE + 4 * (_LATENT // SFA_QSFA_TILE_SIZE)
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_size > 0
        and block_table.dtype in (torch.int32, torch.int64)
        and block_table.device == cache.device
        and positions.device == cache.device
        and positions.dtype in (torch.int32, torch.int64)
        and candidates <= _MAX_COMPACT_CANDIDATES
        and (batched or (block_table.ndim == 1 and block_table.is_contiguous() and positions.stride(1) == 1))
    )
    if not use_direct_layout:
        if batched:
            for request in range(block_table.shape[0]):
                slots = slice(request * queries_per_request, (request + 1) * queries_per_request)
                gather_compact_c8_packed_rows(
                    cache,
                    block_table[request],
                    block_size,
                    positions[slots],
                    output=PackedC8KV(values[slots], mask[slots]),
                )
            return PackedC8KV(values, mask)
        # Compact indices before reading 576-wide rows so holes and leading padding
        # have the same layout as in the fused reader. Dequantization stays in FP32.
        order = torch.argsort((positions < 0).to(torch.int32), dim=1, stable=True)
        packed = positions.gather(1, order)
        invalid = packed < 0
        values.copy_(gather_c8_rows_torch(cache, block_table, block_size, packed, padding_mask=invalid))
        mask.copy_(invalid[:, None, None, :])
        return PackedC8KV(values, mask)
    if batched:
        positions = positions.contiguous()
    packed = torch.empty((queries, candidates), dtype=positions.dtype, device=positions.device)
    if queries and candidates:
        _prepare_c8_candidates[(queries,)](
            positions,
            packed,
            mask,
            None,
            None,
            None,
            candidates,
            *positions.stride(),
            1,
            False,
            True,
            triton.next_power_of_2(candidates),
            num_warps=1,
        )
        # Retain FP32 dequantization, then round once on the BF16 output store.
        _read_c8_rows[(triton.cdiv(packed.numel(), _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            packed,
            values,
            packed.numel(),
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            block_table.stride(0) if batched else 0,
            block_table.stride(1) if batched else 1,
            queries_per_request * candidates if batched else 1,
            num_warps=1,
            enable_fp_fusion=False,
            enable_graph_optimize=False,
        )
    return PackedC8KV(values, mask)


def gather_compact_c8_batch(cache, block_table, block_size, positions, queries_per_request, *, output):
    """Read rank-wide page tables through the common compact C8 wrapper."""
    return gather_compact_c8_packed_rows(
        cache, block_table, block_size, positions, output=output, queries_per_request=queries_per_request
    )


@triton.jit
def _read_c8_qk(
    query,
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    scores,
    values,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    CANDIDATE_TILE: tl.constexpr,
):
    qi = tl.program_id(0)
    row = tl.program_id(1) * CANDIDATE_TILE + tl.arange(0, CANDIDATE_TILE)
    head = tl.arange(0, HEAD_TILE)
    position = tl.load(positions + qi * TOPK + row, row < TOPK, -1)
    live = position >= 0
    page = tl.load(block_table + position // PAGE_SIZE, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    q_base = (qi * HEADS + head[:, None]) * (LATENT + ROPE)
    value_base = (qi * TOPK + row[:, None]) * LATENT
    acc = tl.zeros((HEAD_TILE, CANDIDATE_TILE), tl.float32)

    lane = tl.arange(0, SCALE_TILE)
    for group in tl.static_range(LATENT // SCALE_TILE):
        col = group * SCALE_TILE + lane
        q = tl.load(query + q_base + col[None, :], head[:, None] < HEADS, 0).to(tl.float32)
        bits = tl.load(cache + slot[:, None] * ROW_BYTES + col[None, :], live[:, None], 0)
        scale = tl.load(scale_cache + slot * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + group, live, 0)
        k = _decode_e4m3fn(bits) * scale[:, None]
        tl.store(values + value_base + col[None, :], k, row[:, None] < TOPK)
        acc = tl.dot(q, tl.trans(k), acc, input_precision="ieee")

    rope = tl.arange(0, ROPE)
    q_rope = tl.load(query + q_base + LATENT + rope[None, :], head[:, None] < HEADS, 0).to(tl.float32)
    k_rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + rope[None, :], live[:, None], 0).to(
        tl.float32
    )
    acc = tl.dot(q_rope, tl.trans(k_rope), acc, input_precision="ieee")
    tl.store(
        scores + (qi * HEADS + head[:, None]) * TOPK + row[None, :],
        acc,
        (head[:, None] < HEADS) & (row[None, :] < TOPK),
    )


def supports_c8_qk_heads(heads: int) -> bool:
    return 0 < heads <= _QK_HEAD_TILE


def gather_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK and the 512 latent values needed by PV for each candidate."""
    if query.ndim != 3 or not supports_c8_qk_heads(query.shape[1]):
        raise ValueError("C8 QK requires between 1 and 16 attention heads")
    if (
        query.shape[2] != _LATENT + _ROPE
        or not query.is_contiguous()
        or cache.ndim != 2
        or cache.dtype != torch.uint8
        or not cache.is_contiguous()
        or cache.shape[1] < _LATENT + 2 * _ROPE + 16
        or cache.shape[1] % 4
        or cache.storage_offset() % 4
        or block_table.ndim != 1
        or not block_table.is_contiguous()
        or block_table.dtype not in (torch.int32, torch.int64)
        or block_size <= 0
        or positions.ndim != 2
        or positions.shape[0] != query.shape[0]
        or positions.dtype not in (torch.int32, torch.int64)
        or any(tensor.device != query.device for tensor in (cache, block_table, positions))
    ):
        raise ValueError("C8 QK requires dense 576-channel queries and compatible packed cache/table/position layouts")
    queries, heads, _ = query.shape
    topk = positions.shape[1]
    scores = torch.empty((queries, heads, topk), dtype=torch.float32, device=query.device)
    values = torch.empty((queries, topk, _LATENT), dtype=torch.float32, device=query.device)
    _read_c8_qk[(queries, triton.cdiv(topk, _QK_CANDIDATE_TILE))](
        query,
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        block_table,
        positions.contiguous(),
        scores,
        values,
        cache.shape[-1],
        block_size,
        _LATENT,
        _ROPE,
        SFA_QSFA_TILE_SIZE,
        heads,
        topk,
        _QK_HEAD_TILE,
        _QK_CANDIDATE_TILE,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return scores, values


def attend_compact_c8(query, packed, selected, sink, scale, *, fuse_metadata=False, prepared_metadata=None):
    """Treat each verification slot as one independent sparse-attention batch."""
    queries, heads, _ = query.shape
    width = selected.shape[-1]
    preserve_gaps = heads == 32 and width == 2048
    if prepared_metadata is not None:
        lengths, used_lengths, indices = prepared_metadata
    elif fuse_metadata:
        lengths, used_lengths, indices = compact_c8_metadata(selected, preserve_gaps=preserve_gaps)
    else:
        lengths = (selected >= 0).sum(dim=-1, dtype=torch.int32)
        used_lengths = lengths.clamp_min(1)
        indices = torch.arange(width, device=query.device, dtype=torch.int32)
        indices = indices.view(1, 1, 1, width).expand(queries, 1, 1, width).contiguous()
        if preserve_gaps:
            # Two Python integer branches in torch.where would promote lengths to int64.
            used_lengths.masked_fill_(lengths > 0, width)
            indices = indices.masked_fill(selected[:, None, None] < 0, -1)
    # The sparse Decode route retains physical slot indices across holes. For
    # sliding windows the valid candidates are contiguous and lengths trim the tail.
    kv = packed.view(queries, width, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context = c8_sparse_attention(
        query.view(queries, 1, heads, 576),
        kv,
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=used_lengths,
        layout_query="BSND",
        layout_kv="BSND",
    )
    return context[:, 0].masked_fill(lengths[:, None, None] == 0, 0)
