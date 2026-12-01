# SPDX-License-Identifier: Apache-2.0
"""Materialize only QSA pages needed by this step's BF16 Union attention."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _mark_pages(
    indices,
    positions,
    lengths,
    requests,
    table,
    used,
    index_stride,
    table_stride,
    column_stride,
    num_requests,
    table_cols,
    num_pages,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    group_col = tl.arange(0, TILE)
    req = tl.load(requests + row)
    pos = tl.load(positions + row)
    valid_req = (req >= 0) & (req < num_requests) & (pos >= 0)
    safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1).to(tl.int64)
    length = tl.load(lengths + safe_req, valid_req, other=0)
    visible = tl.minimum(pos + 1, length)
    group = tl.load(indices + row * index_stride + group_col, group_col < GROUPS, other=-1)
    page_col = group // 32
    valid_col = valid_req & (group >= 0) & (group < visible // 4) & (page_col < table_cols)
    safe_col = tl.minimum(tl.maximum(page_col, 0), table_cols - 1).to(tl.int64)
    page = tl.load(table + safe_req * table_stride + safe_col * column_stride, valid_col, other=-1)
    valid_page = valid_col & (page >= 0) & (page < num_pages)
    safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_page, 1, valid_page)
    tail_col = visible // 128
    valid_tail = valid_req & (visible > 0) & (visible % 4 != 0) & (tail_col < table_cols)
    safe_tail_col = tl.minimum(tl.maximum(tail_col, 0), table_cols - 1).to(tl.int64)
    tail_page = tl.load(table + safe_req * table_stride + safe_tail_col * column_stride, valid_tail, other=-1)
    valid_tail_page = valid_tail & (tail_page >= 0) & (tail_page < num_pages)
    safe_tail_page = tl.minimum(tl.maximum(tail_page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_tail_page, 1, valid_tail_page)


@triton.jit
def _mark_request_pages(table, lengths, used, row_stride, col_stride, cols, num_pages, TILE: tl.constexpr):
    req = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    length = tl.load(lengths + req)
    valid_col = (col < cols) & (col * 128 < length)
    safe_col = tl.minimum(col, cols - 1).to(tl.int64)
    page = tl.load(table + req * row_stride + safe_col * col_stride, valid_col, other=-1)
    valid_page = valid_col & (page >= 0) & (page < num_pages)
    safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_page, 1, valid_page)


@triton.jit
def _scale(byte):
    exponent = byte.to(tl.uint32)
    value = (exponent << 23).to(tl.float32, bitcast=True)
    return tl.where(exponent == 255, float("nan"), tl.where(exponent == 0, 5.877471754111438e-39, value))


@triton.jit
def _decode_e2m1(byte, odd):
    nibble = tl.where(odd, byte >> 4, byte & 15)
    mag = (nibble & 7).to(tl.float32)
    # Positive E2M1 values are [0, .5, 1, 1.5, 2, 3, 4, 6].
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 6, mag - 2, (mag - 4) * 2))
    return tl.where((nibble & 8) != 0, -value, value)


@triton.jit
def _restore_pages(
    pages,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    FP4: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    dst_page = tile // (128 // ROWS)
    src_page = tl.load(pages + dst_page).to(tl.int64)
    row = tile % (128 // ROWS) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    src_row = (src_page * 128 + row) * HEADS + head
    mask = col[None, :] < DIM
    if FP4:
        src = src_row[:, None] * (DIM // 2) + col[None, :] // 2
        odd = (col[None, :] & 1) != 0
        key = _decode_e2m1(tl.load(k + src, mask, other=0), odd)
        value = _decode_e2m1(tl.load(v + src, mask, other=0), odd)
    else:
        src = src_row[:, None] * DIM + col[None, :]
        key = tl.load(k + src, mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = tl.load(v + src, mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    group = tl.arange(0, WIDTH // 32)
    key_scale = _scale(
        tl.load(ks + src_row[:, None] * (DIM // 32) + group[None, :], group[None, :] < DIM // 32, other=127)
    )
    key = (key.reshape(ROWS, WIDTH // 32, 32) * key_scale[:, :, None]).reshape(ROWS, WIDTH)
    # [page, 2, H, D, 2]; both 64-token tiles and both 32-token halves
    # carry the same per-channel scale for the entire sequence.
    value_scale = _scale(tl.load(vs + (src_page * 2 * HEADS + head) * DIM * 2 + col * 2, col < DIM, other=127))
    dst = ((dst_page.to(tl.int64) * 128 + row[:, None]) * HEADS + head) * DIM + col[None, :]
    tl.store(out_k + dst, key, mask)
    tl.store(out_v + dst, value * value_scale[None, :], mask)


@triton.jit
def _scatter_current(
    destinations,
    k,
    v,
    out_k,
    out_v,
    kr,
    kh,
    kc,
    vr,
    vh,
    vc,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    dest = tl.load(destinations + row).to(tl.int64)
    col = tl.arange(0, WIDTH)
    mask = (dest >= 0) & (col < DIM)
    dst = (dest * HEADS + head) * DIM + col
    tl.store(out_k + dst, tl.load(k + row * kr + head * kh + col * kc, mask, other=0), mask)
    tl.store(out_v + dst, tl.load(v + row * vr + head * vh + col * vc, mask, other=0), mask)


def prepare_union_pages(num_pages, slots, indices, positions, lengths, requests, table, request_page_limit):
    if num_pages <= 0:
        raise ValueError("Union page pool must be nonempty")
    groups = indices.shape[1] - 3
    used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
    if request_page_limit:
        cols = min(request_page_limit, table.shape[1])
        if table.shape[0] > 0 and cols > 0:
            _mark_request_pages[(table.shape[0], triton.cdiv(cols, 64))](
                table,
                lengths.contiguous(),
                used,
                table.stride(0),
                table.stride(1),
                cols,
                num_pages,
                TILE=64,
            )
    elif indices.shape[0] > 0 and table.shape[0] > 0 and table.shape[1] > 0 and groups > 0:
        _mark_pages[(indices.shape[0],)](
            indices,
            positions.contiguous(),
            lengths.contiguous(),
            requests.contiguous(),
            table,
            used,
            indices.stride(0),
            table.stride(0),
            table.stride(1),
            table.shape[0],
            table.shape[1],
            num_pages,
            GROUPS=groups,
            TILE=triton.next_power_of_2(groups),
        )
    pages = torch.nonzero(used).flatten()
    page_map = torch.where(used.bool(), used.cumsum(0, dtype=torch.int32) - 1, -1)
    slot = slots.reshape(-1).long()
    valid_slot = (slot >= 0) & (slot < num_pages * 128)
    page = page_map[(slot // 128).clamp(0, num_pages - 1)].long()
    dest = torch.where(valid_slot & (page >= 0), page * 128 + slot.remainder(128), -1)
    return pages, dest, page_map


def materialize_prepared_pages(cache, current_kv, pages, destinations):
    k, v, ks, vs = cache
    current_k, current_v = current_kv
    n = pages.numel()
    heads, dim = current_k.shape[-2:]
    fp4 = k.dtype == torch.uint8
    if k.shape[2] != heads or current_v.shape[-2:] != (heads, dim) or k.shape[-1] * (2 if fp4 else 1) != dim:
        raise ValueError("QSA Union cache shape does not match the current KV heads and dimension")
    shape = (max(n, 1), 128, heads, dim)
    if n:
        out_k = current_k.new_empty(shape)
        out_v = current_v.new_empty(shape)
        width = triton.next_power_of_2(dim)
        _restore_pages[(n * 4, heads)](
            pages,
            k.view(torch.uint8),
            v.view(torch.uint8),
            ks,
            vs,
            out_k,
            out_v,
            HEADS=heads,
            DIM=dim,
            WIDTH=width,
            ROWS=32,
            FP4=fp4,
        )
        rows = min(destinations.numel(), current_k.shape[0], current_v.shape[0])
        if rows:
            _scatter_current[(rows, heads)](
                destinations,
                current_k,
                current_v,
                out_k,
                out_v,
                *current_k.stride(),
                *current_v.stride(),
                HEADS=heads,
                DIM=dim,
                WIDTH=width,
            )
    else:
        out_k = current_k.new_zeros(shape)
        out_v = current_v.new_zeros(shape)
    return out_k, out_v
