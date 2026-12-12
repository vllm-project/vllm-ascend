# SPDX-License-Identifier: Apache-2.0
"""Materialize only QSA pages needed by this step's BF16 Union attention."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MXFP8_GROUP_SIZE,
    resolve_qsa_kv_layout,
)

# Marking a bounded request table avoids scanning every selected group on large batches.
_SPARSE_MARK_ELEMENT_THRESHOLD = 16384
_REQUEST_SUPERSET_PAGE_LIMIT = 4096
# Prefix-cached 128K prefill batches can schedule 16-32 requests whose logical
# page sums exceed 4096 while their shared prefix deduplicates to ~1K-3K
# physical pages inside `_mark_request_pages`.
_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT = 32768

# Mark columns within one request, then compact across the full physical page pool.
_MARK_COLUMNS_PER_TILE = 64
_COMPACT_PAGES_PER_TILE = 256
# Split a page across programs to bound the live FP32 dequantization buffers.
_RESTORE_ROWS_PER_TILE = 32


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
    PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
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
    GROUPS_PER_PAGE: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO
    page_col = group // GROUPS_PER_PAGE
    valid_col = valid_req & (group >= 0) & (group < visible // COMPRESS_RATIO) & (page_col < table_cols)
    safe_col = tl.minimum(tl.maximum(page_col, 0), table_cols - 1).to(tl.int64)
    page = tl.load(table + safe_req * table_stride + safe_col * column_stride, valid_col, other=-1)
    valid_page = valid_col & (page >= 0) & (page < num_pages)
    safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_page, 1, valid_page)
    tail_col = visible // PAGE_SIZE
    valid_tail = valid_req & (visible > 0) & (visible % COMPRESS_RATIO != 0) & (tail_col < table_cols)
    safe_tail_col = tl.minimum(tl.maximum(tail_col, 0), table_cols - 1).to(tl.int64)
    tail_page = tl.load(table + safe_req * table_stride + safe_tail_col * column_stride, valid_tail, other=-1)
    valid_tail_page = valid_tail & (tail_page >= 0) & (tail_page < num_pages)
    safe_tail_page = tl.minimum(tl.maximum(tail_page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_tail_page, 1, valid_tail_page)


@triton.jit
def _mark_request_pages(
    table, lengths, used, row_stride, col_stride, cols, num_pages, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    req = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    length = tl.load(lengths + req)
    valid_col = (col < cols) & (col * PAGE_SIZE < length)
    safe_col = tl.minimum(col, cols - 1).to(tl.int64)
    page = tl.load(table + req * row_stride + safe_col * col_stride, valid_col, other=-1)
    valid_page = valid_col & (page >= 0) & (page < num_pages)
    safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_page, 1, valid_page)


@triton.jit
def _decode_e8m0(byte):
    FP32_MANTISSA_BITS: tl.constexpr = 23
    E8M0_NAN: tl.constexpr = 255
    # E8M0 and FP32 share an exponent bias. Byte zero encodes 2**-127,
    # which is subnormal in FP32 and cannot be decoded by shifting alone.
    E8M0_MIN_SCALE: tl.constexpr = 5.877471754111438e-39
    exponent = byte.to(tl.uint32)
    value = (exponent << FP32_MANTISSA_BITS).to(tl.float32, bitcast=True)
    return tl.where(exponent == E8M0_NAN, float("nan"), tl.where(exponent == 0, E8M0_MIN_SCALE, value))


@triton.jit
def _decode_e2m1(byte, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Move the sign, exponent and single mantissa bit into FP16 positions.
    # All E2M1 codes, including signed zero and +/-0.5, are exactly representable
    # with the FP16 exponent bias. Compensate for the bias difference (15 - 1).
    packed = byte.to(tl.uint16)
    lo = ((packed & 7) << 9) | ((packed & 8) << 12)
    hi = ((packed & 112) << 5) | ((packed & 128) << 8)
    low = lo.to(tl.uint16).to(tl.float16, bitcast=True)
    high = hi.to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.join(low, high).reshape(ROWS, WIDTH).to(tl.float32) * 16384.0


@triton.jit
def _restore_pages(
    pages,
    restore_indices,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    PAGE_SIZE: tl.constexpr,
    SCALE_GROUP_SIZE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HND: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    FP4: tl.constexpr,
):
    TILES_PER_PAGE: tl.constexpr = PAGE_SIZE // ROWS
    head = tl.program_id(0) % HEADS
    tile = tl.program_id(0) // HEADS
    dst_page = tile // TILES_PER_PAGE
    if restore_indices is not None:
        dst_page = tl.load(restore_indices + dst_page)
        if dst_page < 0:
            return
    src_page = tl.load(pages + dst_page).to(tl.int64)
    row = tile % TILES_PER_PAGE * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    index = head * PAGE_SIZE + row if HND else row * HEADS + head
    src_row = src_page * PAGE_SIZE * HEADS + index
    mask = col[None, :] < DIM
    if FP4:
        # Read each packed byte only once and interleave the decoded pair in registers.
        packed_col = tl.arange(0, WIDTH // 2)
        offset = index[:, None] * (DIM // 2) + packed_col[None, :]
        packed_mask = packed_col[None, :] < DIM // 2
        key_bytes = tl.load(k + src_page * K_PAGE_STRIDE + offset, packed_mask, other=0)
        value_bytes = tl.load(v + src_page * V_PAGE_STRIDE + offset, packed_mask, other=0)
        key = _decode_e2m1(key_bytes, ROWS, WIDTH)
        value = _decode_e2m1(value_bytes, ROWS, WIDTH)
    else:
        offset = index[:, None] * DIM + col[None, :]
        key_bytes = tl.load(k + src_page * K_PAGE_STRIDE + offset, mask, other=0)
        value_bytes = tl.load(v + src_page * V_PAGE_STRIDE + offset, mask, other=0)
        key = key_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = value_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    E8M0_UNIT_SCALE: tl.constexpr = 127
    K_GROUPS: tl.constexpr = DIM // SCALE_GROUP_SIZE
    TILE_GROUPS: tl.constexpr = WIDTH // SCALE_GROUP_SIZE
    group = tl.arange(0, TILE_GROUPS)
    key_scale = _decode_e8m0(
        tl.load(ks + src_row[:, None] * K_GROUPS + group[None, :], group[None, :] < K_GROUPS, other=E8M0_UNIT_SCALE)
    )
    key = (key.reshape(ROWS, TILE_GROUPS, SCALE_GROUP_SIZE) * key_scale[:, :, None]).reshape(ROWS, WIDTH)
    # GBSA repeats the same static V scale in both half-pages and twice per channel.
    # Read the first copy from the first half-page.
    V_GROUPS_PER_PAGE: tl.constexpr = 2
    V_COPIES_PER_CHANNEL: tl.constexpr = 2
    v_head = head * V_GROUPS_PER_PAGE if HND else head
    scale_offset = (src_page * HEADS * V_GROUPS_PER_PAGE + v_head) * DIM * V_COPIES_PER_CHANNEL
    value_scale = _decode_e8m0(
        tl.load(vs + scale_offset + col * V_COPIES_PER_CHANNEL, col < DIM, other=E8M0_UNIT_SCALE)
    )
    dst = (dst_page.to(tl.int64) * PAGE_SIZE * HEADS + index[:, None]) * DIM + col[None, :]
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
    vr,
    kh,
    vh,
    kc,
    vc,
    HEADS: tl.constexpr,
    HND: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
):
    head = tl.program_id(0) % HEADS
    row = tl.program_id(0).to(tl.int64) // HEADS
    slot = tl.load(destinations + row).to(tl.int64)
    dest = (slot // PAGE_SIZE * HEADS + head) * PAGE_SIZE + slot % PAGE_SIZE if HND else slot * HEADS + head
    col = tl.arange(0, WIDTH)
    mask = (slot >= 0) & (col < DIM)
    tl.store(out_k + dest * DIM + col, tl.load(k + row * kr + head * kh + col * kc, mask, other=0), mask)
    tl.store(out_v + dest * DIM + col, tl.load(v + row * vr + head * vh + col * vc, mask, other=0), mask)


def uses_request_superset_pages(
    indices: torch.Tensor,
    table: torch.Tensor,
    request_page_limit: int = 0,
    *,
    superset_page_budget_ok: bool = False,
    num_query_rows: int | None = None,
) -> bool:
    """Return whether union page marking ignores per-layer sparse indices."""
    groups = indices.shape[1] - GBSA_RESIDUAL_TOKENS
    rows = indices.shape[0] if num_query_rows is None else num_query_rows
    return bool(request_page_limit) or (
        rows * groups >= _SPARSE_MARK_ELEMENT_THRESHOLD
        and (superset_page_budget_ok or 0 < table.shape[0] * table.shape[1] <= _REQUEST_SUPERSET_PAGE_LIMIT)
    )


def _request_page_mask(num_pages, table, lengths, cols):
    used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
    if table.shape[0] and cols:
        _mark_request_pages[(table.shape[0], triton.cdiv(cols, _MARK_COLUMNS_PER_TILE))](
            table,
            lengths.contiguous(),
            used,
            table.stride(0),
            table.stride(1),
            cols,
            num_pages,
            PAGE_SIZE=GBSA_PAGE_SIZE,
            TILE=_MARK_COLUMNS_PER_TILE,
        )
    return used


@triton.jit
def _compact_pages(mapping, history_rank, pages, restore_indices, count, TILE: tl.constexpr):
    physical = tl.program_id(0) * TILE + tl.arange(0, TILE)
    compact = tl.load(mapping + physical, physical < count, other=-1)
    rank = tl.load(history_rank + physical, physical < count, other=-1)
    tl.store(pages + tl.maximum(compact, 0), physical, compact >= 0)
    if restore_indices is not None:
        tl.store(restore_indices + tl.maximum(rank, 0), compact, rank >= 0)


def prepare_union_pages(
    num_pages,
    slots,
    indices,
    positions,
    lengths,
    requests,
    table,
    request_page_limit,
    *,
    history_lengths=None,
    active_table_cols: int = 0,
    superset_page_budget_ok: bool = False,
):
    if num_pages <= 0:
        raise ValueError("Union page pool must be nonempty")
    groups = indices.shape[1] - GBSA_RESIDUAL_TOKENS
    use_request_superset = uses_request_superset_pages(
        indices,
        table,
        request_page_limit,
        superset_page_budget_ok=superset_page_budget_ok,
    )
    if use_request_superset:
        cols = min(request_page_limit, table.shape[1]) if request_page_limit else table.shape[1]
        if active_table_cols > 0:
            cols = min(cols, active_table_cols)
        used = _request_page_mask(num_pages, table, lengths, cols)
    else:
        used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
        if indices.shape[0] > 0 and table.shape[0] > 0 and table.shape[1] > 0 and groups > 0:
            # TODO(A2/A3): Add non-conflicting sparse fallback for extreme batches
            # exceeding `_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT`.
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
                PAGE_SIZE=GBSA_PAGE_SIZE,
                COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
                GROUPS=groups,
                TILE=triton.next_power_of_2(groups),
            )
    page_map = torch.where(used.bool(), used.cumsum(0, dtype=torch.int32) - 1, -1)
    if history_lengths is None:
        pages = torch.nonzero(used).flatten()
        restore_indices = None
    else:
        # Shared pages need restoration if any request reads their history.
        # Read both counts together once per layout to size the BF16 workspace
        # and the restore launch independently of the logical page count.
        cols = min(active_table_cols, table.shape[1]) if active_table_cols else table.shape[1]
        history = _request_page_mask(num_pages, table, history_lengths, cols) & used
        history_rank = torch.where(history.bool(), history.cumsum(0, dtype=torch.int32) - 1, -1)
        count, restore_count = torch.stack((used.sum(), history.sum())).tolist()
        pages = torch.empty(count, dtype=torch.int64, device=table.device)
        restore_indices = torch.empty(restore_count, dtype=torch.int32, device=table.device)
        if count:
            _compact_pages[(triton.cdiv(num_pages, _COMPACT_PAGES_PER_TILE),)](
                page_map,
                history_rank,
                pages,
                restore_indices if restore_count else None,
                num_pages,
                TILE=_COMPACT_PAGES_PER_TILE,
            )
    return pages, compact_current_destinations(num_pages, slots, page_map), page_map, restore_indices


def compact_current_destinations(num_pages, slots, page_map):
    slot = slots.reshape(-1).long()
    valid_slot = (slot >= 0) & (slot < num_pages * GBSA_PAGE_SIZE)
    page = page_map[(slot // GBSA_PAGE_SIZE).clamp(0, num_pages - 1)].long()
    return torch.where(valid_slot & (page >= 0), page * GBSA_PAGE_SIZE + slot.remainder(GBSA_PAGE_SIZE), -1)


def materialize_prepared_pages(cache, current_kv, pages, destinations, *, restore_indices=None):
    """Restore selected MXFP4 or MXFP8 pages to BF16 and overlay fresh rows."""
    k, v, ks, vs = cache
    current_k, current_v = current_kv
    n = pages.numel()
    heads, layout = resolve_qsa_kv_layout(k)
    is_hnd = layout == "PA_BNBD"
    dim = current_k.shape[-1]
    # A raw-byte MXFP8 page still has one byte per channel.
    fp4 = k.dtype == torch.uint8 and k.shape[-1] * 2 == dim
    if (
        current_k.shape[-2] != heads
        or current_v.shape[-2:] != (heads, dim)
        or k.shape != v.shape
        or k.shape[-1] * (2 if fp4 else 1) != dim
    ):
        raise ValueError("QSA Union cache shape does not match current KV heads and dimension")
    shape = (max(n, 1), *k.shape[1:-1], dim)
    if n:
        out_k = current_k.new_empty(shape)
        out_v = current_v.new_empty(shape)
        width = triton.next_power_of_2(dim)
        restore_count = n if restore_indices is None else restore_indices.numel()
        if restore_count:
            tiles_per_page = GBSA_PAGE_SIZE // _RESTORE_ROWS_PER_TILE
            _restore_pages[(restore_count * tiles_per_page * heads,)](
                pages,
                restore_indices,
                k.view(torch.uint8),
                v.view(torch.uint8),
                ks,
                vs,
                out_k,
                out_v,
                PAGE_SIZE=GBSA_PAGE_SIZE,
                SCALE_GROUP_SIZE=MXFP8_GROUP_SIZE,
                K_PAGE_STRIDE=k.stride(0),
                V_PAGE_STRIDE=v.stride(0),
                HEADS=heads,
                HND=is_hnd,
                DIM=dim,
                WIDTH=width,
                ROWS=_RESTORE_ROWS_PER_TILE,
                FP4=fp4,
            )
        rows = min(destinations.numel(), current_k.shape[0], current_v.shape[0])
        if rows:
            _scatter_current[(rows * heads,)](
                destinations,
                current_k,
                current_v,
                out_k,
                out_v,
                current_k.stride(0),
                current_v.stride(0),
                current_k.stride(1),
                current_v.stride(1),
                current_k.stride(-1),
                current_v.stride(-1),
                HEADS=heads,
                HND=is_hnd,
                PAGE_SIZE=GBSA_PAGE_SIZE,
                DIM=dim,
                WIDTH=width,
            )
    else:
        out_k = current_k.new_zeros(shape)
        out_v = current_v.new_zeros(shape)
    return out_k, out_v
