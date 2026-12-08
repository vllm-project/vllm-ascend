# SPDX-License-Identifier: Apache-2.0
"""Materialize only QSA pages needed by this step's BF16 Union attention."""

import torch
from vllm.triton_utils import tl, triton

_SPARSE_MARK_ELEMENT_THRESHOLD = 16384
_REQUEST_SUPERSET_PAGE_LIMIT = 4096
# Prefix-cached 128K prefill batches can schedule 16-32 requests whose logical
# page sums exceed 4096 while their shared prefix deduplicates to ~1K-3K
# physical pages inside `_mark_request_pages`.
_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT = 32768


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
def _restore_mxfp8_pages(
    pages,
    restore_indices,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    PAGE_STRIDE: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    tile = tl.program_id(0)
    dst_page = tile // (128 // ROWS)
    if restore_indices is not None:
        dst_page = tl.load(restore_indices + dst_page)
        if dst_page < 0:
            return
    src_page = tl.load(pages + dst_page).to(tl.int64)
    row = tile % (128 // ROWS) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    src_row = src_page * 128 + row
    src = src_page * PAGE_STRIDE + row[:, None] * DIM + col[None, :]
    mask = col[None, :] < DIM
    key = tl.load(k + src, mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    value = tl.load(v + src, mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    group = tl.arange(0, WIDTH // 32)
    key_scale = _scale(
        tl.load(ks + src_row[:, None] * (DIM // 32) + group[None, :], group[None, :] < DIM // 32, other=127)
    )
    key = (key.reshape(ROWS, WIDTH // 32, 32) * key_scale[:, :, None]).reshape(ROWS, WIDTH)
    value_scale = _scale(tl.load(vs + src_page * 4 * DIM + col * 2, col < DIM, other=127))
    dst = (dst_page.to(tl.int64) * 128 + row[:, None]) * DIM + col[None, :]
    tl.store(out_k + dst, key, mask)
    tl.store(out_v + dst, value * value_scale[None, :], mask)


@triton.jit
def _scatter_current(destinations, k, v, out_k, out_v, kr, vr, kc, vc, DIM: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    dest = tl.load(destinations + row)
    col = tl.arange(0, WIDTH)
    mask = (dest >= 0) & (col < DIM)
    tl.store(out_k + dest * DIM + col, tl.load(k + row * kr + col * kc, mask, other=0), mask)
    tl.store(out_v + dest * DIM + col, tl.load(v + row * vr + col * vc, mask, other=0), mask)


def uses_request_superset_pages(
    indices: torch.Tensor,
    table: torch.Tensor,
    request_page_limit: int = 0,
    *,
    superset_page_budget_ok: bool = False,
) -> bool:
    """Return whether union page marking ignores per-layer sparse indices."""
    groups = indices.shape[1] - 3
    return bool(request_page_limit) or (
        indices.shape[0] * groups >= _SPARSE_MARK_ELEMENT_THRESHOLD
        and (superset_page_budget_ok or 0 < table.shape[0] * table.shape[1] <= _REQUEST_SUPERSET_PAGE_LIMIT)
    )


def _request_page_mask(num_pages, table, lengths, cols):
    used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
    if table.shape[0] and cols:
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
    groups = indices.shape[1] - 3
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
            _compact_pages[(triton.cdiv(num_pages, 256),)](
                page_map, history_rank, pages, restore_indices if restore_count else None, num_pages, TILE=256
            )
    return pages, compact_current_destinations(num_pages, slots, page_map), page_map, restore_indices


def compact_current_destinations(num_pages, slots, page_map):
    slot = slots.reshape(-1).long()
    valid_slot = (slot >= 0) & (slot < num_pages * 128)
    page = page_map[(slot // 128).clamp(0, num_pages - 1)].long()
    return torch.where(valid_slot & (page >= 0), page * 128 + slot.remainder(128), -1)


def materialize_prepared_pages(cache, current_kv, pages, destinations, *, v_scale=None, restore_indices=None):
    """Restore selected C8 pages (MXFP8 on A5; INT8 on A2/A3) to BF16 and overlay fresh rows."""
    if cache[0].dtype == torch.int8:
        return materialize_int8_union_pages(cache, current_kv, pages, destinations, v_scale=v_scale)
    k, v, ks, vs = cache
    current_k, current_v = current_kv
    n = pages.numel()
    shape = (max(n, 1), 128, 1, k.shape[-1])
    if n:
        out_k = current_k.new_empty(shape)
        out_v = current_v.new_empty(shape)
        dim = k.shape[-1]
        width = triton.next_power_of_2(dim)
        restore_count = n if restore_indices is None else restore_indices.numel()
        if restore_count:
            _restore_mxfp8_pages[(restore_count * 4,)](
                pages,
                restore_indices,
                k.view(torch.uint8),
                v.view(torch.uint8),
                ks,
                vs,
                out_k,
                out_v,
                PAGE_STRIDE=k.stride(0),
                DIM=dim,
                WIDTH=width,
                ROWS=32,
            )
        rows = min(destinations.numel(), current_k.shape[0], current_v.shape[0])
        if rows:
            _scatter_current[(rows,)](
                destinations,
                current_k,
                current_v,
                out_k,
                out_v,
                current_k.stride(0),
                current_v.stride(0),
                current_k.stride(-1),
                current_v.stride(-1),
                DIM=dim,
                WIDTH=width,
            )
    else:
        out_k = current_k.new_zeros(shape)
        out_v = current_v.new_zeros(shape)
    return out_k, out_v


def materialize_int8_union_pages(cache, current_kv, pages, destinations, *, v_scale=None):
    """Dequantize selected A2/A3 INT8 history pages to BF16 and overlay fresh BF16 rows."""
    del cache, current_kv, pages, destinations, v_scale
    # TODO(A2/A3): Implement Triton INT8 -> BF16 Union page restoration kernel
    # (`_restore_int8_pages` + `_scatter_int8_current_rows`, see #23497) for P-node
    # prefill disaggregation when Union GBSA does not consume INT8 C8 directly.
    raise NotImplementedError(
        "TODO(A2/A3): INT8 C8 Union prefill page materialization is pending implementation on A2/A3."
    )
