# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA HiSparse INT8 and MXFP8 decode layout and native GBSA selected-row gather."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_DECODE_GROUPS,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
    MXFP8_HEAD_DIM,
)

# The byte-wide INT8 gather uses smaller row tiles than the word-wide MX path.
_INT8_BLOCK_ROWS = 8
_MXFP8_BLOCK_ROWS = 64


@triton.jit(do_not_specialize=["num_queries", "source_rows"])
def _gather_qsa_c8_pages_kernel(
    source_ptr,
    source_scale_bits_ptr,
    row_ids_ptr,
    keys_ptr,
    values_ptr,
    key_scale_bits_ptr,
    num_queries,
    source_rows,
    source_page_stride,
    row_ids_stride,
    SOURCE_PAGE_SIZE: tl.constexpr,
    SELECTED_ROWS: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    HEAD_WORDS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    SCALE_WORDS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    query = row // PADDED_ROWS
    lane = row % PADDED_ROWS
    src = tl.load(row_ids_ptr + query * row_ids_stride + lane, (query < num_queries) & (lane < SELECTED_ROWS), -1)
    # Match the ordinary gather's padding convention. GBSA masks those rows.
    src = tl.maximum(src, 0).to(tl.int64)
    src_offset = src // SOURCE_PAGE_SIZE * source_page_stride + src % SOURCE_PAGE_SIZE * ROW_WORDS
    valid = (query < num_queries) & (src < source_rows)
    scale_bits = tl.load(source_scale_bits_ptr + src_offset // SCALE_WORDS + 2 * HEAD_WORDS // SCALE_WORDS, valid, 0)
    tl.store(key_scale_bits_ptr + row, scale_bits, valid)

    dim = tl.arange(0, HEAD_WORDS)
    src = src_offset[:, None] + dim[None, :]
    dst = row[:, None] * HEAD_WORDS + dim[None, :]
    key = tl.load(source_ptr + src, valid[:, None], 0)
    tl.store(keys_ptr + dst, key, valid[:, None])
    value = tl.load(source_ptr + src + HEAD_WORDS, valid[:, None], 0)
    tl.store(values_ptr + dst, value, valid[:, None])


def supports_qsa_c8_packed_pages(packed: torch.Tensor, head_dim: int, kv_format: QSAKVCacheFormat) -> bool:
    """Check the native single-head D256 gather. Each K scale fits one int32 or int64 word."""
    if (
        not HAS_TRITON
        or packed.device.type != "npu"
        or head_dim != MXFP8_HEAD_DIM
        or kv_format not in (QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.MXFP8_C8)
        or packed.dtype not in (torch.bfloat16, torch.uint8)
        or packed.ndim != 3
        or packed.shape[1] != GBSA_PAGE_SIZE
        or packed.stride(-1) != 1
        or not packed.shape[0]
    ):
        return False
    row_bytes = qsa_c8_row_width(kv_format, 1, head_dim)
    scale_bytes = qsa_c8_key_scale_bytes(kv_format, head_dim)
    element_size = packed.element_size()
    return (
        packed.shape[-1] * element_size == row_bytes
        and packed.stride(1) * element_size == row_bytes
        and packed.stride(0) * element_size % scale_bytes == 0
        and packed.storage_offset() * element_size % scale_bytes == 0
    )


def try_gather_qsa_c8_pages(
    packed: torch.Tensor, row_ids: torch.Tensor, pages_per_query: int, head_dim: int, kv_format: QSAKVCacheFormat
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather virtual row IDs directly into single-head native GBSA pages without a staging copy."""
    page_size = GBSA_PAGE_SIZE
    if (
        not supports_qsa_c8_packed_pages(packed, head_dim, kv_format)
        or row_ids.device != packed.device
        or row_ids.dtype != torch.int32
        or row_ids.ndim != 2
        or row_ids.stride(1) != 1
        or not row_ids.shape[0]
        or not 0 < row_ids.shape[1] <= pages_per_query * page_size
    ):
        return None

    row_bytes = packed.shape[-1] * packed.element_size()
    page_stride = packed.stride(0) * packed.element_size()
    pages = row_ids.shape[0] * pages_per_query
    # Copy MXFP8 payloads as 32-bit words and all eight E8M0 bytes as one
    # 64-bit word. Address arithmetic below uses payload words, not bytes.
    mx = kv_format is QSAKVCacheFormat.MXFP8_C8
    word_dtype, scale_dtype = (torch.int32, torch.int64) if mx else (torch.int8, torch.int32)
    word_bytes = word_dtype.itemsize
    head_words = head_dim // word_bytes
    keys = packed.new_empty((pages, page_size, 1, head_words), dtype=word_dtype)
    values = torch.empty_like(keys)
    scales = packed.new_empty((pages, page_size, 1, 1), dtype=scale_dtype)
    block_rows = _MXFP8_BLOCK_ROWS if mx else _INT8_BLOCK_ROWS
    _gather_qsa_c8_pages_kernel[(triton.cdiv(pages * page_size, block_rows),)](
        packed.view(word_dtype),
        packed.view(scale_dtype),
        row_ids,
        keys,
        values,
        scales,
        row_ids.shape[0],
        packed.shape[0] * page_size,
        page_stride // word_bytes,
        row_ids.stride(0),
        SOURCE_PAGE_SIZE=page_size,
        SELECTED_ROWS=row_ids.shape[1],
        PADDED_ROWS=pages_per_query * page_size,
        HEAD_WORDS=head_words,
        ROW_WORDS=row_bytes // word_bytes,
        SCALE_WORDS=scale_dtype.itemsize // word_bytes,
        BLOCK_ROWS=block_rows,
        multibuffer=False,
    )
    if mx:
        scale_pages = scales.view(torch.float8_e8m0fnu).unflatten(
            -1, (head_dim // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE), MX_SCALE_PACK_SIZE)
        )
        return keys.view(torch.float8_e4m3fn), values.view(torch.float8_e4m3fn), scale_pages
    return keys, values, scales.view(torch.float32).reshape(pages, 1, page_size)


@triton.jit
def _qsa_c8_virtual_row(physical, source_pages, page_stride, PAGE_SIZE: tl.constexpr):
    safe = tl.maximum(physical, 0)
    page = safe // page_stride
    offset = safe % page_stride
    return tl.where((physical >= 0) & (page < source_pages) & (offset < PAGE_SIZE), page * PAGE_SIZE + offset, -1)


@triton.jit
def _qsa_c8_tail_row(offset, first, second, third, tail_count):
    value = tl.where(offset == 0, first, tl.where(offset == 1, second, third))
    return tl.where((offset >= 0) & (offset < tail_count), value, -1)


@triton.jit(do_not_specialize=["source_pages", "page_stride", "physical_stride"])
def _prepare_qsa_c8_decode_layout_kernel(
    physical_ptr,
    virtual_ptr,
    compact_ptr,
    lengths_ptr,
    table_ptr,
    requests_ptr,
    positions_ptr,
    bounds_ptr,
    source_pages,
    page_stride,
    physical_stride,
    GROUPS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PRIVATE_PAGES: tl.constexpr,
    TABLE_TILE: tl.constexpr,
):
    query = tl.program_id(0)
    group = tl.arange(0, GROUPS)
    lane = tl.arange(0, GROUP_SIZE)
    group_width: tl.constexpr = GROUPS * GROUP_SIZE
    tail_width: tl.constexpr = GROUP_SIZE - 1
    logical_width: tl.constexpr = group_width + tail_width
    compact_width: tl.constexpr = GROUPS + tail_width
    columns = group[:, None] * GROUP_SIZE + lane[None, :]
    row = physical_ptr + query * physical_stride
    source = tl.load(row + columns)
    virtual = _qsa_c8_virtual_row(source, source_pages, page_stride, PAGE_SIZE)
    valid_group = tl.min((virtual >= 0).to(tl.int32), 1)
    group_count = tl.sum(valid_group, 0)
    if tl.sum((valid_group * (group >= group_count).to(tl.int32)), 0) != 0:
        # Only internal holes need a scan. Read back ranks using a binary
        # search so the writes are contiguous even on older Ascend compilers.
        prefix = tl.cumsum(valid_group, 0)
        desired_rank = tl.minimum(group, group_count - 1)
        low = tl.full((GROUPS,), 0, tl.int32)
        high = tl.full((GROUPS,), GROUPS - 1, tl.int32)
        for _ in tl.range(SEARCH_STEPS, loop_unroll_factor=1):
            mid = (low + high) // 2
            advance = tl.gather(prefix, mid, axis=0) <= desired_rank
            low = tl.where(advance, mid + 1, low)
            high = tl.where(advance, high, mid)
        source = tl.load(row + low[:, None] * GROUP_SIZE + lane[None, :], group[:, None] < group_count, -1)
        virtual = _qsa_c8_virtual_row(source, source_pages, page_stride, PAGE_SIZE)

    # LI-v2 appends three independently masked tail tokens after the complete groups.
    t0 = _qsa_c8_virtual_row(tl.load(row + group_width), source_pages, page_stride, PAGE_SIZE)
    t1 = _qsa_c8_virtual_row(tl.load(row + group_width + 1), source_pages, page_stride, PAGE_SIZE)
    t2 = _qsa_c8_virtual_row(tl.load(row + group_width + 2), source_pages, page_stride, PAGE_SIZE)
    v0, v1, v2 = t0 >= 0, t1 >= 0, t2 >= 0
    tail_count = v0.to(tl.int32) + v1.to(tl.int32) + v2.to(tl.int32)
    first = tl.where(v0, t0, tl.where(v1, t1, t2))
    second = tl.where(v0 & v1, t1, t2)
    tail_start = group_count * GROUP_SIZE
    tail_virtual = _qsa_c8_tail_row(columns - tail_start, first, second, t2, tail_count)

    virtual_row = virtual_ptr + query * logical_width
    tl.store(virtual_row + columns, tl.where(group[:, None] < group_count, virtual, tail_virtual))
    tail_virtual = _qsa_c8_tail_row(group_width + lane - tail_start, first, second, t2, tail_count)
    tl.store(virtual_row + group_width + lane, tail_virtual, lane < tail_width)

    compact_row = compact_ptr + query * compact_width
    tl.store(compact_row + group, tl.where(group < group_count, group, -1))
    tl.store(compact_row + GROUPS + lane, tl.where(lane < tail_count, tail_start + lane, -1), lane < tail_width)
    length = tail_start + tail_count
    tl.store(lengths_ptr + query, length)
    tl.store(positions_ptr + query, length - 1)
    tl.store(requests_ptr + query, query)
    tl.store(bounds_ptr + query, query.to(tl.int64))
    if query == 0:
        tl.store(bounds_ptr + tl.num_programs(0), tl.num_programs(0).to(tl.int64))
    page = tl.arange(0, TABLE_TILE)
    tl.store(table_ptr + query * PRIVATE_PAGES + page, query * PRIVATE_PAGES + page, page < PRIVATE_PAGES)


def supports_qsa_c8_decode_layout(
    physical: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> bool:
    """Check whether resolved IDs can use the group-preserving Decode layout kernel."""
    width = GBSA_DECODE_GROUPS * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    return (
        HAS_TRITON
        and physical.device.type == "npu"
        and physical.dtype == torch.int32
        and physical.ndim == 2
        and physical.shape[0] > 0
        and physical.shape[1] == width
        and physical.stride(1) == 1
        and page_tokens == GBSA_PAGE_SIZE
        and 0 < source_pages <= torch.iinfo(torch.int32).max // page_tokens
        and page_tokens <= page_stride <= torch.iinfo(torch.int32).max
    )


def try_prepare_qsa_c8_decode_layout(
    physical: torch.Tensor, lengths: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare stable, group-preserving virtual IDs and private GBSA page metadata."""
    groups = GBSA_DECODE_GROUPS
    group_size = GBSA_COMPRESS_RATIO
    tail_size = GBSA_RESIDUAL_TOKENS
    width = groups * group_size + tail_size
    if (
        not supports_qsa_c8_decode_layout(physical, source_pages, page_tokens, page_stride)
        or lengths.shape != (physical.shape[0],)
        or lengths.stride(0) != 1
        or lengths.dtype != torch.int32
        or lengths.device != physical.device
    ):
        return None
    queries = physical.shape[0]
    pages_per_query = triton.cdiv(width, page_tokens)
    virtual = physical.new_empty((queries, width))
    compact = physical.new_empty((queries, groups + tail_size))
    table = physical.new_empty((queries, pages_per_query))
    request_ids = physical.new_empty((queries,))
    positions = physical.new_empty((queries,))
    bounds = physical.new_empty((queries + 1,), dtype=torch.int64)
    _prepare_qsa_c8_decode_layout_kernel[(queries,)](
        physical,
        virtual,
        compact,
        lengths,
        table,
        request_ids,
        positions,
        bounds,
        source_pages,
        page_stride,
        physical.stride(0),
        GROUPS=groups,
        SEARCH_STEPS=groups.bit_length() - 1,
        GROUP_SIZE=group_size,
        PAGE_SIZE=page_tokens,
        PRIVATE_PAGES=pages_per_query,
        TABLE_TILE=triton.next_power_of_2(pages_per_query),
        multibuffer=False,
    )
    return virtual, compact, table, request_ids, positions, bounds
