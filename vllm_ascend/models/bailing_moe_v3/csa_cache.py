# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ling CSA cache kernels for compressed index writes and strided MLA page reads."""

import torch
import torch_npu
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

logger = init_logger(__name__)


@triton.jit(do_not_specialize=["rows"])
def _ling_csa_visible(Pos, Length, End, Out, rows, WIDTH: tl.constexpr):
    row = tl.arange(0, 256)
    # Last cumulative length changes on graph replay. Zero visible tokens
    # make the selection kernel write -1 directly into all padding slots.
    live = (row < rows) & (row < tl.load(End).to(tl.int32))
    pos = tl.load(Pos + row, live, other=-1)
    bound = tl.load(Length + row // WIDTH, live, other=0)
    count = tl.maximum(tl.minimum(pos + 1, bound), 0)
    tl.store(Out + row, count.to(tl.int32), row < rows)


def dspark_visible(positions, lengths, ends, requests, width):
    out = positions.new_empty((requests, width), dtype=torch.int32)
    _ling_csa_visible[(1,)](positions, lengths, ends[-1:], out, requests * width, width)
    return out


@triton.jit
def _ling_csa_slots(
    Ids, Table, Slots, Local, Selected, Lengths, QueryEnds, columns, pitch, pages,
    WIDTH: tl.constexpr, TOKENS: tl.constexpr, PAGE: tl.constexpr, BLOCKS: tl.constexpr, BANK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 4096)
    idx = tl.load(Ids + row * TOKENS + col, col < TOKENS, other=-1)
    inside = (idx >= 0) & (idx < columns * PAGE)
    logical = tl.where(inside, idx, 0)
    # Loading a different GM address per selected token serializes on A3.
    # Stage the request's page table once and gather inside local memory.
    column = tl.arange(0, BANK)
    bank = tl.load(Table + row // WIDTH * pitch + column, column < columns, other=0)
    tl.static_assert(PAGE == 128)
    block = tl.gather(bank, logical >> 7, axis=0)
    valid = inside & (block > 0) & (block < pages)
    # Page zero is reserved. Reproduce both the invalid-page offset and
    # the zero-filled padding of the original int64 slot vectors.
    slot = tl.where(valid, block, 0) * PAGE + (logical & 127)
    tl.store(Slots + row * BLOCKS * PAGE + col, slot, col < BLOCKS * PAGE)
    group = tl.arange(0, 1024)
    live = tl.gather(valid.to(tl.int32), group * 4, axis=0)
    tl.store(Selected + row * 513 + group, tl.where(live != 0, group, -1), group < 513)
    page = tl.arange(0, 32)
    tl.store(Local + row * BLOCKS + page, row * BLOCKS + page, page < BLOCKS)
    tl.store(Lengths + row, tl.sum(valid.to(tl.int32), 0))
    tl.store(QueryEnds + row, row + 1)


def try_gather_csa_decode(key, rope, table, indices):
    """Gather DSpark's aligned runs of four followed by up to three causal tokens."""
    if (
        not _supports_strided_prefill_cache(key, rope)
        or key.dtype != torch.bfloat16
        or any(
            x.stride(1) != x.size(-1) or x.stride(0) < 128 * x.size(-1) or x.stride(0) % x.size(-1)
            for x in (key, rope)
        )
        or not 0 < key.size(0) <= 2**24 - 1
        or indices.device != key.device
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
        or indices.ndim != 3
        or indices.shape[1:] != (1, 2051)
        or table.device != key.device
        or table.ndim != 2
        or table.dtype != torch.int32
        or table.stride(1) != 1
        or not 0 < table.size(1) <= 16384
        or not 0 < table.size(0) <= 32
        or indices.size(0) not in (table.size(0), 6 * table.size(0))
        or not hasattr(torch.ops._C_ascend, "ling_csa_gather")
    ):
        return None
    logger.info_once("Ling CSA using fused DSpark KV gather and grouped SFA")
    rows, _, tokens = indices.shape
    page = key.size(1)
    blocks = triton.cdiv(tokens, page)
    slots = indices.new_empty((rows, blocks * page))
    selected = indices.new_empty((rows, 1, triton.cdiv(tokens, 4)))
    local = indices.new_empty((rows, blocks))
    lengths = indices.new_empty((rows,))
    query_ends = indices.new_empty((rows,))
    _ling_csa_slots[(rows,)](
        indices, table, slots, local, selected, lengths, query_ends, table.size(1), table.stride(0),
        key.size(0), rows // table.size(0), tokens, page, blocks, triton.next_power_of_2(table.size(1)),
    )
    packed = torch.ops._C_ascend.ling_csa_gather(key, rope, slots)
    return packed, local, selected, lengths, query_ends


@triton.jit
def _store_csa(
    pooled,
    raw,
    slots,
    tail_rows,
    cache,
    tail,
    BLOCK_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    TAIL_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    dst = tl.load(tail_rows + row).to(tl.int64)
    cols = tl.arange(0, TILE)
    key = tl.load(pooled + row * D + cols, cols < D, other=0)
    offset = slot // BLOCK_SIZE * CACHE_STRIDE + slot % BLOCK_SIZE * D
    tl.store(cache + offset + cols, key, (slot >= 0) & (cols < D))
    value = tl.load(raw + row * WIDTH + cols, cols < WIDTH, other=0)
    offset = dst // RATIO * TAIL_STRIDE + dst % RATIO * WIDTH
    tl.store(tail + offset + cols, value, (dst >= 0) & (cols < WIDTH))


def store_csa(pooled, raw, slots, tail_rows, cache, tail):
    _store_csa[(raw.shape[0],)](
        pooled.contiguous(),
        raw.contiguous(),
        slots,
        tail_rows,
        cache,
        tail,
        cache.shape[1],
        cache.stride(0),
        tail.stride(0),
        tail.shape[1],
        cache.shape[-1],
        raw.shape[-1],
        triton.next_power_of_2(raw.shape[-1]),
    )


# Batch geometry and page offsets can change on every prefill chunk.
@triton.jit(
    do_not_specialize=["batches", "table_row_stride", "columns", "capacity"],
    do_not_specialize_on_alignment=["TABLE", "PAGE_OFFSETS"],
)
def _gather(
    K,
    R,
    TABLE,
    PAGE_OFFSETS,
    OUT_K,
    OUT_R,
    LOCAL,
    batches,
    table_row_stride,
    max_pages,
    k_page_stride,
    r_page_stride,
    K_ROW: tl.constexpr,
    R_ROW: tl.constexpr,
    PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    K_DIM: tl.constexpr,
    R_DIM: tl.constexpr,
    SINGLE: tl.constexpr,
    columns,
    capacity,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offsets = tl.arange(0, ROWS)
    k_dim = tl.arange(0, K_DIM)
    r_dim = tl.arange(0, R_DIM)
    # Requests start at logical page zero and always copy whole pages.
    tl.static_assert(PAGE % ROWS == 0)
    for request in range(batches):
        if SINGLE:
            start_page = 0
            # The allocation bound varies with every chunk. Keep it a runtime
            # scalar so a new sequence length cannot trigger a Triton build.
            stop_page = tl.minimum(tl.cdiv(tl.load(PAGE_OFFSETS), PAGE), capacity)
            for chunk in range(pid * 256, columns, programs * 256):
                col = chunk + tl.arange(0, 256)
                tl.store(LOCAL + col, col, col < columns)
        else:
            start_page = tl.load(PAGE_OFFSETS + request)
            stop_page = tl.load(PAGE_OFFSETS + request + 1)
        prior_tiles = start_page * (PAGE // ROWS)
        active_tiles = (stop_page - start_page) * (PAGE // ROWS)
        first_tile = (pid + programs - prior_tiles % programs) % programs
        for tile in range(first_tile, active_tiles, programs):
            source = tile * ROWS
            logical = source // PAGE
            physical = tl.load(TABLE + request * table_row_stride + logical)
            valid_page = (physical >= 0) & (physical < max_pages)
            safe_page = tl.where(valid_page, physical, 0).to(tl.int64)
            k_base = K + safe_page * k_page_stride + (source % PAGE) * K_ROW
            r_base = R + safe_page * r_page_stride + (source % PAGE) * R_ROW
            payload_k = tl.load(k_base + offsets[:, None] * K_ROW + k_dim[None, :])
            payload_r = tl.load(r_base + offsets[:, None] * R_ROW + r_dim[None, :])
            payload_k = tl.where(valid_page, payload_k, 0)
            payload_r = tl.where(valid_page, payload_r, 0)
            dst = start_page * PAGE + source + offsets
            tl.store(OUT_K + dst[:, None] * K_DIM + k_dim[None, :], payload_k)
            tl.store(OUT_R + dst[:, None] * R_DIM + r_dim[None, :], payload_r)


def _supports_strided_prefill_cache(key_cache: torch.Tensor, rope_cache: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and key_cache.device.type == "npu"
        and rope_cache.device == key_cache.device
        and key_cache.ndim == 4
        and key_cache.shape[1:] == (128, 1, 512)
        and rope_cache.shape == (key_cache.size(0), 128, 1, 64)
        and not (key_cache.is_contiguous() and rope_cache.is_contiguous())
        and key_cache.dtype in (torch.bfloat16, torch.float16)
        and rope_cache.dtype == key_cache.dtype
        and key_cache.stride(-1) == 1
        and rope_cache.stride(-1) == 1
        and all(torch_npu.get_npu_format(cache) in (0, 2) for cache in (key_cache, rope_cache))
    )


def try_gather_strided_prefill(key_cache, rope_cache, page_table, page_offsets, key, rope, *, local=None) -> bool:
    """Pack live MLA pages using the same device offsets as the local block table."""
    single = local is not None
    batches = 1 if single else page_offsets.numel() - 1
    if (
        not _supports_strided_prefill_cache(key_cache, rope_cache)
        or page_table.ndim != 2
        or page_table.size(0) < batches
        or page_table.stride(1) != 1
        or page_table.dtype != torch.int32
        or page_offsets.ndim != 1
        or (single and (
            page_offsets.numel() != 1
            or page_table.size(0) != 1
            or local.shape != page_table.shape
            or local.device != page_table.device
            or local.dtype != torch.int32
            or not local.is_contiguous()
        ))
        or batches < 0
        or page_offsets.dtype != torch.int32
        or not page_offsets.is_contiguous()
        or key.ndim != 4
        or key.shape[1:] != key_cache.shape[1:]
        or rope.shape != (key.size(0), *rope_cache.shape[1:])
        or key.dtype != key_cache.dtype
        or rope.dtype != key_cache.dtype
        or not key.is_contiguous()
        or not rope.is_contiguous()
        or any(x.device != key_cache.device for x in (page_table, page_offsets, key, rope))
    ):
        return False
    if not key.numel():
        return True
    if not batches or not page_table.size(1):
        return False
    init_device_properties_triton()
    cores = get_vectorcore_num()
    _gather[(cores,)](
        key_cache,
        rope_cache,
        page_table,
        page_offsets,
        key,
        rope,
        local if single else page_table,
        batches,
        page_table.stride(0),
        key_cache.size(0),
        key_cache.stride(0),
        rope_cache.stride(0),
        key_cache.stride(1),
        rope_cache.stride(1),
        key_cache.size(1),
        8,
        key_cache.size(-1),
        rope_cache.size(-1),
        single,
        page_table.size(1),
        key.size(0),
    )
    return True
