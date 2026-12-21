# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ling CSA cache kernels for compressed index writes and strided MLA page reads."""

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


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
    do_not_specialize=["batches", "table_row_stride"],
    do_not_specialize_on_alignment=["TABLE", "PAGE_OFFSETS"],
)
def _gather(
    K,
    R,
    TABLE,
    PAGE_OFFSETS,
    OUT_K,
    OUT_R,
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
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offsets = tl.arange(0, ROWS)
    k_dim = tl.arange(0, K_DIM)
    r_dim = tl.arange(0, R_DIM)
    # Requests start at logical page zero and always copy whole pages.
    tl.static_assert(PAGE % ROWS == 0)
    for request in range(batches):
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


def try_gather_strided_prefill(key_cache, rope_cache, page_table, page_offsets, key, rope) -> bool:
    """Pack live MLA pages using the same device offsets as the local block table."""
    batches = page_offsets.numel() - 1
    if (
        not _supports_strided_prefill_cache(key_cache, rope_cache)
        or page_table.ndim != 2
        or page_table.size(0) < batches
        or page_table.stride(1) != 1
        or page_table.dtype != torch.int32
        or page_offsets.ndim != 1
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
    )
    return True
