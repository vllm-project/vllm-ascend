# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mapped-Host refill, URMA descriptors, invalidation and packed KV layout operations.

Residency planning is provided by the native AscendC resolver.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_INVALID_INDEX = tl.constexpr(-1)
# Hot table entries hold nonnegative signed int32 Host slots.
_HOST_SLOT_BITS = tl.constexpr(torch.iinfo(torch.int32).bits - 1)
_MAX_HOST_SLOT = tl.constexpr(torch.iinfo(torch.int32).max)
# The largest signed int64 sorts after every valid (state, slot) key.
_INVALID_SORTED_SLOT_KEY = tl.constexpr(torch.iinfo(torch.int64).max)
_PREFILL_REPRESENTATIVE_TILE = 256
_MAX_PREFILL_REPRESENTATIVE_ROWS = torch.iinfo(torch.int32).max - _PREFILL_REPRESENTATIVE_TILE
# Tile sizes for fallback cached_tokens sync: cover 256 requests per duplicate
# check pass, vectorize 128 Hot slots per program, and scan 32 source pages per tile.
_SYNC_REQ_TILE = 256
_SYNC_SLOT_TILE = 128
_SYNC_PAGE_TILE = 32
# The A5 C8 plan has two active INT32 bitmap words, each covering 32 groups of 32 references.
_URMA_C8_TOPK = 2048
_URMA_MAX_ROWS = 1024  # Maximum query count in a profiled descriptor bank.
_URMA_TRACE_SHAPE = (1025, 4)  # One header and 1024 samples of (total, selected, valid_rows, rows).


@triton.jit(
    do_not_specialize=["num_rows"],
    do_not_specialize_on_alignment=["index_ptr", "source_ptr", "representatives_ptr"],
)
def _scatter_min_representatives_kernel(index_ptr, source_ptr, representatives_ptr, num_rows, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = row < num_rows
    destination = tl.load(index_ptr + row, valid, other=0)
    position = tl.load(source_ptr + row, valid, other=0)
    tl.atomic_min(representatives_ptr + destination, position, mask=valid)


class TritonScatterMinRepresentativesKernel(AscendTritonJitKernel["TritonScatterMinRepresentativesKernel.CompileKey"]):
    kernel = _scatter_min_representatives_kernel
    # The launch spec supplies all arguments explicitly: avoid inspect.signature
    # binding on each small prefill reduction.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        block_size: int

    def dispatch(self, *, BLOCK_SIZE: int) -> CompileKey:
        return self.CompileKey(block_size=BLOCK_SIZE)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        # All pointers are int64; runtime length and pointer alignment do not
        # specialize. The tile is the only configurable compile-time argument.
        return self._trace_dispatch(self.dispatch)(BLOCK_SIZE=_PREFILL_REPRESENTATIVE_TILE)

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            index=TritonWarmupTensor(torch.int64, shape=(key.block_size,)),
            source=TritonWarmupTensor(torch.int64, shape=(key.block_size,)),
            representatives=TritonWarmupTensor(torch.int64, shape=(key.block_size,)),
            num_rows=key.block_size,
            BLOCK_SIZE=key.block_size,
        )

    @kernel_launcher
    def __call__(self, index, source, representatives, num_rows: int, BLOCK_SIZE: int) -> LaunchSpec:
        return (triton.cdiv(num_rows, BLOCK_SIZE),), dict(
            index_ptr=index,
            source_ptr=source,
            representatives_ptr=representatives,
            num_rows=num_rows,
            BLOCK_SIZE=BLOCK_SIZE,
        )


# One process-local launcher is shared by startup registration and runtime.
# It retains compilation metadata only, never request tensors or outputs.
_TRITON_SCATTER_MIN_REPRESENTATIVES = TritonScatterMinRepresentativesKernel()


def scatter_min_representatives(
    representatives: torch.Tensor, index: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """In-place int64 amin on contiguous, nonoverlapping vectors on one NPU.

    The caller supplies same-NPU vectors and valid compact IDs
    in ``[0, representatives.numel())``.
    Existing output values participate in the min (``include_self=True``).
    No input contents are read on the host; empty input launches no kernel.
    """
    tensors = (representatives, index, source)
    if any(t.ndim != 1 or t.dtype != torch.int64 or not t.is_contiguous() for t in tensors):
        raise ValueError("HiSparse representative selection requires contiguous int64 vectors")
    if index.shape != source.shape:
        raise ValueError("HiSparse representative indices and source must have matching shapes")
    num_rows = index.numel()
    # Keep both Triton's runtime scalar type and the row offset arithmetic int32.
    if num_rows > _MAX_PREFILL_REPRESENTATIVE_ROWS:
        raise ValueError("HiSparse representative input exceeds the int32 row limit")
    if num_rows:
        if not representatives.numel():
            raise ValueError("HiSparse representative output must be nonempty for nonempty input")
        _TRITON_SCATTER_MIN_REPRESENTATIVES(index, source, representatives, num_rows, _PREFILL_REPRESENTATIVE_TILE)
    return representatives


@triton.jit(do_not_specialize=["prefill_hot_rows", "prefill_plan_width"])
def gather_rows_kernel(
    host_address,
    hot,
    source,
    destination,
    counts,
    mask_ptr,
    attention,
    state,
    HOST_ROWS: tl.constexpr,
    HOT_ROWS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
    HOT_STRIDE_BYTES: tl.constexpr,
    TOP_K: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    HAS_ATTENTION: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BLOCK: tl.constexpr,
    PARALLEL_COLUMNS: tl.constexpr = 0,
    prefill_hot_rows=None,
    prefill_plan_width=None,
):
    row = tl.program_id(1) if PARALLEL_COLUMNS > 0 else tl.program_id(0)
    offset = tl.arange(0, BLOCK)
    padding = tl.load(state + row) < 0 if HAS_STATE else False
    if PARALLEL_COLUMNS > 0:
        tl.static_assert(not HAS_ATTENTION)
        count = tl.minimum(TOP_K, tl.maximum(tl.load(counts + row), 0))
        # Empty compact plans do not inspect stale source/destination entries.
        # Keep enough independent programs for small misses and retain the
        # original contiguous byte-copy shape instead of a wide 2-D payload.
        if ~padding:
            for col in range(tl.program_id(0), count, PARALLEL_COLUMNS):
                index = row * TOP_K + col
                src = tl.load(source + index)
                dst = tl.load(destination + index)
                valid = (src >= 0) & (dst >= 0) & (dst < HOT_ROWS)
                if valid:
                    host = host_address.to(tl.pointer_type(tl.uint8))
                    destination_offset = dst.to(tl.int64) // HOT_BLOCK * HOT_STRIDE_BYTES + dst % HOT_BLOCK * ROW_BYTES
                    for start in range(0, ROW_BYTES, BLOCK):
                        payload = tl.load(
                            host + src.to(tl.int64) * ROW_BYTES + start + offset,
                            mask=(src < HOST_ROWS) & (start + offset < ROW_BYTES),
                            other=0,
                        )
                        tl.store(hot + destination_offset + start + offset, payload, mask=start + offset < ROW_BYTES)
    else:
        plan_width = TOP_K if prefill_plan_width is None else prefill_plan_width
        hot_rows = HOT_ROWS if prefill_hot_rows is None else prefill_hot_rows
        col = tl.program_id(1)
        index = row * plan_width + col
        dst = tl.load(destination + index)
        if HAS_ATTENTION:
            value = tl.where(
                (dst >= 0) & ~padding, dst // HOT_BLOCK * ATTENTION_BLOCK + dst % HOT_BLOCK, _INVALID_INDEX
            )
            tl.store(attention + index, value)
        copy = tl.load(mask_ptr + index) != 0
        if copy & ~padding:
            src = tl.load(source + index)
            valid = (src >= 0) & (dst >= 0) & (dst < hot_rows)
            if valid:
                host = host_address.to(tl.pointer_type(tl.uint8))
                destination_offset = dst.to(tl.int64) // HOT_BLOCK * HOT_STRIDE_BYTES + dst % HOT_BLOCK * ROW_BYTES
                for start in range(0, ROW_BYTES, BLOCK):
                    payload = tl.load(
                        host + src.to(tl.int64) * ROW_BYTES + start + offset,
                        mask=(src < HOST_ROWS) & (start + offset < ROW_BYTES),
                        other=0,
                    )
                    tl.store(hot + destination_offset + start + offset, payload, mask=start + offset < ROW_BYTES)


@triton.jit
def invalidate_kernel(
    tables,
    states,
    requests,
    written,
    REQUESTS: tl.constexpr,
    STATE_ROWS: tl.constexpr,
    REGION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    dgi = tl.load(tables + tl.program_id(2)).to(tl.pointer_type(tl.int32))
    token = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(requests + token)
    state = tl.load(states + request, mask=(request >= 0) & (request < REQUESTS), other=_INVALID_INDEX)
    value = tl.load(written + token)
    valid = (state >= 0) & (state < STATE_ROWS) & (value >= 0) & (offset < REGION)
    ptr = dgi + state.to(tl.int64) * REGION + offset
    cached = tl.load(ptr, mask=valid, other=_INVALID_INDEX)
    tl.store(ptr, _INVALID_INDEX, mask=valid & (cached == value))


@triton.jit(do_not_specialize=["ROWS"])
def invalidate_written_slots_batched(
    tables,
    states,
    requests,
    written,
    ROWS,
    REQUESTS: tl.constexpr,
    STATE_ROWS: tl.constexpr,
    REGION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    dgi = tl.load(tables + tl.program_id(1)).to(tl.pointer_type(tl.int32))
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # One program owns this tile across all states. Process writes in order
    # so a contiguous store preserves other tags without cross-program races.
    for token in range(ROWS):
        request = tl.load(requests + token)
        state = tl.load(states + request, mask=(request >= 0) & (request < REQUESTS), other=_INVALID_INDEX)
        value = tl.load(written + token)
        valid = (state >= 0) & (state < STATE_ROWS) & (value >= 0) & (value <= _MAX_HOST_SLOT) & (offset < REGION)
        ptr = dgi + state.to(tl.int64) * REGION + offset
        cached = tl.load(ptr, mask=valid, other=_INVALID_INDEX)
        # Tags are INT32; reject out-of-range writes before narrowing INT64.
        tl.store(ptr, tl.where(cached == value.to(tl.int32), _INVALID_INDEX, cached), mask=valid)


@triton.jit(do_not_specialize=["ROWS", "REQUESTS", "STATES"])
def pack_written_slot_keys(
    states,
    requests,
    written,
    keys,
    ROWS,
    REQUESTS,
    STATES,
    TILE: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    request = tl.load(requests + row, mask=row < ROWS, other=_INVALID_INDEX)
    slot = tl.load(written + row, mask=row < ROWS, other=_INVALID_INDEX)
    valid = (request >= 0) & (request < REQUESTS) & (slot >= 0) & (slot <= _MAX_HOST_SLOT)
    state = tl.load(states + request, mask=valid, other=_INVALID_INDEX)
    valid = valid & (state >= 0) & (state < STATES)
    # Each key identifies a Host slot within one request state. Slots above
    # int32 cannot match a Hot entry and share the padding sentinel.
    key = (state.to(tl.int64) << _HOST_SLOT_BITS) | slot.to(tl.int64)
    tl.store(keys + row, tl.where(valid, key, _INVALID_SORTED_SLOT_KEY), mask=row < ROWS)


@triton.jit(do_not_specialize=["ROWS"])
def invalidate_written_slots_sorted(
    tables,
    keys,
    ROWS,
    HOT: tl.constexpr,
    TILE: tl.constexpr,
    STEPS: tl.constexpr,
    UNROLL_SEARCH: tl.constexpr = True,
):
    table = tl.load(tables + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    state = tl.program_id(1)
    offset = tl.program_id(2) * TILE + tl.arange(0, TILE)
    pointer = table + state.to(tl.int64) * HOT + offset
    cached = tl.load(pointer, mask=offset < HOT, other=_INVALID_INDEX)
    valid = (offset < HOT) & (cached >= 0)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        query = (state.to(tl.int64) << _HOST_SLOT_BITS) | cached.to(tl.int64)
        low = tl.full((TILE,), 0, tl.int32)
        high = tl.full((TILE,), ROWS, tl.int32)
        # Keep low/high loop-carried on arch22: fully unrolling this masked
        # binary search fails Triton-Ascend's TritonToUnstructure pass.
        # Ascend 950 retains the existing unrolled search.
        for _ in tl.range(STEPS, loop_unroll_factor=STEPS if UNROLL_SEARCH else 1):
            active = valid & (low < high)
            mid = low + (high - low) // 2
            value = tl.load(keys + mid, mask=active, other=_INVALID_SORTED_SLOT_KEY)
            advance = active & (value < query)
            low = tl.where(advance, mid + 1, low)
            high = tl.where(active & ~advance, mid, high)
        inside = valid & (low < ROWS)
        key = tl.load(keys + low, mask=inside, other=_INVALID_SORTED_SLOT_KEY)
        tl.store(pointer, _INVALID_INDEX, mask=inside & (key == query))


@triton.jit
def pack_attention_rows_kernel(
    cache,
    indices,
    latent,
    rope,
    K: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    LATENT: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    i = tl.arange(0, BLOCK)
    physical = tl.load(indices + row * INDEX_STRIDE + col)
    valid = (physical >= 0) & (physical < CACHE_ROWS)
    base = physical.to(tl.int64) // CACHE_BLOCK * CACHE_STRIDE + physical % CACHE_BLOCK * WIDTH
    value = tl.load(cache + base + i, mask=valid & (i < WIDTH), other=0)
    tl.store(latent + (row * K + col).to(tl.int64) * LATENT + i, value, mask=i < LATENT)
    tl.store(
        rope + (row * K + col).to(tl.int64) * (WIDTH - LATENT) + i - LATENT, value, mask=(i >= LATENT) & (i < WIDTH)
    )


@triton.jit
def scatter_packed_kv_kernel(
    latent,
    rope,
    cache,
    slots,
    valid_rows,
    CACHE_ROWS: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    LATENT: tl.constexpr,
    LATENT_STRIDE: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    slot = tl.load(slots + row)
    valid = (slot >= 0) & (slot < CACHE_ROWS)
    if HAS_VALID:
        valid = valid & (row < tl.load(valid_rows))
    a = tl.load(latent + row.to(tl.int64) * LATENT_STRIDE + i, mask=valid & (i < LATENT), other=0)
    b = tl.load(rope + row.to(tl.int64) * ROPE_STRIDE + i - LATENT, mask=valid & (i >= LATENT) & (i < WIDTH), other=0)
    base = slot.to(tl.int64) // CACHE_BLOCK * CACHE_STRIDE + slot % CACHE_BLOCK * WIDTH
    tl.store(cache + base + i, tl.where(i < LATENT, a, b), mask=valid & (i < WIDTH))


@triton.jit
def gather_resident_rows_kernel(
    source,
    destination,
    row_ids,
    ROWS,
    SOURCE_ROWS,
    SOURCE_BLOCK: tl.constexpr,
    SOURCE_STRIDE: tl.constexpr,
    DEST_BLOCK: tl.constexpr,
    DEST_STRIDE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    src = tl.load(row_ids + row, mask=row < ROWS, other=_INVALID_INDEX).to(tl.int64)
    src = tl.maximum(src, 0)
    src_offset = src // SOURCE_BLOCK * SOURCE_STRIDE + src % SOURCE_BLOCK * ROW_BYTES
    dst_offset = row // DEST_BLOCK * DEST_STRIDE + row % DEST_BLOCK * ROW_BYTES
    byte = tl.program_id(1) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
    valid = (row < ROWS) & (src < SOURCE_ROWS)
    mask = valid[:, None] & (byte[None, :] < ROW_BYTES)
    payload = tl.load(source + src_offset[:, None] + byte[None, :], mask=mask, other=0)
    tl.store(destination + dst_offset[:, None] + byte[None, :], payload, mask=mask)


@triton.jit
def _load_recycled_tile(tables, state_indices, STATES: tl.constexpr, HOT: tl.constexpr, TILE: tl.constexpr):
    table = tl.load(tables + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    state = tl.load(state_indices + tl.program_id(1))
    slot = tl.program_id(2) * TILE + tl.arange(0, TILE)
    mask = (state >= 0) & (state < STATES) & (slot < HOT)
    ptr = table + state * HOT + slot
    value = tl.load(ptr, mask=mask, other=_INVALID_INDEX)
    return ptr, mask, value


@triton.jit(do_not_specialize=["first", "last"], do_not_specialize_on_alignment=["first", "last"])
def _invalidate_recycled_range(
    tables,
    state_indices,
    first,
    last,
    STATES: tl.constexpr,
    HOT: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    TILE: tl.constexpr,
):
    ptr, mask, value = _load_recycled_tile(tables, state_indices, STATES, HOT, TILE)
    hit = (value >= first * PAGE_ROWS) & (value <= last * PAGE_ROWS + (PAGE_ROWS - 1))
    tl.store(ptr, tl.where(hit, _INVALID_INDEX, value), mask=mask)


# The tuple length is fixed at warmup. Its elements are runtime block IDs.
RECYCLED_BLOCK_BUCKET = 32
_RECYCLED_BLOCK_BUCKET = tl.constexpr(RECYCLED_BLOCK_BUCKET)
RECYCLED_FLAG_COUNT = 4096
_FLAG_COUNT = tl.constexpr(RECYCLED_FLAG_COUNT)


@triton.jit(do_not_specialize=["blocks"], do_not_specialize_on_alignment=["blocks"])
def _invalidate_recycled_groups(
    tables,
    state_indices,
    blocks,
    STATES: tl.constexpr,
    HOT: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    TILE: tl.constexpr,
):
    ptr, mask, value = _load_recycled_tile(tables, state_indices, STATES, HOT, TILE)
    # Integer page starts stay exact at INT32_MAX on A3, unlike division.
    hit = tl.full((TILE,), False, tl.int1)
    if (PAGE_ROWS & (PAGE_ROWS - 1)) == 0:
        page_start = value & (-PAGE_ROWS)
        for i in tl.static_range(_RECYCLED_BLOCK_BUCKET):
            hit = hit | (page_start == blocks[i] * PAGE_ROWS)
    else:
        for i in tl.static_range(_RECYCLED_BLOCK_BUCKET):
            first = blocks[i] * PAGE_ROWS
            hit = hit | ((value >= first) & (value <= first + (PAGE_ROWS - 1)))
    tl.store(ptr, tl.where(hit, _INVALID_INDEX, value), mask=mask)


@triton.jit(do_not_specialize=["base"], do_not_specialize_on_alignment=["base"])
def _invalidate_recycled_flags(
    tables,
    state_indices,
    flags,
    base,
    STATES: tl.constexpr,
    HOT: tl.constexpr,
    SHIFT: tl.constexpr,
    TILE: tl.constexpr,
):
    ptr, mask, value = _load_recycled_tile(tables, state_indices, STATES, HOT, TILE)
    relative = (tl.maximum(value, 0) >> SHIFT) - base
    # Load a contiguous window once per tile. Mask the gather index, then reject
    # out-of-window tags so wrapping never invalidates an unrelated page.
    keys = tl.load(flags + tl.arange(0, _FLAG_COUNT)).to(tl.float32)
    flag = tl.gather(keys, relative & (_FLAG_COUNT - 1), axis=0)
    hit = (value >= 0) & (relative >= 0) & (relative < _FLAG_COUNT) & (flag != 0)
    tl.store(ptr, tl.where(hit, _INVALID_INDEX, value), mask=mask)


def _default_urma_descriptor_lanes(rows: int, topk: int, block: int) -> int:
    """Choose column-tile parallelism from half the device vector cores.

    Rounding to nearest keeps low-core SKUs (e.g., 56 AIV at rows=16) from
    halving parallelism while avoiding excessive prefix-scan duplication.
    """
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    target = max(1, get_vectorcore_num() // 2)
    tiles = (topk + block - 1) // block
    return min(max(1, (target + rows // 2) // rows), tiles, 64)


@triton.jit
def _write_urma_descriptor_packet(
    out64_ptr,
    out32_ptr,
    pos,
    mask,
    s,
    d,
    host,
    hot,
    zero,
    host_rows,
    hot_rows,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    DST_OFFSET_I64: tl.constexpr,
    SIZES_OFFSET_I32: tl.constexpr,
):
    valid = (s >= 0) & (d >= 0) & (d < hot_rows)
    # Keep zero-length holes in the packet; an out-of-range positive source_ptr means zero fill.
    safe_s = tl.where(valid & (s < host_rows), s, 0)
    safe_d = tl.where(valid, d, 0)
    src = tl.where(valid & (s < host_rows), host + safe_s.to(tl.int64) * WIDTH, zero)
    dst = hot + (safe_d // PAGE).to(tl.int64) * STRIDE + (safe_d % PAGE).to(tl.int64) * WIDTH
    tl.store(out64_ptr + pos, src, mask=mask)
    tl.store(out64_ptr + DST_OFFSET_I64 + pos, dst, mask=mask)
    tl.store(out32_ptr + SIZES_OFFSET_I32 + pos, tl.where(valid, WIDTH, 0), mask=mask)


@triton.jit
def _write_follower_plan(original_ptr, residual_ptr, row, use_c8, TOPK: tl.constexpr, PLAN_WIDTH: tl.constexpr):
    offset = row * PLAN_WIDTH
    cols = offset + tl.arange(0, TOPK)
    bitmap = offset + TOPK
    words = bitmap + tl.arange(0, PLAN_WIDTH - TOPK)
    if use_c8:
        tl.store(residual_ptr + cols, tl.load(original_ptr + cols))
        tl.store(residual_ptr + words, tl.load(original_ptr + words))
    # The bank starts all-hit. Only a previous Host read can require a reset.
    elif (tl.load(residual_ptr + bitmap) | tl.load(residual_ptr + bitmap + 1)) != 0:
        tl.store(residual_ptr + cols, -1)
        tl.store(residual_ptr + words, 0)


@triton.jit(
    do_not_specialize=["h0", "d0", "h1", "d1", "h2", "d2", "zero", "hr0", "dr0", "hr1", "dr1", "hr2", "dr2", "limit"],
    do_not_specialize_on_alignment=["hr0", "dr0", "hr1", "dr1", "hr2", "dr2", "limit"],
)
def _build_urma_descriptors_kernel(
    source_ptr,
    destination_ptr,
    counts_ptr,
    out64_ptr,
    out32_ptr,
    h0,
    d0,
    h1,
    d1,
    h2,
    d2,
    zero,
    hr0,
    dr0,
    W0: tl.constexpr,
    P0: tl.constexpr,
    S0: tl.constexpr,
    hr1,
    dr1,
    W1: tl.constexpr,
    P1: tl.constexpr,
    S1: tl.constexpr,
    hr2,
    dr2,
    W2: tl.constexpr,
    P2: tl.constexpr,
    S2: tl.constexpr,
    SHARE_F2: tl.constexpr,
    SHARE_F3: tl.constexpr,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE64: tl.constexpr,
    STRIDE32: tl.constexpr,
    DST_OFFSET_I64: tl.constexpr,
    SIZES_OFFSET_I32: tl.constexpr,
    COUNTS_OFFSET_I32: tl.constexpr,
    MAX_BATCH_SIZE: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    LANES: tl.constexpr,
    BINS: tl.constexpr,
    B: tl.constexpr,
    request_ids_ptr,
    valid_rows_ptr,
    original_ptr,
    residual_ptr,
    limit,
    owner_ptr,
    trace_ptr,
    PLAN_WIDTH: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // LANES
    lane = pid % LANES
    count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 0), TOPK)
    if LANES > 1 and (request_ids_ptr is not None or owner_ptr is not None):
        # Lane zero also owns the plan for queries with duplicate reads only.
        if (lane != 0) & (lane * BLOCK >= count):
            return
    # No global prefix workspace or cross-program barrier. Each program owns disjoint tuples.
    ids = tl.arange(0, R)
    if request_ids_ptr is not None:
        valid_rows = tl.minimum(ROWS, tl.maximum(tl.load(valid_rows_ptr), 0))
        count = tl.where(row < valid_rows, count, 0)
    else:
        valid_rows = ROWS
    raw = tl.load(counts_ptr + ids, mask=ids < valid_rows, other=0)
    clamped = tl.minimum(tl.maximum(raw, 0), TOPK)
    start = tl.sum(tl.where(ids < row, clamped, 0), axis=0)
    publish = pid == 0
    if request_ids_ptr is not None:
        # Both overlap resolvers fill each request densely. Only a full row
        # that still fits can have more misses in a later query of this request.
        total = start + count
        if (count == TOPK) & (total <= limit) & (limit < ROWS * TOPK):
            req = tl.load(request_ids_ptr + row)
            reqs = tl.load(request_ids_ptr + ids, mask=ids < valid_rows, other=-1)
            total = tl.sum(tl.where((ids < row) | (reqs == req), clamped, 0), axis=0)
        use_c8 = (row < valid_rows) & (total > limit)
        count = tl.where(use_c8, 0, count)
        # Publish once, from the last fitting row if all fit (row 0 if
        # empty), or the first query of the first over-budget request.
        publish = (lane == 0) & (row == tl.maximum(valid_rows - 1, 0)) & (total <= limit)
        if lane == 0:
            if use_c8 & (start <= limit):
                prev = tl.load(request_ids_ptr + tl.maximum(row - 1, 0))
                publish = (row == 0) | (prev != tl.load(request_ids_ptr + row))
                total = start
            _write_follower_plan(original_ptr, residual_ptr, row, use_c8, TOPK, PLAN_WIDTH)
    elif owner_ptr is not None:
        # Exact-row control. Invalidate the suffix without loading Host IDs.
        take = tl.minimum(count, tl.maximum(0, limit - start))
        for base in range(take + lane * BLOCK, count, LANES * BLOCK):
            col = base + tl.arange(0, BLOCK)
            d = tl.load(destination_ptr + row * TOPK + col, mask=col < count, other=-1)
            tl.store(owner_ptr + d, -1, mask=(d >= 0) & (d < dr0))
        count = take
    if publish:
        if request_ids_ptr is None:
            total = tl.sum(clamped, axis=0)
            if owner_ptr is not None:
                total = tl.minimum(total, limit)
        if trace_ptr is not None:
            # One program per group invocation. Replays are serialized on
            # the group's producer stream; there is no cross-program read.
            seen = tl.load(trace_ptr)
            # Skip the four-word header of the 1024-sample diagnostic ring.
            sample = trace_ptr + (1 + seen % 1024) * 4
            tl.store(sample, tl.sum(clamped, axis=0))
            tl.store(sample + 1, total)
            tl.store(sample + 2, valid_rows)
            tl.store(sample + 3, ROWS)
            tl.store(trace_ptr, seen + 1)
        b = tl.arange(0, B)
        used = tl.minimum(tl.maximum(total - b * MAX_BATCH_SIZE, 0), MAX_BATCH_SIZE)
        for layer in tl.static_range(3):
            tl.store(out32_ptr + layer * STRIDE32 + COUNTS_OFFSET_I32 + b, used, mask=b < BINS)
    for base in range(lane * BLOCK, count, LANES * BLOCK):
        col = base + tl.arange(0, BLOCK)
        mask = col < count
        idx = row * TOPK + col
        s = tl.load(source_ptr + idx, mask=mask, other=-1)
        d = tl.load(destination_ptr + idx, mask=mask, other=-1)
        if owner_ptr is not None:
            tag = tl.where((s >= 0) & (s < hr0), s, -1)
            tl.store(owner_ptr + d, tag, mask=(d >= 0) & (d < dr0))
        pos = start + col
        # Give all three inlined calls the same scalar operands where bounds match F1.
        # Width, page size and stride remain independent for each follower.
        _write_urma_descriptor_packet(
            out64_ptr,
            out32_ptr,
            pos,
            mask,
            s,
            d,
            h0,
            d0,
            zero,
            hr0,
            dr0,
            W0,
            P0,
            S0,
            DST_OFFSET_I64,
            SIZES_OFFSET_I32,
        )
        _write_urma_descriptor_packet(
            out64_ptr + STRIDE64,
            out32_ptr + STRIDE32,
            pos,
            mask,
            s,
            d,
            h1,
            d1,
            zero,
            hr0 if SHARE_F2 else hr1,
            dr0 if SHARE_F2 else dr1,
            W1,
            P1,
            S1,
            DST_OFFSET_I64,
            SIZES_OFFSET_I32,
        )
        _write_urma_descriptor_packet(
            out64_ptr + 2 * STRIDE64,
            out32_ptr + 2 * STRIDE32,
            pos,
            mask,
            s,
            d,
            h2,
            d2,
            zero,
            hr0 if SHARE_F3 else hr2,
            dr0 if SHARE_F3 else dr2,
            W2,
            P2,
            S2,
            DST_OFFSET_I64,
            SIZES_OFFSET_I32,
        )


def _check_urma_output(output, *inputs):
    """Caller-owned contiguous buffers must have disjoint byte ranges."""
    start = output.data_ptr()
    end = start + output.nbytes
    if any(t.data_ptr() < end and start < t.data_ptr() + t.nbytes for t in inputs):
        raise ValueError("Overlapping HiSparse URMA buffers")


def _check_urma_c8_plan(rows, topk, original, residual, device, *inputs):
    from vllm_ascend.hisparse.fast_residency import HOST_PLAN_BITMAP_WORDS

    if (
        not 0 < rows <= _URMA_MAX_ROWS
        or topk != _URMA_C8_TOPK
        or original.shape != (rows, topk + HOST_PLAN_BITMAP_WORDS)
        or residual.shape != original.shape
        or any(
            t.dtype != torch.int32 or t.device != device or not t.is_contiguous() for t in (original, residual, *inputs)
        )
    ):
        raise ValueError("Invalid URMA C8 plan")
    _check_urma_output(residual, original, *inputs)


def build_urma_descriptors(
    source,
    destination,
    counts,
    bank,
    bindings,
    layouts,
    *,
    block=128,
    lanes=None,
    request_split=None,
    row_split=None,
    request_trace=None,
):
    """Write three URMA descriptor packets into the preallocated bank on the current stream.

    The caller owns memory registration, stream ordering and the lifetime of the buffers.

    Layout order matches _cache_layout caller: (host_rows, hot_rows, width, page, stride_bytes).
    Bank is the profiled uint8 storage. Column offsets use actual shape, never max capacity.
    request_split requires dense per-request counts, contiguous runs of request IDs,
    valid length, the leader plan, a separate all-hit initialized follower plan
    and the per-follower budget. row_split supplies an owner table and budget.
    Optional request_trace is a dedicated, initially zeroed diagnostic ring.
    """
    from vllm_ascend.hisparse.urma.layout import (
        COUNT_ITEMSIZE,
        MAX_BATCH,
        NUM_FOLLOWERS,
        PACKET_ALIGNMENT,
        SRC_ITEMSIZE,
        urma_packet_layout,
    )

    rows, topk = source.shape
    slots = rows * topk
    if (
        not 0 < rows <= _URMA_MAX_ROWS
        or not 0 < slots < 2**31
        or len(bindings) != NUM_FOLLOWERS
        or len(layouts) != NUM_FOLLOWERS
        or destination.shape != source.shape
        or counts.shape != (rows,)
        or any(
            t.dtype != torch.int32 or t.device != source.device or not t.is_contiguous()
            for t in (source, destination, counts)
        )
    ):
        raise ValueError("Invalid URMA plan")
    packet = urma_packet_layout(slots)
    if (
        bank.device != source.device
        or bank.dtype != torch.uint8
        or bank.ndim != 2
        or bank.shape[0] != NUM_FOLLOWERS
        or not bank.is_contiguous()
        or bank.shape[1] % PACKET_ALIGNMENT
        or bank.shape[1] < packet.used_bytes
    ):
        raise ValueError("Invalid URMA descriptor bank")
    _check_urma_output(bank, source, destination, counts)
    if any(min(layout) <= 0 for layout in layouts):
        raise ValueError("Invalid URMA layout")
    # Spread small batches across roughly half the device vector cores without empty tiles.
    if lanes is None:
        lanes = _default_urma_descriptor_lanes(rows, topk, block)
    if block not in (64, 128, 256, 512) or not 1 <= lanes <= 64:
        raise ValueError("Invalid launch geometry")
    addresses = tuple(value for _, h, d, _ in bindings for value in (h, d))
    zero = bindings[0][3]
    if not zero or any(not addr for addr in addresses) or any(b[3] != zero for b in bindings):
        raise ValueError("Invalid host/Hot bases or zero row")
    share_f2 = layouts[1][:2] == layouts[0][:2]
    share_f3 = layouts[2][:2] == layouts[0][:2]
    geometry = tuple(n for item in layouts for n in item)
    request_ids = valid_rows = original = residual = owner = None
    limit = 0
    if request_split is not None:
        request_ids, valid_rows, original, residual, limit = request_split
        if row_split is not None or request_ids.shape != (rows,) or valid_rows.numel() != 1:
            raise ValueError("Invalid URMA request split")
        _check_urma_c8_plan(rows, topk, original, residual, source.device, request_ids, valid_rows)
        _check_urma_output(bank, original, request_ids, valid_rows)
        _check_urma_output(residual, source, destination, counts, bank)
    elif row_split is not None:
        owner, limit = row_split
        if (
            topk != _URMA_C8_TOPK
            or owner.ndim != 1
            or owner.numel() < layouts[0][1]
            or owner.dtype != torch.int32
            or owner.device != source.device
            or not owner.is_contiguous()
        ):
            raise ValueError("Invalid URMA owner table")
        _check_urma_output(owner, source, destination, counts, bank)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit < 2**31:
        raise ValueError("Invalid URMA split budget")
    if request_trace is not None:
        if (
            request_split is None
            or request_trace.shape != _URMA_TRACE_SHAPE
            or request_trace.dtype != torch.int32
            or request_trace.device != source.device
            or not request_trace.is_contiguous()
        ):
            raise ValueError("Invalid URMA request trace")
        _check_urma_output(
            request_trace, source, destination, counts, bank, request_ids, valid_rows, original, residual
        )
    # These are views only. No tensor allocation, CPU prefix scan or item() during replay.
    _build_urma_descriptors_kernel[(rows * lanes,)](
        source,
        destination,
        counts,
        bank.view(torch.int64),
        bank.view(torch.int32),
        *addresses,
        zero,
        *geometry,
        share_f2,
        share_f3,
        rows,
        topk,
        bank.shape[1] // SRC_ITEMSIZE,
        bank.shape[1] // COUNT_ITEMSIZE,
        packet.dst_offset_i64,
        packet.sizes_offset_i32,
        packet.counts_offset_i32,
        MAX_BATCH,
        max(8, triton.next_power_of_2(rows)),
        block,
        lanes,
        packet.bins,
        max(8, triton.next_power_of_2(packet.bins)),
        request_ids,
        valid_rows,
        original,
        residual,
        limit,
        owner,
        request_trace,
        residual.shape[1] if residual is not None else 0,
    )


@triton.jit(do_not_specialize=["hot_rows"], do_not_specialize_on_alignment=["hot_rows"])
def _build_urma_c8_residual_kernel(
    original_ptr,
    mapped_ptr,
    owner_ptr,
    residual_ptr,
    hot_rows,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
    PLAN_WIDTH: tl.constexpr,
):
    # Each program owns one INT32 bitmap word and the corresponding references.
    WORD_BITS: tl.constexpr = 32
    GROUP_SIZE: tl.constexpr = 32
    TILE: tl.constexpr = WORD_BITS * GROUP_SIZE
    WORDS: tl.constexpr = TOPK // TILE
    pid = tl.program_id(0)
    row = pid // WORDS
    word = pid % WORDS
    col = word * TILE + tl.arange(0, TILE)
    base = row * PLAN_WIDTH
    ref = tl.load(original_ptr + base + col)
    key = tl.load(mapped_ptr + row * TOPK + col)
    positive = tl.maximum(0, key)
    offset = positive % STRIDE
    raw = (positive // STRIDE) * PAGE + offset
    miss = (ref != -1) & (key >= 0)
    valid = miss & (offset < PAGE) & (raw < hot_rows)
    tag = tl.load(owner_ptr + tl.where(valid, raw, 0), mask=valid, other=-1)
    host = tl.where(ref >= 0, ref, -2 - ref)
    # The writer and all duplicate readers of a prefetched row switch to Hot together.
    tail = tl.where(miss & ((tag != host) | (tag < 0)), ref, -1)
    tl.store(residual_ptr + base + col, tail)
    flags = tl.reshape((tail != -1).to(tl.int32), (WORD_BITS, GROUP_SIZE))
    groups = tl.max(flags, axis=1)
    bits = tl.sum(groups.to(tl.uint32) << tl.arange(0, WORD_BITS).to(tl.uint32), axis=0)
    tl.store(residual_ptr + base + TOPK + word, bits.to(tl.int32))
    if word == 0:
        extra = tl.arange(0, PLAN_WIDTH - TOPK)
        tl.store(residual_ptr + base + TOPK + extra, 0, mask=extra >= WORDS)


def build_urma_c8_residual(original, mapped, owner, residual, hot_rows, stride, page):
    """Write the exact-row C8 plan after build_urma_descriptors on the same stream.

    Stride and page are in rows. Only the leading mapped.shape[0] plan rows
    are written. The leader plan and the current owner table are read-only.
    """
    rows, topk = mapped.shape
    if owner.ndim != 1 or not 0 < hot_rows <= owner.numel() or not 0 < page <= stride:
        raise ValueError("Invalid URMA C8 owner table or page layout")
    output = residual[:rows]
    _check_urma_c8_plan(rows, topk, original, output, mapped.device, mapped, owner)
    # One program per active bitmap word in the fixed 2048-entry C8 format.
    _build_urma_c8_residual_kernel[(rows * 2,)](
        original, mapped, owner, output, hot_rows, stride, page, topk, original.shape[1]
    )
    return output


@triton.jit(
    do_not_specialize=["source_stride", "num_requests", "num_states", "src_cols", "hot_size", "block_size"],
    do_not_specialize_on_alignment=["dgi_ptr", "cached_ptr", "states_ptr", "source_ptr"],
)
def _sync_cached_tokens_kernel(
    dgi_ptr,
    cached_ptr,
    states_ptr,
    source_ptr,
    source_stride,
    num_requests,
    num_states,
    src_cols,
    hot_size,
    block_size,
    REQ_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
    PAGE_TILE: tl.constexpr,
):
    pid_req = tl.program_id(0)
    pid_tile = tl.program_id(1)
    st = tl.load(states_ptr + pid_req)
    valid = (st >= 0) & (st < num_states)
    is_latest = valid
    if valid:
        for r_base in range(0, num_requests, REQ_TILE):
            r_offs = r_base + tl.arange(0, REQ_TILE)
            in_r = r_offs < num_requests
            other_st = tl.load(states_ptr + r_offs, mask=in_r, other=-1)
            later_dup = (r_offs > pid_req) & in_r & (other_st == st)
            is_latest = is_latest & (tl.sum(later_dup.to(tl.int32), axis=0) == 0)

    if is_latest:
        slots = pid_tile * SLOT_TILE + tl.arange(0, SLOT_TILE)
        in_slot = slots < hot_size
        row_off = st.to(tl.int64) * hot_size + slots
        tags = tl.load(dgi_ptr + row_off, mask=in_slot, other=-1)
        cur_tok = tl.load(cached_ptr + row_off, mask=in_slot, other=-1)

        has_tag = in_slot & (tags >= block_size)
        want_blk = tags // block_size
        offset = tags % block_size
        req_src_base = source_ptr + pid_req.to(tl.int64) * source_stride

        cur_page = cur_tok // block_size
        can_keep = has_tag & (cur_tok >= 0) & (cur_page < src_cols) & ((cur_tok % block_size) == offset)
        cur_blk = tl.load(req_src_base + cur_page, mask=can_keep, other=-1)
        keep_hit = can_keep & (cur_blk == want_blk)
        already_ok = (~has_tag & (cur_tok == -1)) | keep_hit

        if tl.sum((in_slot & ~already_ok).to(tl.int32), axis=0) > 0:
            reconstructed = tl.where(keep_hit, cur_tok, -1)
            need_search = has_tag & ~keep_hit
            if tl.sum(need_search.to(tl.int32), axis=0) > 0:
                p_base = 0
                while (p_base < src_cols) & (tl.sum(need_search.to(tl.int32), axis=0) > 0):
                    p_offs = p_base + tl.arange(0, PAGE_TILE)
                    p_valid = p_offs < src_cols
                    blks = tl.load(req_src_base + p_offs, mask=p_valid, other=-1)
                    eq = need_search[:, None] & p_valid[None, :] & (want_blk[:, None] == blks[None, :])
                    first_p = tl.min(tl.where(eq, p_offs[None, :], src_cols), axis=1)
                    any_eq = first_p < src_cols
                    cand = first_p.to(tl.int64) * block_size + offset.to(tl.int64)
                    in_i32 = any_eq & (cand <= _MAX_HOST_SLOT)
                    reconstructed = tl.where(in_i32, cand.to(tl.int32), reconstructed)
                    need_search = need_search & ~any_eq
                    p_base += PAGE_TILE
            tl.store(cached_ptr + row_off, reconstructed, mask=in_slot)


def sync_cached_tokens(
    dgi: torch.Tensor,
    cached_tokens: torch.Tensor,
    request_state_indices: torch.Tensor,
    source_block_table: torch.Tensor,
    block_size: int,
) -> None:
    """Reconstruct logical ``cached_tokens`` in place from updated ``dgi`` tags."""
    if block_size <= 0 or block_size > torch.iinfo(torch.int32).max:
        raise ValueError("block_size must be a positive int32 integer")
    device = cached_tokens.device
    if dgi.device != device or request_state_indices.device != device or source_block_table.device != device:
        raise ValueError("sync_cached_tokens inputs must reside on the same device")
    if (
        dgi.dtype != torch.int32
        or cached_tokens.dtype != torch.int32
        or request_state_indices.dtype != torch.int32
        or source_block_table.dtype != torch.int32
    ):
        raise ValueError("sync_cached_tokens requires int32 tensors")
    if (
        dgi.ndim != 2
        or cached_tokens.shape != dgi.shape
        or not dgi.is_contiguous()
        or not cached_tokens.is_contiguous()
    ):
        raise ValueError("dgi and cached_tokens must be matching contiguous 2-D tensors")
    if request_state_indices.ndim != 1 or not request_state_indices.is_contiguous():
        raise ValueError("request_state_indices must be a contiguous 1-D tensor")
    if source_block_table.ndim != 2 or source_block_table.stride(1) != 1:
        raise ValueError("source_block_table must be a 2-D tensor with contiguous columns")

    requests = min(request_state_indices.numel(), source_block_table.size(0))
    num_states, hot_size = cached_tokens.shape
    if requests <= 0 or source_block_table.size(1) <= 0 or num_states <= 0 or hot_size <= 0:
        return
    grid = (requests, triton.cdiv(hot_size, _SYNC_SLOT_TILE))
    _sync_cached_tokens_kernel[grid](
        dgi,
        cached_tokens,
        request_state_indices,
        source_block_table,
        source_block_table.stride(0),
        requests,
        num_states,
        source_block_table.size(1),
        hot_size,
        block_size,
        REQ_TILE=_SYNC_REQ_TILE,
        SLOT_TILE=_SYNC_SLOT_TILE,
        PAGE_TILE=_SYNC_PAGE_TILE,
    )
