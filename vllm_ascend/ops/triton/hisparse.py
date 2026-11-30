# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mapped-Host refill, invalidation and packed KV layout operations.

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


@triton.jit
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
        col = tl.program_id(1)
        index = row * TOP_K + col
        dst = tl.load(destination + index)
        if HAS_ATTENTION:
            value = tl.where(
                (dst >= 0) & ~padding, dst // HOT_BLOCK * ATTENTION_BLOCK + dst % HOT_BLOCK, _INVALID_INDEX
            )
            tl.store(attention + index, value)
        copy = tl.load(mask_ptr + index) != 0
        if copy & ~padding:
            src = tl.load(source + index)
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
def _invalidate_recycled_groups(
    tables,
    blocks,
    state_indices,
    STATES: tl.constexpr,
    HOT: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    ITERATIONS: tl.constexpr,
    TILE: tl.constexpr,
):
    table = tl.load(tables + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    state = tl.load(state_indices + tl.program_id(1))
    slot = tl.program_id(2) * TILE + tl.arange(0, TILE)
    valid = (state >= 0) & (state < STATES) & (slot < HOT)
    value = tl.load(table + state * HOT + slot, mask=valid, other=_INVALID_INDEX)
    valid = valid & (value >= 0)
    page = tl.maximum(value, 0) // PAGE_ROWS
    first = tl.load(blocks)
    last = tl.load(blocks + BLOCK_COUNT - 1)
    valid = valid & (page >= first) & (page <= last)
    low = tl.full((TILE,), 0, tl.int32)
    high = tl.full((TILE,), BLOCK_COUNT, tl.int32)
    for _ in tl.static_range(ITERATIONS):
        active = valid & (low < high)
        middle = low + (high - low) // 2
        key = tl.load(blocks + middle, mask=active, other=0)
        advance = active & (key < page)
        high = tl.where(active & ~advance, middle, high)
        low = tl.where(advance, middle + 1, low)
    key = tl.load(blocks + low, mask=valid & (low < BLOCK_COUNT), other=0)
    tl.store(table + state * HOT + slot, _INVALID_INDEX, mask=valid & (low < BLOCK_COUNT) & (key == page))


@triton.jit(do_not_specialize=["num_rows"])
def lim_map_topk_rows_kernel(
    slots,
    sources,
    requests,
    long_rows,
    visible,
    prefix,
    hot_table,
    source_table,
    dst_out,
    src_out,
    tail_out,
    num_rows,
    TOP_K: tl.constexpr,
    TAIL: tl.constexpr,
    CACHE_LIMIT: tl.constexpr,
    CHUNK: tl.constexpr,
    HOT_BLOCKS: tl.constexpr,
    SOURCE_BLOCKS: tl.constexpr,
    HOT_STRIDE: tl.constexpr,
    SOURCE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Translate LIM logical outputs of one query row into physical rows.

    ``slots``/``sources`` are LIM's ``topk_dst_slots``/``topk_src_ids`` (logical
    hot slot and source position, -1 padded). ``dst_out``/``src_out`` receive
    Hot-slab and Host-pool physical rows for the gather; ``tail_out`` receives
    the physical rows of the tail ring for the attention selection.
    """
    row = tl.program_id(0)
    request = tl.load(requests + row)
    live = (row < num_rows) & (request >= 0)
    for start in range(0, TOP_K, CHUNK):
        col = start + tl.arange(0, CHUNK)
        in_bounds = (col < TOP_K) & live
        index = row * TOP_K + col
        slot = tl.load(slots + index, mask=in_bounds, other=-1)
        source = tl.load(sources + index, mask=in_bounds, other=-1)
        valid = in_bounds & (slot >= 0) & (slot < CACHE_LIMIT)
        hot_block_index = slot // BLOCK_SIZE
        valid = valid & (hot_block_index < HOT_BLOCKS)
        hot_block = tl.load(hot_table + request * HOT_STRIDE + hot_block_index, mask=valid, other=-1)
        valid = valid & (hot_block > 0)
        destination = tl.where(valid, hot_block * BLOCK_SIZE + slot % BLOCK_SIZE, _INVALID_INDEX)
        source_valid = in_bounds & (source >= 0)
        source_block_index = source // BLOCK_SIZE
        source_valid = source_valid & (source_block_index < SOURCE_BLOCKS)
        source_block = tl.load(source_table + request * SOURCE_STRIDE + source_block_index, mask=source_valid, other=-1)
        source_valid = source_valid & (source_block >= 0)
        host_row = tl.where(source_valid, source_block * BLOCK_SIZE + source % BLOCK_SIZE, _INVALID_INDEX)
        tl.store(dst_out + index, destination)
        tl.store(src_out + index, host_row)
    is_long = tl.load(long_rows + request) != 0
    row_visible = tl.load(visible + row)
    row_prefix = tl.load(prefix + row)
    col = tl.arange(0, TAIL)
    tail_valid = live & is_long & (col < row_visible - row_prefix)
    position = row_prefix + col
    ring_slot = CACHE_LIMIT + position % TAIL
    ring_block_index = ring_slot // BLOCK_SIZE
    tail_valid = tail_valid & (ring_block_index < HOT_BLOCKS)
    ring_block = tl.load(hot_table + request * HOT_STRIDE + ring_block_index, mask=tail_valid, other=-1)
    tail_valid = tail_valid & (ring_block > 0)
    tail_row = tl.where(tail_valid, ring_block * BLOCK_SIZE + ring_slot % BLOCK_SIZE, _INVALID_INDEX)
    tl.store(tail_out + row * TAIL + col, tail_row)


@triton.jit(do_not_specialize=["num_rows"])
def lim_map_request_rows_kernel(
    slots,
    sources,
    hot_table,
    source_table,
    dst_out,
    src_out,
    num_rows,
    WIDTH: tl.constexpr,
    IN_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    CHUNK: tl.constexpr,
    HOT_BLOCKS: tl.constexpr,
    SOURCE_BLOCKS: tl.constexpr,
    HOT_STRIDE: tl.constexpr,
    SOURCE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Translate LIM's request-level first-fill lists into physical rows."""
    row = tl.program_id(0)
    live = row < num_rows
    for start in range(0, WIDTH, CHUNK):
        col = start + tl.arange(0, CHUNK)
        in_bounds = (col < WIDTH) & live
        slot = tl.load(slots + row * IN_STRIDE + col, mask=in_bounds, other=-1)
        source = tl.load(sources + row * IN_STRIDE + col, mask=in_bounds, other=-1)
        valid = in_bounds & (slot >= 0) & (slot < OUT_STRIDE)
        hot_block_index = slot // BLOCK_SIZE
        valid = valid & (hot_block_index < HOT_BLOCKS)
        hot_block = tl.load(hot_table + row * HOT_STRIDE + hot_block_index, mask=valid, other=-1)
        valid = valid & (hot_block > 0)
        destination = tl.where(valid, hot_block * BLOCK_SIZE + slot % BLOCK_SIZE, _INVALID_INDEX)
        source_valid = in_bounds & (source >= 0)
        source_block_index = source // BLOCK_SIZE
        source_valid = source_valid & (source_block_index < SOURCE_BLOCKS)
        source_block = tl.load(source_table + row * SOURCE_STRIDE + source_block_index, mask=source_valid, other=-1)
        source_valid = source_valid & (source_block >= 0)
        host_row = tl.where(source_valid, source_block * BLOCK_SIZE + source % BLOCK_SIZE, _INVALID_INDEX)
        tl.store(dst_out + row * OUT_STRIDE + col, destination)
        tl.store(src_out + row * OUT_STRIDE + col, host_row)


@triton.jit(do_not_specialize=["num_rows"])
def lim_tail_plan_kernel(
    long_rows,
    prefix,
    seq_lens,
    hot_table,
    source_table,
    src_out,
    dst_out,
    counts,
    num_rows,
    TAIL: tl.constexpr,
    CACHE_LIMIT: tl.constexpr,
    HOT_BLOCKS: tl.constexpr,
    SOURCE_BLOCKS: tl.constexpr,
    HOT_STRIDE: tl.constexpr,
    SOURCE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Request-level Host -> Hot plan for the not-yet-retired tail ring."""
    row = tl.program_id(0)
    live = row < num_rows
    is_long = tl.load(long_rows + row) != 0
    row_prefix = tl.load(prefix + row)
    row_visible = tl.load(seq_lens + row)
    col = tl.arange(0, TAIL)
    valid = live & is_long & (col < row_visible - row_prefix)
    position = row_prefix + col
    source_block_index = position // BLOCK_SIZE
    valid = valid & (source_block_index < SOURCE_BLOCKS)
    source_block = tl.load(source_table + row * SOURCE_STRIDE + source_block_index, mask=valid, other=-1)
    valid = valid & (source_block >= 0)
    host_row = tl.where(valid, source_block * BLOCK_SIZE + position % BLOCK_SIZE, _INVALID_INDEX)
    ring_slot = CACHE_LIMIT + position % TAIL
    hot_block_index = ring_slot // BLOCK_SIZE
    valid = valid & (hot_block_index < HOT_BLOCKS)
    hot_block = tl.load(hot_table + row * HOT_STRIDE + hot_block_index, mask=valid, other=-1)
    valid = valid & (hot_block > 0)
    destination = tl.where(valid, hot_block * BLOCK_SIZE + ring_slot % BLOCK_SIZE, _INVALID_INDEX)
    tl.store(src_out + row * TAIL + col, host_row)
    tl.store(dst_out + row * TAIL + col, destination)
    tl.store(counts + row, tl.sum(valid.to(tl.int32)))


@triton.jit(do_not_specialize=["num_rows"])
def lim_map_attention_rows_kernel(
    hot_rows,
    sources,
    tail_rows,
    requests,
    pools,
    residency,
    long_rows,
    visible,
    prefix,
    attn_topk,
    attn_tail,
    num_rows,
    TOP_K: tl.constexpr,
    TAIL: tl.constexpr,
    CHUNK: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    RESIDENT_STRIDE_ROWS: tl.constexpr,
    RES_STRIDE: tl.constexpr,
    RES_PAGES: tl.constexpr,
    RES_ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_RESIDENCY: tl.constexpr,
):
    """Final attention rows of LIM's selection: Resident pages first, Hot slots otherwise.

    ``hot_rows``/``tail_rows`` are the Host -> Hot gather destinations of the
    LIM slots (physical Hot-slab rows). A source position whose page is still
    GPU-resident (``residency`` > 0) is read from its Resident page directly;
    the Host mirror of a page written in this decode step is not complete
    when the attention runs, so the Hot copy is only correct for pages that
    were retired to the Host earlier.
    """
    row = tl.program_id(0)
    request = tl.load(requests + row)
    live = (row < num_rows) & (request >= 0)
    pool = tl.load(pools + tl.maximum(request, 0), mask=live, other=0)
    pool = tl.where(pool >= 0, pool, 0)
    for start in range(0, TOP_K, CHUNK):
        col = start + tl.arange(0, CHUNK)
        in_bounds = (col < TOP_K) & live
        index = row * TOP_K + col
        hot = tl.load(hot_rows + index, mask=in_bounds, other=-1)
        source = tl.load(sources + index, mask=in_bounds, other=-1)
        source_valid = in_bounds & (source >= 0)
        page = tl.maximum(source, 0) // BLOCK_SIZE
        if HAS_RESIDENCY:
            gpu_block = tl.load(
                residency + pool * RES_STRIDE + page,
                mask=source_valid & (page < RES_PAGES) & (pool < RES_ROWS),
                other=0,
            )
        else:
            gpu_block = tl.zeros((CHUNK,), dtype=tl.int32)
        hot_attn = tl.where(hot >= 0, hot // HOT_BLOCK * ATTENTION_BLOCK + hot % HOT_BLOCK, _INVALID_INDEX)
        resident_attn = gpu_block * RESIDENT_STRIDE_ROWS + tl.maximum(source, 0) % BLOCK_SIZE
        value = tl.where((gpu_block > 0) & source_valid, resident_attn, hot_attn)
        tl.store(attn_topk + index, value)
    is_long = tl.load(long_rows + tl.maximum(request, 0), mask=live, other=0) != 0
    row_visible = tl.load(visible + row)
    row_prefix = tl.load(prefix + row)
    col = tl.arange(0, TAIL)
    tail_valid = live & is_long & (col < row_visible - row_prefix)
    position = row_prefix + col
    page = position // BLOCK_SIZE
    if HAS_RESIDENCY:
        gpu_block = tl.load(
            residency + pool * RES_STRIDE + page, mask=tail_valid & (page < RES_PAGES) & (pool < RES_ROWS), other=0
        )
    else:
        gpu_block = tl.zeros((TAIL,), dtype=tl.int32)
    ring = tl.load(tail_rows + row * TAIL + col, mask=tail_valid, other=-1)
    ring_attn = tl.where(ring >= 0, ring // HOT_BLOCK * ATTENTION_BLOCK + ring % HOT_BLOCK, _INVALID_INDEX)
    resident_attn = gpu_block * RESIDENT_STRIDE_ROWS + position % BLOCK_SIZE
    value = tl.where((gpu_block > 0) & tail_valid, resident_attn, ring_attn)
    tl.store(attn_tail + row * TAIL + col, value)
