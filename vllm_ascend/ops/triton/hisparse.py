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
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import _resolve_triton_ascend_op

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


_STAGED_C8_BLOCK_ROWS = 128
# Bound UB working sets. Larger block tables or K use the existing Torch path.
_STAGED_C8_MAX_TABLE_COLUMNS = 4096
_STAGED_C8_MAX_TOPK = 2048
# Match a 1M context with 128-token logical pages. Read only the selected window.
RESIDENT_C8_MAX_TABLE_COLUMNS = 8192
_RESIDENT_C8_TABLE_WINDOW = 512
_sort = _resolve_triton_ascend_op("sort") if HAS_TRITON else None


@triton.jit(do_not_specialize=["table_rows", "table_columns", "staged_pages"])
def _map_staged_c8_indices_kernel(
    logical_ptr,
    table_ptr,
    request_ptr,
    physical_ptr,
    table_rows,
    table_columns,
    staged_pages,
    TOPK: tl.constexpr,
    TOPK_TILE: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(request_ptr + row)
    req = tl.where(req < 0, req + table_rows, req)
    valid_req = (req >= 0) & (req < table_rows)
    table_col = tl.arange(0, TABLE_TILE)
    # Load the small lookup table contiguously once. Ascend's vector gather
    # accepts FP32 payloads, so preserve the integer IDs via bitcast.
    page_ids = tl.load(
        table_ptr + req * table_columns + table_col, mask=valid_req & (table_col < table_columns), other=-1
    )
    col = tl.arange(0, TOPK_TILE)
    logical = tl.load(logical_ptr + row * TOPK + col, mask=col < TOPK, other=-1)
    page = logical // BLOCK_ROWS
    lookup = tl.minimum(tl.maximum(page, 0), table_columns - 1)
    staged = tl.gather(page_ids.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
    valid = valid_req & (logical >= 0) & (page < table_columns) & (staged >= 0) & (staged < staged_pages)
    physical = staged * BLOCK_ROWS + (logical & (BLOCK_ROWS - 1))
    tl.store(physical_ptr + row * TOPK + col, tl.where(valid, physical, -1), mask=col < TOPK)


def map_staged_c8_indices(
    logical: torch.Tensor, table: torch.Tensor, requests: torch.Tensor, staged_pages: int
) -> torch.Tensor | None:
    """Translate logical Top-K using compact 128-row staging pages in one pass.

    Keep duplicate and invalid positions unchanged. The attention caller still
    compacts valid indices stably. Return None for unsupported tensor layouts.
    """
    if logical.ndim != 2 or table.ndim != 2 or requests.shape != (logical.shape[0],):
        return None
    rows, topk = logical.shape
    table_rows, table_columns = table.shape
    if (
        logical.device.type != "npu"
        or not (0 < topk <= _STAGED_C8_MAX_TOPK and 0 < table_columns <= _STAGED_C8_MAX_TABLE_COLUMNS)
        or not (0 < staged_pages <= torch.iinfo(torch.int32).max // _STAGED_C8_BLOCK_ROWS)
        or table_rows == 0
        or any(
            t.dtype != torch.int32 or t.device != logical.device or not t.is_contiguous()
            for t in (logical, table, requests)
        )
    ):
        return None
    if rows == 0:
        return logical
    physical = torch.empty_like(logical)
    _map_staged_c8_indices_kernel[(rows,)](
        logical,
        table,
        requests,
        physical,
        table_rows,
        table_columns,
        staged_pages,
        TOPK=topk,
        TOPK_TILE=triton.next_power_of_2(topk),
        TABLE_TILE=triton.next_power_of_2(table_columns),
        BLOCK_ROWS=_STAGED_C8_BLOCK_ROWS,
        multibuffer=False,
    )
    return physical


@triton.jit(do_not_specialize=["request_count", "table_rows", "table_columns"])
def _map_resident_c8_indices_kernel(
    logical_ptr,
    request_ptr,
    state_ptr,
    table_ptr,
    num_valid_rows_ptr,
    output_ptr,
    request_count,
    table_rows,
    table_columns,
    LOGICAL_ROW_STRIDE: tl.constexpr,
    LOGICAL_COL_STRIDE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_COL_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_COL_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_TILE: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    STRIDE_ROWS: tl.constexpr,
    MAX_PAGE_ID: tl.constexpr,
    HAS_STATE: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, TOPK_TILE)
    live = row < tl.load(num_valid_rows_ptr)
    request = tl.load(request_ptr + row * REQUEST_STRIDE, mask=live, other=-1)
    if HAS_STATE:
        state = tl.load(state_ptr + request * STATE_STRIDE, mask=(request >= 0) & (request < request_count), other=-1)
    else:
        state = request
    physical = tl.full((TOPK_TILE,), -1, tl.int32)
    if (state >= 0) & (state < table_rows):
        logical = tl.load(
            logical_ptr + row * LOGICAL_ROW_STRIDE + columns * LOGICAL_COL_STRIDE, mask=columns < TOPK, other=-1
        )
        page = tl.maximum(logical, 0) // BLOCK_ROWS
        valid_page = (logical >= 0) & (page < table_columns)
        first = tl.min(tl.where(valid_page, page, table_columns), 0)
        last_page = tl.max(tl.where(valid_page, page, -1), 0)
        table = table_ptr + state * TABLE_ROW_STRIDE
        if last_page - first < TABLE_TILE:
            page_columns = first + tl.arange(0, TABLE_TILE)
            page_ids = tl.load(
                table + page_columns * TABLE_COL_STRIDE, mask=page_columns < table_columns, other=0
            )
            lookup = tl.minimum(tl.maximum(page - first, 0), TABLE_TILE - 1)
            resident = tl.gather(page_ids.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
        else:
            # A wide selection can touch any page in the 1M-context block table.
            resident = tl.load(table + page * TABLE_COL_STRIDE, mask=valid_page, other=0)
        valid = valid_page & (resident > 0) & (resident <= MAX_PAGE_ID)
        physical = tl.where(valid, resident * STRIDE_ROWS + logical % BLOCK_ROWS, -1)
        count = tl.sum(valid.to(tl.int32), 0)
        last = tl.max(tl.where(valid, columns, -1), 0)
        if count != last + 1:
            # Unique position keys preserve duplicate IDs and their order.
            # A cumsum-based scatter can trap the A3 vector core on replay.
            order = _sort(tl.where(valid, columns.to(tl.float32), float("inf")), descending=False)
            lookup = tl.minimum(order, TOPK_TILE - 1).to(tl.int32)
            gathered = tl.gather(physical.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
            physical = tl.where(order < float("inf"), gathered, -1)
    tl.store(output_ptr + row * OUTPUT_ROW_STRIDE + columns * OUTPUT_COL_STRIDE, physical, mask=columns < TOPK)


def map_resident_c8_indices(
    logical: torch.Tensor,
    request_ids: torch.Tensor,
    request_state_indices: torch.Tensor | None,
    resident_block_table: torch.Tensor,
    num_valid_rows: torch.Tensor,
    output: torch.Tensor,
    *,
    block_size: int,
    stride_rows: int,
    num_blocks: int,
) -> torch.Tensor:
    """Map live, fully resident C8 selections into an existing output buffer.

    The caller owns the live residency guard. State IDs index the resident
    table; pass None to use request IDs directly. Page zero and negative
    entries are invalid. Compact invalid selections without reordering hits.
    """
    if logical.ndim != 2 or output.shape != logical.shape or resident_block_table.ndim != 2:
        raise ValueError("HiSparse resident mapping expects 2-D indices and page tables")
    rows, topk = logical.shape
    table_rows, table_columns = resident_block_table.shape
    tensors = (logical, request_ids, resident_block_table, num_valid_rows, output)
    if request_state_indices is not None:
        tensors += (request_state_indices,)
    if (
        logical.device.type != "npu"
        or any(t.dtype != torch.int32 or t.device != logical.device for t in tensors)
        or request_ids.shape != (rows,)
        or num_valid_rows.numel() != 1
        or (request_state_indices is not None and request_state_indices.ndim != 1)
        or not 0 < topk <= _STAGED_C8_MAX_TOPK
        or not 0 < table_columns <= RESIDENT_C8_MAX_TABLE_COLUMNS
        or not 0 < block_size <= stride_rows <= torch.iinfo(torch.int32).max
        or num_blocks < 1
    ):
        raise ValueError("Unsupported HiSparse resident C8 mapping inputs")
    if rows == 0:
        return output
    state = request_ids if request_state_indices is None else request_state_indices
    _map_resident_c8_indices_kernel[(rows,)](
        logical,
        request_ids,
        state,
        resident_block_table,
        num_valid_rows,
        output,
        state.numel(),
        table_rows,
        table_columns,
        *logical.stride(),
        request_ids.stride(0),
        state.stride(0),
        *resident_block_table.stride(),
        *output.stride(),
        TOPK=topk,
        TOPK_TILE=triton.next_power_of_2(topk),
        TABLE_TILE=min(_RESIDENT_C8_TABLE_WINDOW, triton.next_power_of_2(table_columns)),
        BLOCK_ROWS=block_size,
        STRIDE_ROWS=stride_rows,
        MAX_PAGE_ID=min(num_blocks - 1, (torch.iinfo(torch.int32).max - block_size + 1) // stride_rows),
        HAS_STATE=request_state_indices is not None,
        multibuffer=False,
    )
    return output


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
