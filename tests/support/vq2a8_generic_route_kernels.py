# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only gather/inverse/restore route kernels for native identity-route checks.

The shared integer metadata primitive stays in production; row permutation and
restoration exist only for test comparisons and never participate in serving.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.activation.vq2a8_gs32_routes import (
    INT64_GATHER_BITS,  # noqa: F401 - exposed for NPU compilation checks
    INT64_SUM_BITS,  # noqa: F401 - exposed for NPU compilation checks
    PREFILL_ROW_BLOCK,
    _prefill_metadata_kernel,
    _sum_int64_counts,
)

RESTORE_COLUMN_BLOCK = 4096


@triton.jit(do_not_specialize=["ROWS", "EXPERTS"])
def _prefill_metadata_rows_kernel(
    counts_ptr,
    source_starts_ptr,
    physical_starts_ptr,
    tile_ends_ptr,
    gather_ptr,
    inverse_ptr,
    ROWS,
    EXPERTS,
    EXPERT_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    task = tl.program_id(0).to(tl.int64)
    physical = tl.arange(0, EXPERT_BLOCK)
    tile_ends = tl.load(tile_ends_ptr + physical, mask=physical < EXPERTS, other=0).to(tl.int64)
    slot = tl.min(tl.where((physical < EXPERTS) & (task < tile_ends), physical, EXPERTS), axis=0)
    if slot < EXPERTS:
        previous_tiles = tl.load(tile_ends_ptr + slot - 1, mask=slot > 0, other=0).to(tl.int64)
        tile_start = (task - previous_tiles) * ROW_BLOCK
        count = tl.load(counts_ptr + slot).to(tl.int64)
        source_start = tl.load(source_starts_ptr + slot).to(tl.int64)
        physical_start = tl.load(physical_starts_ptr + slot).to(tl.int64)
        local_rows = tile_start + tl.arange(0, ROW_BLOCK).to(tl.int64)
        physical_rows = physical_start + local_rows
        source_rows = source_start + local_rows
        active = (local_rows < count) & (physical_rows < ROWS) & (source_rows < ROWS)
        # Scalar expert offsets plus a fixed-size affine tile, never a vector
        # whose register footprint or compilation cost grows with row capacity.
        tl.store(gather_ptr + physical_rows, source_rows, mask=active)
        tl.store(inverse_ptr + source_rows, physical_rows, mask=active)


@triton.jit(do_not_specialize=["ROWS", "EXPERTS"])
def _restore_metadata_kernel(
    counts_ptr,
    route_flags_ptr,
    metadata_ptr,
    ROWS,
    EXPERTS,
    EXPERT_BLOCK: tl.constexpr,
):
    physical = tl.arange(0, EXPERT_BLOCK)
    counts = tl.load(counts_ptr + physical, mask=physical < EXPERTS, other=0).to(tl.int64)
    valid_counts = tl.min(((counts >= 0) & (counts <= ROWS)).to(tl.int32), axis=0) == 1
    live_rows, total_valid = _sum_int64_counts(tl.minimum(tl.maximum(counts, 0), ROWS))
    route_valid = (tl.load(route_flags_ptr) == 1) & valid_counts & total_valid & (live_rows <= ROWS)
    tl.store(metadata_ptr, tl.where(route_valid, live_rows, 0))
    tl.store(metadata_ptr + 1, route_valid.to(tl.int64))


@triton.jit(do_not_specialize=["ROWS"])
def _restore_kernel(
    output_ptr,
    inverse_ptr,
    metadata_ptr,
    result_ptr,
    block_flags_ptr,
    ROWS,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    COLUMN_BLOCKS: tl.constexpr,
):
    live_rows = tl.load(metadata_ptr).to(tl.int64)
    route_valid = tl.load(metadata_ptr + 1) == 1
    row = tl.program_id(0).to(tl.int64)
    column_block = tl.program_id(1)
    source = tl.load(inverse_ptr + row).to(tl.int64)
    selected = (source >= 0) & (source < live_rows) & (source < ROWS)
    mapping_valid = (source == -1) | selected
    valid = route_valid & mapping_valid
    # Empty/excluded logical rows do no width-sized loads or reductions.
    if route_valid & selected:
        columns = column_block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = columns < WIDTH
        values = tl.load(output_ptr + source * WIDTH + columns, mask=active, other=0).to(tl.float32)
        finite = (values == values) & (tl.abs(values) != float("inf"))
        tl.store(result_ptr + row * WIDTH + columns, tl.where(finite, values, 0), mask=active)
        valid = tl.min(tl.where(active, finite, True).to(tl.int32), axis=0) == 1
    tl.store(block_flags_ptr + row * COLUMN_BLOCKS + column_block, valid.to(tl.int32))


def prepare_metadata(
    hidden, group_list, group_type, expert_ids, logical_slots, *, allow_padding=False, subset=False, retained=None
):
    rows = hidden.shape[0]
    experts = expert_ids.numel()
    counts = torch.empty_like(expert_ids)
    source_starts = torch.empty_like(expert_ids)
    physical_starts = torch.empty_like(expert_ids)
    tile_ends = torch.empty_like(expert_ids)
    if retained is not None:
        retained.extend((source_starts, physical_starts, tile_ends))
    restore_metadata = torch.empty((2,), device=hidden.device, dtype=torch.int64)
    gather = torch.full((rows,), -1, device=hidden.device, dtype=torch.int64)
    inverse = torch.full_like(gather, -1)
    flags = torch.empty((1,), device=hidden.device, dtype=torch.int32)
    _prefill_metadata_kernel[(1,)](
        group_list,
        expert_ids,
        logical_slots,
        counts,
        source_starts,
        physical_starts,
        tile_ends,
        restore_metadata,
        flags,
        ROWS=rows,
        EXPERTS=experts,
        LOGICAL=group_list.numel(),
        GROUP_TYPE=group_type,
        LOGICAL_BLOCK=triton.next_power_of_2(group_list.numel()),
        EXPERT_BLOCK=triton.next_power_of_2(experts),
        ROW_BLOCK=PREFILL_ROW_BLOCK,
        ALLOW_PADDING=allow_padding,
        SUBSET=subset,
        # A5 AutoVectorize V2 hits consolidateToTail for this metadata kernel;
        # preserve the validated local workaround for both prefill and decode.
        enable_auto_vectorize_v2=False,
    )
    if rows:
        # Sum of expert tile counts is <= ceil(rows/block)+experts-1.
        # This removes the experts*ceil(rows/block) mostly-empty launch grid.
        _prefill_metadata_rows_kernel[(triton.cdiv(rows, PREFILL_ROW_BLOCK) + experts - 1,)](
            counts,
            source_starts,
            physical_starts,
            tile_ends,
            gather,
            inverse,
            ROWS=rows,
            EXPERTS=experts,
            EXPERT_BLOCK=triton.next_power_of_2(experts),
            ROW_BLOCK=PREFILL_ROW_BLOCK,
        )
    return counts, gather, inverse, flags, restore_metadata


def restore(output, inverse, counts, flags, result, *, metadata=None):
    rows, width = output.shape
    block = min(RESTORE_COLUMN_BLOCK, triton.next_power_of_2(width))
    column_blocks = triton.cdiv(width, block)
    block_flags = torch.empty((rows * column_blocks,), device=output.device, dtype=torch.int32)
    if metadata is None:
        metadata = torch.empty((2,), device=output.device, dtype=torch.int64)
        _restore_metadata_kernel[(1,)](
            counts,
            flags,
            metadata,
            ROWS=rows,
            EXPERTS=counts.numel(),
            EXPERT_BLOCK=triton.next_power_of_2(counts.numel()),
        )
    if rows:
        _restore_kernel[(rows, column_blocks)](
            output,
            inverse,
            metadata,
            result,
            block_flags,
            ROWS=rows,
            WIDTH=width,
            BLOCK=block,
            COLUMN_BLOCKS=column_blocks,
        )
    else:
        # No row programs run, but invalid standalone metadata must still fail.
        return metadata[1:2].to(torch.int32)
    return block_flags
