# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Split KV clearing launches that exceed the Ascend grid limit."""

from functools import partial
from math import prod

from vllm.triton_utils import tl, triton

_MAX_PROGRAMS = 65535


@triton.jit
def _zero_kv_blocks_with_chunk_offset(
    seg_addrs_ptr,
    seg_block_strides_ptr,
    seg_page_sizes_ptr,
    block_ids_ptr,
    BLOCK_SIZE: tl.constexpr,
    chunk_offset_base,
):
    block_index = tl.program_id(0)
    segment_index = tl.program_id(1)
    chunk_index = tl.program_id(2) + chunk_offset_base
    block_stride_el = tl.load(seg_block_strides_ptr + segment_index)
    page_size_el = tl.load(seg_page_sizes_ptr + segment_index)
    chunk_offset = chunk_index.to(tl.int64) * BLOCK_SIZE
    if chunk_offset >= page_size_el:
        return
    block_id = tl.load(block_ids_ptr + block_index)
    seg_addr = tl.load(seg_addrs_ptr + segment_index)
    ptr = tl.cast(seg_addr, tl.pointer_type(tl.int32))
    block_offset = block_id.to(tl.int64) * block_stride_el.to(tl.int64)
    cols = chunk_offset + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    tl.store(
        ptr + block_offset + cols,
        tl.zeros([BLOCK_SIZE], dtype=tl.int32),
        mask=cols < page_size_el,
    )


def _tiles(size: int, limit: int):
    for start in range(0, size, limit):
        yield slice(start, min(start + limit, size))


def _launch_in_chunks(grid, seg_addrs_ptr, seg_block_strides_ptr, seg_page_sizes_ptr, block_ids_ptr, **kwargs):
    n_blocks, n_segments, n_chunks = grid
    # Allocate the remaining grid budget using the actual size of each tail tile.
    for blocks in _tiles(n_blocks, _MAX_PROGRAMS):
        block_count = blocks.stop - blocks.start
        for segments in _tiles(n_segments, _MAX_PROGRAMS // block_count):
            segment_count = segments.stop - segments.start
            chunk_limit = _MAX_PROGRAMS // (block_count * segment_count)
            for chunks in _tiles(n_chunks, chunk_limit):
                tile = (block_count, segment_count, chunks.stop - chunks.start)
                _zero_kv_blocks_with_chunk_offset[tile](
                    seg_addrs_ptr[segments],
                    seg_block_strides_ptr[segments],
                    seg_page_sizes_ptr[segments],
                    block_ids_ptr[blocks],
                    chunk_offset_base=chunks.start,
                    **kwargs,
                )


class ZeroKVBlocksLauncher:
    """Preserve the upstream kernel[grid](...) interface for regular grids."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        if prod(grid) <= _MAX_PROGRAMS:
            return self.kernel[grid]
        return partial(_launch_in_chunks, grid)
