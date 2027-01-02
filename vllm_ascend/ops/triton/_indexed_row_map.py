# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map independent dense row tiles between a cache and a packed tensor."""

from vllm.triton_utils import tl, triton


@triton.jit
def _indexed_row_map_kernel(
    state,
    packed,
    indices,
    state_stride: tl.int64,
    index_stride,
    packed_stride: tl.int64,
    has_initial_state,
    flag_stride,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TO_CACHE: tl.constexpr,
):
    """Copy one tile with grid axes (payload tile, selected row).

    Cache indices are valid for active rows. Scatter destinations must be
    disjoint. Gather writes dense packed rows and zero-fills inactive rows.
    """
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_row = offsets < ROW_SIZE

    if TO_CACHE:
        state_row = tl.load(indices + row * index_stride).to(tl.int64)
        source = packed + row * packed_stride
        destination = state + state_row * state_stride
        read_mask = in_row
    else:
        active = tl.load(has_initial_state + row * flag_stride).to(tl.int1)
        # Inactive rows may carry sentinel indices and must not read state.
        state_row = tl.load(indices + row * index_stride, mask=active, other=0).to(tl.int64)
        source = state + state_row * state_stride
        destination = packed + row * ROW_SIZE
        read_mask = in_row & active

    LOAD_OTHER: tl.constexpr = None if TO_CACHE else 0
    values = tl.load(source + offsets, mask=read_mask, other=LOAD_OTHER)
    tl.store(destination + offsets, values, mask=in_row)
