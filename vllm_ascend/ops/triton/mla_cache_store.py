# SPDX-License-Identifier: Apache-2.0
"""Scatter one MLA component using its physical page stride."""

from vllm.triton_utils import tl, triton


@triton.jit
def _scatter_component(
    rows,
    slots,
    cache,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
    row_stride: tl.constexpr,
    width: tl.constexpr,
    capacity: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token).to(tl.int64)
    if (slot >= 0) & (slot < capacity):
        cols = tl.arange(0, width)
        row = tl.load(rows + token * width + cols)
        offset = (slot // block_size) * block_stride + (slot % block_size) * row_stride
        tl.store(cache + offset + cols, row)


def scatter_component(rows, slots, cache):
    blocks, block_size, heads, width = cache.shape
    assert heads == 1 and cache.stride(-1) == 1 and rows.is_contiguous()
    # Every launched program reads one slot and one `width`-wide source row, so a
    # short slot vector or a narrower source row reads past its input before the
    # destination capacity guard inside the kernel can help.
    assert slots.numel() == rows.shape[0], "scatter_component needs one slot per source row"
    assert rows.numel() == rows.shape[0] * width, "scatter_component source rows must match the cache width"
    _scatter_component[(rows.shape[0],)](
        rows, slots.contiguous(), cache, block_size, cache.stride(0), cache.stride(1), width, blocks * block_size
    )
