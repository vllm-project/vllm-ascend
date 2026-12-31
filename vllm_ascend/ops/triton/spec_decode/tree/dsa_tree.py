# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.tree_attention.dsa_layout import (
    MAX_PAGE_COUNT,
    MAX_WIDTH,
    PAGE,
    TreeIndexPlan,
)

PAGE_TABLE_TILE = 128


@triton.jit(do_not_specialize=["first_page"])
def _index_plan_kernel(
    rows,
    visibility,
    seq_lens,
    table,
    first_page,
    ends,
    lengths,
    block_table,
    sources,
    prefix,
    paths,
    TABLE_STRIDE: tl.constexpr,
    COLUMNS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    W: tl.constexpr,
    NODE_BITS: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    # Tile long tables independently of the number of visible ancestors.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    request = tl.load(rows + 4 * row)
    node = tl.load(rows + 4 * row + 1)
    end = tl.load(rows + 4 * row + 2)
    width = tl.load(rows + 4 * row + 3)
    seq = tl.load(seq_lens + request).to(tl.int32)
    base = tl.maximum(0, seq - width)
    live = node >= 0
    source_table = table + request * TABLE_STRIDE
    page = tile * TABLE_TILE + tl.arange(0, TABLE_TILE)
    original = tl.load(source_table + page, page < COLUMNS, other=0).to(tl.int32)
    delta = page - base // PAGE_SIZE
    own = live & (delta >= 0) & (delta < 2)
    mapped = tl.where(own, first_page + row * 2 + delta, original)
    tl.store(block_table + row * COLUMNS + page, mapped, page < COLUMNS)

    if (COLUMNS <= TABLE_TILE) | (tile == 0):
        # Parents precede children, so the inclusive mask packs in depth order.
        # Prefill and padding have node -1 and therefore read no mask lanes.
        lane = tl.arange(0, 1 << NODE_BITS)
        start = (request * W + tl.maximum(node, 0)) * W
        visible = tl.load(visibility + start + lane, (lane <= node) & (lane < W), other=0)
        keep = (visible != 0).to(tl.int32)
        counts = tl.cumsum(keep, 0)
        size = tl.sum(keep, 0)
        # Find the first node whose prefix count exceeds each rank. A square
        # comparison matrix would need a 256 x 256 tile for a 129-node tree.
        path = tl.zeros((1 << NODE_BITS,), tl.int32)
        for bit in tl.static_range(NODE_BITS):
            stride = 1 << (NODE_BITS - 1 - bit)
            path += tl.where(tl.gather(counts, path + stride - 1, 0) <= lane, stride, 0)
        path = tl.where(lane < size, path, W)
        tl.store(paths + row * W + lane, path, lane < W)
        tl.store(ends + row, end)
        tl.store(prefix + row, tl.where(live, base, -1))
        tl.store(lengths + row, tl.where(live, base + size, tl.where(width > 0, seq, 0)))

        offset = tl.arange(0, KEY_TILE)
        rank = offset - base % PAGE_SIZE
        step = tl.gather(path, tl.minimum(tl.maximum(rank, 0), W - 1), 0)
        logical = base + tl.where(rank < 0, rank, step)
        source_page = tl.minimum(logical // PAGE_SIZE, COLUMNS - 1)
        if COLUMNS <= TABLE_TILE:
            physical = tl.gather(original, source_page, 0)
        else:
            # The path can start in any tile, including a partial final tile.
            physical = tl.load(source_table + source_page, live & (rank < size), other=0).to(tl.int32)
        valid = live & (rank < size) & (physical > 0) & (physical < first_page)
        src = tl.where(valid, physical * PAGE_SIZE + logical % PAGE_SIZE, -1)
        tl.store(sources + row * (PAGE_SIZE + W) + offset, src, offset < PAGE_SIZE + W)


def fill_index_plan(
    rows: torch.Tensor,
    visibility: torch.Tensor,
    seq_lens: torch.Tensor,
    table: torch.Tensor,
    first_page: int,
    plan: TreeIndexPlan | None = None,
    *,
    scratch_rows: int | None = None,
) -> TreeIndexPlan:
    if rows.ndim != 2 or table.ndim != 2 or seq_lens.ndim != 1 or visibility.ndim != 3:
        raise ValueError("Invalid GLM tree plan input dimensions")
    n, columns, width = rows.shape[0], table.shape[1], visibility.shape[1]
    if (
        not columns
        or not n
        or rows.shape[1] != 4
        or rows.dtype != torch.int32
        or table.stride(1) != 1
        or seq_lens.stride(0) != 1
        or not 2 <= width <= MAX_WIDTH
        or visibility.shape[2] != width
        or visibility.dtype != torch.bool
        or not visibility.is_contiguous()
        or not rows.is_contiguous()
    ):
        raise ValueError("Expected contiguous GLM tree rows, square visibility masks and unit-stride page columns")
    if scratch_rows is None:
        scratch_rows = n
    if not 0 < scratch_rows <= n or not 0 < first_page <= MAX_PAGE_COUNT - 2 * scratch_rows:
        raise ValueError("GLM private index page addresses must fit in int32 slots")
    # Check the shared plan once per group, before any layer consumes it.
    shapes = ((n,), (n,), (n, columns), (n, PAGE + width), (n,), (n, width))
    if plan is None:
        plan = TreeIndexPlan(*(rows.new_empty(shape) for shape in shapes))
    elif any(
        t.shape != shape or t.dtype != torch.int32 or not t.is_contiguous()
        for t, shape in zip(plan, shapes, strict=True)
    ):
        raise ValueError("GLM tree plan shape changed inside a capture bucket")
    table_tile = min(PAGE_TABLE_TILE, triton.next_power_of_2(columns))
    _index_plan_kernel[(n, triton.cdiv(columns, table_tile))](
        rows,
        visibility.view(torch.int8),
        seq_lens,
        table,
        first_page,
        *plan,
        table.stride(0),
        columns,
        PAGE,
        width,
        (width - 1).bit_length(),
        table_tile,
        triton.next_power_of_2(PAGE + width),
        enable_auto_bind_sub_block=False,
    )
    return plan


@triton.jit(do_not_specialize=["first_page"])
def _stage_keys_kernel(
    keys,
    scales,
    sources,
    prefix,
    lengths,
    first_page,
    PAGE_SIZE: tl.constexpr,
    W: tl.constexpr,
    NODE_TILE: tl.constexpr,
    WORDS: tl.constexpr,
):
    # A single program owns both private pages. Other rows cannot read them.
    row = tl.program_id(0)
    start = tl.load(prefix + row)
    if start < 0:
        return  # Ordinary sequences and graph padding do not use private pages.

    base = sources + row * (PAGE_SIZE + W)
    limit = first_page.to(tl.int64) * PAGE_SIZE
    dst = (first_page + row * 2).to(tl.int64) * PAGE_SIZE
    tail = start % PAGE_SIZE

    # _index_plan_kernel maps the entire suffix of the history to one
    # physical page, or marks all its slots invalid. Copy it as a span.
    # Slot IDs fit in int32. The word offset into the FP8 tensor may not.
    src = tl.load(base).to(tl.int64)
    if (tail > 0) & (src >= 0) & (src + tail <= limit):
        col = tl.arange(0, PAGE_SIZE * WORDS)
        data = tl.load(keys + src * WORDS + col, col < tail * WORDS, other=0)
        tl.store(keys + dst * WORDS + col, data, col < tail * WORDS)
        off = tl.arange(0, PAGE_SIZE)
        history_scales = tl.load(scales + src + off, off < tail, other=0)
        tl.store(scales + dst + off, history_scales, off < tail)

    # Only the root-to-node path is noncontiguous. Preserve its exact order
    # even across the page boundary. Scales fit in one masked vector.
    slot = tl.arange(0, NODE_TILE)
    path = tl.load(base + tail + slot, slot < W, other=-1)
    active = (path >= 0) & (path < limit)
    # Ascend may issue an indirect load before applying the lane mask.
    path_scales = tl.load(scales + tl.where(active, path, 0), active, other=0)
    count = tl.load(lengths + row) - start
    tl.store(scales + dst + tail + slot, path_scales, active)
    for j in tl.range(0, count):
        origin = tl.load(base + tail + j).to(tl.int64)
        if (origin >= 0) & (origin < limit):
            word = tl.arange(0, WORDS)
            value = tl.load(keys + origin * WORDS + word)
            tl.store(keys + (dst + tail + j) * WORDS + word, value)


def stage_index_keys_(
    cache: tuple[torch.Tensor, ...], plan: TreeIndexPlan, first_page: int, scratch_rows: int | None = None
) -> None:
    keys, scales = cache
    rows, width = plan.path.shape
    if scratch_rows is None:
        scratch_rows = rows
    if not 0 < scratch_rows <= rows or keys.shape[0] < first_page + 2 * scratch_rows:
        raise ValueError("Insufficient private GLM indexer pages for this step")
    _stage_keys_kernel[(scratch_rows,)](
        keys.view(torch.int32),
        scales,
        plan.sources,
        plan.prefix,
        plan.lengths,
        first_page,
        PAGE,
        width,
        triton.next_power_of_2(width),
        32,
        enable_auto_bind_sub_block=False,
    )


@triton.jit
def _restore_topk_kernel(
    indices,
    ends,
    lengths,
    prefix,
    paths,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
):
    seq = tl.program_id(0)
    start = tl.load(prefix + seq)
    if start >= 0:
        row = tl.load(ends + seq) - 1
        end = tl.load(lengths + seq)
        col = tl.arange(0, TOPK)
        offsets = indices + row * TOPK + col
        logical = tl.load(offsets)
        valid = (logical >= 0) & (logical < end)
        delta = logical - start
        remap = valid & (delta >= 0) & (delta < WIDTH)
        # History offsets are negative relative to the branch. Keep all addresses in this row.
        node = tl.load(paths + seq * WIDTH + tl.where(remap, delta, 0), remap, other=0)
        physical = tl.where(remap, start + node, logical)
        # CANN pads short Top-K results. Never expose an inactive index
        # through masking against the (larger) packed target sequence length.
        tl.store(offsets, tl.where(valid & (col < end), physical, -1))


def restore_topk_(indices: torch.Tensor, plan: TreeIndexPlan) -> torch.Tensor:
    if indices.shape[-1] != 2048 or indices.dtype != torch.int32 or not indices.is_contiguous():
        raise ValueError("GLM tree expects contiguous int32 Top-2048 indices")
    width = plan.path.shape[1]
    _restore_topk_kernel[(plan.ends.numel(),)](
        indices, plan.ends, plan.lengths, plan.prefix, plan.path, width, 2048, enable_auto_bind_sub_block=False
    )
    return indices
