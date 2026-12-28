# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise index-key staging and QLI-to-SFA slot translation for GLM W16."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, WIDTH, TreeIndexPlan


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
    TABLE_TILE: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    # One program per QLI sequence. Ancestor IDs are already in depth
    # order, so a prefix sum packs the path without a host round trip.
    row = tl.program_id(0)
    request = tl.load(rows + 4 * row)
    node = tl.load(rows + 4 * row + 1)
    end = tl.load(rows + 4 * row + 2)
    width = tl.load(rows + 4 * row + 3)
    seq = tl.load(seq_lens + request).to(tl.int32)
    base = tl.maximum(0, seq - width)
    live = node >= 0
    lane = tl.arange(0, W)
    start = (request * (W - 1) + tl.maximum(node - 1, 0)) * (W - 1)
    ancestor = tl.load(visibility + start + tl.maximum(lane - 1, 0), (node > 0) & (lane > 0), other=0)
    keep = (live & (lane == 0)) | (ancestor != 0)
    order = tl.cumsum(keep.to(tl.int32), 0) - 1
    size = tl.sum(keep.to(tl.int32), 0)
    match = (lane[:, None] == order[None, :]) & keep[None, :]
    path = tl.min(tl.where(match, lane[None, :], W), 1)
    tl.store(paths + row * W + lane, path)
    tl.store(ends + row, end)
    tl.store(prefix + row, tl.where(live, base, -1))
    tl.store(lengths + row, tl.where(live, base + size, tl.where(width > 0, seq, 0)))

    page = tl.arange(0, TABLE_TILE)
    original = tl.load(table + request * TABLE_STRIDE + page, page < COLUMNS, other=0).to(tl.int32)
    delta = page - base // PAGE_SIZE
    own = live & (delta >= 0) & (delta < 2)
    mapped = tl.where(own, first_page + row * 2 + delta, original)
    tl.store(block_table + row * COLUMNS + page, mapped, page < COLUMNS)

    offset = tl.arange(0, KEY_TILE)
    rank = offset - base % PAGE_SIZE
    step = tl.gather(path, tl.minimum(tl.maximum(rank, 0), W - 1), 0)
    logical = base + tl.where(rank < 0, rank, step)
    physical = tl.gather(original, tl.minimum(logical // PAGE_SIZE, COLUMNS - 1), 0)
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
) -> TreeIndexPlan:
    """Produce all QLI inputs and copy addresses in a single dispatch per group."""
    n = rows.shape[0]
    columns = table.shape[1]
    if (
        not columns
        or not n
        or table.stride(1) != 1
        or seq_lens.stride(0) != 1
        or visibility.shape[1:] != (WIDTH - 1, WIDTH - 1)
        or not visibility.is_contiguous()
        or not rows.is_contiguous()
    ):
        raise ValueError("Expected row-contiguous W16 tree and page table")
    if plan is None:
        plan = TreeIndexPlan(
            rows.new_empty(n),
            rows.new_empty(n),
            rows.new_empty((n, columns)),
            rows.new_empty((n, PAGE + WIDTH)),
            rows.new_empty(n),
            rows.new_empty((n, WIDTH)),
        )
    elif plan.block_table.shape != (n, columns):
        raise ValueError("GLM tree plan shape changed inside a capture bucket")
    _index_plan_kernel[(n,)](
        rows,
        visibility.view(torch.int8),
        seq_lens,
        table,
        first_page,
        plan.ends,
        plan.lengths,
        plan.block_table,
        plan.sources,
        plan.prefix,
        plan.path,
        table.stride(0),
        columns,
        PAGE,
        WIDTH,
        triton.next_power_of_2(columns),
        triton.next_power_of_2(PAGE + WIDTH),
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
    WORDS: tl.constexpr,
):
    # A single program owns both private pages. Other rows cannot read them.
    row = tl.program_id(0)
    start = tl.load(prefix + row)
    if start < 0:
        return  # Ordinary sequences and graph padding do not use private pages.

    base = sources + row * (PAGE_SIZE + W)
    limit = first_page * PAGE_SIZE
    dst = (first_page + row * 2) * PAGE_SIZE
    tail = start % PAGE_SIZE

    # _index_plan_kernel maps the entire suffix of the history to one
    # physical page, or marks all its slots invalid. Copy it as a span.
    src = tl.load(base)
    if (tail > 0) & (src >= 0) & (src + tail <= limit):
        col = tl.arange(0, PAGE_SIZE * WORDS)
        data = tl.load(keys + src * WORDS + col, col < tail * WORDS, other=0)
        tl.store(keys + dst * WORDS + col, data, col < tail * WORDS)
        off = tl.arange(0, PAGE_SIZE)
        history_scales = tl.load(scales + src + off, off < tail, other=0)
        tl.store(scales + dst + off, history_scales, off < tail)

    # Only the root-to-node path is noncontiguous. Preserve its exact order
    # even across the page boundary. Scales fit in one masked vector.
    slot = tl.arange(0, W)
    path = tl.load(base + tail + slot)
    active = (path >= 0) & (path < limit)
    path_scales = tl.load(scales + path, active, other=0)
    count = tl.load(lengths + row) - start
    tl.store(scales + dst + tail + slot, path_scales, active)
    for j in tl.range(0, count):
        origin = tl.load(base + tail + j)
        if (origin >= 0) & (origin < limit):
            word = tl.arange(0, WORDS)
            value = tl.load(keys + origin * WORDS + word)
            tl.store(keys + (dst + tail + j) * WORDS + word, value)


def stage_index_keys_(cache: tuple[torch.Tensor, ...], plan: TreeIndexPlan, first_page: int) -> None:
    """Populate only the private suffix. Read no sibling and never overwrite the input pages."""
    keys, scales = cache
    rows, width = plan.sources.shape
    if (
        keys.shape[1:] != (PAGE, 1, 128)
        or keys.dtype != torch.float8_e4m3fn
        or scales.shape != (*keys.shape[:-1], 1)
        or not keys.is_contiguous()
        or not scales.is_contiguous()
        or keys.shape[0] < first_page + 2 * rows
        or width != PAGE + WIDTH
        or plan.lengths.shape != (rows,)
        or plan.prefix.shape != (rows,)
        or not plan.sources.is_contiguous()
        or not plan.lengths.is_contiguous()
        or not plan.prefix.is_contiguous()
    ):
        raise ValueError("GLM W16 needs dedicated 128-token FP8 index pages and one scale per key")
    _stage_keys_kernel[(rows,)](
        keys.view(torch.int32),
        scales,
        plan.sources,
        plan.prefix,
        plan.lengths,
        first_page,
        PAGE,
        WIDTH,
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
        node = tl.load(paths + seq * WIDTH + delta, remap, other=0)
        physical = tl.where(remap, start + node, logical)
        # CANN pads short Top-K results. Never expose an inactive index
        # through masking against the (larger) packed target sequence length.
        tl.store(offsets, tl.where(valid & (col < end), physical, -1))


def restore_topk_(indices: torch.Tensor, plan: TreeIndexPlan) -> torch.Tensor:
    """Return [T,1,2048] packed positions in place, preserving selection order."""
    if indices.shape[-1] != 2048 or indices.dtype != torch.int32 or not indices.is_contiguous():
        raise ValueError("GLM tree expects contiguous int32 Top-2048 indices")
    _restore_topk_kernel[(plan.ends.numel(),)](
        indices, plan.ends, plan.lengths, plan.prefix, plan.path, WIDTH, 2048, enable_auto_bind_sub_block=False
    )
    return indices


@triton.jit(do_not_specialize=["num_rows"])
def _short_tree_topk_kernel(
    out,
    ends,
    lengths,
    prefix,
    path,
    num_rows,
    ROWS: tl.constexpr,
    W: tl.constexpr,
    TOPK: tl.constexpr,
):
    # One program per target token, regardless of the prefill / verification
    # order. ends is nondecreasing and may include padding at the end.
    token = tl.program_id(0)
    lane = tl.arange(0, ROWS)
    boundary = tl.load(ends + lane, lane < num_rows, other=2147483647)
    owner = tl.sum((boundary <= token).to(tl.int32), 0)
    active = owner < num_rows
    owner = tl.minimum(owner, num_rows - 1)
    end = tl.load(ends + owner)
    valid = tl.load(lengths + owner) - (end - token - 1)
    base = tl.load(prefix + owner)
    col = tl.arange(0, TOPK)
    # For a normal prompt or chunk, each query sees the linear causal
    # prefix. Tree sequences instead have one query each, with their own
    # visible length. Translate only their path back to packed positions.
    offset = col - base
    on_path = (base >= 0) & (offset >= 0) & (offset < W) & (col < valid)
    node = tl.load(path + owner * W + offset, on_path, other=0)
    slot = tl.where(on_path, base + node, col)
    tl.store(out + token * TOPK + col, tl.where(active & (col < valid), slot, -1))


def short_tree_topk_(out: torch.Tensor, plan: TreeIndexPlan) -> torch.Tensor:
    """Populate exact slots once when *all* packed sequence lengths are strictly below K."""
    rows = plan.ends.numel()
    if (
        not 0 < rows <= 128
        or out.ndim != 3
        or out.shape[1:] != (1, 2048)
        or not out.shape[0]
        or out.dtype != torch.int32
        or not out.is_contiguous()
        or any(x.shape != (rows,) for x in (plan.ends, plan.lengths, plan.prefix))
        or plan.path.shape != (rows, WIDTH)
        or any(
            x.dtype != torch.int32 or not x.is_contiguous() or x.device != out.device
            for x in (plan.ends, plan.lengths, plan.prefix, plan.path)
        )
    ):
        raise ValueError("Invalid GLM W16 short index view")
    _short_tree_topk_kernel[(out.shape[0],)](
        out, plan.ends, plan.lengths, plan.prefix, plan.path, rows, 128, WIDTH, 2048, enable_auto_bind_sub_block=False
    )
    return out
