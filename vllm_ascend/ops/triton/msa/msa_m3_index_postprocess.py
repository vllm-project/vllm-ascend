# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TopK helpers around the AscendC MsaIndexScore operator."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sharded_indexer import _sort_candidate_pairs

# FP32 represents every integer through 2**24 exactly. Reserve that endpoint
# as the invalid sort key: valid logical block IDs must be in [0, 2**24).
# Unlike +inf this finite key is supported by the Ascend FP32 sort extension.
FP32_INDEX_SENTINEL = 1 << 24

_SPARSE_BLOCK_SIZE = 128
_SCORE_ALIGNMENT = 16
_PREPARE_TILE = 256
_SORTED_POSTPROCESS_ROWS = 4
_SORTED_POSTPROCESS_TILE = 32
_SORTED_POSTPROCESS_TOPK = 16


@triton.jit
def _write_local_index_pages(
    table,
    pages,
    logical,
    seq_len,
    row,
    width,
    row_stride,
    col_stride,
    rank,
    SHARDS: tl.constexpr,
    STRIPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    history = tl.maximum(seq_len - 1, 0) // PAGE_SIZE
    count = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(width, TILE)):
        cols = tile * TILE + tl.arange(0, TILE)
        physical = tl.load(table + row * row_stride + cols * col_stride, cols < width, other=-1)
        global_page = (cols // STRIPE * SHARDS + rank) * STRIPE + cols % STRIPE
        owned = (cols < width) & (global_page < history) & (physical >= 0)
        included = owned.to(tl.int32)
        prefix = count + tl.cumsum(included, 0)
        # Owned columns grow from the front in logical order. Identical padding
        # grows from the back, so every in-bounds column writes a unique slot.
        dst = tl.where(owned, prefix - 1, width - 1 - (cols - prefix))
        tl.store(pages + row * width + dst, tl.where(owned, physical, 0), cols < width)
        tl.store(logical + row * width + dst, tl.where(owned, global_page, -1), cols < width)
        count += tl.sum(included, 0)
    return count * PAGE_SIZE


@triton.jit(do_not_specialize=["width", "rank"])
def _build_local_index_pages(
    table,
    seq_lens,
    pages,
    logical,
    lengths,
    width,
    row_stride,
    col_stride,
    seq_stride,
    rank,
    SHARDS: tl.constexpr,
    STRIPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(seq_lens + row * seq_stride)
    length = _write_local_index_pages(
        table, pages, logical, seq_len, row, width, row_stride, col_stride, rank, SHARDS, STRIPE, PAGE_SIZE, TILE
    )
    tl.store(lengths + row, length)


def build_local_index_pages(table, seq_lens, pages, logical, lengths, shards, rank, stripe):
    """Compact complete owned history pages into preallocated contiguous graph buffers."""
    rows, width = table.shape
    if not rows:
        return
    if not width:
        lengths.zero_()
        return
    # Bound the scan's on-chip storage for arbitrarily long contexts.
    tile = min(triton.next_power_of_2(width), 256)
    _build_local_index_pages[(rows,)](
        table,
        seq_lens,
        pages,
        logical,
        lengths,
        width,
        *table.stride(),
        seq_lens.stride(0),
        rank,
        shards,
        stripe,
        _SPARSE_BLOCK_SIZE,
        tile,
    )


@triton.jit
def _write_index_slots(
    source, output, count, rank, tile_id, SHARDS: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr
):
    offset = tile_id * TILE + tl.arange(0, TILE)
    slot = tl.load(source + offset, offset < count, other=-1)
    page = slot // BLOCK
    owned = (slot >= 0) & (page % SHARDS == rank)
    local = page // SHARDS * BLOCK + slot % BLOCK
    tl.store(output + offset, tl.where(owned, local, -1), offset < count)


@triton.jit
def _remap_index_slots(source, output, count, rank, SHARDS: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
    _write_index_slots(source, output, count, rank, tl.program_id(0), SHARDS, BLOCK, TILE)


def remap_index_slots(source, output, shards, rank):
    """Convert a shared-table slot to the single local Index K page per block."""
    if source.numel():
        tile = 256
        _remap_index_slots[(triton.cdiv(source.numel(), tile),)](
            source, output, source.numel(), rank, shards, _SPARSE_BLOCK_SIZE, tile
        )


@triton.jit(do_not_specialize=["rows", "width", "rank", "slot_count"])
def _build_index_decode_metadata(
    table,
    seq_lens,
    pages,
    logical,
    lengths,
    context_lens,
    slots,
    local_slots,
    rows,
    width,
    row_stride,
    col_stride,
    seq_stride,
    slot_count,
    query_len,
    rank,
    SHARDS: tl.constexpr,
    STRIPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < rows:
        seq_len = tl.load(seq_lens + program * seq_stride)
        length = _write_local_index_pages(
            table,
            pages,
            logical,
            seq_len,
            program,
            width,
            row_stride,
            col_stride,
            rank,
            SHARDS,
            STRIPE,
            PAGE_SIZE,
            TABLE_TILE,
        )
        tl.store(lengths + program, length)
        tl.store(context_lens + program, seq_len - query_len)
    else:
        _write_index_slots(slots, local_slots, slot_count, rank, program - rows, SHARDS, PAGE_SIZE, SLOT_TILE)


def build_index_decode_metadata(
    table, seq_lens, pages, logical, lengths, context_lens, slots, local_slots, query_len, shards, rank, stripe
):
    """Prepare sharded Index K metadata for a uniform Decode batch."""
    rows, width = table.shape
    slot_tile = 256
    _build_index_decode_metadata[(rows + triton.cdiv(slots.numel(), slot_tile),)](
        table,
        seq_lens,
        pages,
        logical,
        lengths,
        context_lens,
        slots,
        local_slots,
        rows,
        width,
        *table.stride(),
        seq_lens.stride(0),
        slots.numel(),
        query_len,
        rank,
        shards,
        stripe,
        _SPARSE_BLOCK_SIZE,
        min(triton.next_power_of_2(width), 256) if width else 1,
        slot_tile,
    )


def _rank_index_candidates(scores, ids, valid, topk):
    # FP32 ID keys are exact below the shared sentinel. The two stable device
    # sorts retain the complete FP32 score, breaking equal scores by ID.
    keys = torch.where(valid, ids, FP32_INDEX_SENTINEL).float()
    values = scores.masked_fill(~valid, -float("inf"))
    keys, by_id = torch.sort(keys, dim=-1, stable=True)
    values, by_score = torch.sort(values.gather(-1, by_id), dim=-1, descending=True, stable=True)
    keys = keys.gather(-1, by_score[..., :topk])
    ids = torch.where(keys < FP32_INDEX_SENTINEL, keys, -1).int()
    values = values[..., :topk]
    if ids.shape[-1] < topk:
        pad = (0, topk - ids.shape[-1])
        ids = torch.nn.functional.pad(ids, pad, value=-1)
        values = torch.nn.functional.pad(values, pad, value=-float("inf"))
    return ids, values.contiguous()


def _visible_index_blocks(context_lens, query_len):
    tokens = context_lens.shape[0] * query_len
    offset = torch.arange(tokens, dtype=context_lens.dtype, device=context_lens.device) % query_len
    positions = context_lens.repeat_interleave(query_len) + offset
    return ((positions + _SPARSE_BLOCK_SIZE) // _SPARSE_BLOCK_SIZE).clamp_min(0)


@triton.jit
def _ordered_history_column(
    ids, contexts, skips, query, cols, width, query_len, INIT: tl.constexpr, LOCAL: tl.constexpr, BLOCK: tl.constexpr
):
    request = query // query_len
    shift = tl.load(skips + request) if INIT > 0 else 0
    source = cols + shift
    logical = tl.load(ids + request * width + source, source < width, other=-1)
    visible = tl.maximum((tl.load(contexts + request) + query % query_len + BLOCK) // BLOCK, 0)
    return source, logical, (source < width) & (logical >= INIT) & (logical < visible - LOCAL)


@triton.jit
def _prepare_ordered_history(
    scores,
    ids,
    contexts,
    skips,
    out,
    tokens,
    score_width,
    width,
    query_len,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    query, head = tl.program_id(0), tl.program_id(1)
    cols = tl.program_id(2) * TILE + tl.arange(0, TILE)
    source, _, valid = _ordered_history_column(ids, contexts, skips, query, cols, width, query_len, INIT, LOCAL, BLOCK)
    row = head * tokens + query
    values = tl.load(scores + row * score_width + source, valid, other=-float("inf"))
    tl.store(out + row * width + cols, values, cols < width)


@triton.jit
def _pack_ordered_history(
    scores,
    ids,
    contexts,
    skips,
    order,
    out,
    tokens,
    score_width,
    width,
    query_len,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    query, head = tl.program_id(0), tl.program_id(1)
    row = head * tokens + query
    cols = tl.load(order + row * width + tl.arange(0, K)).to(tl.int32)
    source, logical, valid = _ordered_history_column(
        ids, contexts, skips, query, cols, width, query_len, INIT, LOCAL, BLOCK
    )
    values = tl.load(scores + row * score_width + source, valid, other=-float("inf"))
    pairs = tl.join(values.to(tl.int32, bitcast=True), tl.where(valid, logical, -1).to(tl.int32))
    tl.store(out + row * (2 * K) + tl.arange(0, 2 * K), tl.reshape(pairs, (2 * K,)))


@triton.jit
def _pack_native_index_candidates(
    columns,
    scores,
    ids,
    contexts,
    out,
    tokens,
    width,
    query_len,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    query = row % tokens
    lane = tl.arange(0, TILE)
    column = tl.load(columns + row * K + lane, lane < K, other=-1)
    logical = tl.load(ids + query // query_len * width + column, (column >= 0) & (column < width), other=-1)
    visible = tl.maximum((tl.load(contexts + query // query_len) + query % query_len + BLOCK) // BLOCK, 0)
    valid = (logical >= INIT) & (logical < visible - LOCAL)
    value = tl.load(scores + row * K + lane, valid & (lane < K), other=-float("inf"))
    pairs = tl.join(value.to(tl.int32, bitcast=True), tl.where(valid, logical, -1).to(tl.int32))
    offsets = tl.arange(0, 2 * TILE)
    tl.store(out + row * (2 * K) + offsets, tl.reshape(pairs, (2 * TILE,)), offsets < 2 * K)


def pack_native_index_candidates(columns, scores, logical_ids, context_lens, query_len, init_blocks, local_blocks):
    """Translate native compact columns and FP32 scores into the TP candidate payload."""
    heads, tokens, topk = columns.shape
    if columns.dtype != torch.int32 or scores.dtype != torch.float32 or columns.shape != scores.shape:
        raise ValueError("Expected matching int32 columns and FP32 native TopK scores")
    if logical_ids.shape[1] >= FP32_INDEX_SENTINEL:
        raise ValueError("Logical block IDs exceed the FP32 merge key range")
    packed = columns.new_empty((heads, tokens, topk, 2))
    if heads and tokens:
        _pack_native_index_candidates[(heads * tokens,)](
            columns.contiguous(),
            scores.contiguous(),
            logical_ids,
            context_lens,
            packed,
            tokens,
            logical_ids.shape[1],
            query_len,
            init_blocks,
            local_blocks,
            _SPARSE_BLOCK_SIZE,
            topk,
            triton.next_power_of_2(topk),
        )
    return packed


def local_index_candidates(
    scores, logical_ids, context_lens, query_len, topk, init_blocks, local_blocks, *, logical_ids_sorted=False
):
    """Pack a fixed number of FP32 score bits and logical IDs per head and query."""
    width = logical_ids.shape[1]
    if width > scores.shape[-1] or width >= FP32_INDEX_SENTINEL or scores.dtype != torch.float32:
        raise ValueError("Expected FP32 index scores covering each compact page column")
    if (
        logical_ids_sorted
        and scores.device.type == "npu"
        and topk == _SORTED_POSTPROCESS_TOPK
        and width >= topk
        and scores.numel()
        and scores.is_contiguous()
        and logical_ids.is_contiguous()
        and context_lens.is_contiguous()
    ):
        # The metadata builder puts ascending owned IDs before padding. Skip
        # forced prefix pages so valid -inf scores also precede masked entries.
        skips = context_lens
        if init_blocks:
            prefix = logical_ids[:, :init_blocks]
            skips = ((prefix >= 0) & (prefix < init_blocks)).sum(1, dtype=torch.int32)
        heads, tokens, score_width = scores.shape
        prepared = scores.new_empty((heads, tokens, width))
        _prepare_ordered_history[(tokens, heads, triton.cdiv(width, 128))](
            scores,
            logical_ids,
            context_lens,
            skips,
            prepared,
            tokens,
            score_width,
            width,
            query_len,
            init_blocks,
            local_blocks,
            _SPARSE_BLOCK_SIZE,
            128,
        )
        order = torch.sort(prepared, dim=-1, descending=True, stable=True).indices
        packed = scores.new_empty((heads, tokens, topk, 2), dtype=torch.int32)
        _pack_ordered_history[(tokens, heads)](
            scores,
            logical_ids,
            context_lens,
            skips,
            order,
            packed,
            tokens,
            score_width,
            width,
            query_len,
            init_blocks,
            local_blocks,
            _SPARSE_BLOCK_SIZE,
            topk,
        )
        return packed
    ids = logical_ids.repeat_interleave(query_len, dim=0).unsqueeze(0).expand(scores.shape[0], -1, -1)
    visible = _visible_index_blocks(context_lens, query_len)
    valid = (ids >= init_blocks) & (ids < (visible - local_blocks).view(1, -1, 1))
    selected, values = _rank_index_candidates(scores[..., :width], ids, valid, topk)
    return torch.stack((values.view(torch.int32), selected), dim=-1)


@triton.jit
def _merge_four_index_heads(
    packed,
    contexts,
    out,
    counts,
    tokens,
    rank,
    query_len,
    WORLD: tl.constexpr,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    query, local_head = tl.program_id(0), tl.program_id(1)
    head = rank * (4 // WORLD) + local_head
    slots = tl.arange(0, WORLD * 16)
    offset = (((slots // 16 * 4 + head) * tokens + query) * 16 + slots % 16) * 2
    logical = tl.load(packed + offset + 1)
    values = tl.load(packed + offset).to(tl.float32, bitcast=True)
    valid = logical >= 0
    values = tl.where(valid, values, -float("inf"))
    ids = tl.where(valid, logical.to(tl.float32), SENTINEL)
    _, ids = _sort_candidate_pairs(values, ids, 5 if WORLD == 2 else 6)
    visible = tl.maximum((tl.load(contexts + query // query_len) + query % query_len + BLOCK) // BLOCK, 0)
    start = tl.maximum(visible - LOCAL, 0)
    prefix = tl.minimum(start, INIT)
    budget = 16 - prefix - (visible - start)
    forced = tl.where(slots < budget + prefix, slots - budget, start + slots - budget - prefix)
    keys = tl.where(slots < budget, ids, forced.to(tl.float32))
    keys = tl.where(slots < 16, keys, SENTINEL)
    keys = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False).reshape((WORLD * 16,))
    valid = (slots < 16) & (keys < SENTINEL)
    row = local_head * tokens + query
    tl.store(out + row * 16 + slots, tl.where(valid, keys.to(tl.int32), -1), slots < 16)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), 0))


def merge_index_candidates(packed, context_lens, query_len, world, rank, init_blocks, local_blocks):
    """Merge only the local main KV heads and return sorted GBSA block IDs."""
    gathered_heads, tokens, topk, _ = packed.shape
    heads = gathered_heads // world
    local_heads = max(1, heads // world)
    if (
        heads == 4
        and world in (2, 4)
        and topk == 16
        and tokens
        and packed.device.type == "npu"
        and packed.is_contiguous()
        and context_lens.is_contiguous()
    ):
        indices = packed.new_empty((local_heads, tokens, topk))
        counts = packed.new_empty((local_heads, tokens))
        _merge_four_index_heads[(tokens, local_heads)](
            packed,
            context_lens,
            indices,
            counts,
            tokens,
            rank,
            query_len,
            world,
            init_blocks,
            local_blocks,
            _SPARSE_BLOCK_SIZE,
            float(FP32_INDEX_SENTINEL),
        )
        return indices, counts
    first_head = rank * heads // world
    per_rank = packed.view(world, heads, tokens, topk, 2)[:, first_head : first_head + local_heads]
    pairs = per_rank.permute(1, 2, 0, 3, 4).reshape(local_heads, tokens, world * topk, 2)
    ids = pairs[..., 1]
    scores = pairs[..., 0].contiguous().view(torch.float32)
    selected, _ = _rank_index_candidates(scores, ids, ids >= 0, topk)
    visible = _visible_index_blocks(context_lens, query_len).view(1, -1, 1)
    local_start = (visible - local_blocks).clamp_min(0)
    prefix = local_start.clamp_max(init_blocks)
    budget = topk - prefix - (visible - local_start)
    slots = torch.arange(topk, dtype=ids.dtype, device=ids.device).view(1, 1, -1)
    forced = torch.where(slots < budget + prefix, slots - budget, local_start + slots - budget - prefix)
    selected = torch.where(slots < budget, selected, forced)
    keys = torch.where(selected >= 0, selected, FP32_INDEX_SENTINEL).float()
    ordered = torch.sort(keys, dim=-1).values.int()
    valid = ordered < FP32_INDEX_SENTINEL
    return torch.where(valid, ordered, -1), valid.sum(-1, dtype=torch.int32)


@triton.jit
def _ascendc_decode_score_prepare_kernel(
    score_ptr,
    prepared_ptr,
    context_ptr,
    stride_sh,
    stride_sq,
    stride_sk,
    stride_ph,
    stride_pq,
    stride_pk,
    stride_context,
    logical_blocks,
    prepared_width,
    decode_query_len,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    query = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.program_id(2) * TILE + tl.arange(0, TILE)
    request = query // decode_query_len
    offset = query % decode_query_len
    context = tl.load(context_ptr + request * stride_context).to(tl.int32)
    visible_blocks = tl.maximum((context + offset + BLOCK_SIZE) // BLOCK_SIZE, 0)
    valid = (cols < logical_blocks) & (cols < visible_blocks)

    # Never load unwritten padding, including full-graph zero-length rows.
    scores = tl.load(
        score_ptr + head * stride_sh + query * stride_sq + cols * stride_sk,
        mask=valid,
        other=float("-inf"),
    )
    if INIT_BLOCKS > 0:
        scores = tl.where(valid & (cols < INIT_BLOCKS), 1.0e30, scores)
    if LOCAL_BLOCKS > 0:
        local_start = tl.maximum(visible_blocks - LOCAL_BLOCKS, 0)
        # Preserve the existing precedence: local blocks override init blocks.
        scores = tl.where(valid & (cols >= local_start), 1.0e29, scores)
    tl.store(
        prepared_ptr + head * stride_ph + query * stride_pq + cols * stride_pk,
        scores,
        mask=cols < prepared_width,
    )


@triton.jit
def _ascendc_decode_topk_postprocess_kernel(
    raw_ptr,
    indices_ptr,
    counts_ptr,
    context_ptr,
    stride_rh,
    stride_rq,
    stride_rk,
    stride_ih,
    stride_iq,
    stride_ik,
    stride_ch,
    stride_cq,
    stride_context,
    logical_blocks,
    decode_query_len,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    SORT_INDICES: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    query = tl.program_id(0)
    head = tl.program_id(1)
    slots = tl.arange(0, TILE)
    context = tl.load(context_ptr + (query // decode_query_len) * stride_context).to(tl.int32)
    visible_blocks = tl.maximum((context + query % decode_query_len + BLOCK_SIZE) // BLOCK_SIZE, 0)
    visible_blocks = tl.minimum(visible_blocks, logical_blocks)
    raw = tl.load(
        raw_ptr + head * stride_rh + query * stride_rq + slots * stride_rk,
        mask=slots < TOPK,
        other=-1,
    )
    valid = (slots < TOPK) & (raw >= 0) & (raw < visible_blocks)
    count = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(counts_ptr + head * stride_ch + query * stride_cq, count)
    if SORT_INDICES:
        keys = tl.where(valid, raw.to(tl.int32).to(tl.float32), SENTINEL)
        # A single selected ID is already ordered, even with a padded tile.
        if TOPK > 1:
            keys = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False).reshape((TILE,))
        selected = tl.where(keys == SENTINEL, -1, keys).to(tl.int32)
    else:
        selected = tl.where(valid, raw, -1).to(tl.int32)
    tl.store(
        indices_ptr + head * stride_ih + query * stride_iq + slots * stride_ik,
        selected,
        mask=slots < TOPK,
    )


@triton.jit
def _ascendc_decode_topk_sorted_batched_kernel(
    raw_ptr,
    indices_ptr,
    counts_ptr,
    context_ptr,
    tokens,
    logical_blocks,
    decode_query_len,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    cols = tl.arange(0, TILE)
    context = tl.load(context_ptr + rows // decode_query_len, rows < tokens, other=0).to(tl.int32)
    visible_blocks = tl.maximum((context + rows % decode_query_len + BLOCK_SIZE) // BLOCK_SIZE, 0)
    visible_blocks = tl.minimum(visible_blocks, logical_blocks)
    offsets = (head * tokens + rows[:, None]) * TOPK + cols[None, :]
    mask = (rows[:, None] < tokens) & (cols[None, :] < TOPK)
    raw = tl.load(raw_ptr + offsets, mask, other=-1).to(tl.int32)
    valid = (cols[None, :] < TOPK) & (raw >= 0) & (raw < visible_blocks[:, None])
    counts = tl.sum(valid.to(tl.int32), axis=1)
    tl.store(counts_ptr + head * tokens + rows, counts, rows < tokens)
    keys = tl.where(valid, raw.to(tl.float32), SENTINEL)
    ordered = tl.extra.cann.extension.sort(keys, dim=1, descending=False)
    selected = tl.where(ordered == SENTINEL, -1, ordered).to(tl.int32)
    tl.store(indices_ptr + offsets, selected, mask)


def index_decode_topk_fused(
    score: torch.Tensor,
    context_lens: torch.Tensor,
    decode_query_len: int,
    topk: int,
    logical_block_count: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    *,
    sort_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int32 block IDs and valid counts for AscendC decode.

    ``score`` is a workspace: contiguous, sufficiently wide storage is prepared
    in place. Clone it first if the original scores are needed by the caller.
    ``sort_indices`` orders the selected IDs, without changing the TopK set.
    """
    if score.ndim != 3 or score.dtype != torch.float32:
        raise ValueError("Expected a [heads, query_tokens, score_width] float32 tensor")
    if context_lens.ndim != 1 or context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one int32/int64 context length per request")
    if score.device != context_lens.device:
        raise ValueError("Scores and context lengths must be on the same device")
    if decode_query_len <= 0 or score.shape[1] != context_lens.numel() * decode_query_len:
        raise ValueError("Decode tokens must equal request count times decode_query_len")
    if not 0 <= logical_block_count <= score.shape[-1] or topk <= 0:
        raise ValueError("Invalid logical block count or TopK")
    if init_blocks < 0 or local_blocks < 0:
        raise ValueError("Forced block counts must be non-negative")

    if sort_indices and logical_block_count > FP32_INDEX_SENTINEL:
        raise ValueError("FP32 block sorting requires exactly representable block IDs")

    heads, tokens, width = score.shape
    if heads == 0 or tokens == 0:
        return (
            torch.empty((heads, tokens, topk), dtype=torch.int32, device=score.device),
            torch.empty((heads, tokens), dtype=torch.int32, device=score.device),
        )

    prepared_width = max(
        width,
        (topk + _SCORE_ALIGNMENT - 1) // _SCORE_ALIGNMENT * _SCORE_ALIGNMENT,
    )
    prepared = (
        score
        if score.is_contiguous() and prepared_width == width
        else torch.empty(
            (heads, tokens, prepared_width),
            dtype=score.dtype,
            device=score.device,
        )
    )
    _ascendc_decode_score_prepare_kernel[(tokens, heads, triton.cdiv(prepared_width, _PREPARE_TILE))](
        score,
        prepared,
        context_lens,
        *score.stride(),
        *prepared.stride(),
        context_lens.stride(0),
        logical_block_count,
        prepared_width,
        decode_query_len,
        INIT_BLOCKS=init_blocks,
        LOCAL_BLOCKS=local_blocks,
        BLOCK_SIZE=_SPARSE_BLOCK_SIZE,
        TILE=_PREPARE_TILE,
    )

    # TopK sees one contiguous, fully masked width; no score slice/copy is needed.
    _, raw_indices = torch.topk(prepared, k=topk, dim=-1)
    indices = torch.empty(
        (heads, tokens, topk),
        dtype=torch.int32,
        device=score.device,
    )
    counts = torch.empty(
        (heads, tokens),
        dtype=torch.int32,
        device=score.device,
    )
    if sort_indices:
        raw_indices = raw_indices.contiguous()
        context_lens = context_lens.contiguous()
    if sort_indices and topk == _SORTED_POSTPROCESS_TOPK:
        _ascendc_decode_topk_sorted_batched_kernel[(triton.cdiv(tokens, _SORTED_POSTPROCESS_ROWS), heads)](
            raw_indices,
            indices,
            counts,
            context_lens,
            tokens,
            logical_block_count,
            decode_query_len,
            TOPK=topk,
            BLOCK_SIZE=_SPARSE_BLOCK_SIZE,
            ROWS=_SORTED_POSTPROCESS_ROWS,
            TILE=_SORTED_POSTPROCESS_TILE,
            SENTINEL=float(FP32_INDEX_SENTINEL),
        )
        return indices, counts
    _ascendc_decode_topk_postprocess_kernel[(tokens, heads)](
        raw_indices,
        indices,
        counts,
        context_lens,
        *raw_indices.stride(),
        *indices.stride(),
        *counts.stride(),
        context_lens.stride(0),
        logical_block_count,
        decode_query_len,
        TOPK=topk,
        BLOCK_SIZE=_SPARSE_BLOCK_SIZE,
        TILE=max(32, triton.next_power_of_2(topk)) if sort_indices else triton.next_power_of_2(topk),
        SORT_INDICES=sort_indices,
        SENTINEL=float(FP32_INDEX_SENTINEL),
    )
    return indices, counts
