# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash select indexpool."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import (
    _SELECTION_BUDGET,
    _SELECTION_RATIO,
    BUDGET,
    INDEX_DIM,
    RATIO,
)
from vllm_ascend.ops.triton.hy_v4_flash.build_indexpool_candidates import mask_group_ids, sparse_candidates
from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import pack_c8_queries


def prepare_paged_indexpool_selection(
    visible,
    max_groups,
    *,
    quantized,
    num_heads=16,
    head_dim=INDEX_DIM,
    ratio=RATIO,
    budget=BUDGET,
    fuse_postprocess=False,
    use_pki=False,
):
    from cann_ops_transformer import ops

    batch, queries = visible.shape
    if use_pki:
        from flashinfer import hy_v4

        lengths, residual = paged_indexer_lengths(visible, token_counts=True)
        metadata = hy_v4.pool_key_indexer_metadata(
            num_heads,
            (budget + 1) * ratio,
            ratio,
            residual,
            seqused_k=lengths,
            max_seqlen_q=queries,
            max_seqlen_k=max_groups,
            layout_k="PA_BBND",
            backend="ascendc",
        )
        return lengths, residual, metadata

    # CANN aligns Q to the right edge of the captured query window. A trailing
    # padded query still occupies a slot in that window.
    if fuse_postprocess:
        lengths, residual = paged_indexer_lengths(visible)
    else:
        offsets = torch.arange(queries - 1, -1, -1, device=visible.device)
        right_edge = (visible + offsets).masked_fill(visible < 0, 0).amax(dim=1)
        lengths = (right_edge // ratio).to(torch.int32).clamp_min(budget + 1)
        residual = (right_edge % ratio).to(torch.int32) if ratio != 1 else None
    metadata_op = ops.quant_lightning_indexer_metadata if quantized else ops.lightning_indexer_metadata
    metadata = metadata_op(
        num_heads,
        1,
        head_dim,
        budget,
        *((1,) if quantized else ()),
        seqused_k=lengths,
        cmp_residual_k=residual,
        batch_size=batch,
        max_seqlen_q=queries,
        max_seqlen_k=max_groups,
        layout_q="BSND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return lengths, residual, metadata


def select_pages(
    query,
    weights,
    pages,
    table,
    visible,
    max_groups,
    *,
    scales=None,
    selection_state=None,
    ratio=RATIO,
    budget=BUDGET,
    fuse_postprocess=False,
    use_pki=False,
    pki_out=None,
):
    """Score rank-local physical pages using the consumer's logical block table.

    CANN QLI V2 ranks BF16-rounded scores on the quantized path. Near-cutoff
    ties can therefore select different groups from the FP32-score LI path.
    """
    from cann_ops_transformer import ops

    batch, queries = visible.shape
    num_heads, head_dim = query.shape[-2:]
    fuse_postprocess = fuse_postprocess and scales is None and (ratio, budget) == (RATIO, BUDGET)
    if selection_state is None:
        selection_state = prepare_paged_indexpool_selection(
            visible,
            max_groups,
            quantized=scales is not None,
            num_heads=num_heads,
            head_dim=head_dim,
            ratio=ratio,
            budget=budget,
            fuse_postprocess=fuse_postprocess,
            use_pki=use_pki,
        )
    lengths, residual, metadata = selection_state
    args = dict(
        seqused_k=lengths,
        cmp_residual_k=residual,
        block_table=table.contiguous(),
        metadata=metadata,
        max_seqlen_q=queries,
        layout_q="BSND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
        return_value=0,
    )
    weights = weights.reshape(batch, queries, num_heads)
    if scales is not None:
        encoded, query_scales = pack_c8_queries(query)
        encoded = encoded.reshape(batch, queries, num_heads, head_dim)
        query_scales = query_scales.reshape(batch, queries, num_heads)
        if use_pki:
            from flashinfer import hy_v4

            # FlashInfer returns indices and an empty FP32 values tensor.
            out = None if pki_out is None else (pki_out, weights.new_empty(0, dtype=torch.float32))
            indices, _ = hy_v4.pool_key_indexer(
                encoded,
                pages,
                weights,
                query_scales,
                scales,
                (budget + 1) * ratio,
                ratio,
                metadata,
                block_table=args["block_table"],
                out=out,
                backend="ascendc",
            )
            # PKI metadata encodes lengths, not the individual padded query rows.
            # Mask in place so a bound DFly snapshot sees the same IDs as paged QSFA.
            return indices.masked_fill_(visible[..., None] < 0, -1)
        groups, _ = ops.quant_lightning_indexer(
            encoded,
            pages,
            weights,
            query_scales,
            scales,
            budget,
            1,
            **args,
        )
        return _expand_paged_c8_candidates(groups.reshape(-1, budget), visible, max_groups, ratio, budget)
    else:
        groups, _ = ops.lightning_indexer(
            query.to(torch.bfloat16).reshape(batch, queries, num_heads, head_dim), pages, weights, budget, **args
        )
    groups = groups.view(batch, queries, budget)
    if fuse_postprocess:
        return paged_indexer_candidates(groups, visible, max_groups)
    cutoff = visible // ratio
    ordered = groups.masked_fill((groups < 0) | (groups >= cutoff[..., None]), max_groups).sort(dim=-1).values
    offsets = torch.arange(ratio, device=query.device)
    history = ordered[..., None] * ratio + offsets
    history.masked_fill_(ordered[..., None] == max_groups, -1)
    tail = cutoff[..., None] * ratio + offsets
    tail.masked_fill_(tail > visible[..., None], -1)
    sparse = torch.cat((history.flatten(-2), tail), dim=-1)
    # Keep the latest PR's dense short-context and padding contract.
    dense = torch.arange((budget + 1) * ratio, device=query.device).expand(batch, queries, -1)
    dense = dense.masked_fill(dense > visible[..., None], -1)
    return torch.where((cutoff > budget)[..., None], sparse, dense)


@triton.jit(do_not_specialize=["rows"])
def _expand_paged_c8_positions(
    groups,
    visible,
    output,
    rows,
    TILE: tl.constexpr,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
):
    width = (BUDGET + 1) * RATIO
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index // width
    column = index % width
    group_slot = column // RATIO
    lane = column % RATIO
    live = row < rows
    position = tl.load(visible + row, live, -1).to(tl.int64)
    cutoff = position // RATIO
    group = tl.load(groups + row * BUDGET + group_slot, live & (group_slot < BUDGET), -1).to(tl.int64)
    history = tl.where((group >= 0) & (group < cutoff), group * RATIO + lane, -1)
    tail = cutoff * RATIO + lane
    sparse = tl.where(group_slot < BUDGET, history, tl.where(tail <= position, tail, -1))
    tl.store(output + index, tl.where(cutoff > BUDGET, sparse, tl.where(column <= position, column, -1)), live)


def _expand_paged_c8_candidates(groups, visible, max_groups, ratio, budget):
    # Float32 represents these group IDs exactly and keeps Sort on AI Core.
    ordered = mask_group_ids(groups, max_groups, torch.float32).sort(dim=-1).values
    output = visible.new_empty((*visible.shape, (budget + 1) * ratio), dtype=torch.int64)
    tile = 1024
    _expand_paged_c8_positions[(triton.cdiv(output.numel(), tile),)](
        ordered,
        visible.contiguous(),
        output,
        visible.numel(),
        tile,
        budget,
        ratio,
        num_warps=1,
    )
    return output


@triton.jit(do_not_specialize=["key_rows", "key_tiles", "query_rows"])
def _fuse_partial_index_scores(
    per_head,
    weights,
    positions,
    output,
    key_rows,
    key_tiles,
    query_rows,
    TILE: tl.constexpr,
):
    program = tl.program_id(0)
    query = program // key_tiles
    key = (program % key_tiles) * TILE + tl.arange(0, TILE)
    head = tl.arange(0, 16)
    live = key < key_rows
    head_scores = tl.load(
        per_head + (head[:, None] * query_rows + query) * key_rows + key[None, :],
        live[None, :],
        other=0,
    )
    head_weight = tl.load(weights + query * 16 + head)
    scores = tl.sum(tl.maximum(head_scores, 0.0) * head_weight[:, None], axis=0)
    visible_group = tl.load(positions + query).to(tl.int32) >> 2
    scores = tl.where(key < visible_group, scores, -float("inf"))
    tl.store(output + query * key_rows + key, scores, live)


@triton.jit(do_not_specialize=["count", "sentinel"])
def _mask_partial_topk_indices(values, selected, masked, count, sentinel, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = index < count
    score = tl.load(values + index, live, other=0)
    group = tl.load(selected + index, live, other=0)
    tl.store(masked + index, tl.where(score == -float("inf"), sentinel, group), live)


@triton.jit(do_not_specialize=["rows"])
def _expand_partial_index_candidates(ordered, positions, output, rows, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index >> 11
    group = (index & 2047) >> 2
    lane = index & 3
    live = row < rows
    history = group < 511
    position = tl.load(positions + row, live, other=0).to(tl.int64)
    cutoff = position >> 2
    group_id = tl.load(ordered + row * 511 + group, live & history, other=0)
    history_id = tl.where(group_id < cutoff, (group_id << 2) + lane, -1)
    tail = (cutoff << 2) + lane
    candidate = tl.where(history, history_id, tl.where(tail <= position, tail, -1))
    tl.store(output + index, candidate, live)


def _select_partial_candidates(scores, positions, num_keys):
    values, selected = scores.topk(511, dim=-1)
    masked = torch.empty_like(selected)
    rows, budget = selected.shape
    tile = 512
    count = rows * budget
    _mask_partial_topk_indices[(triton.cdiv(count, tile),)](
        values,
        selected,
        masked,
        count,
        num_keys,
        tile,
    )
    ordered = masked.sort(dim=-1).values
    output = torch.empty((rows, 2048), dtype=selected.dtype, device=selected.device)
    _expand_partial_index_candidates[(triton.cdiv(rows * 2048, tile),)](
        ordered,
        positions,
        output,
        rows,
        tile,
    )
    return output


def select_partial_prefill_pool(query, weights, keys, positions, ratio, budget):
    """Select candidates for a partial Prefill chunk with the native TopK and Sort."""
    if (
        HAS_TRITON
        and query.device.type == "npu"
        and is_950()
        and ratio == 4
        and budget == 511
        and query.dtype == weights.dtype == keys.dtype == torch.float32
        and query.ndim == 3
        and query.shape[1:] == (16, INDEX_DIM)
        and 2 <= query.shape[0] < 16
        and query.is_contiguous()
        and weights.shape == query.shape[:2]
        and weights.is_contiguous()
        and keys.ndim == 2
        and keys.shape[1] == INDEX_DIM
        and keys.shape[0] >= 8192
        and keys.is_contiguous()
        and positions.shape == (query.shape[0],)
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and query.device == weights.device == keys.device == positions.device
    ):
        rows, num_keys = query.shape[0], keys.shape[0]
        per_head = torch.matmul(query.transpose(0, 1), keys.T)
        if per_head.is_contiguous():
            scores = torch.empty((rows, num_keys), device=query.device, dtype=torch.float32)
            tile = 512
            tiles = triton.cdiv(num_keys, tile)
            _fuse_partial_index_scores[(rows * tiles,)](
                per_head,
                weights,
                positions,
                scores,
                num_keys,
                tiles,
                rows,
                tile,
                enable_fp_fusion=False,
            )
            return _select_partial_candidates(scores, positions, num_keys)
    return sparse_candidates(query, weights, keys, positions, ratio, budget)


@triton.jit
def _paged_indexer_lengths(
    visible,
    lengths,
    residual,
    BATCH: tl.constexpr,
    QUERIES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    TOKEN_COUNTS: tl.constexpr,
    MIN_USED: tl.constexpr,
    BLOCK: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    column = tl.arange(0, QUERY_BLOCK)
    position = tl.load(
        visible + row[:, None] * ROW_STRIDE + column[None, :] * COLUMN_STRIDE,
        (row[:, None] < BATCH) & (column[None, :] < QUERIES),
        other=-1,
    ).to(tl.int64)
    # CANN aligns all captured query slots, including trailing padding.
    right = tl.where((column[None, :] < QUERIES) & (position >= 0), position + QUERIES - 1 - column[None, :], 0)
    position = tl.max(right, axis=1)
    if TOKEN_COUNTS:
        # PKI takes token counts, not the last position. Graph padding needs a legal right edge.
        position = tl.maximum(position + 1, QUERIES)
    # Preserve conversion to int32 before the used-length clamp.
    used = (position >> LOG2_RATIO).to(tl.int32)
    tl.store(lengths + row, tl.maximum(used, MIN_USED), row < BATCH)
    tl.store(residual + row, (position & (RATIO - 1)).to(tl.int32), row < BATCH)


@triton.jit
def _mask_paged_indexer_groups(
    groups,
    visible,
    output,
    ROWS: tl.constexpr,
    QUERIES: tl.constexpr,
    VISIBLE_ROW_STRIDE: tl.constexpr,
    VISIBLE_COLUMN_STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    group = tl.load(groups + row * BUDGET + lane, lane < BUDGET, other=0)
    position = tl.load(visible + row // QUERIES * VISIBLE_ROW_STRIDE + row % QUERIES * VISIBLE_COLUMN_STRIDE)
    # Arithmetic shift preserves floor division for negative padding positions.
    cutoff = position >> LOG2_RATIO
    value = tl.where((group < 0) | (group >= cutoff), SENTINEL, group)
    tl.store(output + row * BUDGET + lane, value, lane < BUDGET)


@triton.jit
def _expand_paged_indexer_groups(
    ordered,
    visible,
    output,
    QUERIES: tl.constexpr,
    VISIBLE_ROW_STRIDE: tl.constexpr,
    VISIBLE_COLUMN_STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    SENTINEL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(visible + row // QUERIES * VISIBLE_ROW_STRIDE + row % QUERIES * VISIBLE_COLUMN_STRIDE)
    cutoff = position >> LOG2_RATIO
    group_lane = lane // RATIO
    group = tl.load(ordered + row * BUDGET + group_lane, group_lane < BUDGET, other=SENTINEL)
    history = (group * RATIO).to(tl.int64) + lane % RATIO
    history = tl.where(group == SENTINEL, -1, history)
    tail = (cutoff * RATIO).to(tl.int64) + lane % RATIO
    tail = tl.where(tail > position, -1, tail)
    sparse = tl.where(group_lane < BUDGET, history, tail)
    dense = tl.where(lane > position, -1, lane.to(tl.int64))
    value = tl.where(cutoff > BUDGET, sparse, dense)
    tl.store(output + row * WIDTH + lane, value, lane < WIDTH)


def paged_indexer_lengths(visible, *, token_counts=False):
    batch, queries = visible.shape
    lengths = torch.empty((batch,), dtype=torch.int32, device=visible.device)
    residual = torch.empty_like(lengths)
    # Bound each program's work; the grid covers the entire request batch.
    block = min(triton.next_power_of_2(batch), 128)
    _paged_indexer_lengths[(triton.cdiv(batch, block),)](
        visible,
        lengths,
        residual,
        batch,
        queries,
        *visible.stride(),
        RATIO,
        RATIO.bit_length() - 1,
        token_counts,
        0 if token_counts else BUDGET + 1,
        block,
        triton.next_power_of_2(queries),
        num_warps=1,
    )
    return lengths, residual


def paged_indexer_candidates(groups, visible, max_groups):
    batch, queries = visible.shape
    masked = torch.empty_like(groups)
    _mask_paged_indexer_groups[(batch * queries,)](
        groups,
        visible,
        masked,
        batch * queries,
        queries,
        *visible.stride(),
        BUDGET,
        RATIO.bit_length() - 1,
        max_groups,
        triton.next_power_of_2(BUDGET),
        num_warps=1,
    )
    ordered = masked.sort(dim=-1).values
    width = (BUDGET + 1) * RATIO
    output = torch.empty((batch, queries, width), dtype=torch.int64, device=visible.device)
    _expand_paged_indexer_groups[(batch * queries,)](
        ordered,
        visible,
        output,
        queries,
        *visible.stride(),
        BUDGET,
        RATIO,
        RATIO.bit_length() - 1,
        max_groups,
        width,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return output


@triton.jit
def _prepare_indexpool_geometry(
    visible,
    used,
    residual,
    cutoff,
    offsets,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    RATIO: tl.constexpr,
    MIN_USED: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    index = tl.program_id(0) * BLOCK + lane
    position = tl.load(visible + index * STRIDE, index < ROWS, other=0)
    # Arithmetic shift is floor division for signed integers, including -1
    # padding. Keep the original int32 cast BEFORE the used-length clamp.
    quotient = position >> LOG2_RATIO
    tl.store(cutoff + index, quotient, index < ROWS)
    if tl.program_id(0) == 0:
        last_position = tl.load(visible + (ROWS - 1) * STRIDE)
        last_cutoff = (last_position >> LOG2_RATIO).to(tl.int32)
        tl.store(used, tl.maximum(last_cutoff, MIN_USED))
        tl.store(residual, (last_position & (RATIO - 1)).to(tl.int32))
        tl.store(offsets + lane, lane.to(tl.int64), lane < RATIO)


def _indexpool_selection_geometry(visible):
    if (
        visible.device.type == "npu"
        and is_950()
        and visible.ndim == 1
        and 0 < visible.numel() <= _SELECTION_BLOCK
        and visible.dtype in (torch.int32, torch.int64)
    ):
        cutoff = torch.empty_like(visible)
        used = torch.empty(1, dtype=torch.int32, device=visible.device)
        residual = torch.empty_like(used)
        offsets = torch.empty(_SELECTION_RATIO, dtype=torch.int64, device=visible.device)
        _prepare_indexpool_geometry[(1,)](
            visible,
            used,
            residual,
            cutoff,
            offsets,
            visible.numel(),
            visible.stride(0),
            _SELECTION_BLOCK,
            _SELECTION_LOG2_RATIO,
            _SELECTION_RATIO,
            _SELECTION_BUDGET + 1,
            num_warps=1,
        )
        return used, residual, cutoff, offsets
    cutoff = visible // _SELECTION_RATIO
    used = cutoff[-1:].to(torch.int32).clamp_min(_SELECTION_BUDGET + 1)
    residual = (visible[-1:] % _SELECTION_RATIO).to(torch.int32)
    offsets = torch.arange(_SELECTION_RATIO, device=visible.device)
    return used, residual, cutoff, offsets


_SELECTION_LOG2_RATIO = 2

_SELECTION_BLOCK = 128
