# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused adapters for CANN pooled indexing: inputs, cache writes and indices."""

from types import SimpleNamespace

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device import indexer_c4

FP8_E4M3_MAX = tl.constexpr(448.0)


@triton.jit()
def _keypool_layer_norm(key, norm_weight_ptr, norm_bias_ptr, eps, cols, HEAD_DIM: tl.constexpr):
    valid_cols = cols < HEAD_DIM
    gamma = tl.load(norm_weight_ptr + cols, valid_cols, other=0).to(tl.float32)
    beta = tl.load(norm_bias_ptr + cols, valid_cols, other=0).to(tl.float32)
    centered = tl.where(valid_cols[None, :], key - tl.sum(key, 1)[:, None] / HEAD_DIM, 0.0)
    variance = tl.sum(centered * centered, 1)[:, None] / HEAD_DIM
    return centered * tl.rsqrt(variance + eps) * gamma[None, :] + beta[None, :]


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "tail_width",
        "num_tail_slots",
        "tail_capacity",
        "tail_page_rows",
        "num_cache_slots",
        "cache_page_rows",
        "query_stride",
        "start_stride",
        "slot_stride",
        "history_stride",
        "write_stride",
        "retained_stride",
        "cache_stride",
        "scale_stride",
    ]
)
def _fused_keypool_and_cache_write_kernel(
    token_kv_ptr,
    tail_ptr,
    cache_ptr,
    scales_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    ape_ptr,
    query_start_ptr,
    start_pos_ptr,
    pooled_slots_ptr,
    history_indices_ptr,
    write_indices_ptr,
    retained_indices_ptr,
    eps,
    num_tokens,
    tail_width,
    num_tail_slots,
    tail_capacity,
    tail_page_rows,
    num_cache_slots,
    cache_page_rows,
    query_stride,
    start_stride,
    slot_stride,
    history_stride,
    write_stride,
    retained_stride,
    cache_stride,
    scale_stride,
    HEAD_DIM: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    POOL_RATIO: tl.constexpr,
    BLOCK_POOL_ROWS: tl.constexpr,
    SPECULATIVE: tl.constexpr,
    FP8: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.program_id(1)
    cols = tl.arange(0, BLOCK_CHANNELS)
    valid_cols = cols < HEAD_DIM

    if row < tail_width:
        dest = tl.load(write_indices_ptr + req * write_stride + row).to(tl.int64)
        valid = (dest >= 0) & (dest < num_tail_slots) & (dest % tail_page_rows < tail_capacity)
        if SPECULATIVE:
            source = tl.load(retained_indices_ptr + req * retained_stride + row).to(tl.int64)
        else:
            begin = tl.load(query_start_ptr + req * query_stride)
            end = tl.load(query_start_ptr + (req + 1) * query_stride)
            offset = tl.load(start_pos_ptr + req * start_stride) % POOL_RATIO
            source = end - (offset + end - begin) % POOL_RATIO + row
            # A trailing group can begin in history. Keep those old rows in place.
            valid = valid & (source >= begin) & (source < end)
        if valid & (source >= 0) & (source < num_tokens):
            values_ptr = token_kv_ptr + source.to(tl.int64) * (2 * HEAD_DIM) + cols
            key = tl.load(values_ptr, valid_cols, other=0).to(tl.float32)
            gate = tl.load(values_ptr + HEAD_DIM, valid_cols, other=0).to(tl.float32)
            key = _keypool_layer_norm(key[None, :], norm_weight_ptr, norm_bias_ptr, eps, cols, HEAD_DIM)
            dest_ptr = tail_ptr + dest * (2 * HEAD_DIM) + cols
            tl.store(dest_ptr, tl.sum(key, 0), valid_cols)
            tl.store(dest_ptr + HEAD_DIM, gate, valid_cols)
    else:
        # The last token of each complete pool carries its compressed cache slot.
        pool_index = row - tail_width
        begin = tl.load(query_start_ptr + req * query_stride)
        end = tl.load(query_start_ptr + (req + 1) * query_stride)
        offset = tl.load(start_pos_ptr + req * start_stride) % POOL_RATIO
        first = begin + pool_index * POOL_RATIO - offset
        last = first + POOL_RATIO - 1
        slot = tl.load(pooled_slots_ptr + last * slot_stride, (last < end) & (last < num_tokens), other=-1).to(tl.int64)
        if (slot >= 0) & (slot < num_cache_slots):
            pool_rows = tl.arange(0, BLOCK_POOL_ROWS)
            sources = first + pool_rows
            valid_rows = pool_rows < POOL_RATIO
            current = (sources >= begin) & valid_rows
            previous = (sources < begin) & valid_rows
            current_mask = current[:, None] & valid_cols[None, :]
            previous_mask = previous[:, None] & valid_cols[None, :]
            projected_ptr = token_kv_ptr + sources[:, None] * (2 * HEAD_DIM) + cols[None, :]
            key = tl.load(projected_ptr, current_mask, other=0).to(tl.float32)
            gate = tl.load(projected_ptr + HEAD_DIM, current_mask, other=0).to(tl.float32)
            old_rows = tl.load(history_indices_ptr + req * history_stride + pool_rows, previous, other=0).to(tl.int64)
            old_ptr = tail_ptr + old_rows[:, None] * (2 * HEAD_DIM) + cols[None, :]
            prior_key = tl.load(old_ptr, previous_mask, other=0)
            prior_gate = tl.load(old_ptr + HEAD_DIM, previous_mask, other=0)
            key = _keypool_layer_norm(key, norm_weight_ptr, norm_bias_ptr, eps, cols, HEAD_DIM)
            key = tl.where(current[:, None], key, prior_key)
            gate = tl.where(current[:, None], gate, prior_gate)
            position_bias = tl.load(
                ape_ptr + pool_rows[:, None] * HEAD_DIM + cols[None, :],
                valid_rows[:, None] & valid_cols[None, :],
                other=0,
            )
            logits = tl.where(valid_rows[:, None], gate + position_bias, float("-inf"))
            exponent = tl.exp(logits - tl.max(logits, 0)[None, :])
            probability = exponent / tl.sum(exponent, 0)[None, :]
            # Match the native kernel's softmax and pooled-output rounding.
            probability = probability.to(token_kv_ptr.dtype.element_ty).to(tl.float32)
            value = tl.sum(key * probability, 0).to(token_kv_ptr.dtype.element_ty)

            page = slot // cache_page_rows
            page_row = slot % cache_page_rows
            if FP8:
                value = value.to(tl.float32)
                maximum = tl.max(tl.where(valid_cols, tl.abs(value), 0), 0)
                scale = tl.where(maximum > 0, maximum / FP8_E4M3_MAX, 1.0)
                value = value / scale
                tl.store(scales_ptr + page * scale_stride + page_row, scale)
            dest_ptr = cache_ptr + page * cache_stride + page_row * HEAD_DIM + cols
            tl.store(dest_ptr, value, valid_cols)


def fused_keypool_and_write_caches(
    token_kv, tail, cache, scales, metadata, tail_metadata, weight, bias, ape, eps, max_query
):
    """Normalize projected keys and write the pooled and rollback caches in place."""
    fp8 = cache.dtype == torch.float8_e4m3fn
    if cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("Fused KPool compressed cache must be bfloat16 or float8_e4m3fn.")
    if fp8 != (scales is not None):
        raise ValueError("Fused KPool FP8 cache and FP32 scales must be provided together.")

    inputs = tail_metadata.cann_inputs
    writes = inputs.write_indices
    retained = inputs.retained_indices
    query_start = metadata.query_start_loc
    start_pos = metadata.start_pos
    pooled_slots = metadata.slot_mapping
    pool_ratio, head_dim = ape.shape
    num_reqs, tail_width = writes.shape
    # Allow for up to pool_ratio - 1 history tokens in the first pool.
    pools_per_request = triton.cdiv(max_query, pool_ratio)
    # Each request has one program per tail row and one per possible completed pool.
    grid = (tail_width + pools_per_request, num_reqs)
    _fused_keypool_and_cache_write_kernel[grid](
        token_kv,
        tail,
        cache,
        scales,
        weight,
        bias,
        ape,
        query_start,
        start_pos,
        pooled_slots,
        inputs.history_indices,
        writes,
        retained,
        eps,
        num_tokens=token_kv.shape[0],
        tail_width=tail_width,
        num_tail_slots=tail.shape[0] * inputs.page_rows,
        tail_capacity=tail.shape[1],
        tail_page_rows=inputs.page_rows,
        num_cache_slots=cache.shape[0] * cache.shape[1],
        cache_page_rows=cache.shape[1],
        query_stride=query_start.stride(0),
        start_stride=start_pos.stride(0),
        slot_stride=pooled_slots.stride(0),
        history_stride=inputs.history_indices.stride(0),
        write_stride=writes.stride(0),
        retained_stride=retained.stride(0) if retained is not None else 0,
        cache_stride=cache.stride(0),
        scale_stride=scales.stride(0) if scales is not None else 0,
        HEAD_DIM=head_dim,
        BLOCK_CHANNELS=triton.next_power_of_2(head_dim),
        POOL_RATIO=pool_ratio,
        BLOCK_POOL_ROWS=triton.next_power_of_2(pool_ratio),
        SPECULATIVE=retained is not None,
        FP8=fp8,
        enable_fp_fusion=False,
    )


@triton.jit(
    do_not_specialize=[
        "tail_rows",
        "tail_blocks",
        "cache_blocks",
        "INPUT_STRIDE",
        "INPUT_WIDTH",
        "KEY_STRIDE",
        "GATE_STRIDE",
    ]
)
def _write_keypool_caches_kernel(
    tail,
    cache,
    scale_cache,
    key,
    gate,
    pooled,
    pooled_scales,
    writes,
    state_rows,
    state,
    slots,
    tail_rows,
    HEAD_DIM: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    tail_blocks,
    CAPACITY: tl.constexpr,
    cache_blocks,
    BLOCK_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    POOLED_STRIDE: tl.constexpr,
    INPUT_STRIDE,
    INPUT_WIDTH,
    SPECULATIVE: tl.constexpr,
    FP8: tl.constexpr,
    INT8: tl.constexpr,
    BLOCK: tl.constexpr,
    # Row strides of the key / gate buffers. The tail projection emits either
    # one fused [N, 2 * HEAD_DIM] buffer serving both halves (stride ==
    # 2 * HEAD_DIM) or a contiguous layer-normed key plus a strided gate view;
    # without a tail projection both strides are unused.
    KEY_STRIDE,
    GATE_STRIDE,
    hif4_values,
    hif4_scales,
    HIF4: tl.constexpr,
    CACHE_WIDTH: tl.constexpr,
    SCALE_WIDTH: tl.constexpr,
    HIF4_STRIDE: tl.constexpr,
    HIF4_SCALE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if row < tail_rows:
        input_row = row // INPUT_WIDTH * INPUT_STRIDE + row % INPUT_WIDTH
        dest = tl.load(writes + input_row).to(tl.int64)
        valid = (dest >= 0) & (dest // PAGE_ROWS < tail_blocks) & (dest % PAGE_ROWS < CAPACITY)
        if SPECULATIVE:
            k = tl.load(key + row * KEY_STRIDE + cols, valid & (cols < HEAD_DIM), other=0)
            g = tl.load(
                gate + row * GATE_STRIDE + cols - HEAD_DIM, valid & (cols >= HEAD_DIM) & (cols < 2 * HEAD_DIM), other=0
            )
            tail_value = tl.where(cols < HEAD_DIM, k, g)
        else:
            source = tl.load(state_rows + input_row, valid, other=0).to(tl.int64)
            tail_value = tl.load(state + source * 2 * HEAD_DIM + cols, valid & (cols < 2 * HEAD_DIM), other=0)
        tl.store(tail + dest * 2 * HEAD_DIM + cols, tail_value, valid & (cols < 2 * HEAD_DIM))
    else:
        pool_row = row - tail_rows
        slot = tl.load(slots + pool_row).to(tl.int64)
        valid = (slot >= 0) & (slot < cache_blocks * BLOCK_SIZE)
        if HIF4:
            # The values plane keeps two HiF4 codes per byte; the separately
            # allocated FP32 scale plane keeps one scale per 64 logical values.
            # Both addresses use the same compressed slot. Neither plane is
            # ever written for a negative or out-of-capacity pooled slot.
            address = cache + slot // BLOCK_SIZE * CACHE_STRIDE + slot % BLOCK_SIZE * CACHE_WIDTH + cols
            packed = tl.load(hif4_values + pool_row * HIF4_STRIDE + cols, valid & (cols < CACHE_WIDTH), other=0)
            tl.store(address, packed, valid & (cols < CACHE_WIDTH))
            scale_address = scale_cache + slot // BLOCK_SIZE * SCALE_STRIDE + slot % BLOCK_SIZE * SCALE_WIDTH + cols
            block_scale = tl.load(
                hif4_scales + pool_row * HIF4_SCALE_STRIDE + cols,
                valid & (cols < SCALE_WIDTH),
                other=0.0,
            )
            tl.store(scale_address, block_scale, valid & (cols < SCALE_WIDTH))
        else:
            pool_value = tl.load(pooled + pool_row * POOLED_STRIDE + cols, valid & (cols < HEAD_DIM), other=0)
            if FP8:
                pool_value = pool_value.to(tl.float32)
                maximum = tl.max(tl.abs(pool_value), 0)
                scale = tl.where(maximum > 0, maximum / FP8_E4M3_MAX, 1.0)
                pool_value = pool_value / scale
                tl.store(scale_cache + slot // BLOCK_SIZE * SCALE_STRIDE + slot % BLOCK_SIZE, scale, valid)
            address = cache + slot // BLOCK_SIZE * CACHE_STRIDE + slot % BLOCK_SIZE * CACHE_WIDTH + cols
            tl.store(address, pool_value, valid & (cols < CACHE_WIDTH))
            if INT8:
                scale = tl.load(pooled_scales + pool_row, valid, other=1.0)
                scale_address = scale_cache + slot // BLOCK_SIZE * SCALE_STRIDE + slot % BLOCK_SIZE
                tl.store(scale_address, scale, valid)


def write_keypool_caches(
    tail,
    cache,
    key,
    gate,
    pooled,
    metadata,
    tail_metadata,
    state,
    scale_cache=None,
    pooled_scales=None,
    *,
    hif4_values=None,
    hif4_scales=None,
):
    """Write the FP32 tail and completed pools in the cache's declared format.

    For a packed HiF4 cache, ``pooled`` remains the BF16 source used by the
    pooling/normalization path. Its completed rows are replaced at the write
    boundary by the caller-supplied ``hif4_values`` and ``hif4_scales`` pair;
    the op never quantizes FP32 tails or queries.
    """
    inputs = tail_metadata.cann_inputs
    writes = inputs.write_indices
    tail_rows = writes.numel()
    pooled_rows = pooled.shape[0]
    fp8 = cache.dtype == torch.float8_e4m3fn
    int8 = cache.dtype == torch.int8
    hif4 = cache.dtype == torch.uint8
    if (hif4_values is None) != (hif4_scales is None):
        raise ValueError("HiF4 KPool values and scales must be provided together.")
    if hif4 != (hif4_values is not None):
        raise ValueError("HiF4 KPool planes are valid only with, and required by, a packed uint8 cache.")
    if int8 != (pooled_scales is not None):
        raise ValueError("INT8 KPool keys and scales must be provided together.")
    if int8 and (
        scale_cache is None or scale_cache.shape != (*cache.shape[:-1], 1) or pooled_scales.shape != (pooled_rows,)
    ):
        raise ValueError("INT8 KPool scales must match physical cache slots and pooled rows.")
    logical_dim = tail.shape[-1] // 2
    cache_width = cache.shape[-1]
    scale_width = indexer_c4.scale_dim(logical_dim, force_hif4=True) if hif4 else 1
    if hif4:
        if (
            cache.ndim != 4
            or cache.shape[2] != 1
            or cache_width != logical_dim // 2
            or logical_dim % indexer_c4.HIF4_BLOCK
        ):
            raise ValueError(
                "HiF4 KPool requires a [blocks, slots, 1, head_dim / 2] byte cache with one head "
                f"and a logical head dimension divisible by {indexer_c4.HIF4_BLOCK}."
            )
        if scale_cache is None or (
            scale_cache.shape != (*cache.shape[:-1], scale_width) or scale_cache.dtype != torch.float32
        ):
            raise ValueError(
                "HiF4 KPool requires FP32 block scales shaped "
                f"[cache blocks, slots, heads, head_dim / {indexer_c4.HIF4_BLOCK}]."
            )
        if (
            hif4_values.shape != (pooled_rows, cache_width)
            or hif4_values.dtype != torch.uint8
            or hif4_scales.shape != (pooled_rows, scale_width)
            or hif4_scales.dtype != torch.float32
        ):
            raise ValueError("HiF4 KPool planes must match the pooled rows and declared values/scales widths.")
        if any(t.device != cache.device for t in (hif4_values, hif4_scales, scale_cache)):
            raise ValueError("HiF4 KPool planes and cache must be on the same device.")
        if (
            cache.stride(-1) != 1
            or (cache.shape[1] > 1 and cache.stride(1) != cache_width)
            or scale_cache.stride(-1) != 1
            or (scale_cache.shape[1] > 1 and scale_cache.stride(1) != scale_width)
            or (pooled_rows > 0 and (hif4_values.stride(-1) != 1 or hif4_scales.stride(-1) != 1))
        ):
            raise ValueError(
                "HiF4 KPool values and scales require contiguous inner dimensions and densely packed cache rows; "
                "only the outer block and pooled-row strides may include padding."
            )
    # Each program writes one row: tail rows first, then pooled rows.
    _write_keypool_caches_kernel[(tail_rows + pooled_rows,)](
        tail,
        cache,
        scale_cache,
        key,
        gate,
        pooled,
        pooled_scales,
        writes,
        inputs.state_indices,
        state,
        metadata.pooled_slot_mapping,
        tail_rows,
        logical_dim,
        inputs.page_rows,
        tail.shape[0],
        tail.shape[1],
        cache.shape[0],
        cache.shape[1],
        cache.stride(0),
        scale_cache.stride(0) if scale_cache is not None else 0,
        pooled.stride(0),
        writes.stride(0),
        writes.shape[1],
        key is not None,
        fp8,
        int8,
        triton.next_power_of_2(tail.shape[-1]),
        key.stride(0) if key is not None else logical_dim,
        gate.stride(0) if gate is not None else logical_dim,
        hif4_values,
        hif4_scales,
        hif4,
        cache_width,
        scale_width,
        hif4_values.stride(0) if hif4_values is not None else 0,
        hif4_scales.stride(0) if hif4_scales is not None else 0,
    )


@triton.jit(do_not_specialize=["num_reqs"], do_not_specialize_on_alignment=["positions"])
def _pack_indices_kernel(
    indices,
    positions,
    cumulative,
    output,
    INPUT_STRIDE: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    num_reqs,
    OUTPUT_COLS: tl.constexpr,
    POOLED_INDICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid_row = row < tl.load(cumulative + num_reqs - 1)
    position = tl.load(positions + row, valid_row, other=0).to(tl.int64)
    tail_start = (position + 1) // POOL_SIZE * POOL_SIZE
    history = tl.minimum(tail_start, TOPK).to(tl.int32)
    index_col = cols // POOL_SIZE if POOLED_INDICES else cols
    value = tl.load(indices + row * INPUT_STRIDE + index_col, valid_row & (cols < history), other=-1)
    if POOLED_INDICES:
        value = tl.where(value >= 0, value * POOL_SIZE + cols % POOL_SIZE, -1)
    tail_columns = cols - history
    tail_count = (position + 1 - tail_start).to(tl.int32)
    # Keep wide index vectors in int32: Ascend scalarizes int64 vector
    # conversion to the int32 SFA output. Only position arithmetic is int64.
    tail_value = tail_start.to(tl.int32) + tail_columns
    value = tl.where(
        valid_row & (tail_columns >= 0) & (tail_columns < tail_count) & (cols < TOPK + POOL_SIZE - 1),
        tail_value,
        value,
    )
    tl.store(output + row * OUTPUT_STRIDE + cols, value, cols < OUTPUT_COLS)


def pack_keypool_indices(indices, metadata, topk, pool_size, output_buffer=None, *, pooled_indices=False):
    positions, cumulative = metadata.positions, metadata.cum_query_lens
    if output_buffer is not None:
        output = output_buffer[: indices.shape[0]]
    elif pooled_indices:
        output = indices.new_empty((indices.shape[0], topk + pool_size - 1))
    else:
        output = indices
    _pack_indices_kernel[(indices.shape[0],)](
        indices,
        positions,
        cumulative,
        output,
        indices.stride(0),
        output.stride(0),
        topk,
        pool_size,
        cumulative.numel(),
        output.shape[1],
        pooled_indices,
        triton.next_power_of_2(output.shape[1]),
    )
    return output[:, : topk + pool_size - 1].unsqueeze(1)


METADATA_BLOCK = 64
METADATA_MIN_BLOCK = 8
METADATA_PROGRAMS = 32
# Bound the request inversion tile to fit Ascend unified buffer storage.
METADATA_REQUEST_BLOCK = 128


@triton.jit(do_not_specialize=["n", "tokens", "source", "actual", "pooled_rows", "WIDTH"])
def _build_keypool_metadata_kernel(
    raw_query,
    raw_lengths,
    raw_positions,
    raw_slots,
    pages,
    positions,
    slots,
    seq,
    raw,
    query,
    ends,
    starts,
    tails,
    offsets,
    compact,
    history,
    writes,
    state,
    retained,
    n,
    tokens,
    source,
    actual,
    pooled_rows,
    QUERY_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    LOGICAL: tl.constexpr,
    POOL: tl.constexpr,
    CAPACITY: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    WIDTH,
    TAIL_MODE: tl.constexpr,
    SPECULATIVE: tl.constexpr,
    BLOCK: tl.constexpr,
    REQUESTS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q0 = tl.load(raw_query + row * QUERY_STRIDE, row <= n, other=0)
    q0 = tl.minimum(tl.where(q0 < 0, actual, q0), actual)
    q1 = tl.load(raw_query + (row + 1) * QUERY_STRIDE, row < n, other=0)
    q1 = tl.minimum(tl.where(q1 < 0, actual, q1), actual)
    length = q1 - q0
    raw_len = tl.load(raw_lengths + row * SEQ_STRIDE, row < n, other=0)
    start = raw_len - length
    if TAIL_MODE:
        cols = tl.arange(0, COLUMNS)
        page = tl.load(pages + row * PAGE_STRIDE, row < n, other=0).to(tl.int64)
        hist = tl.maximum(page, 0)[:, None] * PAGE_ROWS + ((start - start % POOL)[:, None] + cols[None, :]) % CAPACITY
        tl.store(history + row[:, None] * POOL + cols[None, :], hist, (row[:, None] < n) & (cols[None, :] < POOL))
        if SPECULATIVE:
            source_row = q1[:, None] - WIDTH + cols[None, :]
            safe = tl.maximum(source_row, 0)
            tl.store(
                retained + row[:, None] * WIDTH + cols[None, :],
                safe.to(tl.int64),
                (row[:, None] < n) & (cols[None, :] < WIDTH),
            )
            valid_row = (
                (row[:, None] < n) & (cols[None, :] < WIDTH) & (source_row >= q0[:, None]) & (source_row < q1[:, None])
            )
            # The circular manager provides no token slot mapping.
            if raw_slots is not None:
                slot = tl.load(raw_slots + safe * SLOT_STRIDE, valid_row, other=-1)
                valid_row = valid_row & (slot >= 0)
            pos = tl.load(
                raw_positions + safe * POS_STRIDE,
                valid_row,
                other=0,
            ).to(tl.int64)
            address = page[:, None] * PAGE_ROWS + pos % CAPACITY
            address = tl.where(valid_row & (page[:, None] >= 0), address, -1)
        else:
            end = start % POOL + length
            state_row = (row + 1 + tl.where(end >= POOL, n, 0))[:, None] * POOL + cols[None, :]
            tl.store(
                state + row[:, None] * WIDTH + cols[None, :],
                state_row.to(tl.int64),
                (row[:, None] < n) & (cols[None, :] < WIDTH),
            )
            pos = (start + length - end % POOL)[:, None] + cols[None, :]
            address = page[:, None] * PAGE_ROWS + pos % CAPACITY
            address = tl.where(
                (length[:, None] > 0) & (cols[None, :] < (end % POOL)[:, None]) & (page[:, None] >= 0), address, -1
            )
        tl.store(writes + row[:, None] * WIDTH + cols[None, :], address, (row[:, None] < n) & (cols[None, :] < WIDTH))
    else:
        pos = tl.load(raw_positions + row * POS_STRIDE, row < source, other=0).to(tl.int64)
        slot = tl.load(raw_slots + row * SLOT_STRIDE, row < source, other=-1).to(tl.int64)
        compressed = slot // LOGICAL * (LOGICAL // POOL) + slot % LOGICAL // POOL
        tl.store(positions + row, pos, row < tokens)
        tl.store(slots + row, tl.where((slot >= 0) & ((pos + 1) % POOL == 0), compressed, -1), row < tokens)
        tl.store(query + row, q0, row <= n)
        tl.store(seq + row, raw_len // POOL, row < n)
        tl.store(raw + row, raw_len, row < n)
        tl.store(ends + row, q1, row < n)
        tl.store(starts + row, start, row < n)
        tl.store(tails + row, raw_len % POOL, row < n)
        tl.store(offsets + row, start % POOL, row < n)
        # Invert request pool counts to locate each compact output's boundary
        # token directly; evicted slots still occupy their CANN output row.
        prefix = tl.full((), 0, tl.int32)
        compact_address = tl.full((BLOCK,), -1, tl.int64)
        for request_start in range(0, n, REQUESTS):
            req = request_start + tl.arange(0, REQUESTS)
            begin = tl.load(raw_query + req * QUERY_STRIDE, req < n, other=0)
            finish = tl.load(raw_query + (req + 1) * QUERY_STRIDE, req < n, other=0)
            begin = tl.minimum(tl.where(begin < 0, actual, begin), actual)
            finish = tl.minimum(tl.where(finish < 0, actual, finish), actual)
            total = tl.load(raw_lengths + req * SEQ_STRIDE, req < n, other=0)
            first = total - (finish - begin)
            count = total // POOL - first // POOL
            inclusive = prefix + tl.cumsum(count, 0)
            prior = inclusive - count
            match = (req[None, :] < n) & (row[:, None] >= prior[None, :]) & (row[:, None] < inclusive[None, :])
            boundary = begin[None, :] + POOL - first[None, :] % POOL - 1 + (row[:, None] - prior[None, :]) * POOL
            token = tl.sum(tl.where(match, boundary, 0), 1)
            valid = tl.sum(match.to(tl.int32), 1) > 0
            pool_slot = tl.load(
                raw_slots + token * SLOT_STRIDE, valid & (token < source) & (row < pooled_rows), other=-1
            ).to(tl.int64)
            address = pool_slot // LOGICAL * (LOGICAL // POOL) + pool_slot % LOGICAL // POOL
            compact_address = tl.where(valid & (pool_slot >= 0), address, compact_address)
            prefix += tl.sum(count, 0)
        tl.store(compact + row + 1, compact_address, row < pooled_rows)
        if tl.program_id(0) == 0:
            tl.store(compact, -1)


def build_keypool_metadata(common, buffers, tokens, source, logical, ratio):
    n = common.num_reqs
    pooled = min(tokens, tokens // ratio + n)
    # Fully padded buckets can have empty source tensors. Keep masked input
    # pointers backed by allocated storage without adding a device operation.
    source_positions = common.positions if source else buffers.positions
    source_slots = common.slot_mapping if source else buffers.slot_mapping
    block = min(
        METADATA_BLOCK,
        max(METADATA_MIN_BLOCK, triton.next_power_of_2(triton.cdiv(max(tokens, n + 1), METADATA_PROGRAMS))),
    )
    _build_keypool_metadata_kernel[(triton.cdiv(max(tokens, n + 1), block),)](
        common.query_start_loc,
        common.seq_lens,
        source_positions,
        source_slots,
        None,
        buffers.positions,
        buffers.slot_mapping,
        buffers.seq_lens,
        buffers.raw_seq_lens,
        buffers.query_start_loc,
        buffers.cum_query_lens,
        buffers.start_pos,
        buffers.pool_tail,
        buffers.start_offsets,
        buffers.pooled_slot_mapping,
        None,
        None,
        None,
        None,
        n,
        tokens,
        source,
        common.num_actual_tokens,
        pooled,
        common.query_start_loc.stride(0),
        common.seq_lens.stride(0),
        source_positions.stride(0),
        source_slots.stride(0),
        0,
        logical,
        ratio,
        0,
        0,
        0,
        False,
        False,
        block,
        METADATA_REQUEST_BLOCK,
        1,
    )
    return (
        buffers.positions[:tokens],
        buffers.slot_mapping[:tokens],
        buffers.seq_lens[:n],
        buffers.raw_seq_lens[:n],
        buffers.query_start_loc[: n + 1],
        buffers.cum_query_lens[:n],
        buffers.start_pos[:n],
        buffers.pool_tail[:n],
    )


def build_tail_inputs(common, pool, capacity, page_rows, retained_width, buffers, *, use_slot_mapping=True):
    n = common.num_reqs
    width = retained_width or pool
    history = buffers["history"][:n]
    writes = buffers["writes"].view(-1)[: n * width].view(n, width)
    state = buffers["state"].view(-1)[: n * width].view(n, width)
    retained = buffers["retained"].view(-1)[: n * width].view(n, width) if retained_width else None
    slot_mapping = common.slot_mapping if use_slot_mapping else None
    _build_keypool_metadata_kernel[(triton.cdiv(n + 1, METADATA_MIN_BLOCK),)](
        common.query_start_loc,
        common.seq_lens,
        common.positions,
        slot_mapping,
        common.block_table_tensor,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        history,
        writes,
        state,
        retained,
        n,
        0,
        0,
        common.num_actual_tokens,
        0,
        common.query_start_loc.stride(0),
        common.seq_lens.stride(0),
        common.positions.stride(0),
        slot_mapping.stride(0) if slot_mapping is not None else 0,
        common.block_table_tensor.stride(0),
        0,
        pool,
        capacity,
        page_rows,
        width,
        True,
        retained_width > 0,
        METADATA_MIN_BLOCK,
        1,
        triton.next_power_of_2(max(pool, capacity)),
    )
    return SimpleNamespace(
        history_indices=history,
        write_indices=writes,
        state_indices=state,
        retained_indices=retained,
        page_rows=page_rows,
    )
