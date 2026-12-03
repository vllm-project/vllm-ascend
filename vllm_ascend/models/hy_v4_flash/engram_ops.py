# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash engram ops."""

import ctypes
import math
from functools import lru_cache
from multiprocessing import shared_memory
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.triton_utils import tl, triton

_RESIDUAL_BLOCK = 1024
_ENGRAM_REUSE_PLAN_ROWS = 128
_ENGRAM_REUSE_SETUP_READ_COST = 4096
_ENGRAM_REUSE_HEAD_TILE = 32
_ENGRAM_REUSE_COLUMN_TILE = 512


@triton.jit
def _residual_kernel(
    hidden,
    value,
    gamma,
    inverse,
    gate,
    scales,
    hashes,
    output,
    rows: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    hash_width: tl.constexpr,
    hash_block: tl.constexpr,
    block: tl.constexpr,
):
    row_channel = tl.program_id(0)
    row = row_channel // channels
    channel = row_channel % channels
    column = tl.program_id(1) * block + tl.arange(0, block)
    live = column < width
    source = tl.load(value + row * width + column, live, 0).to(tl.float32)
    gain = tl.load(gamma + column, live, 0).to(tl.float32)
    rstd = tl.load(inverse + row).to(tl.float32)
    # Preserve gamma * value * inverse ordering, with contraction disabled.
    signal = (gain * source) * rstd
    probability = tl.load(gate + row_channel).to(tl.float32)
    offset = tl.load(scales + channel * width + column, live, 0).to(tl.float32)
    residual = ((probability + offset) * signal).to(tl.bfloat16).to(tl.float32)
    hash_index = tl.arange(0, hash_block)
    index = tl.load(hashes + row * hash_width + hash_index, hash_index < hash_width, -1)
    any_valid = tl.sum((index >= 0).to(tl.int32), 0) > 0
    residual = tl.where(any_valid, residual, 0.0)
    previous = tl.load(hidden + row_channel * width + column, live, 0).to(tl.float32)
    result = (previous + residual).to(tl.bfloat16)
    tl.store(output + row_channel * width + column, result, live)


def fused_residual(hidden, value, gamma, inverse, gate, scales, hashes):
    rows, channels, width = hidden.shape
    output = torch.empty_like(hidden)
    _residual_kernel[(rows * channels, triton.cdiv(width, _RESIDUAL_BLOCK))](
        hidden,
        value,
        gamma,
        inverse,
        gate,
        scales,
        hashes,
        output,
        rows,
        channels,
        width,
        hashes.shape[1],
        triton.next_power_of_2(hashes.shape[1]),
        _RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _lookup_norm_kernel(
    source,
    hashes,
    gamma,
    output,
    row_stride: tl.constexpr,
    head_stride: tl.constexpr,
    col_stride: tl.constexpr,
    hash_row_stride: tl.constexpr,
    hash_head_stride: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    epsilon: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, block)
    valid = tl.load(hashes + row * hash_row_stride + head * hash_head_stride) >= 0
    value = tl.load(
        source + row * row_stride + head * head_stride + col * col_stride,
        col < width,
        0,
    ).to(tl.float32)
    value = tl.where(valid, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / width + epsilon)
    weight = tl.load(gamma + head * width + col, col < width, 0).to(tl.float32)
    normalized = (value * inverse) * weight
    tl.store(output + (row * heads + head) * width + col, normalized, col < width)


def fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype):
    rows, heads, width = source.shape
    output = torch.empty(source.shape, device=source.device, dtype=output_dtype)
    _lookup_norm_kernel[(rows, heads)](
        source,
        hashes,
        gamma,
        output,
        source.stride(0),
        source.stride(1),
        source.stride(2),
        hashes.stride(0),
        hashes.stride(1),
        heads,
        width,
        epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
        enable_graph_optimize=False,
    )
    return output


@triton.jit
def _norm_dot_gate_kernel(
    key,
    query,
    gamma_key,
    gamma_query,
    output,
    key_row_stride: tl.constexpr,
    key_col_stride: tl.constexpr,
    query_row_stride: tl.constexpr,
    query_col_stride: tl.constexpr,
    width: tl.constexpr,
    eps_key: tl.constexpr,
    eps_query: tl.constexpr,
    scale: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < width
    k = tl.load(key + row * key_row_stride + col * key_col_stride, live, 0).to(tl.float32)
    q = tl.load(query + row * query_row_stride + col * query_col_stride, live, 0).to(tl.float32)
    wk = tl.load(gamma_key + col, live, 0).to(tl.float32)
    wq = tl.load(gamma_query + col, live, 0).to(tl.float32)
    ik = tl.rsqrt(tl.sum(k * k, 0) / width + eps_key)
    iq = tl.rsqrt(tl.sum(q * q, 0) / width + eps_query)
    nk = ((k * ik) * wk).to(key.dtype.element_ty).to(tl.float32)
    nq = ((q * iq) * wq).to(query.dtype.element_ty).to(tl.float32)
    product = (nk * nq).to(output.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(output.dtype.element_ty).to(tl.float32)
    scaled = (dot * scale).to(output.dtype.element_ty).to(tl.float32)
    floor = tl.full((), 1.0e-6, tl.float32).to(output.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(scaled), floor, propagate_nan=tl.PropagateNan.ALL)
    magnitude = magnitude.to(output.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(output.dtype.element_ty).to(tl.float32)
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    logit = (root * sign).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + row, tl.sigmoid(logit))


def fused_norm_dot_gate(key, query, key_norm, query_norm):
    rows, width = key.shape
    output = torch.empty((rows,), device=key.device, dtype=torch.promote_types(key.dtype, query.dtype))
    eps_key = key_norm.eps if key_norm.eps is not None else torch.finfo(torch.float32).eps
    eps_query = query_norm.eps if query_norm.eps is not None else torch.finfo(torch.float32).eps
    _norm_dot_gate_kernel[(rows,)](
        key,
        query,
        key_norm.weight,
        query_norm.weight,
        output,
        key.stride(0),
        key.stride(1),
        query.stride(0),
        query.stride(1),
        width,
        eps_key,
        eps_query,
        width**-0.5,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


class PrefetchedEngramRows:
    """Wait only for the table read by the consuming layer."""

    def __init__(self, outputs):
        self.outputs = outputs

    def __getitem__(self, index):
        rows, ready = self.outputs[index]
        stream = torch.npu.current_stream(device=rows.device)
        stream.wait_event(ready)
        rows.record_stream(stream)
        return rows


@triton.jit
def _flash_engram_mapped_rows_kernel(
    hashes,
    weight_ptrs,
    scale_ptrs,
    output,
    vocab_start,
    vocab_end,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // LOCAL_HEADS
    head = HEAD_START + row % LOCAL_HEADS
    index = tl.load(hashes + token * HASH_STRIDE + head).to(tl.int64)
    local_row = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
    chunk = local_row // CHUNK
    offset = local_row % CHUNK
    cols = tl.arange(0, BLOCK)
    addr = tl.load(weight_ptrs + chunk)
    if FP8:
        weight = addr.to(tl.pointer_type(tl.uint8))
        bits = tl.load(weight + offset * WIDTH + cols, cols < WIDTH, other=0)
        value = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = tl.where((bits & 127) == 127, float("nan"), value)
        scales = tl.load(scale_ptrs + chunk).to(tl.pointer_type(tl.bfloat16))
        value = value * tl.load(scales + offset).to(tl.float32)
    else:
        weight = addr.to(tl.pointer_type(tl.bfloat16))
        value = tl.load(weight + offset * WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
    # A negative hash is a padded row. Write the mask with the gathered values.
    tl.store(output + row * WIDTH + cols, tl.where(index >= 0, value, 0.0), cols < WIDTH)


@triton.jit
def _read_batched_bf16_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The mapped UVA buffer is one allocation. Its first chunk is the base
    # of the whole table. Keep large table offsets in 64-bit arithmetic.
    weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, COLS)
    tiles = tl.cdiv(count, ROWS)
    span = tl.cdiv(tiles, CORES)
    first_tile = tl.program_id(0) * span
    for tile in range(first_tile, tl.minimum(first_tile + span, tiles)):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            hash_at = (row // HEADS) * HASH_STRIDE + HEAD_START + row % HEADS
            index = tl.load(hashes + hash_at, row < count, other=-1).to(tl.int64)
            local = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
            valid_col = cols < WIDTH
            value = tl.load(weight + local * WIDTH + cols, (index >= 0) & valid_col, other=0)
            tl.store(output + row * WIDTH + cols, value.to(tl.float32), (row < count) & valid_col)


@triton.jit
def _flash_engram_batched_bf16_kernel(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    _read_batched_bf16_rows(
        hashes,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        count,
        HASH_STRIDE,
        HEAD_START,
        HEADS,
        WIDTH,
        COLS,
        CORES,
        ROWS,
    )


@triton.jit
def _plan_mapped_row_reuse(
    hashes,
    keys,
    ordered,
    order,
    representatives,
    saved_reads,
    tokens,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    PLAN_ROWS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    block = tl.program_id(0)
    rows = block * PLAN_ROWS + tl.arange(0, PLAN_ROWS)
    valid_rows = rows < tokens
    key = tl.load(keys + rows, valid_rows, other=0)
    lower = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    upper = tl.full((PLAN_ROWS,), tokens, dtype=tl.int32)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        looking = valid_rows & (lower < upper)
        before_key = tl.load(ordered + middle, looking, other=0) < key
        lower = tl.where(looking & before_key, middle + 1, lower)
        upper = tl.where(looking & ~before_key, middle, upper)
    proposed_rows = tl.load(order + lower, valid_rows, other=0).to(tl.int32)
    matches = valid_rows & (proposed_rows != rows)
    positive = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    for first_head in range(0, HEADS, HEAD_TILE):
        heads = first_head + tl.arange(0, HEAD_TILE)
        active = valid_rows[:, None] & (heads[None, :] < HEADS)
        offsets = HEAD_START + heads[None, :]
        current = tl.load(hashes + rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        other = tl.load(hashes + proposed_rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        mismatched = tl.sum((current != other).to(tl.int32), axis=1)
        matches &= mismatched == 0
        positive += tl.sum((current >= 0).to(tl.int32), axis=1)
    tl.store(representatives + rows, tl.where(matches, proposed_rows, rows), valid_rows)
    tl.store(saved_reads + block, tl.sum(tl.where(matches, positive, 0), axis=0))


@triton.jit
def _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK: tl.constexpr):
    offsets = tl.arange(0, PLAN_BLOCK)
    return tl.sum(tl.load(saved_reads + offsets, offsets < plans, other=0), 0) >= min_saved_reads


@triton.jit
def _read_adaptive_mapped_rows(
    hashes,
    representatives,
    saved_reads,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    tokens,
    plans,
    min_saved_reads,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    REUSE_COLS: tl.constexpr,
    DIRECT_COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
        columns = tl.arange(0, REUSE_COLS)
        span = tl.cdiv(tokens, CORES)
        start = tl.program_id(0) * span
        for token in range(start, tl.minimum(start + span, tokens)):
            representative = tl.load(representatives + token)
            if representative == token:
                for first_head in range(0, HEADS, HEAD_TILE):
                    for head_offset in tl.static_range(HEAD_TILE):
                        head = first_head + head_offset
                        if head < HEADS:
                            hash_id = tl.load(hashes + token * HASH_STRIDE + HEAD_START + head)
                            local = tl.minimum(
                                tl.maximum(hash_id.to(tl.int64) - vocab_start, 0), vocab_end - vocab_start - 1
                            )
                            for first_column in range(0, WIDTH, REUSE_COLS):
                                column = first_column + columns
                                values = tl.load(
                                    weight + local * WIDTH + column,
                                    (hash_id >= 0) & (column < WIDTH),
                                    other=0,
                                )
                                offset = (token * HEADS + head) * WIDTH + column
                                tl.store(output + offset, values, column < WIDTH)
    else:
        _read_batched_bf16_rows(
            hashes,
            weight_ptrs,
            output,
            vocab_start,
            vocab_end,
            tokens * HEADS,
            HASH_STRIDE,
            HEAD_START,
            HEADS,
            WIDTH,
            DIRECT_COLS,
            CORES,
            ROWS_PER_TILE,
        )


@triton.jit
def _expand_mapped_reused_rows(
    output,
    representatives,
    saved_reads,
    tokens,
    plans,
    min_saved_reads,
    ROW_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    CORES: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        span = tl.cdiv(tokens, CORES)
        begin = tl.program_id(0) * span
        cols = tl.arange(0, BLOCK_WIDTH)
        for token in range(begin, tl.minimum(begin + span, tokens)):
            representative = tl.load(representatives + token)
            # A representative always maps to itself. Only duplicate rows are written here.
            if representative != token:
                for block in range(tl.cdiv(ROW_WIDTH, BLOCK_WIDTH)):
                    offset = block * BLOCK_WIDTH + cols
                    value = tl.load(output + representative * ROW_WIDTH + offset, offset < ROW_WIDTH, other=0)
                    tl.store(output + token * ROW_WIDTH + offset, value, offset < ROW_WIDTH)


def _plan_adaptive_mapped_rows(hashes, head_start, head_end):
    tokens = hashes.size(0)
    local_heads = head_end - head_start
    key = hashes[:, head_end - 1].contiguous()
    ordered, order = torch.sort(key)
    representatives = torch.empty(tokens, dtype=torch.int32, device=hashes.device)
    plans = triton.cdiv(tokens, _ENGRAM_REUSE_PLAN_ROWS)
    saved_reads = torch.empty(plans, dtype=torch.int32, device=hashes.device)
    # Sort one hash to find candidates; validate every local head before sharing
    # rows. Padded heads do not read the host table, so exclude them from savings.
    _plan_mapped_row_reuse[(plans,)](
        hashes,
        key,
        ordered,
        order,
        representatives,
        saved_reads,
        tokens,
        hashes.stride(0),
        head_start,
        local_heads,
        triton.next_power_of_2(min(local_heads, _ENGRAM_REUSE_HEAD_TILE)),
        _ENGRAM_REUSE_PLAN_ROWS,
        tokens.bit_length(),
    )
    return representatives, saved_reads


def _minimum_saved_mapped_reads(tokens, local_heads):
    # Charge fixed planning overhead and an allowance for copying reused rows in device memory.
    return _ENGRAM_REUSE_SETUP_READ_COST + triton.cdiv(3 * tokens * local_heads, 4)


def _gather_adaptive_mapped_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    head_start,
    head_end,
    cores,
    rows_per_tile,
    vector_cores,
):
    tokens, local_heads, width = output.shape
    representatives, saved_reads = _plan_adaptive_mapped_rows(hashes, head_start, head_end)
    plans = saved_reads.numel()
    plan_block = triton.next_power_of_2(plans)
    min_saved_reads = _minimum_saved_mapped_reads(tokens, local_heads)
    _read_adaptive_mapped_rows[(cores,)](
        hashes,
        representatives,
        saved_reads,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        tokens,
        plans,
        min_saved_reads,
        hashes.stride(0),
        head_start,
        local_heads,
        width,
        min(local_heads, _ENGRAM_REUSE_HEAD_TILE),
        triton.next_power_of_2(min(width, _ENGRAM_REUSE_COLUMN_TILE)),
        triton.next_power_of_2(width),
        cores,
        rows_per_tile,
        plan_block,
    )
    expand_cores = min(tokens, vector_cores)
    _expand_mapped_reused_rows[(expand_cores,)](
        output,
        representatives,
        saved_reads,
        tokens,
        plans,
        min_saved_reads,
        local_heads * width,
        min(triton.next_power_of_2(local_heads * width), 4096),
        expand_cores,
        plan_block,
    )
    return output


def gather_mapped_rows(hashes, weight, scale, head_start, head_end, vocab_start, vocab_end):
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer, SharedUvaBuffer
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    tokens, local_heads = hashes.size(0), head_end - head_start
    width = weight.tensor.size(1)
    output = torch.empty((tokens, local_heads, width), dtype=torch.float32, device=hashes.device)
    if output.numel():
        init_device_properties_triton()
        # Mapped gather kernels address adjacent hash columns with unit stride.
        if hashes.stride(-1) != 1:
            hashes = hashes.contiguous()
        if (
            scale is None
            and isinstance(weight, (HostUvaBuffer, SharedUvaBuffer))
            and weight.tensor.dtype == torch.bfloat16
        ):
            count = tokens * local_heads
            rows_per_tile = 4
            vector_cores = get_vectorcore_num()
            cores = min(32, vector_cores, triton.cdiv(count, rows_per_tile))
            from vllm_ascend.device.device_config import is_950

            # Even ideal reuse leaves one token's host reads. Skip planning
            # when that upper bound cannot cover the estimated cost.
            max_saved_reads = (tokens - 1) * local_heads
            if max_saved_reads >= _minimum_saved_mapped_reads(tokens, local_heads) and is_950():
                return _gather_adaptive_mapped_rows(
                    hashes,
                    weight.ptrs,
                    output,
                    vocab_start,
                    vocab_end,
                    head_start,
                    head_end,
                    cores,
                    rows_per_tile,
                    vector_cores,
                )
            _flash_engram_batched_bf16_kernel[(cores,)](
                hashes,
                weight.ptrs,
                output,
                vocab_start,
                vocab_end,
                count,
                hashes.stride(0),
                head_start,
                local_heads,
                width,
                triton.next_power_of_2(width),
                cores,
                rows_per_tile,
            )
            return output
        _flash_engram_mapped_rows_kernel[(tokens * local_heads,)](
            hashes,
            weight.ptrs,
            weight.ptrs if scale is None else scale.ptrs,
            output,
            vocab_start,
            vocab_end,
            hashes.stride(0),
            head_start,
            local_heads,
            width,
            triton.next_power_of_2(width),
            CHUNK_ROWS,
            scale is not None,
        )
    return output


@triton.jit
def _scatter_engram_rows(
    source,
    output0,
    output1,
    output2,
    output3,
    strides: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SOURCE_LAYER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    value = tl.load(source + layer * SOURCE_LAYER + i, valid, other=0).to(tl.float32)
    token = i // (HEADS * DIM)
    head = (i // DIM) % HEADS
    channel = i % DIM
    if layer == 0:
        offset = token * strides[0][0] + head * strides[0][1] + channel * strides[0][2]
        tl.store(output0 + offset, value, valid)
    elif layer == 1:
        offset = token * strides[1][0] + head * strides[1][1] + channel * strides[1][2]
        tl.store(output1 + offset, value, valid)
    elif layer == 2:
        offset = token * strides[2][0] + head * strides[2][1] + channel * strides[2][2]
        tl.store(output2 + offset, value, valid)
    else:
        offset = token * strides[3][0] + head * strides[3][1] + channel * strides[3][2]
        tl.store(output3 + offset, value, valid)


def scatter_engram_rows(source, outputs):
    """Convert stacked BF16 NPU rows into existing FP32 graph buffers once.

    Returns False for unsupported layouts so callers retain their old copies.
    Performs no allocation, address-table upload, or device-to-host conversion.
    """
    # Ascend launch ABI requires explicit output pointer arguments. The current
    # HY4 model has four Engram layers; other layouts retain the original copies.
    if len(outputs) != 4 or source.ndim != 4 or not source.is_contiguous():
        return False
    if source.dtype != torch.bfloat16 or source.device.type != "npu":
        return False
    if source.shape[0] != len(outputs):
        return False
    shape = tuple(source.shape[1:])
    if any(tuple(out.shape) != shape or out.dtype != torch.float32 or out.device != source.device for out in outputs):
        return False
    # Outputs are distinct, persistent layer buffers owned by model_state.
    size = source[0].numel()
    if size:
        _scatter_engram_rows[(triton.cdiv(size, 256), len(outputs))](
            source,
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3],
            tuple(tuple(out.stride()) for out in outputs),
            size,
            shape[1],
            shape[2],
            source.stride(0),
            256,
        )
    return True


class PageableEngramBuffer:
    def __init__(self, shape, dtype, group):
        self.shm = None
        self.tensor = None
        self.group = group
        count = math.prod(shape)
        size = count * torch.empty((), dtype=dtype).element_size()
        leader = dist.get_global_rank(group.cpu_group, 0)
        payload = [None]
        if group.rank_in_group == 0:
            try:
                self.shm = shared_memory.SharedMemory(create=True, size=size)
                payload[0] = self.shm.name
            except Exception as exc:
                payload[0] = "ERROR: " + repr(exc)
        dist.broadcast_object_list(payload, src=leader, group=group.cpu_group)
        if payload[0] is None or payload[0].startswith("ERROR:"):
            raise RuntimeError(f"CPU shared Engram creation failed: {payload[0]}")
        error = None
        try:
            if self.shm is None:
                with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
                    self.shm = shared_memory.SharedMemory(name=payload[0])
            self.tensor = torch.frombuffer(self.shm.buf, dtype=dtype, count=count).reshape(shape)
        except Exception as exc:
            error = repr(exc)
        errors = [None] * group.world_size
        dist.all_gather_object(errors, error, group=group.cpu_group)
        dist.barrier(group=group.cpu_group)
        if group.rank_in_group == 0:
            self.shm.unlink()
        if any(errors):
            raise RuntimeError(f"CPU shared Engram mapping failed: {errors}")

    def close(self):
        self.tensor = None
        if self.shm is not None:
            try:
                self.shm.close()
            except BufferError:
                return
            self.shm = None


NUM_LAYERS = 4
METADATA_FIELDS = 4
PACK_BLOCK = 256


@triton.jit
def _pack_engram_row_hashes(
    src,
    dst,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + (i // (T * H)) * S0 + ((i // H) % T) * S1 + (i % H) * S2, i < N, other=0)
    tl.store(dst + i, value, i < N)


@lru_cache(maxsize=1)
def _lookup_library():
    """Retain one library handle for this worker process; CDLL calls release the GIL."""
    try:
        library = ctypes.CDLL(str(Path(__file__).with_name("engram_row_lookup_cpu.so")))
        fn = library.hy4_engram_rows
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            *([ctypes.c_int64] * 5),
        ]
        fn.restype = ctypes.c_int
        return library, fn
    except (OSError, AttributeError) as exc:
        logger.warning_once("HYV4 row preparation native library unavailable; retaining original path: %s", exc)
        return None


class _RowWorkspace:
    def __init__(self, hashes, rows, embeddings, capacity, signature):
        self.signature = signature
        self.capacity = capacity
        layers, _, heads = hashes.shape
        _, local_heads, dim = rows[0].shape
        self.hash_host = torch.empty(layers * capacity * heads, dtype=torch.int32, pin_memory=True)
        self.hash_device = torch.empty_like(self.hash_host, device=hashes.device)
        size = layers * capacity * local_heads * dim
        self.row_host = torch.empty(size, dtype=torch.bfloat16, pin_memory=True)
        self.row_device = torch.empty(size, dtype=torch.bfloat16, device=hashes.device)
        self.weights = tuple(e.embedding.weight for e in embeddings)
        self.pointers = (ctypes.c_void_p * layers)(*(w.data_ptr() for w in self.weights))
        self.metadata = (ctypes.c_int64 * (layers * METADATA_FIELDS))(
            *(value for e in embeddings for value in (e.head_start, e.head_end, e.vocab_start, e.vocab_end))
        )
        self.download = torch.npu.Event()
        self.consumed = torch.npu.Event()
        self.pending = False


def _lookup_engram_rows(fn, args):
    """CPU-only task: CDLL releases the GIL; pointers are owned by the ticket."""
    result = fn(*args)
    if result:
        raise RuntimeError(f"Engram native row lookup contract failed: {result}")


def _lookup_engram_rows_after_download(download, fn, args):
    # Wait for this batch's D2H on the worker, while the caller builds CPU
    # metadata. The ticket retains pinned buffers until this task is joined.
    # All copies, kernels, and consumed-event recording stay on the caller.
    download.synchronize()
    _lookup_engram_rows(fn, args)


class _PendingEngramRows:
    def __init__(self, future, workspace, rows, row_count, shape):
        self.future = future
        self.workspace = workspace
        self.rows = rows
        self.row_count = row_count
        self.shape = shape

    def wait(self):
        self.future.result()

    def finish(self):
        self.wait()
        workspace = self.workspace
        host_rows = workspace.row_host[: self.row_count]
        device_rows = workspace.row_device[: self.row_count].view(NUM_LAYERS, *self.shape)
        device_rows.copy_(host_rows.view(NUM_LAYERS, *self.shape), non_blocking=True)
        if not scatter_engram_rows(device_rows, self.rows):
            raise RuntimeError("Validated Engram row scatter unexpectedly declined")
        workspace.consumed.record(torch.npu.current_stream(device_rows.device))
        workspace.pending = True


def try_prepare_engram_rows(state, hashes, rows, packed_hashes=None, *, executor=None):
    """Return False on fallback, True when complete, or a task to finish on the caller stream."""
    embeddings = state._engram_embeddings
    if (
        len(rows) != NUM_LAYERS
        or len(embeddings) != NUM_LAYERS
        or hashes.ndim != 3
        or hashes.shape[0] != NUM_LAYERS
        or hashes.dtype != torch.int32
        or hashes.device.type != "npu"
    ):
        return False
    tokens, heads = hashes.shape[1:]
    shape = tuple(rows[0].shape)
    if len(shape) != 3 or shape[0] != tokens:
        return False
    for embedding, out in zip(embeddings, rows, strict=True):
        weight = embedding.embedding.weight
        if (
            tuple(out.shape) != shape
            or out.dtype != torch.float32
            or out.device != hashes.device
            or weight.device.type != "cpu"
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.ndim != 2
            or embedding.fp8
            or embedding.dim != shape[2]
            or weight.shape[1] != shape[2]
            or embedding.head_start < 0
            or embedding.head_end > heads
            or embedding.head_end - embedding.head_start != shape[1]
            or embedding.vocab_end <= embedding.vocab_start
            or weight.shape[0] < embedding.vocab_end - embedding.vocab_start
        ):
            return False
    if packed_hashes is not None and (
        packed_hashes.shape != hashes.shape
        or packed_hashes.dtype != hashes.dtype
        or packed_hashes.device != hashes.device
        or not packed_hashes.is_contiguous()
    ):
        raise ValueError("Invalid packed Engram hash staging view")
    library = _lookup_library()
    if library is None:
        return False
    fn = library[1]
    if tokens == 0:
        return True
    signature = (
        heads,
        shape[1:],
        hashes.device,
        tuple(
            (
                e.embedding.weight.data_ptr(),
                tuple(e.embedding.weight.shape),
                e.head_start,
                e.head_end,
                e.vocab_start,
                e.vocab_end,
                e.dim,
            )
            for e in embeddings
        ),
    )
    workspace = getattr(state, "_engram_row_workspace", None)
    if workspace is None or workspace.signature != signature or workspace.capacity < tokens:
        if workspace is not None and workspace.pending:
            workspace.consumed.synchronize()
        capacity = max(tokens, state._graph_hashes.shape[1])
        workspace = state._engram_row_workspace = _RowWorkspace(hashes, rows, embeddings, capacity, signature)
    if workspace.pending:
        # CPU pinned buffers cannot be overwritten while the previous H2D reads them.
        workspace.consumed.synchronize()
        workspace.pending = False
    stream = torch.npu.current_stream(hashes.device)
    count = hashes.numel()
    host_hashes = workspace.hash_host[:count].view(hashes.shape)
    source = packed_hashes
    if source is None:
        source = workspace.hash_device[:count].view(hashes.shape)
        _pack_engram_row_hashes[(triton.cdiv(count, PACK_BLOCK),)](
            hashes, source, *hashes.stride(), tokens, heads, count, PACK_BLOCK
        )
    host_hashes.copy_(source, non_blocking=True)
    workspace.download.record(stream)
    row_count = NUM_LAYERS * tokens * shape[1] * shape[2]
    host_rows = workspace.row_host[:row_count]
    args = (
        host_hashes.data_ptr(),
        workspace.pointers,
        workspace.metadata,
        host_rows.data_ptr(),
        NUM_LAYERS,
        tokens,
        heads,
        shape[1],
        shape[2],
    )
    if executor is not None:
        future = executor.submit(_lookup_engram_rows_after_download, workspace.download, fn, args)
        return _PendingEngramRows(future, workspace, rows, row_count, shape)
    workspace.download.synchronize()  # Synchronous fallback retains its original dependency.
    _lookup_engram_rows(fn, args)
    device_rows = workspace.row_device[:row_count].view(NUM_LAYERS, *shape)
    device_rows.copy_(host_rows.view(NUM_LAYERS, *shape), non_blocking=True)
    if not scatter_engram_rows(device_rows, rows):
        raise RuntimeError("Validated Engram row scatter unexpectedly declined")
    workspace.consumed.record(stream)
    workspace.pending = True
    logger.info_once("HYV4 Engram row preparation: pinned buffers, native CPU batch lookup and fused scatter enabled")
    return True


@triton.jit
def _norm_dot_gate_many_kernel(
    key,
    query,
    gamma_key,
    gamma_query,
    output,
    key_row_stride: tl.constexpr,
    key_col_stride: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    eps_key: tl.constexpr,
    eps_query: tl.constexpr,
    scale: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.program_id(1)
    col = tl.arange(0, block)
    live = col < width
    k = tl.load(key + row * key_row_stride + channel * width + col * key_col_stride, live, 0).to(tl.float32)
    q = tl.load(query + (row * channels + channel) * width + col, live, 0).to(tl.float32)
    wk = tl.load(gamma_key + channel * width + col, live, 0).to(tl.float32)
    wq = tl.load(gamma_query + channel * width + col, live, 0).to(tl.float32)
    ik = tl.rsqrt(tl.sum(k * k, 0) / width + eps_key)
    iq = tl.rsqrt(tl.sum(q * q, 0) / width + eps_query)
    nk = ((k * ik) * wk).to(key.dtype.element_ty).to(tl.float32)
    nq = ((q * iq) * wq).to(query.dtype.element_ty).to(tl.float32)
    product = (nk * nq).to(output.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(output.dtype.element_ty).to(tl.float32)
    scaled = (dot * scale).to(output.dtype.element_ty).to(tl.float32)
    floor = tl.full((), 1.0e-6, tl.float32).to(output.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(scaled), floor, propagate_nan=tl.PropagateNan.ALL)
    magnitude = magnitude.to(output.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(output.dtype.element_ty).to(tl.float32)
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    logit = (root * sign).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + row * channels + channel, tl.sigmoid(logit))


def fused_norm_dot_gates(first_key, query, gamma_key, gamma_query, eps_key, eps_query):
    """Run the unchanged per-channel reduction in independent grid programs."""
    rows, channels, width = query.shape
    output = torch.empty((rows, channels), device=query.device, dtype=torch.promote_types(first_key.dtype, query.dtype))
    if rows:
        _norm_dot_gate_many_kernel[(rows, channels)](
            first_key,
            query,
            gamma_key,
            gamma_query,
            output,
            first_key.stride(0),
            first_key.stride(1),
            channels,
            width,
            eps_key,
            eps_query,
            width**-0.5,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return output
