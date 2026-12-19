# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for MiniMax M3 block-sparse GQA attention on Ascend.

Migrated from reference/vllm_cp/vllm/models/minimax_m3/common/ops/index_topk.py
and sparse_attn.py. The kernels accept K/V cache tensors directly so Ascend's
split cache layout does not need to be materialized into the GPU
``[num_blocks, 2, ...]`` layout.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

get_aicore_num: Callable[[], Any] | None
init_device_properties_triton: Callable[[], Any] | None
try:
    from vllm_ascend.ops.triton.triton_utils import (
        get_aicore_num as _get_aicore_num,
    )
    from vllm_ascend.ops.triton.triton_utils import (
        init_device_properties_triton as _init_device_properties_triton,
    )
except ImportError:
    get_aicore_num = None
    init_device_properties_triton = None
else:
    get_aicore_num = _get_aicore_num
    init_device_properties_triton = _init_device_properties_triton

get_vectorcore_num: Callable[[], Any] | None
try:
    from vllm_ascend.ops.triton.triton_utils import (
        get_vectorcore_num as _get_vectorcore_num,
    )
except ImportError:
    get_vectorcore_num = None
else:
    get_vectorcore_num = _get_vectorcore_num

# Data-layout constants.
SPARSE_BLOCK_SIZE = 128
SCORE_BLOCK_STRIDE_ALIGNMENT = 16


@triton.jit
def _unpack_e2m1(packed, dimension, scale):
    code = (packed >> ((dimension % 2) * 4)) & 15
    magnitude_code = code & 7
    magnitude = tl.where(
        magnitude_code < 4,
        magnitude_code.to(tl.float32) * 0.5,
        tl.where(magnitude_code < 6, magnitude_code - 2, (magnitude_code - 4) * 2).to(tl.float32),
    )
    signed = tl.where((code & 8) != 0, -magnitude, magnitude)
    return (signed * scale.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _unpack_compact_prefill_kernel(
    key,
    value,
    key_scales,
    value_scales,
    table,
    lengths,
    out,
    width,
    pages,
    table_stride,
    k_stride,
    v_stride,
    ks_stride,
    vs_stride,
    topk_idx,
    cu_seqlens_q,
    SELECTED_ONLY: tl.constexpr,
):
    # One program per K or V page. The physical planes can be interleaved.
    plane_page = tl.program_id(0)
    dest = plane_page % pages
    batch = dest // width
    block = dest % width
    remaining = tl.load(lengths + batch) - block * 128
    if remaining <= 0:
        return
    if SELECTED_ONLY:
        # Union combines only these logical blocks. A short query has at
        # most 64 * 16 indices, so one vector reduction covers the request.
        first = tl.load(cu_seqlens_q + batch).to(tl.int32) * 16
        end = tl.load(cu_seqlens_q + batch + 1).to(tl.int32) * 16
        if end - first <= 1024:
            positions = first + tl.arange(0, 1024)
            ids = tl.load(topk_idx + positions, positions < end, other=-1)
            if tl.max((ids == block).to(tl.int32), 0) == 0:
                return
    page = tl.load(table + batch * table_stride + block).to(tl.int64)
    if page == -2:  # The GBSA table points to a previously mapped physical page.
        return
    remaining = tl.where(page >= 0, remaining, 0)
    page = tl.maximum(page, 0)
    byte_offsets = tl.arange(0, 8192)
    scale_offsets = tl.arange(0, 1024)
    if plane_page < pages:
        packed = tl.load(key + page * k_stride + byte_offsets)
        scale = tl.load(key_scales + page * ks_stride + scale_offsets)
    else:
        packed = tl.load(value + page * v_stride + byte_offsets)
        scale = tl.load(value_scales + page * vs_stride + scale_offsets)

    # E2M1 and FP16 both have a sign and an implicit leading bit for normals.
    # Place the two exponent bits and the mantissa in FP16 bits 11:9.
    # The bias difference (15 - 1) is restored exactly in FP32, including
    # E2M1 subnormals, before applying the original group-16 BF16 scale.
    x = packed.to(tl.int16)
    low = ((x & 7) << 9) | ((x & 8) << 12)
    high = ((x & 112) << 5) | ((x & 128) << 8)
    bits = tl.reshape(tl.join(low.to(tl.uint16), high.to(tl.uint16)), (16384,))
    raw = bits.to(tl.float16, bitcast=True).to(tl.float32) * 16384.0
    # A contiguous 16-way repeat avoids the strided group-scale broadcast
    # emitted by Triton for [1024, 16] * [1024, 1] on Ascend.
    twice = tl.reshape(tl.join(scale, scale), (2048,))
    four = tl.reshape(tl.join(twice, twice), (4096,))
    eight = tl.reshape(tl.join(four, four), (8192,))
    expanded = tl.reshape(tl.join(eight, eight), (16384,))
    result = (raw * expanded.to(tl.float32)).to(tl.bfloat16)
    # E2M1 has magnitude at most 6. Skip the FP8 clamp only for safe pages.
    if tl.max(scale.to(tl.float32), 0) > 74.5:
        result = tl.minimum(tl.maximum(result, -448.0), 448.0).to(tl.bfloat16)
    offsets = tl.arange(0, 16384)
    if remaining < 128:
        result = tl.where(offsets // 128 < remaining, result, 0.0).to(tl.bfloat16)
    tl.store(out + plane_page * 16384 + offsets, result)


def unpack_compact_prefill(
    cache: tuple[torch.Tensor, torch.Tensor],
    scales: tuple[torch.Tensor, torch.Tensor],
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    width: int,
    *,
    topk_idx: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    max_query_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather one layer's compact pages into the bounded FP8 Union workspace."""
    # Avoid expanding an entire long prefix for a few new tokens. Padded
    # TopK entries may cause redundant loads but cannot hide a selected page.
    selected_only = (
        width >= 256
        and 0 < max_query_len <= 64
        and topk_idx is not None
        and topk_idx.ndim == 3
        and topk_idx.shape[0] == 1
        and topk_idx.shape[-1] == 16
        and topk_idx.dtype == torch.int32
        and topk_idx.is_contiguous()
        and cu_seqlens_q is not None
        and cu_seqlens_q.is_contiguous()
    )
    pages = seq_lens.shape[0] * width
    out = torch.empty((2, pages, 128, 1, 128), device=block_table.device, dtype=torch.float8_e4m3fn)
    if pages:
        _unpack_compact_prefill_kernel[(2 * pages,)](
            *cache,
            *scales,
            block_table,
            seq_lens,
            out,
            width,
            pages,
            block_table.stride(0),
            cache[0].stride(0),
            cache[1].stride(0),
            scales[0].stride(0),
            scales[1].stride(0),
            topk_idx if selected_only else block_table,
            cu_seqlens_q if selected_only else seq_lens,
            selected_only,
        )
    return out[0], out[1]


# Index-score kernel configuration.
PREFILL_SCORE_QUERY_TILE_SIZE = 96

# Decode score launch policy. The detected device AIC count is used whenever
# available; 32 is only a fallback when device-property discovery is unavailable.
DECODE_SCORE_FALLBACK_PROGRAM_COUNT = 32
DECODE_SCORE_MAX_CHUNK_COUNT = 256

# Prefill prepare is a Vector/AIV workload. Keep the logical grid close to the
# detected Vector Core count; each program processes a contiguous query range
# for one (batch, head) group and only writes contiguous block segments.
PREFILL_PREPARE_FALLBACK_VECTORCORE_COUNT = 64

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _as_triton_index_kv_cache(
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Normalizes the index-key cache to [num_blocks, 128, head_dim]."""
    if isinstance(index_kv_cache, (tuple, list)):
        index_kv_cache = index_kv_cache[0]
    if index_kv_cache.ndim == 5 and index_kv_cache.shape[0] == 2:
        index_kv_cache = index_kv_cache[0]
    if index_kv_cache.ndim == 4:
        if index_kv_cache.shape[2] != 1:
            raise ValueError(f"Unexpected index cache head dim: {tuple(index_kv_cache.shape)}")
        index_kv_cache = index_kv_cache.squeeze(2)
    if index_kv_cache.ndim != 3:
        raise ValueError(f"Unexpected index cache ndim: {index_kv_cache.ndim}")
    return index_kv_cache


def _split_triton_main_kv_cache(
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(kv_cache, (tuple, list)):
        if len(kv_cache) < 2:
            raise ValueError("Main kv cache tuple must contain K and V tensors")
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    else:
        if kv_cache.ndim != 5:
            raise ValueError(f"Unexpected main kv cache ndim: {kv_cache.ndim}")
        if kv_cache.shape[0] == 2:
            k_cache, v_cache = kv_cache[0], kv_cache[1]
        elif kv_cache.shape[1] == 2:
            k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
        else:
            raise ValueError(f"Unexpected main kv cache shape: {tuple(kv_cache.shape)}")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(f"Unexpected split main kv cache shapes: {tuple(k_cache.shape)}, {tuple(v_cache.shape)}")
    return k_cache, v_cache


def _is_arch_support_pdl() -> bool:
    if current_platform.device_name == "npu":
        return False
    is_supported = getattr(current_platform, "is_arch_support_pdl", None)
    return bool(is_supported()) if callable(is_supported) else False


_SPARSE_ATTN_NUM_STAGES_KWARG: dict | None = None


def _sparse_attn_num_stages_kwarg() -> dict:
    """Triton ``num_stages`` override for the sparse-attn GEMM kernels.

    Forced only where required: CDNA3 (gfx942) caps LDS at
    64 KB, and the default 2-stage pipeline double-buffers the 128x128 K/V tiles
    to ~66 KB ("out of resource: shared memory"), so pin gfx942 to a single
    stage (~32 KB, which fits). Everywhere else (NVIDIA, CDNA4 gfx950) return an
    empty kwarg and let Triton keep its own default -- don't second-guess it.
    Cached: the arch is fixed per process.
    """
    global _SPARSE_ATTN_NUM_STAGES_KWARG
    if _SPARSE_ATTN_NUM_STAGES_KWARG is None:
        kwarg: dict = {}
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx942

            if on_gfx942():
                kwarg = {"num_stages": 1}
        _SPARSE_ATTN_NUM_STAGES_KWARG = kwarg
    return _SPARSE_ATTN_NUM_STAGES_KWARG


@lru_cache(maxsize=1)
def _detected_aicore_count() -> int:
    """Returns the detected Ascend AI Core count, or zero on fallback."""
    if get_aicore_num is None or init_device_properties_triton is None:
        return 0
    try:
        detected = int(get_aicore_num())
        if detected > 0:
            return detected
    except AssertionError:
        pass
    except Exception:
        return 0
    try:
        init_device_properties_triton()
        return max(0, int(get_aicore_num()))
    except Exception:
        return 0


@lru_cache(maxsize=1)
def _detected_vectorcore_count() -> int:
    """Returns the detected Ascend Vector Core count, or zero on fallback."""
    if get_vectorcore_num is None or init_device_properties_triton is None:
        return 0
    try:
        detected = int(get_vectorcore_num())
        if detected > 0:
            return detected
    except AssertionError:
        pass
    except Exception:
        return 0
    try:
        init_device_properties_triton()
        return max(0, int(get_vectorcore_num()))
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Index block-score kernel (paged). score[h, token, block] = max over the
# 128-token block of (idx_q . index_k), causal-masked. BLOCK_SIZE_K == 128 so
# each K-tile is exactly one page (one K tile == one sparse block).
# ---------------------------------------------------------------------------
# Scalar metadata loads do not require pointer-alignment specialization.
@triton.jit(
    do_not_specialize_on_alignment=[
        "sequence_lengths_ptr",
        "prefix_lengths_ptr",
    ]
)
def _prefill_index_score_kernel(
    query_ptr,
    index_key_cache_ptr,
    score_ptr,
    block_table_ptr,
    query_start_offsets_ptr,
    sequence_lengths_ptr,
    prefix_lengths_ptr,
    index_head_count: tl.constexpr,
    head_dim: tl.constexpr,
    query_token_stride,
    query_head_stride,
    query_dim_stride,
    key_block_stride,
    key_position_stride,
    key_dim_stride,
    score_head_stride,
    score_token_stride,
    score_block_stride,
    block_table_batch_stride,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Computes one max dot-product score per visible sparse block."""

    tl.static_assert(
        BLOCK_SIZE_Q <= BLOCK_SIZE_K,
        "BLOCK_SIZE_Q must not exceed BLOCK_SIZE_K",
    )

    query_tile_id = tl.program_id(0)
    batch_head_id = tl.program_id(1)

    batch_id = batch_head_id // index_head_count
    head_id = batch_head_id % index_head_count

    sequence_start = tl.load(query_start_offsets_ptr + batch_id)
    sequence_end = tl.load(query_start_offsets_ptr + batch_id + 1)
    query_length = sequence_end - sequence_start

    sequence_length = tl.load(sequence_lengths_ptr + batch_id)
    prefix_length = tl.load(prefix_lengths_ptr + batch_id)

    query_tile_start = query_tile_id * BLOCK_SIZE_Q
    if query_tile_start >= query_length:
        return

    query_lane_offsets = tl.arange(0, BLOCK_SIZE_Q)
    key_lane_offsets = tl.arange(0, BLOCK_SIZE_K)
    dim_offsets = tl.arange(0, head_dim)

    query_offsets = query_tile_start + query_lane_offsets
    query_mask = query_offsets < query_length
    query_positions = prefix_length + query_offsets

    query = tl.load(
        query_ptr
        + (sequence_start + query_offsets[:, None]) * query_token_stride
        + head_id * query_head_stride
        + dim_offsets[None, :] * query_dim_stride,
        mask=query_mask[:, None].broadcast_to((BLOCK_SIZE_Q, head_dim)),
        other=0.0,
    )

    block_table_row_ptr = block_table_ptr + batch_id * block_table_batch_stride

    score_row_ptrs = score_ptr + head_id * score_head_stride + (sequence_start + query_offsets) * score_token_stride

    # Exclusive upper bound of key positions visible to at least one valid
    # query in this query tile.
    query_tile_valid_end = tl.minimum(
        query_length,
        query_tile_start + BLOCK_SIZE_Q,
    )
    visible_key_end = tl.minimum(
        sequence_length,
        prefix_length + query_tile_valid_end,
    )

    # A block is fully visible to every query in the tile when its final
    # position is no greater than the earliest query position.
    earliest_query_position = prefix_length + query_tile_start
    causally_full_block_count = (earliest_query_position + 1) // BLOCK_SIZE_K

    # Only complete sequence blocks may use an unmasked key load.
    complete_sequence_block_count = sequence_length // BLOCK_SIZE_K

    full_block_count = tl.minimum(
        causally_full_block_count,
        complete_sequence_block_count,
    )

    key_position_offsets = key_lane_offsets[None, :] * key_position_stride
    key_dim_offsets = dim_offsets[:, None] * key_dim_stride

    # Fully visible historical blocks.
    #
    # These blocks require neither a key-position mask nor a causal mask.
    for block_id in tl.range(0, full_block_count):
        page_id = tl.load(block_table_row_ptr + block_id).to(tl.int64)

        key = tl.load(
            index_key_cache_ptr + page_id * key_block_stride + key_position_offsets + key_dim_offsets,
        )

        query_key = tl.dot(query, key)
        block_score = tl.max(query_key, axis=1)

        tl.store(
            score_row_ptrs + block_id * score_block_stride,
            block_score,
            mask=query_mask,
        )

    # Blocks intersecting the query tile's causal boundary or the sequence
    # boundary.
    #
    # When prefix_length is block aligned, this normally processes one block.
    # Keeping it as a loop also correctly handles an unaligned prefix, where
    # the query tile can overlap two sparse blocks.
    boundary_key_start = full_block_count * BLOCK_SIZE_K

    for key_block_start in tl.range(
        boundary_key_start,
        visible_key_end,
        BLOCK_SIZE_K,
    ):
        block_id = key_block_start // BLOCK_SIZE_K

        page_id = tl.load(block_table_row_ptr + block_id).to(tl.int64)

        key_positions = key_block_start + key_lane_offsets
        key_mask = key_positions < sequence_length

        key = tl.load(
            index_key_cache_ptr + page_id * key_block_stride + key_position_offsets + key_dim_offsets,
            mask=key_mask[None, :].broadcast_to((head_dim, BLOCK_SIZE_K)),
            other=0.0,
        )

        query_key = tl.dot(query, key)

        causal_mask = query_positions[:, None] >= key_positions[None, :]
        query_key = tl.where(
            causal_mask & key_mask[None, :],
            query_key,
            float("-inf"),
        )

        block_score = tl.max(
            query_key,
            axis=1,
        )

        tl.store(
            score_row_ptrs + block_id * score_block_stride,
            block_score,
            mask=query_mask,
        )


# ---------------------------------------------------------------------------
# Decode index-score kernel. Decode batches are flattened request-major, with a
# runtime query length used to map each query token back to its request metadata.
# The score scale is omitted because decode only consumes block ordering.
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["decode_query_len", "block_offset"])
def _decode_index_score_kernel(
    q_ptr,  # idx_q: [total_q, num_idx_heads, head_dim]
    ik_cache_ptr,  # index-K cache: [num_blocks, 128, head_dim]
    score_ptr,  # [num_idx_heads, total_q, score_block_stride]
    block_table_ptr,  # [num_reqs, local_max_blocks]
    seq_lens,  # local sequence lengths inside this block shard, [num_reqs]
    global_seq_lens,  # full sequence lengths, [num_reqs]
    num_idx_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_offset,
    decode_query_len,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,
    SCORE_BLOCK_COUNT: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    query_id = tl.program_id(0)
    chunk_id = tl.program_id(1)

    request_id = query_id // decode_query_len
    query_offset = query_id - request_id * decode_query_len

    local_seq_len = tl.load(seq_lens + request_id)
    global_seq_len = tl.load(global_seq_lens + request_id)
    query_pos = global_seq_len - decode_query_len + query_offset
    global_kv_length = tl.maximum(query_pos + 1, 0)
    local_kv_length = tl.minimum(
        tl.maximum(global_kv_length - block_offset * BLOCK_SIZE_K, 0),
        local_seq_len,
    )
    valid_block_count = (local_kv_length + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    full_block_count = local_kv_length // BLOCK_SIZE_K
    valid_global_block_count = (global_kv_length + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    local_start_global = tl.maximum(valid_global_block_count - local_blocks, 0)

    # Exact quotient/remainder partition: all SCORE_BLOCK_COUNT positions have
    # exactly one owner and chunk workloads differ by at most one block.
    blocks_per_chunk: tl.constexpr = SCORE_BLOCK_COUNT // NUM_CHUNKS
    extra_chunks: tl.constexpr = SCORE_BLOCK_COUNT % NUM_CHUNKS
    chunk_extra = tl.where(chunk_id < extra_chunks, 1, 0)
    chunk_start = chunk_id * blocks_per_chunk + tl.minimum(chunk_id, extra_chunks)
    chunk_end = chunk_start + blocks_per_chunk + chunk_extra

    # Preserve the original priority precedence:
    #   local (1e29) overrides init (1e30) when the two ranges overlap.
    valid_end = tl.minimum(chunk_end, valid_block_count)
    init_global_end = tl.minimum(init_blocks, local_start_global)
    init_end = tl.minimum(valid_end, tl.maximum(init_global_end - block_offset, 0))
    normal_start = tl.maximum(chunk_start, tl.maximum(init_blocks - block_offset, 0))
    normal_end = tl.minimum(
        valid_end,
        tl.maximum(local_start_global - block_offset, 0),
    )
    local_begin = tl.maximum(
        chunk_start,
        tl.maximum(local_start_global - block_offset, 0),
    )
    tail_begin = tl.maximum(chunk_start, valid_block_count)

    head_offsets = tl.arange(0, num_idx_heads)
    dim_offsets = tl.arange(0, head_dim)
    key_offsets = tl.arange(0, BLOCK_SIZE_K)
    block_table_row = block_table_ptr + request_id * stride_bt_b
    score_row_base = score_ptr + head_offsets * stride_s_h + query_id * stride_s_n

    init_score = tl.full((num_idx_heads,), 1e30, tl.float32)
    for block_id in tl.range(chunk_start, init_end):
        tl.store(
            score_row_base + block_id * stride_s_k,
            init_score,
        )

    # A chunk containing only init/local/tail blocks does not need Q at all.
    has_normal_blocks = normal_start < normal_end
    query = tl.load(
        q_ptr + query_id * stride_q_n + head_offsets[:, None] * stride_q_h + dim_offsets[None, :] * stride_q_d,
        mask=has_normal_blocks,
        other=0.0,
    )  # [H, D]

    # Fully visible ordinary blocks: no position vector and no QK mask.
    normal_full_end = tl.minimum(normal_end, full_block_count)
    for block_id in tl.range(normal_start, normal_full_end):
        page_id = tl.load(block_table_row + block_id).to(tl.int64)
        key = tl.load(
            ik_cache_ptr
            + page_id * stride_ik_blk
            + key_offsets[None, :] * stride_ik_pos
            + dim_offsets[:, None] * stride_ik_d,
        )  # [D, 128]

        query_key = tl.dot(query, key, out_dtype=tl.float32)
        block_score = tl.max(query_key, axis=1)
        tl.store(
            score_row_base + block_id * stride_s_k,
            block_score,
        )

    # There is at most one partially visible block. Compute it only when it is
    # an ordinary block; init/local partial blocks are already constant stores.
    partial_block_id = full_block_count
    if (partial_block_id < valid_block_count) & (partial_block_id >= normal_start) & (partial_block_id < normal_end):
        page_id = tl.load(block_table_row + partial_block_id).to(tl.int64)
        key = tl.load(
            ik_cache_ptr
            + page_id * stride_ik_blk
            + key_offsets[None, :] * stride_ik_pos
            + dim_offsets[:, None] * stride_ik_d,
        )
        query_key = tl.dot(query, key, out_dtype=tl.float32)
        key_positions = partial_block_id * BLOCK_SIZE_K + key_offsets
        query_key = tl.where(
            key_positions[None, :] < local_kv_length,
            query_key,
            float("-inf"),
        )
        block_score = tl.max(query_key, axis=1)
        tl.store(
            score_row_base + partial_block_id * stride_s_k,
            block_score,
        )

    local_score = tl.full((num_idx_heads,), 1e29, tl.float32)
    for block_id in tl.range(local_begin, valid_end):
        tl.store(
            score_row_base + block_id * stride_s_k,
            local_score,
        )

    invalid_score = tl.full(
        (num_idx_heads,),
        float("-inf"),
        tl.float32,
    )
    for block_id in tl.range(tail_begin, chunk_end):
        tl.store(
            score_row_base + block_id * stride_s_k,
            invalid_score,
        )


# ---------------------------------------------------------------------------
# Decode top-k: torch.topk on scores, then mask invalid block ids per token.
# Forced init/local blocks are already encoded in the scores.
# ---------------------------------------------------------------------------
@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.jit(do_not_specialize=["decode_query_len", "block_offset"])
def _mask_decode_topk_indices_kernel(
    ti_ptr,  # [num_idx_heads, total_q, topk] int32 in/out
    seq_lens,  # local sequence lengths inside this block shard, [num_reqs]
    global_seq_lens,  # full sequence lengths, [num_reqs]
    block_size: tl.constexpr,  # sparse block size (128)
    block_offset,
    topk: tl.constexpr,
    decode_query_len,
    stride_ti_h,
    stride_ti_b,
    stride_ti_t,
    BLOCK_SIZE_T: tl.constexpr,
):
    pid_b = tl.program_id(0)  # flattened query-token id
    pid_h = tl.program_id(1)
    req_id = pid_b // decode_query_len
    q_offset = pid_b - req_id * decode_query_len

    local_seq_len = tl.load(seq_lens + req_id)
    global_seq_len = tl.load(global_seq_lens + req_id)
    query_pos = global_seq_len - decode_query_len + q_offset
    # Full-CG padding uses zero-length request rows. Clamp to an empty
    # attention range instead of letting padded rows produce negative lengths.
    local_kv_len = tl.minimum(tl.maximum(query_pos + 1 - block_offset * block_size, 0), local_seq_len)
    num_blocks = (local_kv_len + block_size - 1) // block_size

    off_t = tl.arange(0, BLOCK_SIZE_T)
    ti_ptrs = ti_ptr + pid_h * stride_ti_h + pid_b * stride_ti_b + off_t * stride_ti_t
    store_mask = off_t < topk
    idx = tl.load(ti_ptrs, mask=store_mask, other=0)
    valid_slot = off_t < tl.minimum(topk, num_blocks)
    valid_idx = (idx >= 0) & (idx < num_blocks)
    masked_idx = tl.where(valid_slot & valid_idx, idx + block_offset, -1)
    tl.store(ti_ptrs, masked_idx.to(ti_ptr.dtype.element_ty), mask=store_mask)


# ---------------------------------------------------------------------------
# Prefill score finalization before torch.topk.
#
# A program handles one query tile and one index head. BLOCK_SIZE_Q is selected
# on the host from {8, 16, 32, 64} so the number of programs stays near a
# configurable target. Since BLOCK_SIZE_Q <= 64 and one sparse block contains
# 128 tokens, a tile can contain at most two distinct valid-block counts.
#
# Init blocks use one regular [Q, K] store. Local blocks are split into the two
# possible valid-block groups, so every store still has a scalar block base and
# regular vector addresses. The invalid tail is also written with a common
# column vector and a row mask; no per-query dynamic scatter is used.
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=["score_block_count", "base_queries", "extra_programs"],
    # A mixed decode+prefill batch slices prefix_lens out of an int32 buffer
    # at a four-byte-shifted offset, so this pointer legitimately arrives in
    # both alignment classes; keep one compiled variant for both.
    do_not_specialize_on_alignment=["prefix_lengths_ptr"],
)
def _prepare_prefill_topk_scores_kernel(
    score_ptr,
    query_start_offsets_ptr,
    prefix_lengths_ptr,
    index_head_count: tl.constexpr,
    init_block_count: tl.constexpr,
    local_block_count: tl.constexpr,
    score_block_count,
    score_head_stride,
    score_token_stride,
    score_block_stride,
    base_queries,
    extra_programs,
    sparse_block_size: tl.constexpr,
    BLOCK_SIZE_FORCE: tl.constexpr,
):
    """Applies init/local priorities with contiguous block stores."""
    query_program_id = tl.program_id(0)
    batch_head_id = tl.program_id(1)
    batch_id = batch_head_id // index_head_count
    head_id = batch_head_id % index_head_count

    # Programs are divided across each (batch, head) group. Each program owns
    # one contiguous query range; query is a scalar loop dimension, while the
    # vector dimension is always the contiguous score block dimension.
    # base_queries / extra_programs arrive as runtime values: folding the
    # per-step max_query_len into constexpr (as MAX_QUERY_LEN once was)
    # re-specialized the kernel for every chunked-prefill length.
    query_count = base_queries + tl.where(query_program_id < extra_programs, 1, 0)
    query_start = query_program_id * base_queries + tl.minimum(query_program_id, extra_programs)

    sequence_start = tl.load(query_start_offsets_ptr + batch_id)
    sequence_end = tl.load(query_start_offsets_ptr + batch_id + 1)
    query_length = sequence_end - sequence_start
    prefix_length = tl.load(prefix_lengths_ptr + batch_id)

    block_offsets = tl.arange(0, BLOCK_SIZE_FORCE)
    safe_last_block = tl.maximum(score_block_count - 1, 0)

    for query_inner in tl.range(0, query_count):
        query_offset = query_start + query_inner
        query_valid = query_offset < query_length
        safe_query_offset = tl.where(query_valid, query_offset, 0)
        token_index = sequence_start + safe_query_offset

        valid_block_count = (prefix_length + safe_query_offset + sparse_block_size) // sparse_block_size
        valid_block_count = tl.minimum(tl.maximum(valid_block_count, 0), score_block_count)
        local_start = tl.maximum(valid_block_count - local_block_count, 0)
        row_base = score_ptr + head_id * score_head_stride + token_index * score_token_stride

        if init_block_count > 0:
            init_count = tl.minimum(init_block_count, valid_block_count)
            init_block_ids = tl.minimum(block_offsets, safe_last_block)
            init_mask = query_valid & (block_offsets < init_count)
            tl.store(row_base + init_block_ids * score_block_stride, 1e30, mask=init_mask)

        if local_block_count > 0:
            local_count = valid_block_count - local_start
            local_block_ids = local_start + block_offsets
            safe_local_block_ids = tl.minimum(local_block_ids, safe_last_block)
            local_mask = query_valid & (block_offsets < local_count)
            tl.store(row_base + safe_local_block_ids * score_block_stride, 1e29, mask=local_mask)


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.jit(
    do_not_specialize_on_alignment=["prefix_lengths_ptr"],
)
def _mask_prefill_topk_indices_kernel(
    topk_indices_ptr,
    query_start_offsets_ptr,
    prefix_lengths_ptr,
    index_head_count: tl.constexpr,
    sparse_block_size: tl.constexpr,
    topk: tl.constexpr,
    index_head_stride,
    index_token_stride,
    index_topk_stride,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    """Replaces invalid prefill top-k block IDs with ``-1``."""
    query_tile_id = tl.program_id(0)
    batch_head_id = tl.program_id(1)
    batch_id = batch_head_id // index_head_count
    head_id = batch_head_id % index_head_count

    sequence_start = tl.load(query_start_offsets_ptr + batch_id)
    sequence_end = tl.load(query_start_offsets_ptr + batch_id + 1)
    query_length = sequence_end - sequence_start
    query_tile_start = query_tile_id * BLOCK_SIZE_Q
    if query_tile_start >= query_length:
        return

    query_lane_offsets = tl.arange(0, BLOCK_SIZE_Q)
    topk_lane_offsets = tl.arange(0, BLOCK_SIZE_T)
    query_offsets = query_tile_start + query_lane_offsets
    query_mask = query_offsets < query_length
    token_indices = sequence_start + query_offsets
    prefix_length = tl.load(prefix_lengths_ptr + batch_id)
    valid_block_counts = (prefix_length + query_offsets + sparse_block_size) // sparse_block_size

    index_ptrs = (
        topk_indices_ptr
        + head_id * index_head_stride
        + token_indices[:, None] * index_token_stride
        + topk_lane_offsets[None, :] * index_topk_stride
    )
    access_mask = query_mask[:, None] & (topk_lane_offsets[None, :] < topk)
    block_ids = tl.load(index_ptrs, mask=access_mask, other=0)

    valid_rank_mask = topk_lane_offsets[None, :] < tl.minimum(
        topk,
        valid_block_counts[:, None],
    )
    valid_block_mask = (block_ids >= 0) & (block_ids < valid_block_counts[:, None])
    output_block_ids = tl.where(
        valid_rank_mask & valid_block_mask,
        block_ids,
        -1,
    )
    tl.store(
        index_ptrs,
        output_block_ids.to(topk_indices_ptr.dtype.element_ty),
        mask=access_mask,
    )


# ---------------------------------------------------------------------------
# GQA block-sparse attention (paged). Main heads attend only to the selected
# blocks. BLOCK_SIZE_K == 128 so each selected block is one page.
# ---------------------------------------------------------------------------
# since prefill metadata is sliced from mixed batch metadata, seq_lens and prefix_lens
# might lose pointer alignment, which trigger Triton recompiles. we don't actually
# need pointer alignment for those tensors anyway because we do scalar load.
@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(args["gqa_group_size"]),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
        "BLOCK_SIZE_QH": lambda args: args["BLOCK_SIZE_Q"] * triton.next_power_of_2(args["gqa_group_size"]),
    }
)
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _gqa_sparse_fwd_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    k_cache_ptr,  # [num_blocks, 128, num_kv_heads, head_dim]
    v_cache_ptr,  # [num_blocks, 128, num_kv_heads, head_dim]
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens_q,
    cu_seqblocks_q,
    seq_lens,
    prefix_lens,
    gqa_group_size,
    head_dim,
    max_topk,
    num_q_loop,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_k_blk,
    stride_k_pos,
    stride_k_h,
    stride_k_d,
    stride_v_blk,
    stride_v_pos,
    stride_v_h,
    stride_v_d,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # One page, or a bounded FP4 page sub_tile.
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    USE_FP8: tl.constexpr,  # fp8 KV cache: dequantize K/V to q.dtype on load
    k_scale_ptr=None,
    v_scale_ptr=None,
    stride_ks_blk=0,
    stride_ks_pos=0,
    stride_ks_h=0,
    stride_vs_blk=0,
    stride_vs_pos=0,
    stride_vs_h=0,
    USE_A8C4: tl.constexpr = False,
    CACHE_BLOCK_SIZE: tl.constexpr = 128,
):
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b)
    q_len = tl.load(cu_seqlens_q + pid_b + 1) - q_start
    q_block_start = tl.load(cu_seqblocks_q + pid_b)
    q_block_len = tl.load(cu_seqblocks_q + pid_b + 1) - q_block_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q * num_q_loop >= q_block_len:
        return
    real_q_loop = min(num_q_loop, q_block_len - pid_q * num_q_loop)
    bt_row = block_table_ptr + pid_b * stride_bt_b
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    for j in range(real_q_loop):
        pid_q_j = pid_q * num_q_loop + j
        t_ptr_j = t_ptr + (q_block_start + pid_q_j) * stride_tn + pid_kh * stride_th
        off_t = tl.arange(0, BLOCK_SIZE_T)
        topk_idx = tl.load(t_ptr_j + off_t * stride_tk, mask=off_t < max_topk, other=-1)
        real_topk = tl.sum((topk_idx >= 0).to(tl.int32), axis=0)
        q_ptrs = tl.make_block_ptr(
            base=q_ptr + q_start * stride_qn + pid_h * stride_qh,
            shape=(q_len, gqa_group_size, head_dim),
            strides=(stride_qn, stride_qh, stride_qd),
            offsets=(pid_q_j * BLOCK_SIZE_Q, 0, 0),
            block_shape=(BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D),
            order=(2, 1, 0),
        )
        q = tl.load(q_ptrs, boundary_check=(0, 1, 2), padding_option="zero")
        if USE_A8C4:
            q = q.to(tl.bfloat16)
        off_q = (
            tl.arange(0, BLOCK_SIZE_Q)[:, None]
            + pid_q_j * BLOCK_SIZE_Q
            + prefix_len
            - tl.arange(0, BLOCK_SIZE_K)[None, :]
        )
        m_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        lse_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_SIZE_QH, BLOCK_SIZE_D), dtype=tl.float32)
        q = tl.reshape(q, BLOCK_SIZE_QH, BLOCK_SIZE_D)
        for _ in range(real_topk):
            blk = tl.load(t_ptr_j).to(tl.int32)
            t_ptr_j = t_ptr_j + stride_tk
            valid_blk = blk >= 0
            safe_blk = tl.maximum(blk, 0)
            c = safe_blk * CACHE_BLOCK_SIZE
            page = tl.load(bt_row + safe_blk, mask=valid_blk, other=-1).to(tl.int64)
            valid_page = valid_blk & (page >= 0)
            tile_end = tl.where(valid_page, tl.minimum(CACHE_BLOCK_SIZE, seq_len - c), 0)
            for tile_start in range(0, tile_end, BLOCK_SIZE_K):
                pos = c + tile_start + off_n
                pos_mask = pos < seq_len
                cache_d = off_d // 2 if USE_A8C4 else off_d
                k = tl.load(
                    k_cache_ptr
                    + page * stride_k_blk
                    + (off_n[None, :] + tile_start) * stride_k_pos
                    + pid_kh * stride_k_h
                    + cache_d[:, None] * stride_k_d,
                    mask=d_mask[:, None],
                    other=0.0,
                )
                if USE_FP8:
                    k = k.to(q.dtype)
                if USE_A8C4:
                    k_scale = tl.load(
                        k_scale_ptr
                        + page * stride_ks_blk
                        + (off_n[None, :] + tile_start) * stride_ks_pos
                        + pid_kh * stride_ks_h
                        + (off_d[:, None] // 16),
                        mask=d_mask[:, None],
                        other=0.0,
                    )
                    k = _unpack_e2m1(k, off_d[:, None], k_scale)
                qk = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
                # causal: q_abs_pos - k_off >= block_start (c)
                qk += tl.where(off_q[:, None, :] >= c + tile_start, 0, float("-inf"))
                qk = tl.reshape(qk, BLOCK_SIZE_QH, BLOCK_SIZE_K)
                qk += tl.dot(q, k) * sm_scale_log2e
                qk = tl.where(pos_mask[None, :], qk, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                active_i = m_ij > float("-inf")
                p = tl.exp2(qk - m_ij[:, None])
                p = tl.where(active_i[:, None], p, 0.0)
                l_ij = tl.sum(p, axis=1)
                acc_scale = tl.where(active_i, tl.exp2(m_i - m_ij), tl.zeros_like(m_i))
                acc_o = acc_o * acc_scale[:, None]
                v = tl.load(
                    v_cache_ptr
                    + page * stride_v_blk
                    + (off_n[:, None] + tile_start) * stride_v_pos
                    + pid_kh * stride_v_h
                    + cache_d[None, :] * stride_v_d,
                    mask=d_mask[None, :],
                    other=0.0,
                )
                if USE_FP8:
                    v = v.to(q.dtype)
                if USE_A8C4:
                    v_scale = tl.load(
                        v_scale_ptr
                        + page * stride_vs_blk
                        + (off_n[:, None] + tile_start) * stride_vs_pos
                        + pid_kh * stride_vs_h
                        + (off_d[None, :] // 16),
                        mask=d_mask[None, :],
                        other=0.0,
                    )
                    v = _unpack_e2m1(v, off_d[None, :], v_scale)
                acc_o += tl.dot(p.to(v.dtype), v)
                m_i = m_ij
                lse_next = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
                lse_i = tl.where(active_i, lse_next, lse_i)
        has_lse = lse_i > float("-inf")
        acc_o = tl.where(
            has_lse[:, None],
            acc_o * tl.exp2(m_i - lse_i)[:, None],
            tl.zeros_like(acc_o),
        )
        acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D)
        o_ptrs = tl.make_block_ptr(
            base=o_ptr + q_start * stride_on + pid_h * stride_oh,
            shape=(q_len, gqa_group_size, head_dim),
            strides=(stride_on, stride_oh, stride_od),
            offsets=(pid_q_j * BLOCK_SIZE_Q, 0, 0),
            block_shape=(BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D),
            order=(2, 1, 0),
        )
        tl.store(o_ptrs, acc_o.to(o_ptr.dtype.element_ty), boundary_check=(0, 1, 2))


# ---------------------------------------------------------------------------
# Decode kernels (split-K). Decode batches are flattened request-major, with a
# runtime query length used to map each query token back to its request metadata.
# This parallelizes over the selected top-k blocks, producing partials that the
# merge kernel combines (flash-decoding). All chunk counts depend only on shape
# constants so the grid is fixed within a cuda graph. Base-2 (exp2/log2)
# softmax matches the prefill kernel.
# ---------------------------------------------------------------------------
@triton.heuristics(
    {
        "BLOCK_SIZE_H": lambda args: max(16, triton.next_power_of_2(args["gqa_group_size"])),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
    }
)
@triton.jit(
    do_not_specialize=[
        "decode_query_len",
    ]
)
def _gqa_sparse_decode_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    k_cache_ptr,  # [num_blocks, 128, num_kv_heads, head_dim]
    v_cache_ptr,  # [num_blocks, 128, num_kv_heads, head_dim]
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # partial out: [NUM_TOPK_CHUNKS, total_q, num_heads, head_dim]
    lse_ptr,  # partial lse (log2): [NUM_TOPK_CHUNKS, total_q, num_heads]
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [num_reqs]
    max_blocks,
    total_q,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_k_blk,
    stride_k_pos,
    stride_k_h,
    stride_k_d,
    stride_v_blk,
    stride_v_pos,
    stride_v_h,
    stride_v_d,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,  # One page, or a bounded FP4 page sub_tile.
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    USE_FP8: tl.constexpr,  # fp8 KV cache: dequantize K/V to q.dtype on load
    USE_PDL: tl.constexpr,
):
    sm_scale_log2e = sm_scale * 1.4426950409
    # split-K over the topk dimension: pid(0) folds (query-token, chunk).
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bc % total_q
    pid_c = pid_bc // total_q
    req_id = pid_b // decode_query_len
    q_offset = pid_b - req_id * decode_query_len
    pid_h = pid_kh * gqa_group_size
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    seq_len = tl.load(seq_lens + req_id)
    query_pos = seq_len - decode_query_len + q_offset
    # Full-CG padding uses zero-length request rows. Clamp to an empty
    # attention range instead of letting padded rows produce negative lengths.
    kv_len = tl.maximum(query_pos + 1, 0)
    num_valid_blocks = (kv_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K

    idx_base = t_ptr + pid_kh * stride_th + pid_b * stride_tn
    off_t = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = tl.load(
        idx_base + off_t * stride_tk,
        mask=off_t < max_topk,
        other=-1,
    )
    topk_valid_blk = (topk_idx >= 0) & (topk_idx < num_valid_blocks) & (topk_idx < max_blocks)
    valid_topk = (off_t < max_topk) & topk_valid_blk
    # Keep all positions up to the last valid selected block. This skips only
    # so interleaved invalid entries remain precision-safe.
    real_topk = tl.max(tl.where(valid_topk, off_t + 1, 0), axis=0)
    chunk_size_topk = tl.maximum(
        1,
        (real_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS,
    )
    chunk_start_topk = pid_c * chunk_size_topk
    chunk_end_topk = tl.minimum(chunk_start_topk + chunk_size_topk, real_topk)

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    bt_row = block_table_ptr + req_id * stride_bt_b

    if chunk_start_topk >= chunk_end_topk:
        lse_ptrs = tl.make_block_ptr(
            base=lse_ptr + pid_c * stride_l_c + pid_b * stride_l_b + pid_h * stride_l_h,
            shape=(gqa_group_size,),
            strides=(stride_l_h,),
            offsets=(0,),
            block_shape=(BLOCK_SIZE_H,),
            order=(0,),
        )
        empty_lse = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
        tl.store(lse_ptrs, empty_lse, boundary_check=(0,))
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    q_ptrs = tl.make_block_ptr(
        base=q_ptr + pid_b * stride_qn + pid_h * stride_qh,
        shape=(gqa_group_size, head_dim),
        strides=(stride_qh, stride_qd),
        offsets=(0, 0),
        block_shape=(BLOCK_SIZE_H, BLOCK_SIZE_D),
        order=(1, 0),
    )
    q = tl.load(q_ptrs, boundary_check=(0, 1), padding_option="zero")

    cur_idx_ptr = idx_base + chunk_start_topk * stride_tk
    for _ in tl.range(chunk_start_topk, chunk_end_topk):
        blk = tl.load(cur_idx_ptr).to(tl.int32)
        cur_idx_ptr += stride_tk
        valid_blk = (blk >= 0) & (blk < num_valid_blocks) & (blk < max_blocks)
        safe_blk = tl.minimum(tl.maximum(blk, 0), max_blocks - 1)
        c = safe_blk * BLOCK_SIZE_K
        page = tl.load(bt_row + safe_blk, mask=valid_blk, other=-1).to(tl.int64)
        valid_page = valid_blk & (page >= 0)
        safe_page = tl.maximum(page, 0)
        pos = c + off_n
        pos_mask = (pos < kv_len) & valid_page
        k = tl.load(
            k_cache_ptr
            + safe_page * stride_k_blk
            + off_n[None, :] * stride_k_pos
            + pid_kh * stride_k_h
            + off_d[:, None] * stride_k_d,
            mask=d_mask[:, None],
            other=0.0,
        )
        if USE_FP8:
            k = k.to(q.dtype)
        qk = tl.dot(q, k) * sm_scale_log2e
        qk = tl.where(pos_mask[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        active_i = m_ij > float("-inf")
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(active_i[:, None], p, 0.0)
        l_ij = tl.sum(p, axis=1)
        acc_scale = tl.where(active_i, tl.exp2(m_i - m_ij), tl.zeros_like(m_i))
        acc_o = acc_o * acc_scale[:, None]
        v = tl.load(
            v_cache_ptr
            + safe_page * stride_v_blk
            + off_n[:, None] * stride_v_pos
            + pid_kh * stride_v_h
            + off_d[None, :] * stride_v_d,
            mask=d_mask[None, :],
            other=0.0,
        )
        if USE_FP8:
            v = v.to(q.dtype)
        acc_o += tl.dot(p.to(v.dtype), v)
        m_i = m_ij
        lse_next = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        lse_i = tl.where(active_i, lse_next, lse_i)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    # Empty chunks for active rows must store zero output; otherwise the merge
    # can hit 0 * NaN. All-empty padded rows may still produce NaNs in merge.
    scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), tl.zeros_like(lse_i))
    acc_o = acc_o * scale[:, None]
    o_ptrs = tl.make_block_ptr(
        base=o_ptr + pid_c * stride_o_c + pid_b * stride_o_b + pid_h * stride_o_h,
        shape=(gqa_group_size, head_dim),
        strides=(stride_o_h, stride_o_d),
        offsets=(0, 0),
        block_shape=(BLOCK_SIZE_H, BLOCK_SIZE_D),
        order=(1, 0),
    )
    tl.store(o_ptrs, acc_o.to(o_ptr.dtype.element_ty), boundary_check=(0, 1))
    lse_ptrs = tl.make_block_ptr(
        base=lse_ptr + pid_c * stride_l_c + pid_b * stride_l_b + pid_h * stride_l_h,
        shape=(gqa_group_size,),
        strides=(stride_l_h,),
        offsets=(0,),
        block_shape=(BLOCK_SIZE_H,),
        order=(0,),
    )
    tl.store(lse_ptrs, lse_i.to(lse_ptr.dtype.element_ty), boundary_check=(0,))


@triton.heuristics({"BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"])})
@triton.jit
def _merge_topk_attn_out_kernel(
    o_ptr,  # partials: [NUM_TOPK_CHUNKS, total_q, num_heads, head_dim]
    lse_ptr,  # partials (log2): [NUM_TOPK_CHUNKS, total_q, num_heads]
    out_ptr,  # merged out: [total_q, num_heads, head_dim]
    head_dim,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_out_n,
    stride_out_h,
    stride_out_d,
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_b, pid_h = tl.program_id(0), tl.program_id(1)

    # NOTE: assume seq_lens is safe to load before gdc_wait()
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    off_c = tl.arange(0, NUM_TOPK_CHUNKS)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    lse_ptrs = lse_ptr + pid_b * stride_l_b + pid_h * stride_l_h + off_c * stride_l_c
    lse = tl.load(lse_ptrs)  # empty chunks contribute -inf -> weight 0
    valid_chunk = lse > float("-inf")
    o = tl.load(
        o_ptr + off_c[:, None] * stride_o_c + pid_b * stride_o_b + pid_h * stride_o_h + off_d[None, :] * stride_o_d,
        mask=valid_chunk[:, None] & (off_d[None, :] < head_dim),
        other=0.0,
    )
    lse_max = tl.max(lse, axis=0)
    has_lse = lse_max > float("-inf")
    safe_lse_max = tl.where(has_lse, lse_max, 0.0)
    weights = tl.where(lse > float("-inf"), tl.exp2(lse - safe_lse_max), 0.0)
    denom = tl.sum(weights, axis=0)
    denom_safe = tl.where(denom > 0.0, denom, 1.0)
    o_merged = tl.sum(o * weights[:, None], axis=0) / denom_safe
    o_merged = tl.where(has_lse, o_merged, tl.zeros((BLOCK_SIZE_D,), dtype=tl.float32))
    out_ptrs = out_ptr + pid_b * stride_out_n + pid_h * stride_out_h + off_d * stride_out_d
    tl.store(out_ptrs, o_merged.to(out_ptr.dtype.element_ty), mask=off_d < head_dim)


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------
def _copy_topk_indices(
    raw_indices: torch.Tensor,
    requested_topk: int,
    output: torch.Tensor | None,
) -> torch.Tensor:
    """Copies top-k indices into an int32 result and pads missing slots."""
    head_count, total_query_tokens, selected_count = raw_indices.shape
    if output is None and selected_count == requested_topk:
        return raw_indices.to(torch.int32)

    if output is None:
        result = torch.empty(
            (head_count, total_query_tokens, requested_topk),
            dtype=torch.int32,
            device=raw_indices.device,
        )
    else:
        result = output[:, :total_query_tokens, :requested_topk]

    if selected_count < requested_topk:
        result.fill_(-1)
    result[..., :selected_count].copy_(raw_indices)
    return result


def _copy_topk_values(
    raw_values: torch.Tensor,
    requested_topk: int,
) -> torch.Tensor:
    """Copies top-k scores into an fp32 result and pads missing slots."""
    head_count, total_query_tokens, selected_count = raw_values.shape
    if selected_count == requested_topk:
        return raw_values

    result = torch.empty(
        (head_count, total_query_tokens, requested_topk),
        dtype=raw_values.dtype,
        device=raw_values.device,
    )
    result.fill_(float("-inf"))
    result[..., :selected_count].copy_(raw_values)
    return result


@torch.no_grad()
def minimax_m3_index_score(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    num_kv_heads: int,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Computes one block score for every visible prefill KV block.

    ``sm_scale`` is accepted for API compatibility. A positive global scale
    does not change block ordering, so this score-only path intentionally omits
    it.
    """
    del sm_scale
    index_kv_cache = _as_triton_index_kv_cache(index_kv_cache)
    total_query_tokens, index_head_count, head_dim = idx_q.shape
    assert index_head_count == num_kv_heads, "M3 requires num_idx_heads == num_kv_heads"

    batch_size = cu_seqlens_q.shape[0] - 1
    max_block_count = triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE)
    score_block_stride = round_up(
        max_block_count,
        SCORE_BLOCK_STRIDE_ALIGNMENT,
    )
    score = torch.full(
        (index_head_count, total_query_tokens, score_block_stride),
        float("-inf"),
        dtype=torch.float32,
        device=idx_q.device,
    )

    score_grid = (
        triton.cdiv(max_query_len, PREFILL_SCORE_QUERY_TILE_SIZE),
        batch_size * index_head_count,
    )
    _prefill_index_score_kernel[score_grid](
        idx_q,
        index_kv_cache,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        index_head_count,
        head_dim,
        idx_q.stride(0),
        idx_q.stride(1),
        idx_q.stride(2),
        index_kv_cache.stride(0),
        index_kv_cache.stride(1),
        index_kv_cache.stride(2),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=PREFILL_SCORE_QUERY_TILE_SIZE,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
    )
    return score


class _PrefillPrepareKernelOwner(AscendTritonJitKernel["_PrefillPrepareKernelOwner.CompileKey"]):
    """JIT-warmup owner of the prefill prepare kernel.

    After the constexpr fold became runtime base/extra arguments, the
    kernel's whole constexpr set is pinned by the model config, so every
    deployment compiles exactly one variant. The score stride classes are
    shape-stable: the contiguous ``[heads, total_q, 16-div]`` fp32 buffer
    keeps stride(2) at 1 and the outer strides 16-divisible for any batch.
    """

    kernel = _prepare_prefill_topk_scores_kernel

    @dataclass(frozen=True)
    class CompileKey:
        index_head_count: int
        init_block_count: int
        local_block_count: int
        sparse_block_size: int
        block_size_force: int
        head_stride_rep: int
        token_stride_rep: int
        block_stride_rep: int

    def dispatch(
        self,
        *,
        index_head_count: int,
        init_block_count: int,
        local_block_count: int,
        sparse_block_size: int,
        block_size_force: int,
        head_stride_rep: int,
        token_stride_rep: int,
        block_stride_rep: int,
    ) -> "_PrefillPrepareKernelOwner.CompileKey":
        return self.CompileKey(
            index_head_count=int(index_head_count),
            init_block_count=int(init_block_count),
            local_block_count=int(local_block_count),
            sparse_block_size=int(sparse_block_size),
            block_size_force=int(block_size_force),
            head_stride_rep=int(head_stride_rep),
            token_stride_rep=int(token_stride_rep),
            block_stride_rep=int(block_stride_rep),
        )

    def get_warmup_keys(
        self,
        *,
        num_index_heads: int,
        init_blocks: int,
        local_blocks: int,
        sparse_block_size: int,
    ) -> list["_PrefillPrepareKernelOwner.CompileKey"]:
        # The whole constexpr set is pinned by the startup configuration, so
        # each registration expands to exactly one key.
        return self._trace_dispatch(self.dispatch)(
            index_head_count=int(num_index_heads),
            init_block_count=int(init_blocks),
            local_block_count=int(local_blocks),
            sparse_block_size=int(sparse_block_size),
            block_size_force=triton.next_power_of_2(max(1, int(init_blocks), int(local_blocks))),
            head_stride_rep=16,
            token_stride_rep=16,
            block_stride_rep=1,
        )

    def warmup_inputs(self, compile_key: "_PrefillPrepareKernelOwner.CompileKey") -> dict[str, Any]:
        # Kernels are compiled, never launched, during warmup: shapes only
        # feed the specialization, so minimal sizes suffice.
        return dict(
            score=TritonWarmupTensor(
                torch.float32,
                shape=(1, 1, 16),
                strides=(compile_key.head_stride_rep, compile_key.token_stride_rep, compile_key.block_stride_rep),
            ),
            cu_seqlens_q=TritonWarmupTensor(torch.int32, shape=(2,)),
            prefix_lens=TritonWarmupTensor(torch.int32, shape=(1,)),
            index_head_count=compile_key.index_head_count,
            init_block_count=compile_key.init_block_count,
            local_block_count=compile_key.local_block_count,
            score_block_count=16,
            base_queries=1,
            extra_programs=0,
            sparse_block_size=compile_key.sparse_block_size,
            block_size_force=compile_key.block_size_force,
            grid=(1, 1),
        )

    @kernel_launcher
    def __call__(
        self,
        score: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        index_head_count: int,
        init_block_count: int,
        local_block_count: int,
        score_block_count: int,
        base_queries: int,
        extra_programs: int,
        sparse_block_size: int,
        block_size_force: int,
        grid: tuple[int, int],
    ) -> LaunchSpec:
        return (grid,), dict(
            score_ptr=score,
            query_start_offsets_ptr=cu_seqlens_q,
            prefix_lengths_ptr=prefix_lens,
            index_head_count=int(index_head_count),
            init_block_count=int(init_block_count),
            local_block_count=int(local_block_count),
            score_block_count=int(score_block_count),
            score_head_stride=score.stride(0),
            score_token_stride=score.stride(1),
            score_block_stride=score.stride(2),
            base_queries=int(base_queries),
            extra_programs=int(extra_programs),
            sparse_block_size=int(sparse_block_size),
            BLOCK_SIZE_FORCE=int(block_size_force),
        )


_MINIMAX_M3_PREFILL_PREPARE_KERNEL = _PrefillPrepareKernelOwner()


def register_minimax_m3_prefill_prepare_warmup(
    *,
    num_index_heads: int,
    init_blocks: int,
    local_blocks: int,
    sparse_block_size: int,
) -> bool:
    """Register the prefill prepare kernel for JIT warmup before capture.

    Callers run this inside an open registry window once the model config is
    final; see ``kernel_warmup`` for the activation site.
    """
    _MINIMAX_M3_PREFILL_PREPARE_KERNEL.register_warmup(
        num_index_heads=int(num_index_heads),
        init_blocks=int(init_blocks),
        local_blocks=int(local_blocks),
        sparse_block_size=int(sparse_block_size),
    )
    return True


@torch.no_grad()
def minimax_m3_index_topk(
    score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finalizes prefill scores and returns zero-based block IDs."""
    assert topk > 0
    index_head_count, total_query_tokens, score_block_count = score.shape
    batch_size = cu_seqlens_q.shape[0] - 1

    force_tile_size = triton.next_power_of_2(max(1, init_blocks, local_blocks))
    batch_head_count = max(1, batch_size * index_head_count)
    detected_vectorcore_count = _detected_vectorcore_count()
    target_program_count = (
        detected_vectorcore_count if detected_vectorcore_count > 0 else PREFILL_PREPARE_FALLBACK_VECTORCORE_COUNT
    )
    programs_per_batch_head = max(1, triton.cdiv(target_program_count, batch_head_count))
    programs_per_batch_head = min(programs_per_batch_head, max(1, max_query_len))
    prepare_grid = (programs_per_batch_head, batch_head_count)
    capped_query_len = max(1, max_query_len)
    _MINIMAX_M3_PREFILL_PREPARE_KERNEL(
        score=score,
        cu_seqlens_q=cu_seqlens_q,
        prefix_lens=prefix_lens,
        index_head_count=index_head_count,
        init_block_count=init_blocks,
        local_block_count=local_blocks,
        score_block_count=score_block_count,
        # Host-side query partition, replacing the constexpr fold so varying
        # chunked-prefill lengths reuse one compiled kernel.
        base_queries=capped_query_len // programs_per_batch_head,
        extra_programs=capped_query_len % programs_per_batch_head,
        sparse_block_size=SPARSE_BLOCK_SIZE,
        block_size_force=force_tile_size,
        grid=prepare_grid,
    )

    total_query_rows = max(1, max_query_len * batch_size * index_head_count)
    required_query_tile_size = triton.cdiv(total_query_rows, 128)
    base_query_tile_size = min(64, triton.next_power_of_2(required_query_tile_size))

    selected_count = min(topk, score_block_count)
    score_rows = score[:, :total_query_tokens, :score_block_count]
    raw_indices = torch.topk(
        score_rows,
        k=selected_count,
        dim=-1,
    ).indices
    topk_indices = _copy_topk_indices(raw_indices, topk, out)

    topk_tile_size = triton.next_power_of_2(max(1, topk))
    mask_tile_limit = max(1, 2048 // topk_tile_size)
    mask_query_tile_size = min(
        base_query_tile_size,
        1 << (mask_tile_limit.bit_length() - 1),
    )
    mask_grid = (
        triton.cdiv(max_query_len, mask_query_tile_size),
        batch_size * index_head_count,
    )
    _mask_prefill_topk_indices_kernel[mask_grid](
        topk_indices,
        cu_seqlens_q,
        prefix_lens,
        index_head_count,
        SPARSE_BLOCK_SIZE,
        topk,
        topk_indices.stride(0),
        topk_indices.stride(1),
        topk_indices.stride(2),
        BLOCK_SIZE_Q=mask_query_tile_size,
    )
    return topk_indices


@torch.no_grad()
def minimax_m3_index_decode(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    decode_query_len: int,
    max_decode_query_len: int | None = None,
    out: torch.Tensor | None = None,
    sm_scale: float | None = None,
    block_offset: int = 0,
    block_count: int | None = None,
    global_seq_lens: torch.Tensor | None = None,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Computes decode block scores and returns zero-based top-k block IDs.

    ``sm_scale`` is accepted for API compatibility and intentionally omitted
    because this score-only path consumes block ordering.
    """
    index_kv_cache = _as_triton_index_kv_cache(index_kv_cache)
    assert topk > 0
    total_query_tokens, index_head_count, head_dim = idx_q.shape
    assert index_head_count == num_kv_heads, "M3 requires num_idx_heads == num_kv_heads"

    if max_decode_query_len is None:
        max_decode_query_len = decode_query_len
    assert decode_query_len <= max_decode_query_len

    request_count = seq_lens.shape[0]
    assert total_query_tokens == request_count * decode_query_len
    if global_seq_lens is None:
        global_seq_lens = seq_lens
    assert global_seq_lens.shape[0] == request_count

    global_max_block_count = triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE)
    if block_count is None:
        max_block_count = global_max_block_count
    else:
        max_block_count = max(0, min(block_count, global_max_block_count - block_offset))
    score_block_stride = round_up(
        max_block_count,
        SCORE_BLOCK_STRIDE_ALIGNMENT,
    )
    score = torch.empty(
        (index_head_count, total_query_tokens, score_block_stride),
        dtype=torch.float32,
        device=idx_q.device,
    )
    detected_aicore_count = _detected_aicore_count()
    target_program_count = detected_aicore_count if detected_aicore_count > 0 else DECODE_SCORE_FALLBACK_PROGRAM_COUNT
    num_kv_chunks = triton.cdiv(
        target_program_count,
        max(1, total_query_tokens),
    )
    num_kv_chunks = max(
        1,
        min(
            num_kv_chunks,
            DECODE_SCORE_MAX_CHUNK_COUNT,
            score_block_stride,
        ),
    )

    _decode_index_score_kernel[(total_query_tokens, num_kv_chunks)](
        idx_q,
        index_kv_cache,
        score,
        block_table,
        seq_lens,
        global_seq_lens,
        index_head_count,
        head_dim,
        block_offset,
        decode_query_len,
        init_blocks,
        local_blocks,
        idx_q.stride(0),
        idx_q.stride(1),
        idx_q.stride(2),
        index_kv_cache.stride(0),
        index_kv_cache.stride(1),
        index_kv_cache.stride(2),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        SCORE_BLOCK_COUNT=score_block_stride,
        NUM_CHUNKS=num_kv_chunks,
    )

    selected_count = min(topk, max_block_count)
    score_rows = score[:, :total_query_tokens, :max_block_count]
    raw_values, raw_indices = torch.topk(
        score_rows,
        k=selected_count,
        dim=-1,
    )
    topk_indices = _copy_topk_indices(raw_indices, topk, out)
    topk_scores = _copy_topk_values(raw_values, topk) if return_scores else None

    _mask_decode_topk_indices_kernel[(total_query_tokens, index_head_count)](
        topk_indices,
        seq_lens,
        global_seq_lens,
        SPARSE_BLOCK_SIZE,
        block_offset,
        topk,
        decode_query_len,
        topk_indices.stride(0),
        topk_indices.stride(1),
        topk_indices.stride(2),
    )
    if return_scores:
        assert topk_scores is not None
        topk_scores = torch.where(topk_indices >= 0, topk_scores, float("-inf"))
        return topk_indices, topk_scores
    return topk_indices


@torch.no_grad()
def minimax_m3_sparse_attn(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [batch, max_blocks]
    cu_seqlens_q: torch.Tensor,  # [batch+1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    *,
    dequant_scale: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """GQA block-sparse attention over the selected blocks. block_size_q == 1."""
    k_cache, v_cache = _split_triton_main_kv_cache(kv_cache)
    total_q, num_heads, head_dim = q.shape
    batch = cu_seqlens_q.shape[0] - 1
    topk = topk_idx.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    use_fp8 = k_cache.dtype in _FP8_DTYPES or v_cache.dtype in _FP8_DTYPES
    packed_kwargs = {}
    if dequant_scale is not None:
        k_scale, v_scale = dequant_scale
        if (
            k_cache.dtype != torch.uint8
            or v_cache.dtype != torch.uint8
            or head_dim != 128
            or k_cache.shape[-1] != head_dim // 2
            or k_scale.shape != (*k_cache.shape[:-1], head_dim // 16)
            or v_scale.shape != k_scale.shape
            or k_scale.dtype != torch.bfloat16
            or v_scale.dtype != torch.bfloat16
            or k_scale.stride(-1) != 1
            or v_scale.stride(-1) != 1
        ):
            raise ValueError("Compact prefill requires D128 packed E2M1 K/V and BF16 group-16 scales")
        packed_kwargs = dict(
            k_scale_ptr=k_scale,
            v_scale_ptr=v_scale,
            stride_ks_blk=k_scale.stride(0),
            stride_ks_pos=k_scale.stride(1),
            stride_ks_h=k_scale.stride(2),
            stride_vs_blk=v_scale.stride(0),
            stride_vs_pos=v_scale.stride(1),
            stride_vs_h=v_scale.stride(2),
            USE_A8C4=True,
        )
    grid = (max_query_len, num_kv_heads, batch)
    _gqa_sparse_fwd_kernel[grid](
        q,
        k_cache,
        v_cache,
        topk_idx,
        output,
        block_table,
        cu_seqlens_q,
        cu_seqlens_q,  # cu_seqblocks_q == cu_seqlens_q when block_size_q == 1
        seq_lens,
        prefix_lens,
        gqa_group_size,
        head_dim,
        topk,
        1,  # num_q_loop
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=1,
        BLOCK_SIZE_K=32 if dequant_scale is not None else SPARSE_BLOCK_SIZE,
        USE_FP8=use_fp8,
        **packed_kwargs,
        **_sparse_attn_num_stages_kwarg(),
    )


@torch.no_grad()
def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [num_reqs, max_blocks]
    seq_lens: torch.Tensor,  # [num_reqs] int32
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    decode_query_len: int,
) -> None:
    """GQA block-sparse attention for decode (split-K over the top-k blocks)."""
    k_cache, v_cache = _split_triton_main_kv_cache(kv_cache)
    total_q, num_heads, head_dim = q.shape
    assert total_q == seq_lens.shape[0] * decode_query_len
    max_topk = topk_idx.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    use_fp8 = k_cache.dtype in _FP8_DTYPES or v_cache.dtype in _FP8_DTYPES
    use_pdl = _is_arch_support_pdl()
    # `launch_pdl` is a Triton runtime kwarg only some backends accept (CUDA
    # SM9+); this ROCm Triton rejects it even when False ("Keyword argument
    # launch_pdl was specified but unrecognised"). Only pass it when PDL is
    # actually supported -- on ROCm use_pdl is always False, so it's omitted.
    pdl_launch = {"launch_pdl": True} if use_pdl else {}
    # split-K over the selected blocks; keep enough programs for small decode
    # batches without regressing long-context sparse decode.
    TARGET_GRID = 64
    MAX_TOPK_CHUNKS = 4
    target = max(
        1,
        min(
            max_topk,
            MAX_TOPK_CHUNKS,
            TARGET_GRID // max(1, total_q * num_kv_heads),
        ),
    )
    num_topk_chunks = 1 << (target.bit_length() - 1)
    o_partial = torch.empty(
        num_topk_chunks,
        total_q,
        num_heads,
        head_dim,
        dtype=q.dtype,
        device=q.device,
    )
    lse_partial = torch.empty(num_topk_chunks, total_q, num_heads, dtype=torch.float32, device=q.device)
    grid = (total_q * num_topk_chunks, num_kv_heads)
    _gqa_sparse_decode_kernel[grid](
        q,
        k_cache,
        v_cache,
        topk_idx,
        o_partial,
        lse_partial,
        block_table,
        seq_lens,
        block_table.shape[-1],
        total_q,
        gqa_group_size,
        head_dim,
        max_topk,
        sm_scale,
        decode_query_len,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        NUM_TOPK_CHUNKS=num_topk_chunks,
        USE_FP8=use_fp8,
        USE_PDL=use_pdl,
        **_sparse_attn_num_stages_kwarg(),
        **pdl_launch,
    )

    merge_grid = (total_q, num_heads)
    _merge_topk_attn_out_kernel[merge_grid](
        o_partial,
        lse_partial,
        output,
        head_dim,
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        NUM_TOPK_CHUNKS=num_topk_chunks,
        USE_PDL=use_pdl,
        **pdl_launch,
    )
