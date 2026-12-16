#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import math

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

_MIN_PAIR_ITERATIONS = 12  # B3-derived workload threshold, not a universal optimum.
_UB_BYTES_MIN = 64 * 1024
_UB_BYTES_MAX = 1024 * 1024
_M4_MAX_KV_HEADS = 2
_M4_SCREEN_CAP_BYTES = 192 * 1024
_M2_PERF_MAX_HEAD_SIZE = 256  # Empirical performance domain, not a hardware limit.


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QKV RoPE positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QKV RoPE positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QKV rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QKV direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QKV RoPE positions, rotary cache and input must share a device")


@triton.jit
def _rms_norm(values, weight, bias, eps, head_size: tl.constexpr, n_heads: tl.constexpr, has_bias: tl.constexpr):
    squares = values * values
    variances = tl.sum(squares, axis=1) / head_size
    reciprocal_std = (1 / tl.sqrt(variances + eps)).reshape(n_heads, 1)
    normalized = values * reciprocal_std
    normalized = normalized * weight
    if has_bias:
        normalized = normalized + bias
    return normalized


@triton.jit
def _rotate_half(values, cos, sin, n_heads: tl.constexpr, half_rope_dim: tl.constexpr):
    x1 = extract_slice(values, offsets=(0, 0), sizes=(n_heads, half_rope_dim), strides=(1, 1))
    x2 = extract_slice(values, offsets=(0, half_rope_dim), sizes=(n_heads, half_rope_dim), strides=(1, 1))
    rotated = insert_slice(values, x1 * cos - x2 * sin, offsets=(0, 0), sizes=(n_heads, half_rope_dim), strides=(1, 1))
    rotated = insert_slice(
        rotated, x2 * cos + x1 * sin, offsets=(0, half_rope_dim), sizes=(n_heads, half_rope_dim), strides=(1, 1)
    )
    return rotated


@triton.jit
def _direct_plane_offsets(
    cos_sin_ptr, positions_ptr, token, position_stride_token, position_stride_axis, cache_rows, cache_stride
):
    position_row = positions_ptr + token * position_stride_token
    t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), cache_rows - 1)
    h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), cache_rows - 1)
    w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis.to(tl.int64)), 0), cache_rows - 1)
    t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * cache_stride
    h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * cache_stride
    w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * cache_stride
    return t_cos_offset, h_cos_offset, w_cos_offset


@triton.jit
def _process_single_row(
    in_qkv_ptr,
    cos_sin_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    q_rmsnorm_weight,
    k_rmsnorm_weight,
    q_bias,
    k_bias,
    task,
    num_tokens,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    has_bias: tl.constexpr,
    is_interleaved: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope_dim: tl.constexpr,
    gate_size: tl.constexpr,
    HEAD_GROUPED: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_stride,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
):
    # A task is a token row, or a token/head pair for the grouped specialization.
    # Promote the token row before stride multiplication to avoid int32 overflow.
    if HEAD_GROUPED:
        local_q_heads: tl.constexpr = 1
        local_kv_heads: tl.constexpr = 1
    else:
        local_q_heads: tl.constexpr = num_q_heads  # type: ignore[no-redef]
        local_kv_heads: tl.constexpr = num_kv_heads  # type: ignore[no-redef]
    if HEAD_GROUPED:
        token = (task // max(num_q_heads, num_kv_heads)).to(tl.int64)
        head = task % max(num_q_heads, num_kv_heads)
        q_valid = head < num_q_heads
        kv_valid = head < num_kv_heads
        row = in_qkv_ptr + token * (q_size + gate_size + 2 * kv_size)
        in_q_gate_tensor = (
            tl.load(
                row + head * (2 * head_size) + tl.arange(0, 2 * head_size),
                mask=q_valid,
                other=0,
            )
            .to(tl.float32)
            .reshape(1, 2 * head_size)
        )
        in_q_tensor = extract_slice(
            in_q_gate_tensor,
            offsets=(0, 0),
            sizes=(1, head_size),
            strides=(1, 1),
        )
        in_gate_tensor = extract_slice(
            in_q_gate_tensor,
            offsets=(0, head_size),
            sizes=(1, head_size),
            strides=(1, 1),
        ).reshape(head_size)
        in_k_tensor = (
            tl.load(
                row + q_size + gate_size + head * head_size + tl.arange(0, head_size),
                mask=kv_valid,
                other=0,
            )
            .to(tl.float32)
            .reshape(1, head_size)
        )
        in_v_tensor = tl.load(
            row + q_size + gate_size + kv_size + head * head_size + tl.arange(0, head_size),
            mask=kv_valid,
            other=0,
        )
    else:
        token = task.to(tl.int64)
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + token * (q_size + gate_size + 2 * kv_size)
        if gate_size > 0:
            in_q_gate_tensor = (
                tl.load(in_q_offset + tl.arange(0, q_size + gate_size))
                .to(tl.float32)
                .reshape(num_q_heads, head_size * 2)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(num_q_heads, head_size),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, head_size),
                sizes=(num_q_heads, head_size),
                strides=(1, 1),
            ).reshape(q_size)
        else:
            in_q_tensor = tl.load(in_q_offset + tl.arange(0, q_size)).to(tl.float32).reshape(num_q_heads, head_size)

        # k
        in_k_offset = in_q_offset + q_size + gate_size
        in_k_tensor = tl.load(in_k_offset + tl.arange(0, kv_size)).to(tl.float32).reshape(num_kv_heads, head_size)
        # v
        in_v_offset = in_k_offset + kv_size
        in_v_tensor = tl.load(in_v_offset + tl.arange(0, kv_size))

    # cos, sin
    cos_offsets = tl.arange(0, half_rope_dim)
    if is_interleaved:
        h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
        w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
        t_mask = ~(h_mask | w_mask)
    else:
        t_mask = cos_offsets < mrope_section_t
        h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
        w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
            cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
        )

    if GATHER_CACHE:
        t_cos_offset, h_cos_offset, w_cos_offset = _direct_plane_offsets(
            cos_sin_ptr,
            positions_ptr,
            token,
            position_stride_token,
            position_stride_axis,
            cache_rows,
            cache_stride,
        )
    else:
        t_cos_offset = cos_sin_ptr + token * rope_dim
        plane_stride = num_tokens.to(tl.int64) * rope_dim
        h_cos_offset = t_cos_offset + plane_stride
        w_cos_offset = h_cos_offset + plane_stride

    # Read each cache row once, then select its contribution to each axis.
    rope_offsets = tl.arange(0, rope_dim)
    t_row = tl.load(t_cos_offset + rope_offsets)
    h_row = tl.load(h_cos_offset + rope_offsets)
    w_row = tl.load(w_cos_offset + rope_offsets)
    t_cos_raw = extract_slice(t_row, offsets=(0,), sizes=(half_rope_dim,), strides=(1,))
    h_cos_raw = extract_slice(h_row, offsets=(0,), sizes=(half_rope_dim,), strides=(1,))
    w_cos_raw = extract_slice(w_row, offsets=(0,), sizes=(half_rope_dim,), strides=(1,))
    t_sin_raw = extract_slice(t_row, offsets=(half_rope_dim,), sizes=(half_rope_dim,), strides=(1,))
    h_sin_raw = extract_slice(h_row, offsets=(half_rope_dim,), sizes=(half_rope_dim,), strides=(1,))
    w_sin_raw = extract_slice(w_row, offsets=(half_rope_dim,), sizes=(half_rope_dim,), strides=(1,))
    cos_half = (tl.where(t_mask, t_cos_raw, 0) + tl.where(h_mask, h_cos_raw, 0) + tl.where(w_mask, w_cos_raw, 0)).to(
        tl.float32
    )
    sin_half = (tl.where(t_mask, t_sin_raw, 0) + tl.where(h_mask, h_sin_raw, 0) + tl.where(w_mask, w_sin_raw, 0)).to(
        tl.float32
    )
    ## compute ##
    q_normalized = _rms_norm(in_q_tensor, q_rmsnorm_weight, q_bias, eps, head_size, local_q_heads, has_bias)
    k_normalized = _rms_norm(in_k_tensor, k_rmsnorm_weight, k_bias, eps, head_size, local_kv_heads, has_bias)
    roped_q = _rotate_half(q_normalized, cos_half, sin_half, local_q_heads, half_rope_dim)
    roped_k = _rotate_half(k_normalized, cos_half, sin_half, local_kv_heads, half_rope_dim)

    q_normalized = roped_q
    k_normalized = roped_k

    if HEAD_GROUPED:
        tl.store(
            out_q_ptr + token * q_size + head * head_size + tl.arange(0, head_size),
            q_normalized.reshape(head_size),
            mask=q_valid,
        )
        tl.store(
            out_k_ptr + token * kv_size + head * head_size + tl.arange(0, head_size),
            k_normalized.reshape(head_size),
            mask=kv_valid,
        )
        tl.store(
            out_v_ptr + token * kv_size + head * head_size + tl.arange(0, head_size),
            in_v_tensor,
            mask=kv_valid,
        )
        tl.store(
            out_gate_ptr + token * gate_size + head * head_size + tl.arange(0, head_size),
            in_gate_tensor,
            mask=q_valid,
        )
    else:
        ## store ##
        # out_q
        out_q_offset = out_q_ptr + token * q_size
        out_q_indices = tl.arange(0, q_size)
        tl.store(out_q_offset + out_q_indices, q_normalized.reshape(q_size))

        # out_k
        out_k_offset = out_k_ptr + token * kv_size
        out_k_indices = tl.arange(0, kv_size)
        tl.store(out_k_offset + out_k_indices, k_normalized.reshape(kv_size))

        # out_v
        out_v_offset = out_v_ptr + token * kv_size
        tl.store(out_v_offset + tl.arange(0, kv_size), in_v_tensor)

        # out_gate
        if gate_size > 0:
            out_gate_offset = out_gate_ptr + token * gate_size
            tl.store(out_gate_offset + tl.arange(0, gate_size), in_gate_tensor)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "position_stride_axis",
        "position_stride_token",
        "cache_stride",
        "cache_rows",
    ]
)
def split_qkv_rmsnorm_mrope_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    has_bias: tl.constexpr,
    is_interleaved: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope_dim: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    gate_size: tl.constexpr,
    BLOCK_M: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_stride,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
    HEAD_GROUPED: tl.constexpr = False,
    WEIGHT_OFFSET: tl.constexpr = 0.0,
):
    tl.static_assert((BLOCK_M == 1 or BLOCK_M == 2) or BLOCK_M == 4, "BLOCK_M must be 1, 2 or experimental 4")
    tl.static_assert(not HEAD_GROUPED or BLOCK_M == 1, "grouped tasks require M1")
    # Keep partition prefixes and every bulk/tail row address in int64.
    block_idx = tl.program_id(0).to(tl.int64)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core.to(tl.int64) * front_core_num
            + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, head_size))
    k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, head_size))

    if WEIGHT_OFFSET != 0.0 or GATHER_CACHE:
        # Match (1 + weight) in the parameter dtype, including BF16 rounding.
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            q_rmsnorm_weight.dtype
        )
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            k_rmsnorm_weight.dtype
        )

    if has_bias:
        q_bias = tl.load(q_bias_ptr + tl.arange(0, head_size))
        k_bias = tl.load(k_bias_ptr + tl.arange(0, head_size))
    else:
        q_bias = None
        k_bias = None

    if BLOCK_M == 1:
        for index in range(loop_num):
            _process_single_row(
                in_qkv_ptr,
                cos_sin_ptr,
                out_q_ptr,
                out_k_ptr,
                out_v_ptr,
                out_gate_ptr,
                q_rmsnorm_weight,
                k_rmsnorm_weight,
                q_bias,
                k_bias,
                block_offset + index,
                num_tokens,
                mrope_section_t,
                mrope_section_h,
                mrope_section_w,
                num_q_heads,
                num_kv_heads,
                head_size,
                q_size,
                kv_size,
                eps,
                has_bias,
                is_interleaved,
                rope_dim,
                half_rope_dim,
                gate_size,
                HEAD_GROUPED,
                positions_ptr,
                position_stride_axis,
                position_stride_token,
                cache_stride,
                cache_rows,
                GATHER_CACHE,
            )
    elif BLOCK_M == 2 or BLOCK_M == 4:
        # Reuse the bounded-head body and independent single-row remainder.
        num_blocks = loop_num // BLOCK_M
        n_tail = loop_num - num_blocks * BLOCK_M
        NK: tl.constexpr = BLOCK_M * num_kv_heads
        # Constexpr selection uses AnnAssign first-definitions inside each
        # static-if branch: a plain re-assignment of a tl.constexpr name
        # demotes it to a scalar tensor on Triton-Ascend 3.2.1 and breaks
        # the constexpr shape contract of the tl.arange/reshape uses below.
        # BLOCK_H_Q = min(num_q_heads, 12)
        if num_q_heads < 12:
            BLOCK_H_Q: tl.constexpr = num_q_heads
        else:
            BLOCK_H_Q: tl.constexpr = 12  # type: ignore[no-redef]
        # Internal M2 calls require whole Q-head tiles, including tail-only work.
        tl.static_assert(num_q_heads % BLOCK_H_Q == 0, "M2 requires complete Q-head tiles")
        # Per-head GM slot width inside the q(+gate) segment of each row:
        # [q_h | gate_h] = head_size * 2 with gate, [q_h] = head_size without.
        if gate_size == 0:
            HEAD_SLOT: tl.constexpr = head_size
        else:
            HEAD_SLOT: tl.constexpr = head_size * 2  # type: ignore[no-redef]
        NQ_TILE: tl.constexpr = BLOCK_M * BLOCK_H_Q
        N_FULL_TILES: tl.constexpr = num_q_heads // BLOCK_H_Q
        # Each bulk block is complete; the independent single-row path handles remainders.
        for index in range(num_blocks):
            ## load ##
            tok = index * BLOCK_M + tl.arange(0, BLOCK_M)
            rows = (block_offset + tok)[:, None]
            row_stride = q_size + gate_size + 2 * kv_size

            # Select each dimension from the same three full coefficient rows.
            cos_offsets = tl.arange(0, half_rope_dim)
            if is_interleaved:
                h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
                w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
                t_mask = ~(h_mask | w_mask)
            else:
                t_mask = cos_offsets < mrope_section_t
                h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
                w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
                    cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
                )

            if GATHER_CACHE:
                position_row = positions_ptr + rows * position_stride_token
                t_pos = tl.load(position_row)
                h_pos = tl.load(position_row + position_stride_axis)
                w_pos = tl.load(position_row + 2 * position_stride_axis.to(tl.int64))
                t_offset = tl.minimum(tl.maximum(t_pos, 0), cache_rows - 1).to(tl.int64) * cache_stride
                h_offset = tl.minimum(tl.maximum(h_pos, 0), cache_rows - 1).to(tl.int64) * cache_stride
                w_offset = tl.minimum(tl.maximum(w_pos, 0), cache_rows - 1).to(tl.int64) * cache_stride

            else:
                t_offset = rows * rope_dim
                plane_stride = num_tokens.to(tl.int64) * rope_dim
                h_offset = t_offset + plane_stride
                w_offset = h_offset + plane_stride

            # Complete blocks contain only valid rows; the single-row path handles remainders.
            rope_offsets = tl.arange(0, rope_dim)
            t_coeff_tile = tl.load(cos_sin_ptr + t_offset + rope_offsets[None, :])
            h_coeff_tile = tl.load(cos_sin_ptr + h_offset + rope_offsets[None, :])
            w_coeff_tile = tl.load(cos_sin_ptr + w_offset + rope_offsets[None, :])

            t_cos_raw = extract_slice(t_coeff_tile, offsets=(0, 0), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1))
            h_cos_raw = extract_slice(h_coeff_tile, offsets=(0, 0), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1))
            w_cos_raw = extract_slice(w_coeff_tile, offsets=(0, 0), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1))
            t_sin_raw = extract_slice(
                t_coeff_tile, offsets=(0, half_rope_dim), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1)
            )
            h_sin_raw = extract_slice(
                h_coeff_tile, offsets=(0, half_rope_dim), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1)
            )
            w_sin_raw = extract_slice(
                w_coeff_tile, offsets=(0, half_rope_dim), sizes=(BLOCK_M, half_rope_dim), strides=(1, 1)
            )
            t_cos_tensor = tl.where(t_mask[None, :], t_cos_raw, 0)
            h_cos_tensor = tl.where(h_mask[None, :], h_cos_raw, 0)
            w_cos_tensor = tl.where(w_mask[None, :], w_cos_raw, 0)
            t_sin_tensor = tl.where(t_mask[None, :], t_sin_raw, 0)
            h_sin_tensor = tl.where(h_mask[None, :], h_sin_raw, 0)
            w_sin_tensor = tl.where(w_mask[None, :], w_sin_raw, 0)

            cos_half = (t_cos_tensor + h_cos_tensor + w_cos_tensor).to(tl.float32)
            sin_half = (t_sin_tensor + h_sin_tensor + w_sin_tensor).to(tl.float32)

            ## Q/Gate complete row blocks and full head tiles ##
            for h_tile in range(N_FULL_TILES):
                tile_cols = tl.arange(0, BLOCK_H_Q * HEAD_SLOT)
                in_q_gate_tile = tl.load(
                    in_qkv_ptr + rows * row_stride + h_tile * BLOCK_H_Q * HEAD_SLOT + tile_cols[None, :],
                )
                if gate_size > 0:
                    q_gate = in_q_gate_tile.to(tl.float32).reshape(NQ_TILE, head_size * 2)
                    in_q_tensor = extract_slice(
                        q_gate,
                        offsets=(0, 0),
                        sizes=(NQ_TILE, head_size),
                        strides=(1, 1),
                    )
                    in_gate_tensor = extract_slice(
                        q_gate,
                        offsets=(0, head_size),
                        sizes=(NQ_TILE, head_size),
                        strides=(1, 1),
                    )
                else:
                    in_q_tensor = in_q_gate_tile.to(tl.float32).reshape(NQ_TILE, head_size)

                # head replication of cos/sin for the current tile
                cos_q = tl.broadcast_to(cos_half[:, None, :], (BLOCK_M, BLOCK_H_Q, half_rope_dim)).reshape(
                    NQ_TILE, half_rope_dim
                )
                sin_q = tl.broadcast_to(sin_half[:, None, :], (BLOCK_M, BLOCK_H_Q, half_rope_dim)).reshape(
                    NQ_TILE, half_rope_dim
                )

                q_normalized = _rms_norm(in_q_tensor, q_rmsnorm_weight, q_bias, eps, head_size, NQ_TILE, has_bias)
                roped_q = _rotate_half(q_normalized, cos_q, sin_q, NQ_TILE, half_rope_dim)
                q_normalized = roped_q

                ## store ##
                store_cols = tl.arange(0, BLOCK_H_Q * head_size)
                tl.store(
                    out_q_ptr + rows * q_size + h_tile * BLOCK_H_Q * head_size + store_cols[None, :],
                    roped_q.reshape(BLOCK_M, BLOCK_H_Q * head_size),
                )
                if gate_size > 0:
                    tl.store(
                        out_gate_ptr + rows * gate_size + h_tile * BLOCK_H_Q * head_size + store_cols[None, :],
                        in_gate_tensor.reshape(BLOCK_M, BLOCK_H_Q * head_size),
                    )

            ## K — after all Q tiles, once per token group ##
            in_k_block = tl.load(
                in_qkv_ptr + rows * row_stride + (q_size + gate_size) + tl.arange(0, kv_size)[None, :],
            )
            in_k_tensor = in_k_block.to(tl.float32).reshape(NK, head_size)

            cos_k = tl.broadcast_to(cos_half[:, None, :], (BLOCK_M, num_kv_heads, half_rope_dim)).reshape(
                NK, half_rope_dim
            )
            sin_k = tl.broadcast_to(sin_half[:, None, :], (BLOCK_M, num_kv_heads, half_rope_dim)).reshape(
                NK, half_rope_dim
            )

            k_normalized = _rms_norm(in_k_tensor, k_rmsnorm_weight, k_bias, eps, head_size, NK, has_bias)
            roped_k = _rotate_half(k_normalized, cos_k, sin_k, NK, half_rope_dim)
            k_normalized = roped_k

            # out_k
            tl.store(
                out_k_ptr + rows * kv_size + tl.arange(0, kv_size)[None, :],
                roped_k.reshape(BLOCK_M, kv_size),
            )

            ## V — pure move, once per token group ##
            in_v_block = tl.load(
                in_qkv_ptr + rows * row_stride + (q_size + gate_size + kv_size) + tl.arange(0, kv_size)[None, :],
            )
            tl.store(
                out_v_ptr + rows * kv_size + tl.arange(0, kv_size)[None, :],
                in_v_block,
            )
        # Remaining tokens use the unchanged independent single-row dataflow.
        for tail_index in range(n_tail):
            tail_row = block_offset + num_blocks * BLOCK_M + tail_index
            _process_single_row(
                in_qkv_ptr,
                cos_sin_ptr,
                out_q_ptr,
                out_k_ptr,
                out_v_ptr,
                out_gate_ptr,
                q_rmsnorm_weight,
                k_rmsnorm_weight,
                q_bias,
                k_bias,
                tail_row,
                num_tokens,
                mrope_section_t,
                mrope_section_h,
                mrope_section_w,
                num_q_heads,
                num_kv_heads,
                head_size,
                q_size,
                kv_size,
                eps,
                has_bias,
                is_interleaved,
                rope_dim,
                half_rope_dim,
                gate_size,
                False,
                positions_ptr,
                position_stride_axis,
                position_stride_token,
                cache_stride,
                cache_rows,
                GATHER_CACHE,
            )


def _get_ub_capacity() -> int | None:
    # The wrapper initializes device properties; the shared getter reads cached bytes.
    # This is routing capacity, not measured free UB or an allocator budget.
    try:
        return get_ub_size_bytes()
    except Exception:
        return None


_M2_KERNEL = triton.autotune(
    configs=[triton.Config({"multibuffer": False}, num_stages=1, num_warps=32)],
    key=[],
)(split_qkv_rmsnorm_mrope_kernel)


# Role-based two-byte empirical screen; not an allocator upper bound.
def working_set(M, q_heads, kv_heads, head_size, rope_dim, has_gate, has_bias=False, is_interleaved=True):
    """Integer bytes using padded budget geometry; actual kernel geometry stays unchanged."""
    for value in (M, q_heads, kv_heads, head_size, rope_dim):
        if type(value) is not int:
            raise TypeError("working-set geometry must use builtin integers")
        if value <= 0:
            raise ValueError("working-set geometry must be positive")
    if any(type(flag) is not bool for flag in (has_gate, has_bias, is_interleaved)):
        raise TypeError("working-set flags must be bool")
    q = min(q_heads, 12)
    if M not in (2, 4) or q_heads % q or rope_dim % 2 or rope_dim > head_size:
        raise ValueError("invalid complete-head working-set geometry")
    # Budget geometry only: q is the bulk Q tile; D/h pad head-size/half-RoPE width.
    # f/w are FP32/two-byte carriers; nq/nk are M head-rows, qt/kt all tail heads.
    # The public wrapper passes the actual D/R to the kernel.
    D = max(128, 1 << (head_size - 1).bit_length())
    h = max(32, 1 << (rope_dim // 2 - 1).bit_length())
    f, w, g, b = 4, 2, int(has_gate), int(has_bias)
    k, nq, nk = kv_heads, M * q, M * kv_heads
    qt, kt = q_heads, kv_heads
    tail_control_bytes = 8 * h + (h + 7) // 8
    bulk_control_bytes, Sinit, Ssel, Sdiv = tail_control_bytes + 3 * M * h * w + 4 * M, max(128 * M, h * w), 64, 32
    bulk_red_q, bulk_mul_q = 2 * nq * D, max(256, 32 * nq)
    bulk_red_k, bulk_mul_k = 2 * nk * D, max(256, 32 * nk)
    tail_red_q, tail_mul_q = 2 * qt * D, max(256, 32 * qt)
    tail_red_k, tail_mul_k = 2 * kt * D, max(256, 32 * kt)
    # Raw, compact, full and two-half weight carriers; bias mirrors them, not the shared ones.
    weight_prep = 2 * D * w + 2 * D * f + (nq + nk) * D * f + 2 * (nq + nk) * h * f
    prepared_parameter_bytes = (1 + b) * weight_prep + (nq + nk) * f
    mask_extra = int(not is_interleaved) * (6 * h * f + 3 * M * h * w + 6 * ((M * h + 7) // 8))
    tail_mask_extra = int(not is_interleaved) * (6 * h * f + 3 * h * w + 6 * ((h + 7) // 8))
    # Compact cos/sin and reserved Q/K coefficient expansion.
    coefficient_bytes = 2 * M * h * f + 2 * (nq + nk) * h * f
    # Q input remains in q_gate_bytes even when Gate is disabled.
    q_gate_bytes, q_compute_bytes, k_compute_bytes, q_statistics_bytes, k_statistics_bytes = (
        (1 + g) * nq * D * f,
        nq * D * f,
        nk * D * f,
        nq * f,
        nk * f,
    )
    q_aux_bytes = max(bulk_red_q, 2 * nq * h * f + bulk_mul_q, 4 * nq * h * f - q_statistics_bytes)
    k_aux_bytes = max(bulk_red_k, 2 * nk * h * f + bulk_mul_k, 4 * nk * h * f - k_statistics_bytes)
    k_raw_bytes = nk * D * w
    k_bulk_bytes = k_raw_bytes + 2 * k_compute_bytes + k_statistics_bytes + k_aux_bytes
    # Bulk Q and whole-K producers execute sequentially; retained K raw is counted.
    bulk = (
        prepared_parameter_bytes
        + coefficient_bytes
        + bulk_control_bytes
        + max(q_gate_bytes + q_compute_bytes + q_statistics_bytes + q_aux_bytes, k_bulk_bytes)
    )
    init_parameter_aux_bytes = (1 + b) * ((q + k) * D * f + 2 * (q + k) * h * f) + 4 * h * f + 6 * M * h * w
    init_control_peak_bytes = max(24 * h + 4 * M, bulk_control_bytes + M * h * w + 2 * ((M * h + 7) // 8))
    init_aux_bytes = init_control_peak_bytes + 2 * M * h * f + M * h * w + Sinit
    # Init includes weight/bias preparation, selected coefficients and packed predicates.
    init = prepared_parameter_bytes + coefficient_bytes + init_parameter_aux_bytes + init_aux_bytes + mask_extra
    k_output_live_bytes = k_raw_bytes + 2 * k_compute_bytes
    output_live_bytes = max(q_gate_bytes + q_compute_bytes, k_output_live_bytes, M * k * D * w)
    k_output_aux_bytes = k_statistics_bytes + max(k_aux_bytes, 4 * nk * h * f + bulk_mul_k)
    output_aux_bytes = max(M * q * D * w, nq * f + 2 * nq * h * f + bulk_mul_q, 4 * nq * h * f, k_output_aux_bytes)
    # Output/V keeps full owners through cast/store, with separate landing and auxiliary peaks.
    output = prepared_parameter_bytes + coefficient_bytes + bulk_control_bytes + output_live_bytes + output_aux_bytes
    # The M1 remainder uses all heads, including Hq beyond the bulk Q-head tile.
    tail_base_bytes = (
        (1 + b) * (2 * D * f + 4 * h * f)
        + (qt + kt) * f
        + 2 * h * f
        + (1 + g) * qt * D * f
        + kt * D * f
        + kt * D * w
        + tail_control_bytes
    )
    tail_live_bytes = (
        qt * D * f
        + kt * D * f
        + (qt + kt) * f
        + max(tail_red_q, tail_red_k, 2 * qt * h * f + tail_mul_q, 2 * kt * h * f + tail_mul_k)
    )
    tail_aux_bytes = (
        ((1 + g) * qt + kt) * D * w
        + (1 + b) * 2 * D * w
        + 7 * h * w
        + 2 * h * f
        + 2 * (qt + kt) * h * f
        + g * qt * D * w
        + Ssel
        + Sdiv
    )
    tail = tail_base_bytes + tail_live_bytes + tail_aux_bytes + tail_mask_extra
    return max(init, bulk, output, tail)


def _validate_scalars(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    has_gate: bool,
    rope_dim: int,
    is_interleaved: bool,
    mrope_section: tuple[int, int, int],
    eps: float,
) -> None:
    """Preserve the adaptive selector's strict scalar checks and their order."""
    for value, label in (
        (num_q_heads, "num_q_heads"),
        (num_kv_heads, "num_kv_heads"),
        (head_size, "head_size"),
        (rope_dim, "rope_dim"),
    ):
        if type(value) is not int:
            raise TypeError(f"{label} must be an integer, not bool or another numeric type")
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_size <= 0:
        raise ValueError("shape dimensions must be positive")
    if rope_dim <= 0 or rope_dim > head_size or rope_dim % 2:
        raise ValueError("rope_dim must be positive, even, and no greater than head_size")
    for flag, label in ((has_gate, "has_gate"), (is_interleaved, "is_interleaved")):
        if type(flag) is not bool:
            raise TypeError(f"{label} must be a real bool")
    for value in mrope_section:
        if type(value) is not int:
            raise TypeError("mrope_section entry must be an integer, not bool or another numeric type")
        if value < 0:
            raise ValueError("mrope_section entries must be non-negative")
    if 2 * sum(mrope_section) != rope_dim:
        raise ValueError("2 * sum(mrope_section) must equal rope_dim")
    if type(eps) is not float or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive float")


def _layout_valid(
    qkv,
    q_weight,
    k_weight,
    cos_sin,
    q_bias,
    k_bias,
    num_tokens,
    q_size,
    gate_size,
    kv_size,
    head_size,
    rope_dim,
    *,
    direct: bool = False,
) -> bool:
    """Check the shapes, contiguous storage, dtype/device and paired biases.

    M1 fallback does not make an arbitrary malformed input kernel-safe.
    """
    if (q_bias is None) != (k_bias is None):
        return False
    tensors = [
        (qkv, (num_tokens, q_size + gate_size + 2 * kv_size)),
        (q_weight, (head_size,)),
        (k_weight, (head_size,)),
    ]
    if not direct:
        tensors.append((cos_sin, (3, num_tokens, rope_dim)))
    if q_bias is not None:
        tensors.extend(((q_bias, (head_size,)), (k_bias, (head_size,))))
    try:
        return all(
            tuple(t.shape) == shape and t.is_contiguous() and t.dtype == qkv.dtype and t.device == qkv.device
            for t, shape in tensors
        )
    except Exception:
        return False


def _t1_grouped_eligible(
    qkv,
    q_weight,
    k_weight,
    cos_sin,
    num_q_heads,
    num_kv_heads,
    head_size,
    eps,
    mrope_section,
    is_interleaved,
    rope_dim,
    q_bias,
    k_bias,
    has_gate,
    core_num,
    *,
    direct: bool = False,
) -> bool:
    """Experimental parameter domain; host qualification is not device acceptance."""
    if (
        type(core_num) is not int
        or core_num <= 0
        or type(num_q_heads) is not int
        or type(num_kv_heads) is not int
        or min(num_q_heads, num_kv_heads) <= 0
        or not 2 <= max(num_q_heads, num_kv_heads) <= core_num
        or type(head_size) is not int
        or head_size != 256
        or type(rope_dim) is not int
        or rope_dim != 64
        or has_gate is not True
        or is_interleaved is not True
        or q_bias is not None
        or k_bias is not None
        or type(eps) is not float
        or eps != 1e-6
        or not isinstance(mrope_section, (list, tuple))
        or len(mrope_section) != 3
        or any(type(section) is not int for section in mrope_section)
        or tuple(mrope_section) != (11, 11, 10)
    ):
        return False
    tensors = (qkv, q_weight, k_weight, cos_sin)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return False
    if qkv.dtype != torch.bfloat16 or getattr(qkv.device, "type", None) != "npu":
        return False
    return _layout_valid(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        q_bias,
        k_bias,
        1,
        num_q_heads * head_size,
        num_q_heads * head_size,
        num_kv_heads * head_size,
        head_size,
        rope_dim,
        direct=direct,
    )


def _bulk_workload_eligible(num_tokens: int, num_q_heads: int, core_num: int) -> bool:
    min_rows = max(1, num_tokens // core_num)
    q_tile = min(num_q_heads, 12)
    return num_q_heads % q_tile == 0 and min_rows // 2 >= _MIN_PAIR_ITERATIONS


def _select_tiling(
    qkv,
    q_weight,
    k_weight,
    cos_sin,
    num_q_heads,
    num_kv_heads,
    head_size,
    eps,
    mrope_section,
    is_interleaved,
    rope_dim,
    q_bias,
    k_bias,
    has_gate,
    core_num,
    *,
    direct: bool = False,
) -> tuple[int, bool]:
    """Select a row block for the qualified layout and workload."""
    num_tokens = qkv.shape[0]
    for value, label, minimum in ((num_tokens, "tokens", 0), (core_num, "core_num", 1)):
        if type(value) is not int:
            raise TypeError(label + " must be a builtin integer")
        if value < minimum:
            raise ValueError(label + " is below its minimum")
    capacity_checked = False
    capacity = None
    if num_tokens == 1 and _t1_grouped_eligible(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        num_q_heads,
        num_kv_heads,
        head_size,
        eps,
        mrope_section,
        is_interleaved,
        rope_dim,
        q_bias,
        k_bias,
        has_gate,
        core_num,
        direct=direct,
    ):
        capacity = _get_ub_capacity()
        capacity_checked = True
        if type(capacity) is int and _UB_BYTES_MIN <= capacity <= _UB_BYTES_MAX:
            if not direct:
                return 1, True
            # A two-row, single-head budget conservatively screens the grouped M1
            # carriers; include three int64 positions plus three int64 addresses, each 32B aligned.
            demand = working_set(2, 1, 1, head_size, rope_dim, has_gate, False, is_interleaved) + 6 * 32
            if demand < capacity:
                return 1, True

    dtype_tag = str(qkv.dtype).replace("torch.", "")
    if dtype_tag not in ("bfloat16", "float16"):
        return 1, False
    if not isinstance(mrope_section, (list, tuple)) or len(mrope_section) != 3:
        raise TypeError("sections must be a three-integer list or tuple")
    has_bias = q_bias is not None
    _validate_scalars(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        has_gate=has_gate,
        rope_dim=rope_dim,
        is_interleaved=is_interleaved,
        mrope_section=(mrope_section[0], mrope_section[1], mrope_section[2]),
        eps=eps,
    )
    q_size = num_q_heads * head_size
    current_layout_valid = _layout_valid(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        q_bias,
        k_bias,
        num_tokens,
        q_size,
        q_size if has_gate else 0,
        num_kv_heads * head_size,
        head_size,
        rope_dim,
        direct=direct,
    )
    if not capacity_checked:
        capacity = _get_ub_capacity()
    if current_layout_valid is not True or num_tokens == 0:
        return 1, False
    if type(capacity) is not int or not _UB_BYTES_MIN <= capacity <= _UB_BYTES_MAX:
        return 1, False

    if not _bulk_workload_eligible(num_tokens, num_q_heads, core_num):
        return 1, False
    # The M2 role screen covers valid geometry; M4 keeps its existing narrow domain.
    if (
        dtype_tag == "bfloat16"
        and has_gate
        and not has_bias
        and head_size == 256
        and rope_dim == 64
        and is_interleaved
        and max(num_q_heads, num_kv_heads) <= 40
        and eps == 1e-6
        and tuple(mrope_section) == (11, 11, 10)
        and num_kv_heads <= _M4_MAX_KV_HEADS
    ):
        demand = working_set(4, num_q_heads, num_kv_heads, head_size, rope_dim, has_gate, has_bias, is_interleaved)
        if type(demand) is not int or demand <= 0:
            raise RuntimeError("invalid working-set result")
        if demand < min(capacity, _M4_SCREEN_CAP_BYTES):
            return 4, False
    if head_size > _M2_PERF_MAX_HEAD_SIZE:
        return 1, False
    demand = working_set(2, num_q_heads, num_kv_heads, head_size, rope_dim, has_gate, has_bias, is_interleaved)
    if type(demand) is not int or demand <= 0:
        raise RuntimeError("invalid working-set result")
    if demand < capacity:
        return 2, False
    return 1, False


def _triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
    gate_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the QKV route and reuse a caller-provided gate buffer when present."""
    if getattr(qkv.device, "type", None) == "npu":
        init_device_properties_triton()
    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    IS_PARTIAL_ROPE = rope_dim != head_size

    if positions is not None:
        _validate_rope_positions(positions, cos_sin, qkv, rope_dim)
        if not qkv.is_contiguous() or qkv.shape[1] != q_size + gate_size + 2 * kv_size:
            raise ValueError("QSA QKV projection must be packed and contiguous")
        if any(
            w.shape != (head_size,)
            or not w.is_contiguous()
            or w.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or w.device != qkv.device
            for w in (q_weight, k_weight)
        ):
            raise ValueError("QSA Q/K weights must match the head width, dtype and device")

    block_m, head_grouped = _select_tiling(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        num_q_heads,
        num_kv_heads,
        head_size,
        eps,
        mrope_section,
        is_interleaved,
        rope_dim,
        q_bias,
        k_bias,
        has_gate,
        core_num,
        direct=positions is not None,
    )

    num_tasks = num_tokens * max(num_q_heads, num_kv_heads) if head_grouped else num_tokens
    front_core_num = core_num
    if num_tasks % core_num != 0:
        front_core_num = num_tasks % core_num

    num_tokens_each_front_core = (num_tasks + core_num - 1) // core_num

    tail_core_num = 0
    if num_tasks > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tasks // core_num

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    if gate_output is None:
        gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)
    else:
        _validate_gate_output(gate_output, qkv, gate_size)

    if not num_tokens:
        return q_output, k_output, v_output, gate_output

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    gather_cache = positions is not None
    launch_kernel = _M2_KERNEL if block_m in (2, 4) else split_qkv_rmsnorm_mrope_kernel
    launch_kernel[(block_dim,)](
        qkv,
        q_weight,
        q_bias,
        k_weight,
        k_bias,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        has_bias,
        is_interleaved,
        rope_dim,
        rope_dim // 2,
        IS_PARTIAL_ROPE,
        gate_size,
        block_m,
        HEAD_GROUPED=head_grouped,
        WEIGHT_OFFSET=weight_offset,
        positions_ptr=positions,
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if gather_cache else None,
        position_stride_token=positions.stride(-1) if gather_cache else None,
        cache_stride=cos_sin.stride(0) if gather_cache else None,
        cache_rows=cos_sin.shape[0] if gather_cache else None,
        GATHER_CACHE=gather_cache,
    )

    return q_output, k_output, v_output, gate_output


def _index_payload_width(head_size: int) -> int:
    """Size the PCP row in int32 words: packed BF16 key followed by T/H/W."""
    bf16_per_word = 2
    position_axes = 3
    return head_size // bf16_per_word + position_axes


def _validate_qk_weights(
    q_weight: torch.Tensor, k_weight: torch.Tensor, head_size: int, projection: torch.Tensor
) -> None:
    for weight in (q_weight, k_weight):
        if (
            weight.shape != (head_size,)
            or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or weight.device != projection.device
        ):
            raise ValueError("QSA Q/K weights must match the head width, dtype and device")


def _validate_gate_output(gate: torch.Tensor, projection: torch.Tensor, width: int) -> None:
    if (
        gate.shape != (projection.shape[0], width)
        or not gate.is_contiguous()
        or gate.dtype != projection.dtype
        or gate.device != projection.device
    ):
        raise ValueError("gate_output must match the packed gate shape, dtype and device")


# The upstream Indexer preparation has separate output and projection semantics.
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "position_stride_axis",
        "position_stride_token",
        "cache_stride",
        "cache_rows",
    ]
)
def _indexer_split_qkv_rmsnorm_mrope_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    index_q_weight_ptr: torch.Tensor,
    out_index_q_ptr: torch.Tensor,
    out_index_k_ptr: torch.Tensor,
    out_index_payload_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    HAS_BIAS: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    GATE_SIZE: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    OUT_K_STRIDE_TOKEN: tl.constexpr,
    OUT_V_STRIDE_TOKEN: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    INDEX_Q_SIZE: tl.constexpr,
    INDEX_K_SIZE: tl.constexpr,
    INDEX_PAYLOAD_WIDTH: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_stride,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
    index_projection_ptr=None,
    INDEX_INPUT_ROW_SIZE: tl.constexpr = 0,
    SEPARATE_INDEXER_INPUT: tl.constexpr = False,
):
    block_idx = tl.program_id(0)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core * front_core_num + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
    k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))
    if HAS_INDEXER:
        index_q_rmsnorm_weight = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0

    if WEIGHT_OFFSET != 0.0 or GATHER_CACHE:
        # Match (1 + weight) in the parameter dtype, including BF16 rounding.
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            q_rmsnorm_weight.dtype
        )
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            k_rmsnorm_weight.dtype
        )

    if HAS_BIAS:
        q_bias = tl.load(q_bias_ptr + tl.arange(0, HEAD_SIZE))
        k_bias = tl.load(k_bias_ptr + tl.arange(0, HEAD_SIZE))

    for index in range(loop_num):
        # int64 so that token_id * stride does not overflow int32 for large batches.
        token_id = (block_offset + index).to(tl.int64)
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
        if GATE_SIZE > 0:
            in_q_gate_tensor = (
                tl.load(in_q_offset + tl.arange(0, Q_SIZE + GATE_SIZE))
                .to(tl.float32)
                .reshape(NUM_Q_HEADS, HEAD_SIZE * 2)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, HEAD_SIZE),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            ).reshape(Q_SIZE)
        else:
            in_q_tensor = tl.load(in_q_offset + tl.arange(0, Q_SIZE)).to(tl.float32).reshape(NUM_Q_HEADS, HEAD_SIZE)

        # k
        in_k_offset = in_q_offset + Q_SIZE + GATE_SIZE
        in_k_tensor = tl.load(in_k_offset + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
        # v
        in_v_offset = in_k_offset + KV_SIZE
        in_v_tensor = tl.load(in_v_offset + tl.arange(0, KV_SIZE))

        if HAS_INDEXER:
            if SEPARATE_INDEXER_INPUT:
                index_q_offset = index_projection_ptr + token_id * INDEX_INPUT_ROW_SIZE
            else:
                index_q_offset = in_q_offset + Q_SIZE + GATE_SIZE + 2 * KV_SIZE
            index_q_tensor = (
                tl.load(index_q_offset + tl.arange(0, INDEX_Q_SIZE))
                .to(tl.float32)
                .reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
            )
            index_k_offset = index_q_offset + INDEX_Q_SIZE
            index_k_tensor = tl.load(index_k_offset + tl.arange(0, INDEX_K_SIZE))

        # cos, sin
        cos_offsets = tl.arange(0, HALF_ROPE_DIM)
        if IS_INTERLEAVED:
            h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
            w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
            t_mask = ~(h_mask | w_mask)
        else:
            t_mask = cos_offsets < mrope_section_t
            h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
            w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
                cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
            )

        if GATHER_CACHE:
            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), cache_rows - 1)
            h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), cache_rows - 1)
            w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis), 0), cache_rows - 1)
            t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * cache_stride
            h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * cache_stride
            w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * cache_stride
        else:
            t_cos_offset = cos_sin_ptr + token_id * ROPE_DIM
            h_cos_offset = t_cos_offset + num_tokens * ROPE_DIM
            w_cos_offset = h_cos_offset + num_tokens * ROPE_DIM
        t_sin_offset = t_cos_offset + HALF_ROPE_DIM
        h_sin_offset = h_cos_offset + HALF_ROPE_DIM
        w_sin_offset = w_cos_offset + HALF_ROPE_DIM

        t_cos_tensor = tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
        h_cos_tensor = tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
        w_cos_tensor = tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
        t_sin_tensor = tl.load(t_sin_offset + cos_offsets, mask=t_mask, other=0)
        h_sin_tensor = tl.load(h_sin_offset + cos_offsets, mask=h_mask, other=0)
        w_sin_tensor = tl.load(w_sin_offset + cos_offsets, mask=w_mask, other=0)

        cos_tensor = (t_cos_tensor + h_cos_tensor + w_cos_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        cos_tensor = tl.broadcast_to(cos_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        sin_tensor = (t_sin_tensor + h_sin_tensor + w_sin_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        sin_tensor = tl.broadcast_to(sin_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        ## compute ##
        # q-rmsnorm
        squares = in_q_tensor * in_q_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_Q_HEADS, 1)
        q_normalized = in_q_tensor * reciprocal_std
        q_normalized = q_normalized * q_rmsnorm_weight
        if HAS_BIAS:
            q_normalized = q_normalized + q_bias

        # k-rmsnorm
        squares = in_k_tensor * in_k_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_KV_HEADS, 1)
        k_normalized = in_k_tensor * reciprocal_std
        k_normalized = k_normalized * k_rmsnorm_weight
        if HAS_BIAS:
            k_normalized = k_normalized + k_bias

        # q-mrope
        x1 = extract_slice(
            q_normalized,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = extract_slice(
            q_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((NUM_Q_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_x = insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                q_normalized,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = q_normalized
        roped_q = cat_x * sin_tensor + orig_qk * cos_tensor

        # k-mrope
        y1 = extract_slice(
            k_normalized,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        y2 = extract_slice(
            k_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = tl.zeros((NUM_KV_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_y = insert_slice(
            cat_y,
            -y2,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = insert_slice(
            cat_y,
            y1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                k_normalized,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = k_normalized
        roped_k = cat_y * sin_tensor + orig_qk * cos_tensor

        if IS_PARTIAL_ROPE:
            q_normalized = insert_slice(
                q_normalized,
                roped_q,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
            k_normalized = insert_slice(
                k_normalized,
                roped_k,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            q_normalized = roped_q
            k_normalized = roped_k

        if HAS_INDEXER:
            index_squares = index_q_tensor * index_q_tensor
            index_variance = tl.sum(index_squares, axis=1) / INDEX_HEAD_SIZE
            index_reciprocal_std = tl.rsqrt(index_variance + INDEX_EPS).reshape(NUM_INDEX_Q_HEADS, 1)
            index_normalized = (index_q_tensor * index_reciprocal_std * index_q_rmsnorm_weight).to(tl.bfloat16)
            index_first = extract_slice(
                index_normalized,
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_second = extract_slice(
                index_normalized,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_cos = extract_slice(
                cos_tensor,
                offsets=(0, 0),
                sizes=(1, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_sin = extract_slice(
                sin_tensor,
                offsets=(0, 0),
                sizes=(1, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_first_cos = (index_first * index_cos).to(tl.bfloat16)
            index_second_sin = (index_second * index_sin).to(tl.bfloat16)
            index_second_cos = (index_second * index_cos).to(tl.bfloat16)
            index_first_sin = (index_first * index_sin).to(tl.bfloat16)
            index_rotary = tl.zeros((NUM_INDEX_Q_HEADS, ROPE_DIM), dtype=tl.bfloat16)
            index_rotary = insert_slice(
                index_rotary,
                (index_first_cos - index_second_sin).to(tl.bfloat16),
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_rotary = insert_slice(
                index_rotary,
                (index_second_cos + index_first_sin).to(tl.bfloat16),
                offsets=(0, HALF_ROPE_DIM),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_normalized = insert_slice(
                index_normalized,
                index_rotary,
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )

        ## store ##
        # out_q
        out_q_offset = out_q_ptr + token_id * Q_SIZE
        out_q_indices = tl.arange(0, Q_SIZE)
        tl.store(out_q_offset + out_q_indices, q_normalized.reshape(Q_SIZE))

        # out_k
        out_k_offset = out_k_ptr + token_id * OUT_K_STRIDE_TOKEN
        out_k_indices = tl.arange(0, KV_SIZE)
        tl.store(out_k_offset + out_k_indices, k_normalized.reshape(KV_SIZE))

        # out_v
        out_v_offset = out_v_ptr + token_id * OUT_V_STRIDE_TOKEN
        tl.store(out_v_offset + tl.arange(0, KV_SIZE), in_v_tensor)

        # out_gate
        if GATE_SIZE > 0:
            out_gate_offset = out_gate_ptr + token_id * GATE_SIZE
            tl.store(out_gate_offset + tl.arange(0, GATE_SIZE), in_gate_tensor)

        if HAS_INDEXER:
            tl.store(
                out_index_q_ptr + token_id * INDEX_Q_SIZE + tl.arange(0, INDEX_Q_SIZE),
                index_normalized.reshape(INDEX_Q_SIZE),
            )
            tl.store(
                out_index_k_ptr + token_id * INDEX_K_SIZE + tl.arange(0, INDEX_K_SIZE),
                index_k_tensor,
            )
            # Pack adjacent BF16 bit patterns into the low/high halves of an int32.
            BF16_BITS: tl.constexpr = 16
            BF16_MASK: tl.constexpr = (1 << BF16_BITS) - 1
            KEY_WORDS: tl.constexpr = INDEX_K_SIZE // 2
            POSITION_AXES: tl.constexpr = INDEX_PAYLOAD_WIDTH - KEY_WORDS
            key_bits = index_k_tensor.to(tl.uint16, bitcast=True).to(tl.int32)
            even_bits = extract_slice(
                key_bits,
                offsets=(0,),
                sizes=(KEY_WORDS,),
                strides=(2,),
            )
            odd_bits = extract_slice(
                key_bits,
                offsets=(1,),
                sizes=(KEY_WORDS,),
                strides=(2,),
            )
            payload = out_index_payload_ptr + token_id * INDEX_PAYLOAD_WIDTH
            tl.store(
                payload + tl.arange(0, KEY_WORDS),
                (even_bits & BF16_MASK) | ((odd_bits & BF16_MASK) << BF16_BITS),
            )
            tl.store(
                payload + KEY_WORDS + tl.arange(0, POSITION_AXES),
                tl.load(position_row + tl.arange(0, POSITION_AXES) * position_stride_axis).to(tl.int32),
            )


def triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin=cos_sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        q_bias=q_bias,
        k_bias=k_bias,
        has_gate=has_gate,
        positions=positions,
        weight_offset=weight_offset,
    )


def triton_split_qkv_rmsnorm_mrope_with_gate_out(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_output, k_output, v_output, _ = _triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin=cos_sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        q_bias=q_bias,
        k_bias=k_bias,
        has_gate=True,
        positions=positions,
        weight_offset=weight_offset,
        gate_output=gate_output,
    )
    return q_output, k_output, v_output


def triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    eps: float,
    index_eps: float,
    mrope_section: list[int],
    rope_dim: int,
    index_projection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare QKV, Indexer QK and PCP payloads from packed or separate projections.

    Separate BF16 projection outputs let MXFP callers retain their original
    weight/scaling ABI without concatenating activations before this launch.
    The caller-provided gate buffer is written in place.
    """
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    index_k_size = index_head_size
    main_width = 2 * q_size + 2 * kv_size
    expected_width = main_width if index_projection is not None else main_width + index_q_size + index_k_size
    if projection.ndim != 2 or not projection.is_contiguous() or projection.shape[1] != expected_width:
        raise ValueError("Fused QSA projection has an invalid packed width")
    if index_projection is not None and (
        index_projection.shape != (projection.shape[0], index_q_size + index_k_size)
        or index_projection.dtype != projection.dtype
        or index_projection.device != projection.device
        or not index_projection.is_contiguous()
    ):
        raise ValueError("Separate QSA Indexer projection has an incompatible shape, dtype or layout")
    if index_head_size <= 0 or index_head_size % 2 or rope_dim > index_head_size:
        raise ValueError("Fused QSA Indexer head and rotary widths are incompatible")
    _validate_qk_weights(q_weight, k_weight, head_size, projection)
    if (
        index_q_weight.shape != (index_head_size,)
        or index_q_weight.dtype != projection.dtype
        or index_q_weight.device != projection.device
        or not index_q_weight.is_contiguous()
    ):
        raise ValueError("Fused QSA Indexer norm weight is incompatible")
    _validate_rope_positions(positions, cos_sin, projection, rope_dim)
    _validate_gate_output(gate_output, projection, q_size)

    num_tokens = projection.shape[0]
    q_output = torch.empty((num_tokens, q_size), dtype=projection.dtype, device=projection.device)
    kv_output = torch.empty((num_tokens, 2, kv_size), dtype=projection.dtype, device=projection.device)
    index_q_output = torch.empty(
        (num_tokens, index_num_q_heads, index_head_size),
        dtype=projection.dtype,
        device=projection.device,
    )
    index_k_output = torch.empty((num_tokens, 1, index_head_size), dtype=projection.dtype, device=projection.device)
    payload_width = _index_payload_width(index_head_size)
    index_payload = torch.empty((num_tokens, payload_width), dtype=torch.int32, device=projection.device)
    if not num_tokens:
        return q_output, kv_output, index_q_output, index_k_output, index_payload

    core_num = get_vectorcore_num()
    front_core_num = num_tokens % core_num or core_num
    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num
    tail_core_num = core_num - front_core_num if num_tokens > core_num else 0
    num_tokens_each_tail_core = num_tokens // core_num
    block_dim = min(core_num, front_core_num + tail_core_num)
    k_output = kv_output[:, 0]
    v_output = kv_output[:, 1]
    _indexer_split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
        projection,
        q_weight,
        q_weight,
        k_weight,
        k_weight,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        index_q_weight,
        index_q_output,
        index_k_output,
        index_payload,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        False,
        True,
        rope_dim,
        rope_dim // 2,
        rope_dim != head_size,
        q_size,
        INPUT_ROW_SIZE=projection.shape[1],
        OUT_K_STRIDE_TOKEN=k_output.stride(0),
        OUT_V_STRIDE_TOKEN=v_output.stride(0),
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        INDEX_HEAD_SIZE=index_head_size,
        INDEX_Q_SIZE=index_q_size,
        INDEX_K_SIZE=index_k_size,
        INDEX_PAYLOAD_WIDTH=payload_width,
        INDEX_EPS=index_eps,
        HAS_INDEXER=True,
        WEIGHT_OFFSET=1.0,
        positions_ptr=positions,
        position_stride_axis=positions.stride(0) if positions.ndim == 2 else 0,
        position_stride_token=positions.stride(-1),
        cache_stride=cos_sin.stride(0),
        cache_rows=cos_sin.shape[0],
        GATHER_CACHE=True,
        index_projection_ptr=index_projection if index_projection is not None else projection,
        INDEX_INPUT_ROW_SIZE=index_projection.shape[1] if index_projection is not None else 0,
        SEPARATE_INDEXER_INPUT=index_projection is not None,
    )
    return q_output, kv_output, index_q_output, index_k_output, index_payload


def triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    eps: float,
    index_eps: float,
    mrope_section: list[int],
    rope_dim: int,
    index_projection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        q_weight,
        k_weight,
        index_q_weight,
        cos_sin,
        positions,
        eps,
        index_eps,
        mrope_section,
        rope_dim,
        index_projection,
    )
    rows = projection.shape[0]
    q = projection.new_empty((rows, num_q_heads * head_size))
    kv = projection.new_empty((rows, 2, num_kv_heads * head_size))
    index_q = projection.new_empty((rows, index_num_q_heads, index_head_size))
    index_k = projection.new_empty((rows, 1, index_head_size))
    payload = torch.empty((rows, _index_payload_width(index_head_size)), dtype=torch.int32, device=projection.device)
    if gate_output.shape != q.shape:
        raise ValueError("Fused QSA fake gate output has an invalid layout")
    return q, kv, index_q, index_k, payload


def triton_split_qkv_rmsnorm_mrope_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0

    q_output = torch.empty(
        num_tokens,
        q_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    k_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    v_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    gate_output = torch.empty(
        num_tokens,
        gate_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    return q_output, k_output, v_output, gate_output


def triton_split_qkv_rmsnorm_mrope_with_gate_out_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_output = torch.empty(num_tokens, num_q_heads * head_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, num_kv_heads * head_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty_like(k_output)
    return q_output, k_output, v_output


direct_register_custom_op(
    op_name="triton_split_qkv_rmsnorm_mrope",
    op_func=triton_split_qkv_rmsnorm_mrope,
    fake_impl=triton_split_qkv_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out",
    op_func=triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
    fake_impl=triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake,
    mutates_args=["gate_output"],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="triton_split_qkv_rmsnorm_mrope_with_gate_out",
    op_func=triton_split_qkv_rmsnorm_mrope_with_gate_out,
    fake_impl=triton_split_qkv_rmsnorm_mrope_with_gate_out_fake,
    mutates_args=["gate_output"],
    dispatch_key="PrivateUse1",
)
