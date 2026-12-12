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

    if GATHER_CACHE:
        # Match (1 + weight) in the parameter dtype, including BF16 rounding.
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + 1.0).to(q_rmsnorm_weight.dtype)
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + 1.0).to(k_rmsnorm_weight.dtype)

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
        for index in range(num_blocks):
            ## load ##
            tok = index * BLOCK_M + tl.arange(0, BLOCK_M)
            valid = tok < loop_num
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

            ## Q/Gate full head tiles — no head-dim mask, token-tail valid only ##
            for h_tile in range(N_FULL_TILES):
                tile_cols = tl.arange(0, BLOCK_H_Q * HEAD_SLOT)
                in_q_gate_tile = tl.load(
                    in_qkv_ptr + rows * row_stride + h_tile * BLOCK_H_Q * HEAD_SLOT + tile_cols[None, :],
                    mask=valid[:, None],
                    other=0,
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
                    mask=valid[:, None],
                )
                if gate_size > 0:
                    tl.store(
                        out_gate_ptr + rows * gate_size + h_tile * BLOCK_H_Q * head_size + store_cols[None, :],
                        in_gate_tensor.reshape(BLOCK_M, BLOCK_H_Q * head_size),
                        mask=valid[:, None],
                    )

            ## K — after all Q tiles, once per token group ##
            in_k_block = tl.load(
                in_qkv_ptr + rows * row_stride + (q_size + gate_size) + tl.arange(0, kv_size)[None, :],
                mask=valid[:, None],
                other=0,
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
                mask=valid[:, None],
            )

            ## V — pure move, once per token group ##
            in_v_block = tl.load(
                in_qkv_ptr + rows * row_stride + (q_size + gate_size + kv_size) + tl.arange(0, kv_size)[None, :],
                mask=valid[:, None],
                other=0,
            )
            tl.store(
                out_v_ptr + rows * kv_size + tl.arange(0, kv_size)[None, :],
                in_v_block,
                mask=valid[:, None],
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
        or core_num != 40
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
        and core_num == 40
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)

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
        positions_ptr=positions,
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if gather_cache else None,
        position_stride_token=positions.stride(-1) if gather_cache else None,
        cache_stride=cos_sin.stride(0) if gather_cache else None,
        cache_rows=cos_sin.shape[0] if gather_cache else None,
        GATHER_CACHE=gather_cache,
    )

    return q_output, k_output, v_output, gate_output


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


direct_register_custom_op(
    op_name="triton_split_qkv_rmsnorm_mrope",
    op_func=triton_split_qkv_rmsnorm_mrope,
    fake_impl=triton_split_qkv_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
