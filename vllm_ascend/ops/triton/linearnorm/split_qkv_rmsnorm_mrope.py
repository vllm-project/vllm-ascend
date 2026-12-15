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


import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice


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
    BLOCK_Q_HEADS: tl.constexpr = 1,
    index_projection_ptr=None,
    INDEX_INPUT_ROW_SIZE: tl.constexpr = 0,
    SEPARATE_INDEXER_INPUT: tl.constexpr = False,
    inv_freq_ptr=None,
    INLINE_COS_SIN: tl.constexpr = False,
    MULTI_AXIS: tl.constexpr = False,
    COS_SIN_SCALE: tl.constexpr = 1.0,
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

    if INLINE_COS_SIN:
        inv_freq = tl.load(inv_freq_ptr + tl.arange(0, HALF_ROPE_DIM)).to(tl.float32)

    for index in range(loop_num):
        # int64 so that token_id * stride does not overflow int32 for large batches.
        token_id = (block_offset + index).to(tl.int64)
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
        q_head_indices = tl.arange(0, BLOCK_Q_HEADS)
        q_feature_indices = tl.arange(0, HEAD_SIZE)
        q_head_mask = q_head_indices < NUM_Q_HEADS
        if GATE_SIZE > 0:
            # Each head packs a query and its output gate.
            Q_AND_GATE_COMPONENTS: tl.constexpr = 2
            in_q_gate_tensor = (
                tl.load(
                    in_q_offset
                    + q_head_indices[:, None] * (HEAD_SIZE * Q_AND_GATE_COMPONENTS)
                    + tl.arange(0, HEAD_SIZE * Q_AND_GATE_COMPONENTS)[None, :],
                    mask=q_head_mask[:, None],
                    other=0,
                )
                .to(tl.float32)
                .reshape(BLOCK_Q_HEADS, HEAD_SIZE * Q_AND_GATE_COMPONENTS)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(BLOCK_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, HEAD_SIZE),
                sizes=(BLOCK_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
        else:
            in_q_tensor = tl.load(
                in_q_offset + q_head_indices[:, None] * HEAD_SIZE + q_feature_indices[None, :],
                mask=q_head_mask[:, None],
                other=0,
            ).to(tl.float32)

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

        if INLINE_COS_SIN:
            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.load(position_row).to(tl.float32)
            if MULTI_AXIS:
                h_pos = tl.load(position_row + position_stride_axis).to(tl.float32)
                w_pos = tl.load(position_row + 2 * position_stride_axis).to(tl.float32)
                pos = tl.where(h_mask, h_pos, tl.where(w_mask, w_pos, t_pos))
            else:
                pos = t_pos
            phase = pos * inv_freq
            # Apply YaRN's amplitude before rounding, just like the rotary cache.
            cos_half = (tl.cos(phase) * COS_SIN_SCALE).to(in_qkv_ptr.type.element_ty).to(tl.float32)
            sin_half = (tl.sin(phase) * COS_SIN_SCALE).to(in_qkv_ptr.type.element_ty).to(tl.float32)
        else:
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
            cos_half = (t_cos_tensor + h_cos_tensor + w_cos_tensor).to(tl.float32)
            sin_half = (t_sin_tensor + h_sin_tensor + w_sin_tensor).to(tl.float32)

        cos_tensor = tl.broadcast_to(cos_half.reshape(1, HALF_ROPE_DIM), (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)
        sin_tensor = tl.broadcast_to(sin_half.reshape(1, HALF_ROPE_DIM), (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        ## compute ##
        # q-rmsnorm
        squares = in_q_tensor * in_q_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(BLOCK_Q_HEADS, 1)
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
            sizes=(BLOCK_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = extract_slice(
            q_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(BLOCK_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((BLOCK_Q_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_x = insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(BLOCK_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(BLOCK_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                q_normalized,
                offsets=(0, 0),
                sizes=(BLOCK_Q_HEADS, ROPE_DIM),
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
                sizes=(BLOCK_Q_HEADS, ROPE_DIM),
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
        q_out_indices = q_head_indices[:, None] * HEAD_SIZE + q_feature_indices[None, :]
        tl.store(out_q_offset + q_out_indices, q_normalized, mask=q_head_mask[:, None])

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
            tl.store(out_gate_offset + q_out_indices, in_gate_tensor, mask=q_head_mask[:, None])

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


def _triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor | None,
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
    inv_freq: torch.Tensor | None = None,
    cos_sin_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split, normalize and rotate QKV using cached rows or inline cos/sin.

    With positions and a full cos_sin table, gather the rows and apply a unit
    offset to the raw Q/K weights by default. An explicit nonzero weight_offset
    applies in all modes. Inline mode accepts one or three position axes and
    multiplies cos/sin by the supplied magnitude scale before rounding.
    """
    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    inline_cos_sin = cos_sin is None
    gather_cache = cos_sin is not None and positions is not None
    if inv_freq is not None and cos_sin is not None:
        raise ValueError("cos_sin and inv_freq are mutually exclusive")
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("head counts must be positive")
    if gather_cache:
        assert positions is not None and cos_sin is not None
        _validate_rope_positions(positions, cos_sin, qkv, rope_dim)
        if not qkv.is_contiguous() or qkv.shape[1] != q_size + gate_size + 2 * kv_size:
            raise ValueError("QSA QKV projection must be packed and contiguous")
        _validate_qk_weights(q_weight, k_weight, head_size, qkv)
    else:
        if inline_cos_sin and any(size <= 0 or size & (size - 1) for size in (num_kv_heads, head_size)):
            raise ValueError("num_kv_heads and head_size must be positive powers of two")
        if not 2 <= rope_dim <= head_size or rope_dim & (rope_dim - 1):
            raise ValueError("rope_dim must be a power of two between 2 and head_size")
        if (
            mrope_section is None
            or len(mrope_section) != 3
            or min(mrope_section) < 0
            or 2 * sum(mrope_section) != rope_dim
        ):
            raise ValueError("invalid mrope_section")
        if qkv.ndim != 2 or qkv.shape[1] != q_size + gate_size + 2 * kv_size:
            raise ValueError("qkv has an invalid shape")
        if (q_bias is None) != (k_bias is None):
            raise ValueError("q_bias and k_bias must be both present or both absent")
        for name, tensor in (("q_weight", q_weight), ("k_weight", k_weight), ("q_bias", q_bias), ("k_bias", k_bias)):
            if tensor is not None and (
                tensor.numel() != head_size or not tensor.is_contiguous() or tensor.device != qkv.device
            ):
                raise ValueError(f"{name} must be contiguous, contain head_size elements, and be on qkv.device")
        if inline_cos_sin:
            if positions is None or inv_freq is None:
                raise ValueError("provide either cos_sin or both positions and inv_freq")
            if positions.shape not in ((num_tokens,), (3, num_tokens)):
                raise ValueError("positions must have shape [num_tokens] or [3, num_tokens]")
            if positions.device != qkv.device or inv_freq.device != qkv.device:
                raise ValueError("positions and inv_freq must be on the same device as qkv")
            if positions.dtype not in (torch.int32, torch.int64):
                raise ValueError("positions must use int32 or int64 indices")
            if inv_freq.numel() != rope_dim // 2 or inv_freq.dtype != torch.float32 or not inv_freq.is_contiguous():
                raise ValueError("inv_freq must be a contiguous float32 tensor of length rope_dim // 2")
        else:
            assert cos_sin is not None
            if cos_sin.shape != (3, num_tokens, rope_dim) or cos_sin.device != qkv.device:
                raise ValueError("cos_sin must have shape [3, num_tokens, rope_dim] and be on qkv.device")
    IS_PARTIAL_ROPE = rope_dim != head_size

    front_core_num = core_num
    if num_tokens % core_num != 0:
        front_core_num = num_tokens % core_num

    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num

    tail_core_num = 0
    if num_tokens > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tokens // core_num

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    if gate_output is None:
        gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)
    else:
        _validate_gate_output(gate_output, qkv, gate_size)

    if not num_tokens:
        return q_output, k_output, v_output, gate_output

    if not gather_cache:
        qkv = qkv.contiguous()
        if cos_sin is not None:
            cos_sin = cos_sin.contiguous()

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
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
        q_weight,
        q_output,
        k_output,
        q_output,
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
        INPUT_ROW_SIZE=qkv.shape[1],
        OUT_K_STRIDE_TOKEN=k_output.stride(0),
        OUT_V_STRIDE_TOKEN=v_output.stride(0),
        NUM_INDEX_Q_HEADS=0,
        INDEX_HEAD_SIZE=0,
        INDEX_Q_SIZE=0,
        INDEX_K_SIZE=0,
        INDEX_PAYLOAD_WIDTH=0,
        INDEX_EPS=0.0,
        HAS_INDEXER=False,
        WEIGHT_OFFSET=weight_offset,
        positions_ptr=positions,
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if positions is not None else None,
        position_stride_token=positions.stride(-1) if positions is not None else None,
        cache_stride=cos_sin.stride(0) if gather_cache and cos_sin is not None else None,
        cache_rows=cos_sin.shape[0] if gather_cache and cos_sin is not None else None,
        GATHER_CACHE=gather_cache,
        BLOCK_Q_HEADS=triton.next_power_of_2(num_q_heads),
        inv_freq_ptr=inv_freq,
        INLINE_COS_SIN=inline_cos_sin,
        MULTI_AXIS=positions is not None and positions.ndim == 2 and positions.stride(0) != 0,
        COS_SIN_SCALE=cos_sin_scale,
    )

    return q_output, k_output, v_output, gate_output


def triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor | None,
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
    inv_freq: torch.Tensor | None = None,
    cos_sin_scale: float = 1.0,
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
        inv_freq=inv_freq,
        cos_sin_scale=cos_sin_scale,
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
    split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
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
        BLOCK_Q_HEADS=triton.next_power_of_2(num_q_heads),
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
    cos_sin: torch.Tensor | None,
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
    inv_freq: torch.Tensor | None = None,
    cos_sin_scale: float = 1.0,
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
