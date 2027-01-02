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

    hd_ar = tl.arange(0, HEAD_SIZE)
    q_rmsnorm_weight = tl.load(q_weight_ptr + hd_ar)
    k_rmsnorm_weight = tl.load(k_weight_ptr + hd_ar)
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
    q_rmsnorm_weight = q_rmsnorm_weight.to(tl.float32)
    k_rmsnorm_weight = k_rmsnorm_weight.to(tl.float32)

    if HAS_BIAS:
        q_bias = tl.load(q_bias_ptr + hd_ar).to(tl.float32)
        k_bias = tl.load(k_bias_ptr + hd_ar).to(tl.float32)

    # Hoist loop-invariant mRoPE masks and index vectors outside the token loop.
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

    if GATE_SIZE > 0:
        qh_idx = tl.arange(0, NUM_Q_HEADS)[:, None]
        d_idx = hd_ar[None, :]
        q_2d_in = qh_idx * (HEAD_SIZE * 2) + d_idx
        g_2d_in = q_2d_in + HEAD_SIZE
        q_2d_out = qh_idx * HEAD_SIZE + d_idx
    else:
        q_1d_ar = tl.arange(0, Q_SIZE)
    kv_ar = tl.arange(0, KV_SIZE)
    if HAS_INDEXER:
        iq_ar = tl.arange(0, INDEX_Q_SIZE)
        ik_ar = tl.arange(0, INDEX_K_SIZE)

    for index in range(loop_num):
        # int64 so that token_id * stride does not overflow int32 for large batches.
        token_id = (block_offset + index).to(tl.int64)
        ## load & early native-dtype pass-through stores ##
        in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
        if GATE_SIZE > 0:
            # Direct 2D load keeps Gate in native dtype (no FP32 roundtrip or extract_slice)
            # and frees UB immediately before RMSNorm/RoPE.
            in_q_tensor = tl.load(in_q_offset + q_2d_in).to(tl.float32)
            in_gate_tensor = tl.load(in_q_offset + g_2d_in)
            tl.store(out_gate_ptr + token_id * GATE_SIZE + q_2d_out, in_gate_tensor)
        else:
            in_q_tensor = tl.load(in_q_offset + q_1d_ar).to(tl.float32).reshape(NUM_Q_HEADS, HEAD_SIZE)

        # k & v
        in_k_offset = in_q_offset + Q_SIZE + GATE_SIZE
        in_k_tensor = tl.load(in_k_offset + kv_ar).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
        in_v_offset = in_k_offset + KV_SIZE
        in_v_tensor = tl.load(in_v_offset + kv_ar)
        tl.store(out_v_ptr + token_id * OUT_V_STRIDE_TOKEN + kv_ar, in_v_tensor)

        if HAS_INDEXER:
            if SEPARATE_INDEXER_INPUT:
                index_q_offset = index_projection_ptr + token_id * INDEX_INPUT_ROW_SIZE
            else:
                index_q_offset = in_q_offset + Q_SIZE + GATE_SIZE + 2 * KV_SIZE
            index_q_tensor = tl.load(index_q_offset + iq_ar).to(tl.float32).reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
            index_k_tensor = tl.load(index_q_offset + INDEX_Q_SIZE + ik_ar)
            tl.store(out_index_k_ptr + token_id * INDEX_K_SIZE + ik_ar, index_k_tensor)

        # cos, sin (half-width [1, HALF_ROPE_DIM], avoiding broadcast_to)
        if GATHER_CACHE:
            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), cache_rows - 1)
            h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), cache_rows - 1)
            w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis), 0), cache_rows - 1)
            t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * cache_stride
            if (t_pos == h_pos) & (h_pos == w_pos):
                # Fast-path for pure text / 1D positions: 2 unmasked loads instead of 6 masked gathers.
                cos_half = tl.load(t_cos_offset + cos_offsets).to(tl.float32)[None, :]
                sin_half = tl.load(t_cos_offset + HALF_ROPE_DIM + cos_offsets).to(tl.float32)[None, :]
            else:
                h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * cache_stride
                w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * cache_stride
                cos_half = (
                    tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
                    + tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
                    + tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
                ).to(tl.float32)[None, :]
                sin_half = (
                    tl.load(t_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=t_mask, other=0)
                    + tl.load(h_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=h_mask, other=0)
                    + tl.load(w_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=w_mask, other=0)
                ).to(tl.float32)[None, :]
        else:
            t_cos_offset = cos_sin_ptr + token_id * ROPE_DIM
            h_cos_offset = t_cos_offset + num_tokens * ROPE_DIM
            w_cos_offset = h_cos_offset + num_tokens * ROPE_DIM
            cos_half = (
                tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
                + tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
                + tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
            ).to(tl.float32)[None, :]
            sin_half = (
                tl.load(t_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=t_mask, other=0)
                + tl.load(h_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=h_mask, other=0)
                + tl.load(w_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=w_mask, other=0)
            ).to(tl.float32)[None, :]

        ## compute: RMSNorm + direct half-rotary (no tl.zeros / cat_x / broadcast_to) ##
        # q-rmsnorm + q-mrope
        q_inv_std = tl.rsqrt(tl.sum(in_q_tensor * in_q_tensor, axis=1) / HEAD_SIZE + EPS).reshape(NUM_Q_HEADS, 1)
        q_normalized = in_q_tensor * q_inv_std * q_rmsnorm_weight
        if HAS_BIAS:
            q_normalized = q_normalized + q_bias
        x1 = extract_slice(q_normalized, offsets=(0, 0), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1))
        x2 = extract_slice(q_normalized, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1))
        q_out = q_normalized.to(out_q_ptr.dtype.element_ty)
        q_out = insert_slice(
            q_out,
            (x1 * cos_half - x2 * sin_half).to(out_q_ptr.dtype.element_ty),
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        q_out = insert_slice(
            q_out,
            (x2 * cos_half + x1 * sin_half).to(out_q_ptr.dtype.element_ty),
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if GATE_SIZE > 0:
            tl.store(out_q_ptr + token_id * Q_SIZE + q_2d_out, q_out)
        else:
            tl.store(out_q_ptr + token_id * Q_SIZE + q_1d_ar, q_out.reshape(Q_SIZE))

        # k-rmsnorm + k-mrope
        k_inv_std = tl.rsqrt(tl.sum(in_k_tensor * in_k_tensor, axis=1) / HEAD_SIZE + EPS).reshape(NUM_KV_HEADS, 1)
        k_normalized = in_k_tensor * k_inv_std * k_rmsnorm_weight
        if HAS_BIAS:
            k_normalized = k_normalized + k_bias
        y1 = extract_slice(k_normalized, offsets=(0, 0), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1))
        y2 = extract_slice(
            k_normalized, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1)
        )
        k_out = k_normalized.to(out_k_ptr.dtype.element_ty)
        k_out = insert_slice(
            k_out,
            (y1 * cos_half - y2 * sin_half).to(out_k_ptr.dtype.element_ty),
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        k_out = insert_slice(
            k_out,
            (y2 * cos_half + y1 * sin_half).to(out_k_ptr.dtype.element_ty),
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        tl.store(out_k_ptr + token_id * OUT_K_STRIDE_TOKEN + kv_ar, k_out.reshape(KV_SIZE))

        if HAS_INDEXER:
            index_variance = tl.sum(index_q_tensor * index_q_tensor, axis=1) / INDEX_HEAD_SIZE
            index_reciprocal_std = tl.rsqrt(index_variance + INDEX_EPS).reshape(NUM_INDEX_Q_HEADS, 1)
            index_normalized = (index_q_tensor * index_reciprocal_std * index_q_rmsnorm_weight).to(tl.bfloat16)
            index_first = extract_slice(
                index_normalized, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            index_second = extract_slice(
                index_normalized, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            index_normalized = insert_slice(
                index_normalized,
                ((index_first * cos_half).to(tl.bfloat16) - (index_second * sin_half).to(tl.bfloat16)).to(tl.bfloat16),
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_normalized = insert_slice(
                index_normalized,
                ((index_second * cos_half).to(tl.bfloat16) + (index_first * sin_half).to(tl.bfloat16)).to(tl.bfloat16),
                offsets=(0, HALF_ROPE_DIM),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            tl.store(out_index_q_ptr + token_id * INDEX_Q_SIZE + iq_ar, index_normalized.reshape(INDEX_Q_SIZE))
            if INDEX_PAYLOAD_WIDTH > 0:
                # Pack adjacent BF16 bit patterns into the low/high halves of an int32.
                BF16_BITS: tl.constexpr = 16
                BF16_MASK: tl.constexpr = (1 << BF16_BITS) - 1
                KEY_WORDS: tl.constexpr = INDEX_K_SIZE // 2
                POSITION_AXES: tl.constexpr = INDEX_PAYLOAD_WIDTH - KEY_WORDS
                key_bits = index_k_tensor.to(tl.uint16, bitcast=True).to(tl.int32)
                even_bits = extract_slice(key_bits, offsets=(0,), sizes=(KEY_WORDS,), strides=(2,))
                odd_bits = extract_slice(key_bits, offsets=(1,), sizes=(KEY_WORDS,), strides=(2,))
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
    """Split, normalize and rotate QKV, optionally gathering positions inline.

    With ``positions=None``, preserve the original ABI: cos_sin contains
    gathered rows and Q/K weights already include the unit offset. With
    positions, cos_sin is the full rotary table and Q/K weights are the raw
    zero-centered parameters; unit offsets are added in their dtype in-kernel.
    """
    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    if positions is not None:
        _validate_rope_positions(positions, cos_sin, qkv, rope_dim)
        if not qkv.is_contiguous() or qkv.shape[1] != q_size + gate_size + 2 * kv_size:
            raise ValueError("QSA QKV projection must be packed and contiguous")
        _validate_qk_weights(q_weight, k_weight, head_size, qkv)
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

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    gather_cache = positions is not None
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
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if gather_cache else None,
        position_stride_token=positions.stride(-1) if gather_cache else None,
        cache_stride=cos_sin.stride(0) if gather_cache else None,
        cache_rows=cos_sin.shape[0] if gather_cache else None,
        GATHER_CACHE=gather_cache,
    )

    return q_output, k_output, v_output, gate_output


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
    planar_kv: bool = False,
    write_index_payload: bool = True,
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
    # C8 quantizers consume K and V separately. Preserve the token-major
    # payload by default for PCP all-gather.
    kv_output = (
        projection.new_empty((2, num_tokens, kv_size)).transpose(0, 1)
        if planar_kv
        else projection.new_empty((num_tokens, 2, kv_size))
    )
    index_q_output = torch.empty(
        (num_tokens, index_num_q_heads, index_head_size),
        dtype=projection.dtype,
        device=projection.device,
    )
    index_k_output = torch.empty((num_tokens, 1, index_head_size), dtype=projection.dtype, device=projection.device)
    payload_width = _index_payload_width(index_head_size) if write_index_payload else 0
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
    planar_kv: bool = False,
    write_index_payload: bool = True,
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
    kv = (
        projection.new_empty((2, rows, num_kv_heads * head_size)).transpose(0, 1)
        if planar_kv
        else projection.new_empty((rows, 2, num_kv_heads * head_size))
    )
    index_q = projection.new_empty((rows, index_num_q_heads, index_head_size))
    index_k = projection.new_empty((rows, 1, index_head_size))
    payload_width = _index_payload_width(index_head_size) if write_index_payload else 0
    payload = torch.empty((rows, payload_width), dtype=torch.int32, device=projection.device)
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
