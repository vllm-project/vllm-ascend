#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

"""QKV split + optional RMSNorm + RoPE, registered as ``torch.ops.vllm.vit_qkv_rope``.

The kernel body is ported verbatim from
``fae_ops.triton.src.split_qkv_rmsnorm_rope``; nothing is specialised away.
RMSNorm (Q/K), bias, gate and partial RoPE all stay in the kernel as the
original ``use_qk_norm`` / ``has_bias`` / ``gate_size`` / ``IS_PARTIAL_ROPE``
constexpr branches.

The Qwen2-VL vision encoder has **no** Q/K normalization, so this wrapper calls
the kernel with ``use_qk_norm=False``, ``has_bias=False``, ``has_gate=False``
and full RoPE. The name therefore keeps the ViT-specific ``vit_qkv_rope``: the
RMSNorm capability exists in the kernel, it is simply not enabled for this
model.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

try:
    from vllm_ascend.ops.triton.triton_utils import (
        extract_slice,
        get_vectorcore_num,
        insert_slice,
    )
except ImportError:  # pragma: no cover - only when Triton is unavailable
    extract_slice = None
    insert_slice = None
    get_vectorcore_num = None

_DEFAULT_CORES = 40


def _core_num() -> int:
    if get_vectorcore_num is not None:
        try:
            return get_vectorcore_num()
        except Exception:  # device properties not initialised (standalone use)
            pass
    return _DEFAULT_CORES


@triton.jit(
    do_not_specialize=["num_tokens", "front_core_num", "num_tokens_each_front_core", "num_tokens_each_tail_core"]
)
def vit_qkv_rope_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_ptr: torch.Tensor,
    sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    sequence,
    batch,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    has_bias: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope_dim: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    gate_size: tl.constexpr,
    use_qk_norm: tl.constexpr,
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

    if use_qk_norm:
        q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, head_size))
        k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, head_size))

    if has_bias:
        q_bias = tl.load(q_bias_ptr + tl.arange(0, head_size))
        k_bias = tl.load(k_bias_ptr + tl.arange(0, head_size))

    for index in tl.range(loop_num):
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + (block_offset + index) * (q_size + gate_size + 2 * kv_size)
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

        # cos, sin - standard RoPE: separate pointers
        # cos layout: [seq_len, half_rope_dim], sin layout: [seq_len, half_rope_dim]
        # Indexed by sequence position (shared across batch)
        global_id = block_offset + index
        sid = global_id // batch
        bid = global_id % batch

        cos_offset = cos_ptr + sid * half_rope_dim
        sin_offset = sin_ptr + sid * half_rope_dim

        cos_tensor = tl.load(cos_offset + tl.arange(0, half_rope_dim)).to(tl.float32)
        sin_tensor = tl.load(sin_offset + tl.arange(0, half_rope_dim)).to(tl.float32)

        # broadcast cos/sin to match [1, rope_dim] for element-wise ops with [num_heads, rope_dim]
        cos_tensor = cos_tensor.reshape(1, half_rope_dim)
        cos_tensor = tl.broadcast_to(cos_tensor, (2, half_rope_dim)).reshape(1, rope_dim)

        sin_tensor = sin_tensor.reshape(1, half_rope_dim)
        sin_tensor = tl.broadcast_to(sin_tensor, (2, half_rope_dim)).reshape(1, rope_dim)

        ## compute ##

        if use_qk_norm:
            # q-rmsnorm
            squares = in_q_tensor * in_q_tensor
            variances = tl.sum(squares, axis=1) / head_size
            reciprocal_std = (1 / tl.sqrt(variances + eps)).reshape(num_q_heads, 1)
            q_normalized = in_q_tensor * reciprocal_std
            q_normalized = q_normalized * q_rmsnorm_weight
            if has_bias:
                q_normalized = q_normalized + q_bias

            # k-rmsnorm
            squares = in_k_tensor * in_k_tensor
            variances = tl.sum(squares, axis=1) / head_size
            reciprocal_std = (1 / tl.sqrt(variances + eps)).reshape(num_kv_heads, 1)
            k_normalized = in_k_tensor * reciprocal_std
            k_normalized = k_normalized * k_rmsnorm_weight
            if has_bias:
                k_normalized = k_normalized + k_bias
        else:
            q_normalized = in_q_tensor
            k_normalized = in_k_tensor

        # q-rope (Neox-style: split into halves, rotate, apply cos/sin)
        x1 = extract_slice(
            q_normalized,
            offsets=(0, 0),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        x2 = extract_slice(
            q_normalized,
            offsets=(0, half_rope_dim),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        cat_x = tl.zeros((num_q_heads, rope_dim), dtype=tl.float32)
        cat_x = insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        cat_x = insert_slice(
            cat_x,
            x1,
            offsets=(0, half_rope_dim),
            sizes=(num_q_heads, half_rope_dim),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                q_normalized,
                offsets=(0, 0),
                sizes=(num_q_heads, rope_dim),
                strides=(1, 1),
            )
        else:
            orig_qk = q_normalized
        roped_q = cat_x * sin_tensor + orig_qk * cos_tensor

        # k-rope
        y1 = extract_slice(
            k_normalized,
            offsets=(0, 0),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        y2 = extract_slice(
            k_normalized,
            offsets=(0, half_rope_dim),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        cat_y = tl.zeros((num_kv_heads, rope_dim), dtype=tl.float32)
        cat_y = insert_slice(
            cat_y,
            -y2,
            offsets=(0, 0),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        cat_y = insert_slice(
            cat_y,
            y1,
            offsets=(0, half_rope_dim),
            sizes=(num_kv_heads, half_rope_dim),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                k_normalized,
                offsets=(0, 0),
                sizes=(num_kv_heads, rope_dim),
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
                sizes=(num_q_heads, rope_dim),
                strides=(1, 1),
            )
            k_normalized = insert_slice(
                k_normalized,
                roped_k,
                offsets=(0, 0),
                sizes=(num_kv_heads, rope_dim),
                strides=(1, 1),
            )
        else:
            q_normalized = roped_q
            k_normalized = roped_k

        out_q_offset = out_q_ptr + (bid * sequence + sid) * q_size
        out_k_offset = out_k_ptr + (bid * sequence + sid) * kv_size
        out_v_offset = out_v_ptr + (bid * sequence + sid) * kv_size

        tl.store(out_q_offset + tl.arange(0, q_size), q_normalized.reshape(q_size))
        tl.store(out_k_offset + tl.arange(0, kv_size), k_normalized.reshape(kv_size))
        tl.store(out_v_offset + tl.arange(0, kv_size), in_v_tensor)

        if gate_size > 0:
            out_gate_offset = out_gate_ptr + (bid * sequence + sid) * gate_size
            tl.store(out_gate_offset + tl.arange(0, gate_size), in_gate_tensor)


def vit_qkv_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV split + (optional) RMSNorm + RoPE, ViT configuration.

    Args:
        qkv: ``[sequence, batch, num_q_heads*head_size + 2*num_kv_heads*head_size]``.
        cos: ``[sequence, head_size // 2]``.
        sin: ``[sequence, head_size // 2]``.

    Returns:
        ``q``, ``k``, ``v`` shaped ``[batch, sequence, heads, head_size]`` and an
        empty gate tensor. RMSNorm, bias and gate are compiled out because the
        vision encoder has none of them.
    """
    core_num = _core_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    sequence = qkv.shape[0]
    batch = qkv.shape[1]

    num_tokens = sequence * batch

    gate_size = 0

    rope_dim = head_size
    IS_PARTIAL_ROPE = False

    # When tokens do not divide evenly across cores, the front cores take one extra token each.
    front_core_num = core_num
    if num_tokens % core_num != 0:
        front_core_num = num_tokens % core_num

    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num

    tail_core_num = 0
    if num_tokens > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tokens // core_num

    q_output = torch.empty(batch, sequence, num_q_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    gate_output = torch.empty(batch, sequence, gate_size, device=qkv.device, dtype=qkv.dtype)

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = False
    use_qk_norm = False

    # The RMSNorm / bias pointers are unused (compiled out), but the kernel
    # signature still expects tensors.
    dummy = torch.empty(1, device=qkv.device, dtype=qkv.dtype)

    vit_qkv_rope_kernel[(block_dim,)](
        qkv,
        dummy,
        dummy,
        dummy,
        dummy,
        cos,
        sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        sequence,
        batch,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        1e-6,
        has_bias,
        rope_dim,
        rope_dim // 2,
        IS_PARTIAL_ROPE,
        gate_size,
        use_qk_norm,
    )

    return q_output, k_output, v_output, gate_output


def vit_qkv_rope_fake(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sequence = qkv.shape[0]
    batch = qkv.shape[1]
    q_output = torch.empty(batch, sequence, num_q_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    gate_output = torch.empty(batch, sequence, 0, device=qkv.device, dtype=qkv.dtype)
    return q_output, k_output, v_output, gate_output


direct_register_custom_op(
    op_name="vit_qkv_rope",
    op_func=vit_qkv_rope,
    fake_impl=vit_qkv_rope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
