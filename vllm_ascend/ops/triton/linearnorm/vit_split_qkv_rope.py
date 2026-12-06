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

"""QKV split + RoPE in one pass, registered as ``torch.ops.vllm.vit_qkv_rope``.

The kernel body is adapted from ``fae_ops.triton.src.split_qkv_rmsnorm_rope``
with the RMSNorm, bias, gate and partial-RoPE branches removed: the Qwen2-VL
vision encoder has no Q/K normalization and no gate, its projection bias is
already applied inside the ``qkv`` linear, and it always uses full-width
NeoX-half RoPE, so those branches would be dead code here.

The Qwen2-VL vision encoder has ``embed_dim=1280`` with 16 heads, so the
attention head dimension is even and ``rope_dim == head_size``.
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
    extract_slice = None  # type: ignore[assignment]
    insert_slice = None  # type: ignore[assignment]
    get_vectorcore_num = None  # type: ignore[assignment]

_DEFAULT_CORES = 40


def _core_num() -> int:
    if get_vectorcore_num is not None:
        try:
            return get_vectorcore_num()
        except Exception:  # device properties not initialised (standalone use)
            pass
    return _DEFAULT_CORES


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "sequence",
        "batch",
    ]
)
def vit_qkv_rope_kernel(
    in_qkv_ptr: torch.Tensor,
    cos_ptr: torch.Tensor,
    sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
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
    rope_dim: tl.constexpr,
    half_rope_dim: tl.constexpr,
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

    for index in tl.range(loop_num):
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + (block_offset + index) * (q_size + 2 * kv_size)
        in_q_tensor = tl.load(in_q_offset + tl.arange(0, q_size)).to(tl.float32).reshape(num_q_heads, head_size)
        # k
        in_k_offset = in_q_offset + q_size
        in_k_tensor = tl.load(in_k_offset + tl.arange(0, kv_size)).to(tl.float32).reshape(num_kv_heads, head_size)
        # v
        in_v_offset = in_k_offset + kv_size
        in_v_tensor = tl.load(in_v_offset + tl.arange(0, kv_size))

        # cos, sin: [seq_len, half_rope_dim] indexed by sequence position (shared across batch)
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
        q_normalized = in_q_tensor
        k_normalized = in_k_tensor

        # q-rope (NeoX-half style: split into halves, rotate, apply cos/sin)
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
        roped_q = cat_x * sin_tensor + q_normalized * cos_tensor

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
        roped_k = cat_y * sin_tensor + k_normalized * cos_tensor

        q_normalized = roped_q
        k_normalized = roped_k

        ## store ##
        out_q_offset = out_q_ptr + (bid * sequence + sid) * q_size
        out_k_offset = out_k_ptr + (bid * sequence + sid) * kv_size
        out_v_offset = out_v_ptr + (bid * sequence + sid) * kv_size

        tl.store(out_q_offset + tl.arange(0, q_size), q_normalized.reshape(q_size))
        tl.store(out_k_offset + tl.arange(0, kv_size), k_normalized.reshape(kv_size))
        tl.store(out_v_offset + tl.arange(0, kv_size), in_v_tensor)


def vit_qkv_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV split + RoPE for the Qwen2-VL vision encoder.

    Args:
        qkv: ``[sequence, batch, num_q_heads*head_size + 2*num_kv_heads*head_size]``.
        cos: ``[sequence, head_size // 2]``.
        sin: ``[sequence, head_size // 2]``.

    Returns:
        ``q``, ``k``, ``v`` shaped ``[batch, sequence, heads, head_size]``.
    """
    core_num = _core_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    sequence = qkv.shape[0]
    batch = qkv.shape[1]

    num_tokens = sequence * batch

    rope_dim = head_size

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

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    vit_qkv_rope_kernel[(block_dim,)](
        qkv,
        cos,
        sin,
        q_output,
        k_output,
        v_output,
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
        rope_dim,
        rope_dim // 2,
    )

    return q_output, k_output, v_output


def vit_qkv_rope_fake(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequence = qkv.shape[0]
    batch = qkv.shape[1]
    q_output = torch.empty(batch, sequence, num_q_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(batch, sequence, num_kv_heads, head_size, device=qkv.device, dtype=qkv.dtype)
    return q_output, k_output, v_output


direct_register_custom_op(
    op_name="vit_qkv_rope",
    op_func=vit_qkv_rope,
    fake_impl=vit_qkv_rope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
