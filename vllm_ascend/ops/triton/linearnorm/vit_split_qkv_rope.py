#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

try:
    from vllm_ascend.ops.triton.triton_utils import (
        extract_slice,
        get_vectorcore_num,
        insert_slice,
    )
except ImportError:
    extract_slice = None
    insert_slice = None
    get_vectorcore_num = None

_DEFAULT_CORES = 40


def _core_num() -> int:
    if get_vectorcore_num is not None:
        try:
            return get_vectorcore_num()
        except Exception:
            pass
    return _DEFAULT_CORES


@triton.jit
def _apply_rope(x, cos, sin, NUM_HEADS: tl.constexpr, HEAD_SIZE: tl.constexpr):
    HALF: tl.constexpr = HEAD_SIZE // 2
    left = extract_slice(x, offsets=(0, 0), sizes=(NUM_HEADS, HALF), strides=(1, 1))
    right = extract_slice(x, offsets=(0, HALF), sizes=(NUM_HEADS, HALF), strides=(1, 1))
    rotated = tl.zeros((NUM_HEADS, HEAD_SIZE), dtype=tl.float32)
    rotated = insert_slice(rotated, -right, offsets=(0, 0), sizes=(NUM_HEADS, HALF), strides=(1, 1))
    rotated = insert_slice(rotated, left, offsets=(0, HALF), sizes=(NUM_HEADS, HALF), strides=(1, 1))
    return rotated * sin + x * cos


@triton.jit(
    do_not_specialize=[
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
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    sequence,
    batch,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
):
    WIDTH: tl.constexpr = NUM_HEADS * HEAD_SIZE
    HALF: tl.constexpr = HEAD_SIZE // 2
    block_idx = tl.program_id(0)

    loop_num = num_tokens_each_front_core
    block_offset = block_idx * loop_num
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core
        block_offset = front_core_num * num_tokens_each_front_core + (block_idx - front_core_num) * loop_num

    for index in tl.range(loop_num):
        token = block_offset + index
        sid = token // batch
        bid = token % batch
        offsets = tl.arange(0, WIDTH)
        src = in_qkv_ptr + token * (3 * WIDTH)
        q = tl.load(src + offsets).to(tl.float32).reshape(NUM_HEADS, HEAD_SIZE)
        k = tl.load(src + WIDTH + offsets).to(tl.float32).reshape(NUM_HEADS, HEAD_SIZE)
        v = tl.load(src + 2 * WIDTH + offsets)
        rotary_offsets = sid * HALF + tl.arange(0, HALF)
        cos = tl.load(cos_ptr + rotary_offsets).to(tl.float32)
        sin = tl.load(sin_ptr + rotary_offsets).to(tl.float32)
        cos = tl.broadcast_to(cos.reshape(1, HALF), (2, HALF)).reshape(1, HEAD_SIZE)
        sin = tl.broadcast_to(sin.reshape(1, HALF), (2, HALF)).reshape(1, HEAD_SIZE)
        dst = (bid * sequence + sid) * WIDTH + offsets
        tl.store(out_q_ptr + dst, _apply_rope(q, cos, sin, NUM_HEADS, HEAD_SIZE).reshape(WIDTH))
        tl.store(out_k_ptr + dst, _apply_rope(k, cos, sin, NUM_HEADS, HEAD_SIZE).reshape(WIDTH))
        tl.store(out_v_ptr + dst, v)


def vit_qkv_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_size <= 0:
        raise ValueError(
            f"attention geometry must be positive, got num_q_heads={num_q_heads}, "
            f"num_kv_heads={num_kv_heads}, head_size={head_size}"
        )
    if head_size % 2 != 0:
        raise ValueError(f"head_size must be even for NeoX-half RoPE, got {head_size}")
    if num_kv_heads != num_q_heads:
        raise ValueError(
            f"GQA is not yet validated for this operator: num_kv_heads={num_kv_heads} != num_q_heads={num_q_heads}"
        )
    width = 3 * num_q_heads * head_size
    if qkv.dim() != 3 or qkv.shape[2] != width:
        raise ValueError(f"qkv must be [sequence, batch, {width}], got {tuple(qkv.shape)}")
    expected_cs = (qkv.shape[0], head_size // 2)
    if tuple(cos.shape) != expected_cs or tuple(sin.shape) != expected_cs:
        raise ValueError(f"cos/sin must have shape {expected_cs}, got {tuple(cos.shape)} / {tuple(sin.shape)}")
    if not (qkv.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
        raise ValueError("qkv, cos and sin must be contiguous")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"unsupported dtype {qkv.dtype}; expected float16 or bfloat16")
    if cos.device != qkv.device or sin.device != qkv.device:
        raise ValueError("qkv, cos and sin must be on the same device")
    if cos.dtype != qkv.dtype or sin.dtype != qkv.dtype:
        raise ValueError(f"cos/sin dtype must match qkv dtype ({qkv.dtype}), got {cos.dtype} / {sin.dtype}")

    sequence, batch, _ = qkv.shape
    outputs = _allocate_outputs(qkv, cos, sin, num_q_heads, num_kv_heads, head_size)
    num_tokens = sequence * batch
    if num_tokens == 0:
        return outputs

    cores = _core_num()
    tail, remainder = divmod(num_tokens, cores)
    vit_qkv_rope_kernel[(min(num_tokens, cores),)](
        qkv,
        cos,
        sin,
        *outputs,
        remainder or cores,
        tail + int(remainder != 0),
        tail,
        sequence,
        batch,
        num_q_heads,
        head_size,
    )
    return outputs


def _allocate_outputs(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequence, batch, _ = qkv.shape
    q = qkv.new_empty((batch, sequence, num_q_heads, head_size))
    k = qkv.new_empty((batch, sequence, num_kv_heads, head_size))
    return q, k, torch.empty_like(k)


direct_register_custom_op(
    op_name="vit_qkv_rope",
    op_func=vit_qkv_rope,
    fake_impl=_allocate_outputs,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
