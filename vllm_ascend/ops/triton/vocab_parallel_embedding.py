# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused Triton kernel for tensor-parallel VocabParallelEmbedding."""

from functools import cache
from typing import Any

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import DEFAULT_UB_SIZE_BYTES
from vllm_ascend.utils import is_internal_npu_format

# Minimum hidden-dimension tile (256 B in BF16/FP16 = 8x 32B Ascend vector blocks).
_MIN_BLOCK_H = 128
# Upper tile cap covering hidden sizes up to 8192 (e.g., DeepSeek H=7168, Llama H=8192)
# in a single contiguous GM->UB vector burst per token row.
_MAX_BLOCK_H = 8192
# Conservative UB bytes per lane (up to 4B FP32 values + 4B int32 lane offsets + 1B mask
# plus compiler double-buffering/scratch). Allows 8192 lanes on 192 KB UB (A2/A3/A5)
# and automatically steps down on smaller UB devices.
_UB_BYTES_PER_LANE = 24
# Minimum plausible UB size in bytes and candidate driver property keys
# (matching vllm_ascend.ops.triton.triton_utils).
_MIN_UB_SIZE_BYTES = 4 * 1024
_UB_SIZE_PROPERTY_KEYS = (
    "ub_size",
    "max_ub_size",
    "unified_buffer_size",
    "max_shared_memory",
    "max_shared_mem",
)


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _prev_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n.bit_length() - 1)


def _select_block_h(hidden_size: int, ub_size_bytes: int) -> int:
    """Choose a power-of-two hidden tile that keeps each row in one tile when UB allows.

    NPUGraph measurements on Ascend 910B4-1 across H=128..7168 show that fitting a
    token row into a single tile (n_h_tiles == 1) avoids repeated token-ID loads and
    split DMA transfers, cutting latency by 1.5x-4.2x compared with multi-tile splits
    while compiling only one BLOCK_H variant per model hidden size.
    """
    ub_cap = min(_MAX_BLOCK_H, _prev_power_of_2(max(_MIN_BLOCK_H, ub_size_bytes // _UB_BYTES_PER_LANE)))
    return min(max(_next_power_of_2(hidden_size), _MIN_BLOCK_H), ub_cap)


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device())


def _get_triton_device_properties_dict(device_index: int) -> dict[str, Any]:
    return triton.runtime.driver.active.utils.get_device_properties(device_index)


@cache
def _query_triton_device_properties(device_index: int) -> tuple[int, int]:
    device_properties = _get_triton_device_properties_dict(device_index)
    num_vectorcores = int(device_properties.get("num_vectorcore", -1))
    if num_vectorcores <= 0:
        raise ValueError(f"Invalid Triton num_vectorcore for device {device_index}: {num_vectorcores}")
    ub_size_bytes = DEFAULT_UB_SIZE_BYTES
    for key in _UB_SIZE_PROPERTY_KEYS:
        value = device_properties.get(key)
        if isinstance(value, (int, float)) and value >= _MIN_UB_SIZE_BYTES:
            ub_size_bytes = int(value)
            break
    return num_vectorcores, ub_size_bytes


def _get_triton_device_properties(device: torch.device) -> tuple[int, int] | None:
    try:
        return _query_triton_device_properties(_resolve_device_index(device))
    except Exception:
        return None


def _is_npu_tensor_pair(input_: torch.Tensor, weight: torch.Tensor) -> bool:
    return weight.device.type == "npu" and input_.device == weight.device


def _pytorch_vocab_parallel_embedding(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    org_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    if added_vocab_start_index == added_vocab_end_index:
        valid_offset = org_vocab_start_index * org_mask
        vocab_mask = org_mask
    else:
        added_mask = (input_ >= added_vocab_start_index) & (input_ < added_vocab_end_index)
        added_offset = added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index) - num_org_vocab_padding
        valid_offset = (org_vocab_start_index * org_mask) + (added_offset * added_mask)
        vocab_mask = org_mask | added_mask
    masked_input = vocab_mask * (input_ - valid_offset)
    out = F.embedding(masked_input.long(), weight)
    out.masked_fill_((~vocab_mask).unsqueeze(-1), 0)
    return out


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "hidden_size",
            "stride_w_v",
            "stride_o_m",
            "org_start",
            "org_end",
            "added_start",
            "added_end",
            "added_offset",
            "num_h_tiles",
            "total_tiles",
        ],
        do_not_specialize_on_alignment=["input_ptr"],
    )
    def _fused_vocab_parallel_embed_kernel(
        input_ptr,
        weight_ptr,
        output_ptr,
        hidden_size,
        stride_w_v,
        stride_o_m,
        org_start,
        org_end,
        added_start,
        added_end,
        added_offset,
        num_h_tiles,
        total_tiles,
        HAS_ADDED: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused vocab-range mask, embedding gather, and out-of-range zero-fill."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offs_base = tl.arange(0, BLOCK_H)
        stride_w_v_64 = stride_w_v.to(tl.int64)
        stride_o_m_64 = stride_o_m.to(tl.int64)
        org_start_64 = org_start.to(tl.int64)
        org_end_64 = org_end.to(tl.int64)
        if HAS_ADDED:
            added_start_64 = added_start.to(tl.int64)
            added_end_64 = added_end.to(tl.int64)
            added_offset_64 = added_offset.to(tl.int64)
        for tile_id in range(pid, total_tiles, num_progs):
            m = tile_id // num_h_tiles
            h_tile = tile_id - m * num_h_tiles
            m64 = m.to(tl.int64)
            tok = tl.load(input_ptr + m64).to(tl.int64)
            in_org = (tok >= org_start_64) & (tok < org_end_64)
            if HAS_ADDED:
                in_added = (tok >= added_start_64) & (tok < added_end_64)
                valid = in_org | in_added
                local_idx = tl.where(in_org, tok - org_start_64, tok - added_offset_64)
            else:
                valid = in_org
                local_idx = tok - org_start_64
            safe_idx = tl.where(valid, local_idx, 0)
            offs_h = h_tile * BLOCK_H + offs_base
            h_mask = offs_h < hidden_size
            vals = tl.load(
                weight_ptr + safe_idx * stride_w_v_64 + offs_h,
                mask=h_mask & valid,
                other=0.0,
            )
            tl.store(output_ptr + m64 * stride_o_m_64 + offs_h, vals, mask=h_mask)


def _ascend_fused_vocab_parallel_embedding(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    hidden_size = weight.shape[1]
    num_tokens = input_.numel()
    if num_tokens == 0 or hidden_size == 0:
        return weight.new_empty((*input_.shape, hidden_size))
    if weight.shape[0] == 0:
        return weight.new_zeros((*input_.shape, hidden_size))

    device_props = (
        _get_triton_device_properties(weight.device)
        if (
            HAS_TRITON
            and _is_npu_tensor_pair(input_, weight)
            and weight.stride(1) == 1
            and not is_internal_npu_format(weight)
        )
        else None
    )
    if device_props is None:
        return _pytorch_vocab_parallel_embedding(
            input_,
            weight,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        )

    num_vectorcores, ub_size_bytes = device_props
    in_1d = input_.reshape(-1)
    if not in_1d.is_contiguous():
        in_1d = in_1d.contiguous()
    out = weight.new_empty((*input_.shape, hidden_size))
    out_2d = out.view(num_tokens, hidden_size)
    has_added = added_vocab_start_index != added_vocab_end_index
    added_offset = (
        added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index) - num_org_vocab_padding
        if has_added
        else 0
    )
    block_h = _select_block_h(hidden_size, ub_size_bytes)
    num_h_tiles = (hidden_size + block_h - 1) // block_h
    total_tiles = num_tokens * num_h_tiles
    num_progs = min(total_tiles, num_vectorcores)
    with torch.npu.device(weight.device):
        _fused_vocab_parallel_embed_kernel[(num_progs,)](
            in_1d,
            weight,
            out_2d,
            hidden_size,
            weight.stride(0),
            out_2d.stride(0),
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
            added_offset,
            num_h_tiles,
            total_tiles,
            HAS_ADDED=has_added,
            BLOCK_H=block_h,
        )
    return out


def _ascend_fused_vocab_parallel_embedding_fake(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    del (
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
    return weight.new_empty((*input_.shape, weight.shape[1]))


direct_register_custom_op(
    op_name="ascend_fused_vocab_parallel_embedding",
    op_func=_ascend_fused_vocab_parallel_embedding,
    fake_impl=_ascend_fused_vocab_parallel_embedding_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fused_vocab_parallel_embedding(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    """Invoke the fused tensor-parallel VocabParallelEmbedding custom op."""
    return torch.ops.vllm.ascend_fused_vocab_parallel_embedding(
        input_,
        weight,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
