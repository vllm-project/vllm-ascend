# SPDX-License-Identifier: Apache-2.0
"""2D group-index packing and fused INT8 C8 KV cache writes for Qwen4Exp QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout

_PACK_2D_BLOCK_M = 8
_PACK_2D_MAX_RESIDUAL = 16


@triton.jit
def _compute_qsa_pack_bounds(
    query_position,
    request,
    sequence_lengths_ptr,
    stride_sequence_lengths,
    valid_row,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request * stride_sequence_lengths,
        mask=valid_row & (request >= 0) & (request < num_requests),
        other=0,
    )
    complete_groups = tl.maximum(
        tl.minimum(
            tl.minimum((query_position + 1) // COMPRESS_RATIO, sequence_length // COMPRESS_RATIO),
            BLOCK_TOPK,
        ),
        0,
    ).to(tl.int32)
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.minimum((query_position + 1) - tail_start, COMPRESS_RATIO - 1)
    valid_tail_count = tl.maximum(tl.minimum(tail_count, sequence_length - tail_start), 0).to(tl.int32)
    return complete_groups, tail_start, valid_tail_count


@triton.jit
def _pack_qsa_group_indices_2d_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    num_rows,
    num_requests,
    BLOCK_M: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    WRITE_RESIDUAL: tl.constexpr = True,
) -> None:
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_rows
    safe_rows = tl.minimum(rows, num_rows - 1).to(tl.int64)
    query_position = tl.load(query_positions_ptr + safe_rows, mask=row_mask, other=0)
    request = tl.load(token_to_req_ptr + safe_rows, mask=row_mask, other=-1)
    complete_groups, tail_start, valid_tail_count = _compute_qsa_pack_bounds(
        query_position,
        request,
        sequence_lengths_ptr,
        stride_sequence_lengths,
        row_mask,
        num_requests,
        BLOCK_TOPK=BLOCK_TOPK,
        COMPRESS_RATIO=COMPRESS_RATIO,
    )
    # Split power-of-2 group block and residual tail so Triton-Ascend emits
    # contiguous 2D burst DMA without padding 515 columns up to 1024.
    group_cols = tl.arange(0, BLOCK_TOPK)
    groups = tl.load(
        block_indices_ptr + safe_rows[:, None] * stride_blocks_row + group_cols[None, :] * stride_blocks_column,
        mask=row_mask[:, None] & (group_cols[None, :] < complete_groups[:, None]),
        other=-1,
    )
    tl.store(
        output_ptr + safe_rows[:, None] * stride_output_row + group_cols[None, :] * stride_output_column,
        groups,
        mask=row_mask[:, None],
    )
    if WRITE_RESIDUAL:
        RESIDUAL: tl.constexpr = COMPRESS_RATIO - 1
        tail_cols = tl.arange(0, TAIL_BLOCK)
        tail_vals = tl.where(
            tail_cols[None, :] < valid_tail_count[:, None],
            tail_start.to(tl.int32)[:, None] + tail_cols[None, :],
            -1,
        )
        tl.store(
            output_ptr
            + safe_rows[:, None] * stride_output_row
            + (BLOCK_TOPK + tail_cols)[None, :] * stride_output_column,
            tail_vals,
            mask=row_mask[:, None] & (tail_cols < RESIDUAL)[None, :],
        )


@triton.jit
def _pack_qsa_group_indices_and_store_c8_kv_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    key_scales_ptr,
    v_scale_ptr,
    slots_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    stride_key_row,
    stride_key_head,
    stride_key_dim,
    stride_value_row,
    stride_value_head,
    stride_value_dim,
    stride_kc_page,
    stride_kc_token,
    stride_kc_head,
    stride_vc_page,
    stride_vc_token,
    stride_vc_head,
    stride_ks_page,
    stride_ks_token,
    stride_ks_head,
    rows,
    num_store_rows,
    num_requests,
    capacity,
    PAGE_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    HEADS: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    VALUE_MIN: tl.constexpr = -128.0,
) -> None:
    row = tl.program_id(0)
    selection_row = row < rows
    query_position = tl.load(query_positions_ptr + row, mask=selection_row, other=0)
    request = tl.load(token_to_req_ptr + row, mask=selection_row, other=-1)
    complete_groups, tail_start, valid_tail_count = _compute_qsa_pack_bounds(
        query_position,
        request,
        sequence_lengths_ptr,
        stride_sequence_lengths,
        selection_row,
        num_requests,
        BLOCK_TOPK=BLOCK_TOPK,
        COMPRESS_RATIO=COMPRESS_RATIO,
    )
    g_cols = tl.arange(0, BLOCK_TOPK)
    groups = tl.load(
        block_indices_ptr + row.to(tl.int64) * stride_blocks_row + g_cols * stride_blocks_column,
        mask=selection_row & (g_cols < complete_groups),
        other=-1,
    )
    out_row_base = output_ptr + row.to(tl.int64) * stride_output_row
    tl.store(out_row_base + g_cols * stride_output_column, groups, mask=selection_row)
    tail_len: tl.constexpr = COMPRESS_RATIO - 1
    t_cols = tl.arange(0, TAIL_BLOCK)
    tails = tl.where(t_cols < valid_tail_count, tail_start.to(tl.int32) + t_cols, -1)
    tl.store(
        out_row_base + (BLOCK_TOPK + t_cols) * stride_output_column,
        tails,
        mask=selection_row & (t_cols < tail_len),
    )

    store_row = row < num_store_rows
    slot = tl.load(slots_ptr + row, mask=store_row, other=-1).to(tl.int64)
    if store_row & (slot >= 0) & (slot < capacity):
        page = slot // PAGE_SIZE
        token = slot % PAGE_SIZE
        dim = tl.arange(0, KV_BLOCK)
        dmask = dim < KV_WIDTH
        for head in tl.static_range(HEADS):
            k_val = tl.load(
                key_ptr + row.to(tl.int64) * stride_key_row + head * stride_key_head + dim * stride_key_dim,
                mask=dmask,
                other=0.0,
            ).to(tl.float32)
            k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_val), 0), QUANT_MAX), SCALE_MIN)
            k_q = tl.minimum(tl.maximum(round_c8_symmetric(k_val, k_sc), -QUANT_MAX), QUANT_MAX).to(tl.int8)
            tl.store(
                key_cache_ptr + page * stride_kc_page + token * stride_kc_token + head * stride_kc_head + dim,
                k_q,
                mask=dmask,
            )
            tl.store(key_scales_ptr + page * stride_ks_page + token * stride_ks_token + head * stride_ks_head, k_sc)
            v_val = tl.load(
                value_ptr + row.to(tl.int64) * stride_value_row + head * stride_value_head + dim * stride_value_dim,
                mask=dmask,
                other=0.0,
            ).to(tl.float32)
            vs_row = tl.load(v_scale_ptr + head * KV_WIDTH + dim, mask=dmask, other=1.0)
            v_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v_val, vs_row))
            v_q = tl.minimum(tl.maximum(v_q, VALUE_MIN), QUANT_MAX).to(tl.int8)
            tl.store(
                value_cache_ptr + page * stride_vc_page + token * stride_vc_token + head * stride_vc_head + dim,
                v_q,
                mask=dmask,
            )


def pack_qsa_group_indices_2d_npu(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    block_topk: int,
    compress_ratio: int,
    *,
    write_residual: bool = True,
) -> torch.Tensor:
    """Pack power-of-two QSA group indices (and optional residual tail) with 2D burst DMA."""
    _pack_qsa_group_indices_2d_kernel[(triton.cdiv(block_indices.shape[0], _PACK_2D_BLOCK_M),)](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        sequence_lengths.stride(0),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_M=_PACK_2D_BLOCK_M,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TAIL_BLOCK=triton.next_power_of_2(compress_ratio - 1),
        WRITE_RESIDUAL=write_residual,
        num_warps=4,
    )
    return out


def pack_qsa_group_indices_and_store_c8_kv_npu(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scale_cache: torch.Tensor,
    v_scale: torch.Tensor,
    slot_mapping: torch.Tensor,
    source_row_map: torch.Tensor | None,
    block_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Pack QSA group/tail indices and quantize/store multi-head NHD/HND INT8 C8 KV in one launch."""
    kc_view, vc_view = key_cache, value_cache
    heads, kv_layout = resolve_qsa_kv_layout(kc_view)
    if kv_layout == "PA_BNBD":
        kc_view = kc_view.transpose(1, 2)
        vc_view = vc_view.transpose(1, 2)
    dim = kc_view.shape[-1]
    if key.ndim == 2 and key.shape[1] == heads * dim and value.shape == key.shape:
        key_3d, val_3d = key.view(key.shape[0], heads, dim), value.view(value.shape[0], heads, dim)
    elif key.ndim == 3 and key.shape[1:] == (heads, dim) and value.shape == key.shape:
        key_3d, val_3d = key, value
    else:
        raise ValueError("QSA fused INT8 C8 K/V rows do not match cache head/dim layout")
    if (
        kc_view.dtype != torch.int8
        or vc_view.dtype != torch.int8
        or vc_view.shape != kc_view.shape
        or kc_view.stride(-1) != 1
        or vc_view.stride(-1) != 1
        or source_row_map is not None
        or block_topk <= 0
        or (block_topk & (block_topk - 1)) != 0
        or not (1 <= compress_ratio - 1 <= _PACK_2D_MAX_RESIDUAL)
    ):
        raise ValueError("QSA fused INT8 C8 K/V store has an incompatible layout")
    slots = slot_mapping.reshape(-1)
    if slots.stride(0) != 1:
        raise ValueError("QSA cache stores require contiguous flattened slot mappings")
    ks_raw = (
        key_scale_cache.squeeze(-1)
        if key_scale_cache.ndim == 4 and key_scale_cache.shape[-1] == 1
        else key_scale_cache
    )
    ks_view = ks_raw.transpose(1, 2)
    num_updates = min(slots.shape[0], key_3d.shape[0], val_3d.shape[0])
    launch_rows = max(block_indices.shape[0], num_updates)
    if launch_rows == 0:
        return out
    _pack_qsa_group_indices_and_store_c8_kv_kernel[(launch_rows,)](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        key_3d,
        val_3d,
        kc_view,
        vc_view,
        ks_view,
        v_scale.contiguous().reshape(-1),
        slots,
        block_indices.stride(0),
        block_indices.stride(1),
        sequence_lengths.stride(0),
        out.stride(0),
        out.stride(1),
        *key_3d.stride(),
        *val_3d.stride(),
        *kc_view.stride()[:3],
        *vc_view.stride()[:3],
        *ks_view.stride(),
        block_indices.shape[0],
        num_updates,
        sequence_lengths.shape[0],
        kc_view.shape[0] * kc_view.shape[1],
        PAGE_SIZE=kc_view.shape[1],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        TAIL_BLOCK=triton.next_power_of_2(compress_ratio - 1),
        HEADS=heads,
        KV_WIDTH=dim,
        KV_BLOCK=triton.next_power_of_2(dim),
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=4,
    )
    return out


__all__ = [
    "pack_qsa_group_indices_2d_npu",
    "pack_qsa_group_indices_and_store_c8_kv_npu",
]
