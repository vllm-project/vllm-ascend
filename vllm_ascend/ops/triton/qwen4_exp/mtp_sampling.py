# SPDX-License-Identifier: Apache-2.0
"""Fused local-argmax pair packing and Tensor-Parallel reduction for MTP drafts.

Each TP rank selects a local argmax, packs ``(ordered_logit_key, global_token_id)``
into an int32 pair, and exchanges only those pairs instead of gathering the full
``[rows, vocab]`` logits tensor. The reduction keeps the lowest token ID on ties
by preferring the first (lowest-rank) shard for equal keys.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

_NAN_ORDERED_KEY = 0x7FFFFFFF


def _float32_to_ordered_int32_torch(vals: torch.Tensor) -> torch.Tensor:
    """Encode Ascend ArgMax ordering, including NaNs and signed zero."""
    bits = vals.to(torch.float32).contiguous().view(torch.int32)
    is_nan = torch.bitwise_and(bits, 0x7FFFFFFF) > 0x7F800000
    ordered = torch.where(bits < 0, torch.bitwise_xor(bits, 0x7FFFFFFF), bits)
    return torch.where(is_nan, torch.full_like(ordered, _NAN_ORDERED_KEY), ordered)


@triton.jit(do_not_specialize=["rows", "vocab_start"])
def _pack_local_argmax_pair_kernel(
    logits_ptr,
    indices_ptr,
    out_pair_ptr,
    logits_stride_0,
    logits_stride_1,
    rows,
    vocab_start,
    NAN_KEY: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    local_idx = tl.load(indices_ptr + row, mask=mask, other=0).to(tl.int32)
    offset = row.to(tl.int64) * logits_stride_0 + local_idx.to(tl.int64) * logits_stride_1
    val = tl.load(logits_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    bits = val.to(tl.int32, bitcast=True)
    # Match the full-vocabulary Ascend ArgMax. NaNs precede all numbers and
    # +0.0 ranks ahead of -0.0. Equal keys keep the first shard during reduction.
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    ordered_key = tl.where(bits < 0, bits ^ 2147483647, bits)
    ordered_key = tl.where(is_nan, NAN_KEY, ordered_key)
    global_idx = local_idx + vocab_start
    tl.store(out_pair_ptr + row * 2, ordered_key, mask=mask)
    tl.store(out_pair_ptr + row * 2 + 1, global_idx, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _reduce_tp_argmax_pairs_kernel(
    gathered_pair_ptr,
    out_ids_ptr,
    rows,
    TP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    best_key = tl.load(gathered_pair_ptr + row * 2, mask=mask, other=0)
    best_id = tl.load(gathered_pair_ptr + row * 2 + 1, mask=mask, other=0).to(tl.int64)
    for r in tl.static_range(1, TP_SIZE):
        base = (r * rows + row) * 2
        cand_key = tl.load(gathered_pair_ptr + base, mask=mask, other=0)
        cand_id = tl.load(gathered_pair_ptr + base + 1, mask=mask, other=0).to(tl.int64)
        better = cand_key > best_key
        best_key = tl.where(better, cand_key, best_key)
        best_id = tl.where(better, cand_id, best_id)
    tl.store(out_ids_ptr + row, best_id, mask=mask)


def pack_local_argmax_pair(
    logits: torch.Tensor,
    local_max_indices: torch.Tensor,
    vocab_start: int,
) -> torch.Tensor:
    """Pack per-row (ordered_logit_key_i32, global_token_id_i32) into [rows, 2] int32."""
    rows = logits.shape[0]
    out_pair = torch.empty((rows, 2), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return out_pair
    if logits.device.type == "npu" and HAS_TRITON:
        block_m = 16
        _pack_local_argmax_pair_kernel[(cdiv(rows, block_m),)](
            logits,
            local_max_indices,
            out_pair,
            logits.stride(0),
            logits.stride(1),
            rows,
            int(vocab_start),
            NAN_KEY=_NAN_ORDERED_KEY,
            BLOCK_M=block_m,
            num_warps=1,
        )
        return out_pair

    idx_i64 = local_max_indices.to(torch.int64)
    row_offsets = torch.arange(rows, device=logits.device, dtype=torch.int64) * logits.shape[-1]
    vals = logits.contiguous().reshape(-1).index_select(0, row_offsets + idx_i64).float()
    keys = _float32_to_ordered_int32_torch(vals)
    global_ids = idx_i64.to(torch.int32) + int(vocab_start)
    out_pair[:, 0] = keys
    out_pair[:, 1] = global_ids
    return out_pair


def _pack_local_argmax_pair_fake(
    logits: torch.Tensor,
    local_max_indices: torch.Tensor,
    vocab_start: int,
) -> torch.Tensor:
    del local_max_indices, vocab_start
    return torch.empty((logits.shape[0], 2), dtype=torch.int32, device=logits.device)


def reduce_tp_argmax_pairs(gathered_pair: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Reduce dim=0 gathered [tp_size * rows, 2] int32 pairs to [rows] int64 token IDs."""
    total_rows = gathered_pair.shape[0]
    rows = total_rows // int(tp_size)
    out_ids = torch.empty((rows,), dtype=torch.int64, device=gathered_pair.device)
    if rows == 0:
        return out_ids
    if gathered_pair.device.type == "npu" and HAS_TRITON and gathered_pair.is_contiguous():
        block_m = 16
        _reduce_tp_argmax_pairs_kernel[(cdiv(rows, block_m),)](
            gathered_pair,
            out_ids,
            rows,
            TP_SIZE=int(tp_size),
            BLOCK_M=block_m,
            num_warps=1,
        )
        return out_ids

    reshaped = gathered_pair.view(int(tp_size), rows, 2)
    keys = reshaped[:, :, 0]
    ids = reshaped[:, :, 1].to(torch.int64)
    if int(tp_size) == 2:
        return torch.where(keys[0] >= keys[1], ids[0], ids[1])
    best_rank = torch.argmax(keys, dim=0).to(torch.int64)
    col_offsets = torch.arange(rows, device=gathered_pair.device, dtype=torch.int64)
    return ids.reshape(-1).index_select(0, best_rank * rows + col_offsets)


def _reduce_tp_argmax_pairs_fake(gathered_pair: torch.Tensor, tp_size: int) -> torch.Tensor:
    rows = gathered_pair.shape[0] // int(tp_size)
    return torch.empty((rows,), dtype=torch.int64, device=gathered_pair.device)


direct_register_custom_op(
    op_name="ascend_pack_local_argmax_pair",
    op_func=pack_local_argmax_pair,
    fake_impl=_pack_local_argmax_pair_fake,
    mutates_args=[],
)

direct_register_custom_op(
    op_name="ascend_reduce_tp_argmax_pairs",
    op_func=reduce_tp_argmax_pairs,
    fake_impl=_reduce_tp_argmax_pairs_fake,
    mutates_args=[],
)
