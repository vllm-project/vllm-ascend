# SPDX-License-Identifier: Apache-2.0
"""Fused local-argmax pair packing and dim=0 TP reduction for MTP draft sampling."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op


def _float32_to_ordered_int32_torch(vals: torch.Tensor) -> torch.Tensor:
    """Encode greedy_argmax scores using Ascend's signed-zero ordering."""
    vals = vals.masked_fill(vals.isnan(), -torch.inf)
    bits = vals.to(torch.float32).contiguous().view(torch.int32)
    return torch.where(bits < 0, torch.bitwise_xor(bits, 0x7FFFFFFF), bits)


@triton.jit(do_not_specialize=["rows", "vocab_start"])
def _pack_local_argmax_pair_kernel(
    logits_ptr,
    indices_ptr,
    out_pair_ptr,
    logits_stride_0,
    logits_stride_1,
    rows,
    vocab_start,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = row < rows
    local_idx = tl.load(indices_ptr + row, mask=mask, other=0).to(tl.int32)
    offset = row.to(tl.int64) * logits_stride_0 + local_idx.to(tl.int64) * logits_stride_1
    val = tl.load(logits_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    # greedy_argmax masks NaNs without changing logits. On a shard containing
    # only NaNs and -inf the selected original value can still be NaN.
    val = tl.where(val != val, float("-inf"), val)
    bits = val.to(tl.int32, bitcast=True)
    # Ascend ArgMax ranks +0.0 ahead of -0.0. Equal keys keep the first shard.
    ordered_key = tl.where(bits < 0, bits ^ 2147483647, bits)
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
            BLOCK_M=block_m,
            num_warps=1,
        )
        return out_pair

    indices = local_max_indices.to(torch.int64)
    vals = logits.gather(1, indices[:, None]).squeeze(1)
    out_pair[:, 0] = _float32_to_ordered_int32_torch(vals)
    out_pair[:, 1] = indices.to(torch.int32) + vocab_start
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
    rows = gathered_pair.shape[0] // tp_size
    if rows == 0:
        return gathered_pair.new_empty((0,), dtype=torch.int64)
    if gathered_pair.device.type == "npu" and HAS_TRITON and gathered_pair.is_contiguous():
        out_ids = gathered_pair.new_empty((rows,), dtype=torch.int64)
        block_m = 16
        _reduce_tp_argmax_pairs_kernel[(cdiv(rows, block_m),)](
            gathered_pair,
            out_ids,
            rows,
            TP_SIZE=tp_size,
            BLOCK_M=block_m,
            num_warps=1,
        )
        return out_ids

    keys, ids = gathered_pair.reshape(tp_size, rows, 2).unbind(dim=-1)
    best_rank = keys.argmax(dim=0, keepdim=True)
    return ids.gather(0, best_rank).squeeze(0).to(torch.int64)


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
