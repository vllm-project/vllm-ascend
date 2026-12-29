# SPDX-License-Identifier: Apache-2.0
"""Fused vocab-parallel embedding lookup for Qwen4Exp MTP on Ascend."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit(do_not_specialize=["num_tokens", "org_vocab_start", "org_vocab_end"])
def _vocab_parallel_embedding_lookup_kernel(
    input_ids_ptr,
    weight_ptr,
    out_ptr,
    weight_stride_0,
    weight_stride_1,
    out_stride_0,
    out_stride_1,
    num_tokens,
    hidden_size,
    org_vocab_start,
    org_vocab_end,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    if row >= num_tokens:
        return

    token_id = tl.load(input_ids_ptr + row).to(tl.int64)
    in_range = (token_id >= org_vocab_start) & (token_id < org_vocab_end)
    local_id = tl.where(in_range, token_id - org_vocab_start, 0)

    cols = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < hidden_size
    vals = tl.load(
        weight_ptr + local_id * weight_stride_0 + cols.to(tl.int64) * weight_stride_1,
        mask=in_range & col_mask,
        other=0.0,
    )
    tl.store(
        out_ptr + row.to(tl.int64) * out_stride_0 + cols.to(tl.int64) * out_stride_1,
        vals,
        mask=col_mask,
    )


def vocab_parallel_embedding_lookup(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start: int,
    org_vocab_end: int,
) -> torch.Tensor:
    """Fuse vocab-range masking, index offset, embedding gather, and zero-fill.

    Equivalent to ``VocabParallelEmbedding._forward_standard`` prior to the
    TP all-reduce when ``added_vocab_start_index == added_vocab_end_index``.
    """
    orig_shape = input_ids.shape
    flat_ids = input_ids.reshape(-1).contiguous()
    num_tokens = flat_ids.shape[0]
    hidden_size = weight.shape[1]
    out = torch.empty((num_tokens, hidden_size), dtype=weight.dtype, device=weight.device)
    if num_tokens == 0:
        return out.view(*orig_shape, hidden_size)

    if weight.device.type == "npu" and HAS_TRITON:
        block_d = 512 if hidden_size >= 512 else 128
        grid = (num_tokens, cdiv(hidden_size, block_d))
        _vocab_parallel_embedding_lookup_kernel[grid](
            flat_ids,
            weight,
            out,
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            num_tokens,
            hidden_size,
            int(org_vocab_start),
            int(org_vocab_end),
            BLOCK_D=block_d,
            num_warps=1,
        )
        return out.view(*orig_shape, hidden_size)

    ids_i64 = flat_ids.to(torch.int64)
    in_range = (ids_i64 >= int(org_vocab_start)) & (ids_i64 < int(org_vocab_end))
    local_ids = torch.where(in_range, ids_i64 - int(org_vocab_start), torch.zeros_like(ids_i64))
    gathered = F.embedding(local_ids, weight)
    gathered.masked_fill_(~in_range.unsqueeze(-1), 0)
    return gathered.view(*orig_shape, hidden_size)


def _vocab_parallel_embedding_lookup_fake(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start: int,
    org_vocab_end: int,
) -> torch.Tensor:
    del org_vocab_start, org_vocab_end
    return torch.empty((*input_ids.shape, weight.shape[1]), dtype=weight.dtype, device=weight.device)


direct_register_custom_op(
    op_name="ascend_qwen4_exp_vocab_parallel_embedding",
    op_func=vocab_parallel_embedding_lookup,
    fake_impl=_vocab_parallel_embedding_lookup_fake,
    mutates_args=[],
)
