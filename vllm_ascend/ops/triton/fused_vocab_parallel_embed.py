# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-kernel Triton lookup + mask for AscendVocabParallelEmbedding.

Replaces the 13 eager pointwise PyTorch ops (mask, offset, subtract, clamp,
embedding, masked_fill_) executed outside torch.compile during
prepare_inputs_embeds.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_tokens", "org_start", "org_end"])
def _vocab_parallel_embed_kernel(
    InputIds_ptr,
    Weight_ptr,
    Out_ptr,
    num_tokens,
    org_start,
    org_end,
    stride_w_v,
    stride_o_t,
    H: tl.constexpr,
    BH: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n_h = H // BH
    total_tasks = num_tokens * n_h
    offs_bh = tl.arange(0, BH)

    for task in range(pid, total_tasks, num_progs):
        row = (task // n_h).to(tl.int64)
        h_tile = task % n_h
        tok = tl.load(InputIds_ptr + row).to(tl.int64)
        valid = (tok >= org_start) & (tok < org_end)
        local_idx = tl.where(valid, tok - org_start, 0)
        offs_h = h_tile * BH + offs_bh
        valid_mask = valid & (offs_bh >= 0)
        vals = tl.load(Weight_ptr + local_idx * stride_w_v + offs_h, mask=valid_mask, other=0.0)
        tl.store(Out_ptr + row * stride_o_t + offs_h, vals)


def fused_vocab_parallel_embed_lookup(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
) -> torch.Tensor:
    orig_shape = input_ids.shape
    flat_ids = input_ids.reshape(-1).contiguous()
    num_tokens = flat_ids.shape[0]
    hidden_size = weight.shape[1]
    out = torch.empty((num_tokens, hidden_size), dtype=weight.dtype, device=weight.device)
    if num_tokens == 0:
        return out.view(*orig_shape, hidden_size)
    bh = 1024 if hidden_size % 1024 == 0 else 256
    n_tasks = num_tokens * (hidden_size // bh)
    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()
    max_programs = num_vectorcore if num_vectorcore > 0 else 48
    grid = (min(max_programs, n_tasks),)
    _vocab_parallel_embed_kernel[grid](
        flat_ids,
        weight,
        out,
        num_tokens,
        org_vocab_start_index,
        org_vocab_end_index,
        weight.stride(0),
        out.stride(0),
        H=hidden_size,
        BH=bh,
    )
    return out.view(*orig_shape, hidden_size)
