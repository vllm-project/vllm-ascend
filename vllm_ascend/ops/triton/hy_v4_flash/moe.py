# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-opted local expert masks for the HY4 AllGather dispatch path."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["elements"])
def _mask_local_experts(expert_map, ids, weights, output, elements, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < elements
    expert = tl.load(ids + index, valid, other=0).to(tl.int32)
    expert = tl.where(expert < 0, expert + EXPERTS, expert)
    local = tl.load(expert_map + expert, valid, other=-1)
    weight = tl.load(weights + index, valid, other=0)
    tl.store(output + index, weight * (local != -1).to(weight.dtype), valid)


def mask_local_experts(
    expert_map: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, *, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Mask contiguous routing weights; preserve Python negative expert indexing."""
    output = torch.empty_like(weights, dtype=dtype)
    block = 1024
    _mask_local_experts[(triton.cdiv(ids.numel(), block),)](
        expert_map,
        ids,
        weights,
        output,
        ids.numel(),
        expert_map.numel(),
        block,
    )
    return output
