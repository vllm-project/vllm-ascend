# SPDX-License-Identifier: Apache-2.0
"""Fuse the MoE expert mask: topk_weights * (expert_map[topk_ids] != -1).

Kept weights are returned unchanged. Masked weights are multiplied by zero,
matching PyTorch's NaN/Inf behavior rather than being directly set to zero.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

# One 1024-element tile bounds each program while covering small decode
# routing tensors in a single program.
_EXPERT_MASK_BLOCK_SIZE = 1024


@triton.jit(do_not_specialize=["n_elements", "num_experts"])
def _moe_expert_mask_weights_kernel(
    weights_ptr,
    ids_ptr,
    map_ptr,
    out_ptr,
    n_elements,
    num_experts,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    w = tl.load(weights_ptr + offs, mask=mask, other=0.0)
    ids = tl.load(ids_ptr + offs, mask=mask, other=0)
    in_bounds = mask & (ids >= 0) & (ids < num_experts)
    e = tl.load(map_ptr + ids, mask=in_bounds, other=-1)
    keep = in_bounds & (e != -1)
    zero = w * 0
    out = tl.where(keep, w, zero)
    tl.store(out_ptr + offs, out, mask=mask)


def _moe_expert_mask_weights_impl(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
) -> torch.Tensor:
    """Return topk_weights * (expert_map[topk_ids] != -1) using one kernel."""
    if topk_weights.dim() != 2 or topk_ids.shape != topk_weights.shape:
        raise ValueError("expected matching 2-D topk_weights/topk_ids")
    if expert_map.dim() != 1:
        raise ValueError("expert map must be 1-D")
    w = topk_weights.contiguous()
    ids = topk_ids.contiguous()
    emap = expert_map.contiguous()
    out = torch.empty_like(w)
    n = w.numel()
    if n:
        _moe_expert_mask_weights_kernel[(triton.cdiv(n, _EXPERT_MASK_BLOCK_SIZE),)](
            w,
            ids,
            emap,
            out,
            n,
            emap.numel(),
            BLOCK_SIZE=_EXPERT_MASK_BLOCK_SIZE,
        )
    return out


def _moe_expert_mask_weights_fake(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(topk_weights)


direct_register_custom_op(
    op_name="ascend_moe_expert_mask_weights",
    op_func=_moe_expert_mask_weights_impl,
    fake_impl=_moe_expert_mask_weights_fake,
    dispatch_key="PrivateUse1",
)
# Keep the graph boundary for torch.compile while avoiding a dispatcher round
# trip on the eager inference path.
moe_expert_mask_weights = eager_bypass_custom_op("ascend_moe_expert_mask_weights", _moe_expert_mask_weights_impl)
