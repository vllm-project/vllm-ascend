# SPDX-License-Identifier: Apache-2.0
"""Fuse the MoE expert mask: topk_weights * (expert_map[topk_ids] != -1).

Kept weights are returned unchanged. Masked weights are multiplied by zero,
matching PyTorch's NaN/Inf behavior rather than being directly set to zero.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

# One 1024-element tile bounds each program while covering small decode
# routing tensors in a single program.
_EXPERT_MASK_BLOCK_SIZE = 1024
_EXPERT_MASK_WEIGHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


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
    safe_ids = tl.where(in_bounds, ids, 0)
    e = tl.load(map_ptr + safe_ids, mask=in_bounds, other=-1)
    keep = in_bounds & (e != -1)
    zero = w * 0
    out = tl.where(keep, w, zero)
    tl.store(out_ptr + offs, out, mask=mask)


class MoeExpertMaskWeightsKernel(AscendTritonJitKernel["MoeExpertMaskWeightsKernel.CompileKey"]):
    kernel = _moe_expert_mask_weights_kernel
    # Explicit binding avoids Python signature binding on each routing call.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        weights_dtype: torch.dtype

    def dispatch(self, *, weights_dtype: torch.dtype) -> CompileKey:
        return self.CompileKey(weights_dtype=weights_dtype)

    def get_warmup_keys(self) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(weights_dtype=_EXPERT_MASK_WEIGHT_DTYPES)

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            weights=TritonWarmupTensor(compile_key.weights_dtype, shape=(1, 1)),
            ids=TritonWarmupTensor(torch.int32, shape=(1, 1)),
            expert_map=TritonWarmupTensor(torch.int32, shape=(1,)),
            out=TritonWarmupTensor(compile_key.weights_dtype, shape=(1, 1)),
            n_elements=1,
            num_experts=1,
            block_size=_EXPERT_MASK_BLOCK_SIZE,
        )

    @kernel_launcher
    def __call__(
        self,
        weights,
        ids,
        expert_map,
        out,
        n_elements: int,
        num_experts: int,
        block_size: int,
    ) -> LaunchSpec:
        return (triton.cdiv(n_elements, block_size),), dict(
            weights_ptr=weights,
            ids_ptr=ids,
            map_ptr=expert_map,
            out_ptr=out,
            n_elements=n_elements,
            num_experts=num_experts,
            BLOCK_SIZE=block_size,
        )


_MOE_EXPERT_MASK_WEIGHTS_KERNEL = MoeExpertMaskWeightsKernel()


def register_moe_expert_mask_warmup() -> None:
    _MOE_EXPERT_MASK_WEIGHTS_KERNEL.register_warmup()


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
        _MOE_EXPERT_MASK_WEIGHTS_KERNEL(
            weights=w,
            ids=ids,
            expert_map=emap,
            out=out,
            n_elements=n,
            num_experts=emap.numel(),
            block_size=_EXPERT_MASK_BLOCK_SIZE,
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
