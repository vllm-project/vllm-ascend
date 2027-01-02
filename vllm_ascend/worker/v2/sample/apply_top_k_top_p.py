# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sample.topk_topp_pyramid import (
    apply_top_k_top_p_triton_ascend,
    can_use_topk_topp_pyramid,
)
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.36.0"):
    # The GPU sample module moved between the v0.36.0 and vLLM main lanes;
    # v0.36.0 still imports the sampler from vllm.v1.sample.ops.
    from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p_pytorch
else:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

_USE_NPU_TOP_K_TOP_P = get_current_hardware_profile().supports(HardwareCapability.NPU_TOP_K_TOP_P)


def _apply_top_k_top_p_npu(  # type: ignore[misc]
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    # ``has_topp_only_rows`` only selects the split top-p Triton pipeline upstream;
    # both the Triton pyramid operator and ACLNN handle top-p-only rows natively.
    #
    # On large-vocabulary NPU tensors (e.g. 32K..248K+), the 3-level zero-sort
    # pyramid Triton operator avoids full-vocab sorting in-place for the default
    # ``-inf`` mask. For tiny vocabularies or unsupported dtypes/devices, fall
    # back to torch_npu.npu_top_k_top_p (aclnnApplyTopKTopP).
    if k is None and p is None:
        return logits
    if HAS_TRITON and can_use_topk_topp_pyramid(logits, k=k, p=p):
        return apply_top_k_top_p_triton_ascend(logits, k=k, p=p)
    if k is not None and k.dtype != torch.int32 and logits.device.type == "npu":
        k = k.clamp(1, logits.shape[-1]).to(torch.int32) if logits.shape[-1] > 0 else k.to(torch.int32)
    return torch_npu.npu_top_k_top_p(logits, k=k, p=p)


def _apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Adapt the upstream reference implementation to the extra top-p flag."""
    return apply_top_k_top_p_pytorch(logits, k=k, p=p)


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Registered entry: mirror upstream's signature, honor ``mask_value``.

    The registered name sits on upstream's defining module, so callers
    following upstream's documented signature must bind correctly: both
    positional and keyword ``mask_value`` calls work. When the Ascend
    Triton pyramid operator is eligible, it avoids full-vocabulary sorting
    (mutating ``logits`` in-place for the default ``-inf`` mask, and running
    on a cloned copy for a non-default ``mask_value`` to match the
    non-mutating fallback below). Otherwise a non-default ``mask_value``
    falls back to upstream's reference implementation on a sanitized copy
    so kept ``-inf`` logits stay distinguishable from positions masked by
    the filter.
    """
    if mask_value != float("-inf"):
        # Without top-k or top-p there are no masked positions, and the
        # rewrite below would clobber legitimate -inf entries instead.
        if k is None and p is None:
            return logits
        if _USE_NPU_TOP_K_TOP_P and HAS_TRITON and can_use_topk_topp_pyramid(logits, k=k, p=p):
            return apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p, mask_value=mask_value)
        input_neginf = torch.isneginf(logits)
        all_neginf = input_neginf.all(dim=-1, keepdim=True)
        sentinel = torch.finfo(logits.dtype).min
        sanitized = torch.where(input_neginf, sentinel, logits)
        out = apply_top_k_top_p_pytorch(sanitized, k=k, p=p)
        masked = torch.isneginf(out)
        out = torch.where(masked, mask_value, out)
        out = torch.where(input_neginf & ~masked, float("-inf"), out)
        return torch.where(all_neginf, float("-inf"), out)
    if _USE_NPU_TOP_K_TOP_P:
        return _apply_top_k_top_p_npu(logits, k, p, has_topp_only_rows=has_topp_only_rows)
    return _apply_top_k_top_p_pytorch(logits, k, p, has_topp_only_rows=has_topp_only_rows)
