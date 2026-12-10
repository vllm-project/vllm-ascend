from typing import TYPE_CHECKING

import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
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
    # the fused operator handles top-p-only rows natively.
    #
    # torch_npu.npu_top_k_top_p calls aclnnApplyTopKTopP.
    # When provided, ``p`` must have the same dtype as ``logits``.
    #
    # A missing side is accepted: ``p=None`` runs only top-k and ``k=None``
    # runs only top-p, so both optional arguments are forwarded untouched.
    # Only two preconditions remain -- both absent is rejected (the early
    # return below keeps that out of the call path), and ``k`` must be
    # int32, since a wider integer dtype fails inside aclnn.
    if k is None and p is None:
        return logits
    if k is not None and k.dtype != torch.int32:
        k = k.to(dtype=torch.int32)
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
    positional and keyword ``mask_value`` calls work. The fused NPU
    operator has no fill-value parameter, so a non-default
    ``mask_value`` bypasses it and runs upstream's reference
    implementation on a sanitized copy. Input ``-inf`` entries are
    swapped for a finite sentinel first, so ``-inf`` in the reference's
    output marks exactly the positions the filter masked. Those
    positions take the requested value -- upstream's Triton kernel
    fills masked positions on the same rule -- and every kept position
    keeps its original logit, including a kept ``-inf``. The honor path
    sorts (slower than the fused operator) and leaves the caller's
    tensor untouched; the reference itself scatters in-place, and the
    sanitized copy absorbs that.
    """
    if mask_value != float("-inf"):
        # Without top-k or top-p there are no masked positions, and the
        # rewrite below would clobber legitimate -inf entries instead.
        if k is None and p is None:
            return logits
        # The reference marks masked positions by writing -inf, but a
        # position that already held -inf and survived the filter is
        # also -inf afterwards, so its output alone cannot tell kept
        # -inf from masked. Swap input -inf for a finite sentinel
        # first: afterwards -inf means "masked by the filter", full
        # stop. Fill exactly those positions -- upstream's Triton
        # kernel writes its fill value on the same rule, including on
        # positions that entered as -inf -- then restore the -inf
        # entries the filter kept.
        input_neginf = torch.isneginf(logits)
        sentinel = torch.finfo(logits.dtype).min
        sanitized = torch.where(input_neginf, sentinel, logits)
        out = apply_top_k_top_p_pytorch(sanitized, k=k, p=p)
        masked = torch.isneginf(out)
        out = torch.where(masked, mask_value, out)
        return torch.where(input_neginf & ~masked, float("-inf"), out)
    if _USE_NPU_TOP_K_TOP_P:
        return _apply_top_k_top_p_npu(logits, k, p, has_topp_only_rows=has_topp_only_rows)
    return _apply_top_k_top_p_pytorch(logits, k, p, has_topp_only_rows=has_topp_only_rows)
