import torch
import torch_npu
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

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
    # NOTE: TopKtopPSampleV2 takes ``(logits, p, k)`` with ``p`` whose dtype matches ``logits``;
    # it is absent on 310P.
    if k is None and p is None:
        return logits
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
    implementation, whose masked positions are pinned to ``-inf``; the
    sentinel is then rewritten to the requested value. That honor path
    sorts (slower than the fused operator) and may update the input
    in-place, matching upstream's reference implementation itself.
    """
    if mask_value != float("-inf"):
        # Without top-k or top-p there are no masked positions, and the
        # rewrite below would clobber legitimate -inf entries instead.
        if k is None and p is None:
            return logits
        out = apply_top_k_top_p_pytorch(logits, k=k, p=p)
        return torch.where(torch.isneginf(out), mask_value, out)
    if _USE_NPU_TOP_K_TOP_P:
        return _apply_top_k_top_p_npu(logits, k, p, has_topp_only_rows=has_topp_only_rows)
    return _apply_top_k_top_p_pytorch(logits, k, p, has_topp_only_rows=has_topp_only_rows)
