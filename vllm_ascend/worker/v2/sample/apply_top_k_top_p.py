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
    # torch_npu.npu_top_k_top_p calls aclnnApplyTopKTopP.
    # When provided, ``p`` must have the same dtype as ``logits``.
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
    """Use the reference filter when the caller needs a custom fill value."""
    if mask_value != float("-inf"):
        if k is None and p is None:
            return logits

        # The reference scatters in place. Work on a copy and give fully
        # suppressed rows equal scores so top-p never softmaxes all -inf.
        num_available = (logits != float("-inf")).sum(dim=1, keepdim=True)
        scores = logits.masked_fill(num_available == 0, 0.0)
        filtered = apply_top_k_top_p_pytorch(scores, k=k, p=p)
        masked = torch.isneginf(filtered)
        if p is None and k is not None:
            # Top-k masks strictly below the kth score. When that score
            # is -inf the entire row survives, including the original -inf.
            masked &= num_available >= k.unsqueeze(1)
        return logits.masked_fill(masked, mask_value)
    if _USE_NPU_TOP_K_TOP_P:
        return _apply_top_k_top_p_npu(logits, k, p, has_topp_only_rows=has_topp_only_rows)
    return _apply_top_k_top_p_pytorch(logits, k, p, has_topp_only_rows=has_topp_only_rows)
