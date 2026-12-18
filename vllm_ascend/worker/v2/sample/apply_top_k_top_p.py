import torch
import torch_npu
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

_USE_NPU_TOP_K_TOP_P = get_current_hardware_profile().supports(HardwareCapability.NPU_TOP_K_TOP_P)
_USE_TILELANG_TOP_K_TOP_P = HAS_TILELANG and get_current_hardware_profile().supports(
    HardwareCapability.SUPPORT_TILELANG
)


def _apply_top_k_top_p_tilelang(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor | None:
    from vllm_ascend.ops.tilelang.top_k_top_p_sampler import try_apply_top_k_top_p

    return try_apply_top_k_top_p(logits, k, p)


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
    # It requires INT32 k and a p matching the logits dtype.
    if k is None and p is None:
        return logits
    if (k is not None and k.dtype != torch.int32) or (p is not None and p.dtype != logits.dtype):
        # Keep wide k values and probability thresholds intact. The reference
        # scatters in place, so give it a private copy even without promotion.
        if k is not None:
            vocab_size = logits.shape[-1]
            k = torch.where((k > 0) & (k < vocab_size), k, vocab_size)
        dtype = logits.dtype if p is None else torch.promote_types(logits.dtype, p.dtype)
        scores = logits.to(dtype=dtype, copy=True)
        out = apply_top_k_top_p_pytorch(scores, k=k, p=None if p is None else p.to(dtype))
        return out.to(logits.dtype)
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
    keeps its original logit, including a kept ``-inf``. Entirely
    forbidden rows stay forbidden even with a finite fill value. This path
    sorts (slower than the fused operator) and leaves the caller's
    tensor untouched; the reference itself scatters in-place, and the
    sanitized copy absorbs that.
    """
    if (k is None and p is None) or (logits.ndim == 2 and logits.shape[0] == 0):
        return logits
    if mask_value != float("-inf"):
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
        all_forbidden = input_neginf.all(dim=-1, keepdim=True)
        return torch.where(all_forbidden | (input_neginf & ~masked), float("-inf"), out)
    if _USE_TILELANG_TOP_K_TOP_P:
        filtered = _apply_top_k_top_p_tilelang(logits, k, p)
        if filtered is not None:
            return filtered
    if _USE_NPU_TOP_K_TOP_P:
        return _apply_top_k_top_p_npu(logits, k, p, has_topp_only_rows=has_topp_only_rows)
    return _apply_top_k_top_p_pytorch(logits, k, p, has_topp_only_rows=has_topp_only_rows)
