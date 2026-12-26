# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32)
    return (x * rrms) * w


# Ascend Triton caps 1D launch grids at 65535 programs; cap the grid and stride
# across tokens so long-context prefills (N > 65535) stay within coreDim.
_MAX_GRID_0 = 65535


@triton.jit(do_not_specialize=["embeds_stride", "prev_stride", "out_stride", "num_tokens"])
def _fused_eh_norm_kernel(
    pos_ptr,
    embeds_ptr,
    embeds_stride: tl.int64,
    prev_ptr,
    prev_stride: tl.int64,
    enorm_w_ptr,
    hnorm_w_ptr,
    eps,
    out_ptr,
    out_stride: tl.int64,
    num_tokens,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    EMBEDS_COL_STRIDE: tl.constexpr,
    PREV_COL_STRIDE: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    hidden_eps,
):
    """MTP input fusion: zero embeds at position 0, RMSNorm(embeds) with enorm
    and RMSNorm(prev_hidden) with hnorm, written side-by-side into ``out``
    ([N, 2H]) ready for the eh_proj GEMM. Replaces where + 2x RMSNorm + cat."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    off = tl.arange(0, BLOCK)
    mask = off < H

    for tok_idx in range(pid, num_tokens, stride):
        tok = tok_idx.to(tl.int64)  # type: ignore[attr-defined]
        e = tl.load(embeds_ptr + tok * embeds_stride + off * EMBEDS_COL_STRIDE, mask=mask, other=0.0)
        if HAS_POSITIONS:
            pos = tl.load(pos_ptr + tok)
            e = tl.where(pos == 0, 0.0, e.to(tl.float32))
        ew = tl.load(enorm_w_ptr + off, mask=mask)
        e_normed = _rms_norm(e, ew, eps, H)
        tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)

        p = tl.load(prev_ptr + tok * prev_stride + off * PREV_COL_STRIDE, mask=mask, other=0.0)
        hw = tl.load(hnorm_w_ptr + off, mask=mask)
        p_normed = _rms_norm(p, hw, hidden_eps, H)
        tl.store(out_ptr + tok * out_stride + H + off, p_normed, mask=mask)


def fused_eh_norm(
    positions: torch.Tensor | None,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
    *,
    hidden_eps: float | None = None,
    enable_fp_fusion: bool = True,
) -> torch.Tensor:
    """Concatenate two weighted RMSNorms, masking embeds only with positions.

    None positions leave both inputs unchanged, as required by HY4 DFly.
    Defaults retain GLM's position-zero masking, shared epsilon and compiler
    fusion. HY4 can preserve its distinct epsilons and unfused FP32 arithmetic.
    """
    if inputs_embeds.shape != previous_hidden.shape:
        raise ValueError("RMSNorm concatenation inputs must have matching shapes")
    n, h = inputs_embeds.shape
    out = torch.empty(n, 2 * h, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    if n == 0:
        return out
    grid = (min(n, _MAX_GRID_0),)
    _fused_eh_norm_kernel[grid](
        positions,
        inputs_embeds,
        inputs_embeds.stride(0),
        previous_hidden,
        previous_hidden.stride(0),
        enorm_w,
        hnorm_w,
        eps,
        out,
        out.stride(0),
        n,
        h,
        triton.next_power_of_2(h),
        inputs_embeds.stride(1),
        previous_hidden.stride(1),
        positions is not None,
        eps if hidden_eps is None else hidden_eps,
        enable_fp_fusion=enable_fp_fusion,
    )
    return out
