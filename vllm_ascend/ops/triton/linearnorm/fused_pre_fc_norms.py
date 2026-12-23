# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gemma_rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32) + 1.0
    return (x * rrms) * w


@triton.jit
def _fused_pre_fc_norms_split_kernel(
    embeds_ptr,
    embeds_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    emb_out_ptr,
    emb_out_stride,
    hid_out_ptr,
    hid_out_stride,
    eps,
    H_EMB: tl.constexpr,
    H_HID: tl.constexpr,
    BLOCK_EMB: tl.constexpr,
    BLOCK_HID: tl.constexpr,
):
    """Qwen4Exp MTP input fusion: Gemma RMSNorm(embeds) over ``H_EMB`` and
    Gemma RMSNorm(hidden) over ``H_HID`` in one launch, written to two
    contiguous outputs that feed the drafter's separate FC GEMMs."""
    tok = tl.program_id(0)
    off_e = tl.arange(0, BLOCK_EMB)
    mask_e = off_e < H_EMB
    off_h = tl.arange(0, BLOCK_HID)
    mask_h = off_h < H_HID

    e = tl.load(embeds_ptr + tok * embeds_stride + off_e, mask=mask_e, other=0.0)
    ew = tl.load(emb_w_ptr + off_e, mask=mask_e, other=0.0)
    h = tl.load(hidden_ptr + tok * hidden_stride + off_h, mask=mask_h, other=0.0)
    hw = tl.load(hid_w_ptr + off_h, mask=mask_h, other=0.0)

    e_normed = _gemma_rms_norm(e, ew, eps, H_EMB)
    h_normed = _gemma_rms_norm(h, hw, eps, H_HID)

    tl.store(emb_out_ptr + tok * emb_out_stride + off_e, e_normed, mask=mask_e)
    tl.store(hid_out_ptr + tok * hid_out_stride + off_h, h_normed, mask=mask_h)


def fused_pre_fc_norms_split(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-width Gemma RMSNorm fusion for the Qwen4Exp MTP drafter.

    The drafter normalizes the token embedding (``[N, H_EMB]``) and the
    multi-stream hidden state (``[N, H_HID]``, ``H_HID = hc_count *
    hidden_size``) before two separate FC GEMMs, so one launch writes two
    contiguous outputs instead of two norm calls. Both norms are
    Gemma-style RMSNorm (scale by ``1 + weight``, fp32 accumulation, fp32
    multiply before the cast back to the input dtype).

    Ascend port of upstream vLLM ``fused_pre_fc_norms_split``
    (vllm-project/vllm#67725) without the CUDA PDL launch hooks.
    """
    assert inputs_embeds.dim() == 2 and inputs_embeds.stride(1) == 1
    assert hidden_states.dim() == 2 and hidden_states.stride(1) == 1
    assert emb_weight.is_contiguous() and hid_weight.is_contiguous()

    n, h_emb = inputs_embeds.shape
    h_hid = hidden_states.shape[1]
    emb_out = torch.empty(n, h_emb, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    hid_out = torch.empty(n, h_hid, dtype=hidden_states.dtype, device=hidden_states.device)
    _fused_pre_fc_norms_split_kernel[(n,)](
        inputs_embeds,
        inputs_embeds.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        emb_out,
        emb_out.stride(0),
        hid_out,
        hid_out.stride(0),
        eps,
        h_emb,
        h_hid,
        triton.next_power_of_2(h_emb),
        triton.next_power_of_2(h_hid),
    )
    return emb_out, hid_out
