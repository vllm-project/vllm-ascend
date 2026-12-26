# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gemma_rms_norm_row(x_ptr, stride, weight_ptr, out_ptr, row, eps, WIDTH: tl.constexpr):
    # Triton-Ascend's vector backend supports the exact widths (2560 and 10240).
    cols = tl.arange(0, WIDTH)
    x = tl.load(x_ptr + row * stride + cols).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    tl.store(out_ptr + row * WIDTH + cols, (x * rrms) * (1.0 + weight))


@triton.jit
def _fused_pre_fc_norms_split_kernel(
    embeds_ptr,
    embeds_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    emb_out_ptr,
    hid_out_ptr,
    eps,
    H_EMB: tl.constexpr,
    H_HID: tl.constexpr,
):
    # Schedule the wider rows first. The two reductions can run on different
    # vector cores even at decode batch size one, with one row live per program.
    pid = tl.program_id(0)
    num_tokens = tl.num_programs(0) // 2
    if pid < num_tokens:
        _gemma_rms_norm_row(hidden_ptr, hidden_stride, hid_w_ptr, hid_out_ptr, pid, eps, H_HID)
    else:
        _gemma_rms_norm_row(embeds_ptr, embeds_stride, emb_w_ptr, emb_out_ptr, pid - num_tokens, eps, H_EMB)


def fused_pre_fc_norms_split(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize Qwen4Exp MTP embeddings and multi-stream hidden rows in one launch.

    Each Gemma RMSNorm uses its own width and raw weight. The two contiguous
    outputs feed separate FC projections. All inputs are read-only.
    """
    if inputs_embeds.ndim != 2 or hidden_states.ndim != 2 or inputs_embeds.size(0) != hidden_states.size(0):
        raise ValueError("Expected two matrices with the same number of tokens")
    n, h_emb = inputs_embeds.shape
    h_hid = hidden_states.size(1)
    if not h_emb or not h_hid or emb_weight.shape != (h_emb,) or hid_weight.shape != (h_hid,):
        raise ValueError("Each nonempty feature dimension needs a matching 1-D norm weight")
    if inputs_embeds.stride(1) != 1 or hidden_states.stride(1) != 1:
        raise ValueError("Expected unit feature strides")
    if not emb_weight.is_contiguous() or not hid_weight.is_contiguous():
        raise ValueError("Expected contiguous norm weights")
    if not (inputs_embeds.device == hidden_states.device == emb_weight.device == hid_weight.device):
        raise ValueError("Expected all inputs on the same device")

    emb_out = torch.empty_like(inputs_embeds, memory_format=torch.contiguous_format)
    hid_out = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)
    if n == 0:
        return emb_out, hid_out

    _fused_pre_fc_norms_split_kernel[(2 * n,)](
        inputs_embeds,
        inputs_embeds.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        emb_out,
        hid_out,
        eps,
        H_EMB=h_emb,
        H_HID=h_hid,
    )
    return emb_out, hid_out
