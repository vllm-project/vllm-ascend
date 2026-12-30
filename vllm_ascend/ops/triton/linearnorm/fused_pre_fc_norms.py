# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Keep an equal number of programs per branch within the A2/A3 launch limit.
_MAX_GRID_0 = 65535
_INT32_MAX = torch.iinfo(torch.int32).max
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _needs_wide_offsets(n: int, width: int, stride: int) -> bool:
    # Include the contiguous output even if the input has a broadcast row stride.
    return (n - 1) * max(stride, width) + width - 1 > _INT32_MAX


@triton.jit
def _gemma_rms_norm_row(x_ptr, stride, weight_ptr, out_ptr, row, eps, WIDTH: tl.constexpr):
    # Triton-Ascend's vector backend supports the exact widths (2560 and 10240).
    cols = tl.arange(0, WIDTH)
    x = tl.load(x_ptr + row * stride + cols).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    tl.store(out_ptr + row * WIDTH + cols, (x * rrms) * (1.0 + weight))


@triton.jit(do_not_specialize=["num_tokens"])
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
    num_tokens,
    H_EMB: tl.constexpr,
    H_HID: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    CAPPED: tl.constexpr,
):
    # Each half of the grid covers its own branch, including any extra rows
    # when the launch is capped. The two branches can run concurrently.
    pid = tl.program_id(0)
    step = tl.num_programs(0) // 2
    if CAPPED:
        # Use a wide loop counter for the final increment as well as the row offsets.
        start = (pid % step).to(tl.int64)
        for row in range(start, num_tokens, step):
            if pid < step:
                _gemma_rms_norm_row(hidden_ptr, hidden_stride, hid_w_ptr, hid_out_ptr, row, eps, H_HID)
            else:
                _gemma_rms_norm_row(embeds_ptr, embeds_stride, emb_w_ptr, emb_out_ptr, row, eps, H_EMB)
    else:
        # Keep the short decode path free of loop overhead.
        if WIDE_OFFSETS:
            pid = pid.to(tl.int64)
        if pid < step:
            _gemma_rms_norm_row(hidden_ptr, hidden_stride, hid_w_ptr, hid_out_ptr, pid, eps, H_HID)
        else:
            _gemma_rms_norm_row(embeds_ptr, embeds_stride, emb_w_ptr, emb_out_ptr, pid - step, eps, H_EMB)


@triton.jit
def _normalize_row(x, scale, eps, WIDTH: tl.constexpr):
    # The persistent schedule supplies a precomputed scale shared by many rows.
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    return (x * rrms) * scale


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_pre_fc_norms_persistent_kernel(
    embeds_ptr,
    hidden_ptr,
    emb_w_ptr,
    hid_w_ptr,
    emb_out_ptr,
    hid_out_ptr,
    eps,
    num_tokens,
    H_EMB: tl.constexpr,
    H_HID: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    # Reuse each FP32 scale across all rows assigned to this vector core.
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    if WIDE_OFFSETS:
        pid = pid.to(tl.int64)
        num_tokens = num_tokens.to(tl.int64)
    hid_cols = tl.arange(0, H_HID)
    hid_scale = 1.0 + tl.load(hid_w_ptr + hid_cols).to(tl.float32)
    for row in range(pid, num_tokens, step):
        offsets = row * H_HID + hid_cols
        hidden = tl.load(hidden_ptr + offsets).to(tl.float32)
        tl.store(hid_out_ptr + offsets, _normalize_row(hidden, hid_scale, eps, H_HID))

    # Four embedding rows fit the same tile as one hidden row. Each row
    # still has its own reduction. Keep partial tiles out of the main loop.
    EMB_ROWS: tl.constexpr = H_HID // H_EMB
    emb_cols = tl.arange(0, H_EMB)
    emb_scale = 1.0 + tl.load(emb_w_ptr + emb_cols).to(tl.float32)
    full_tiles = num_tokens // EMB_ROWS
    for tile in range(pid, full_tiles, step):
        rows = tile * EMB_ROWS + tl.arange(0, EMB_ROWS)
        emb_offsets = rows[:, None] * H_EMB + emb_cols[None, :]
        embeds = tl.load(embeds_ptr + emb_offsets).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(embeds * embeds, axis=1) / H_EMB + eps)
        tl.store(emb_out_ptr + emb_offsets, (embeds * rrms[:, None]) * emb_scale[None, :])
    if pid < num_tokens % EMB_ROWS:
        tail = (full_tiles * EMB_ROWS + pid) * H_EMB + emb_cols
        x = tl.load(embeds_ptr + tail).to(tl.float32)
        tl.store(emb_out_ptr + tail, _normalize_row(x, emb_scale, eps, H_EMB))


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
    if inputs_embeds.dtype not in _SUPPORTED_DTYPES or hidden_states.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("Expected FP16, BF16 or FP32 inputs")
    if emb_weight.dtype != inputs_embeds.dtype or hid_weight.dtype != hidden_states.dtype:
        raise ValueError("Each norm weight must match its input dtype")
    if not isinstance(eps, (float, int)) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a finite positive epsilon")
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

    wide_offsets = _needs_wide_offsets(n, h_emb, inputs_embeds.stride(0)) or _needs_wide_offsets(
        n, h_hid, hidden_states.stride(0)
    )

    # Keep the split launch until each core can process a full embedding
    # tile. Only the contiguous BF16 MTP layout uses the tiled schedule.
    init_device_properties_triton()
    num_cores = get_vectorcore_num()
    if (
        (h_emb, h_hid) == (2560, 10240)
        and n >= (h_hid // h_emb) * num_cores
        and inputs_embeds.dtype == hidden_states.dtype == torch.bfloat16
        and inputs_embeds.is_contiguous()
        and hidden_states.is_contiguous()
    ):
        _fused_pre_fc_norms_persistent_kernel[(num_cores,)](
            inputs_embeds,
            hidden_states,
            emb_weight,
            hid_weight,
            emb_out,
            hid_out,
            eps,
            n,
            H_EMB=h_emb,
            H_HID=h_hid,
            WIDE_OFFSETS=wide_offsets,
            multibuffer=True,
        )
        return emb_out, hid_out

    programs_per_branch = min(n, _MAX_GRID_0 // 2)
    _fused_pre_fc_norms_split_kernel[(2 * programs_per_branch,)](
        inputs_embeds,
        inputs_embeds.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        emb_out,
        hid_out,
        eps,
        n,
        H_EMB=h_emb,
        H_HID=h_hid,
        WIDE_OFFSETS=wide_offsets,
        CAPPED=programs_per_branch < n,
    )
    return emb_out, hid_out
