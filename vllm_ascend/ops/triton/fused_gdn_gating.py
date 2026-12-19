# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

UNIFIED_BUFFER_SIZE = 1572864


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "NUM_HEADS",
        "NUM_BATCHES",
        "stride_a_row",
        "stride_b_row",
        "beta",
        "threshold",
        "ROW_ITER",
    ]
)
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS,
    NUM_BATCHES,
    stride_a_row,
    stride_b_row,
    beta,
    threshold,
    OUTPUT_RAW_BETA: tl.constexpr,
    BLK_HEADS: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
    ROW_ITER,
):
    i_b, i_s = tl.program_id(0), tl.program_id(1)
    COL_ITER = tl.cdiv(NUM_HEADS, BLK_HEADS)
    inv_beta = 1.0 / beta

    for col_idx in range(0, COL_ITER):
        head_off = col_idx * BLK_HEADS + tl.arange(0, BLK_HEADS)
        head_mask = head_off < NUM_HEADS

        blk_A_log = tl.load(A_log + head_off, mask=head_mask, other=0.0).to(tl.float32)
        blk_bias = tl.load(dt_bias + head_off, mask=head_mask, other=0.0).to(tl.float32)
        neg_exp_A = -tl.exp(blk_A_log)

        for row_idx in range(0, ROW_ITER):
            batch_off = i_b * ROW_ITER * BLK_BATCHES + row_idx * BLK_BATCHES + tl.arange(0, BLK_BATCHES)
            mask = head_mask[None, :] & (batch_off[:, None] < NUM_BATCHES)
            off_a = batch_off[:, None] * stride_a_row + i_s * NUM_HEADS + head_off[None, :]
            off_b = batch_off[:, None] * stride_b_row + i_s * NUM_HEADS + head_off[None, :]
            off_out = batch_off[:, None] * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off[None, :]

            blk_a = tl.load(a + off_a, mask=mask, other=0.0).to(tl.float32)
            blk_b = tl.load(b + off_b, mask=mask, other=0.0)

            x = blk_a + blk_bias[None, :]
            bx = beta * x
            # Compensated log1p(exp(bx)) preserves the negative softplus tail in FP32
            # (where 1 + exp(bx) rounds to 1 for bx <= -17 and cann libdevice.log1p
            # lowers to log(1 + u), which drops g to 0 when paired with large A_log).
            exp_bx = tl.exp(bx)
            one_plus = 1.0 + exp_bx
            log1p_exp = tl.where(one_plus == 1.0, exp_bx, tl.log(one_plus) * (exp_bx / (one_plus - 1.0)))
            softplus_x = tl.where(bx <= threshold, inv_beta * log1p_exp, x)

            blk_g = neg_exp_A[None, :] * softplus_x
            tl.store(g + off_out, blk_g.to(g.dtype.element_ty), mask=mask)

            if OUTPUT_RAW_BETA:
                blk_beta_output = blk_b
            else:
                blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
            tl.store(beta_output + off_out, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask)


def fused_gdn_gating_patch(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    output_raw_beta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Non-unit inner head strides force elementwise gather in triton-ascend
    # (15x slower and prone to UB overflow on widened head tiles), so materialize
    # contiguous copies only when stride(-1) != 1 while keeping row-strided
    # views (such as ba.chunk(2, dim=-1)) zero-copy via stride_a_row/stride_b_row.
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    if not A_log.is_contiguous():
        A_log = A_log.contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()

    batch, num_heads = a.shape
    seq_len = 1

    output_shape = (1, batch, num_heads)
    g = torch.empty(output_shape, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(output_shape, dtype=b.dtype, device=b.device)
    if batch == 0 or num_heads == 0:
        return g, beta_output

    init_device_properties_triton()
    num_cores = get_vectorcore_num()

    BLK_HEADS = max(16, min(128, triton.next_power_of_2(num_heads)))
    # Cap BLK_BATCHES * BLK_HEADS <= 4096 (16 KiB per FP32 tile) so the
    # compensated log1p intermediates stay inside 192 KiB VectorCore UB at H>=128.
    BLK_BATCHES = 32 if BLK_HEADS >= 128 else 64
    progs = min(num_cores, triton.cdiv(batch, BLK_BATCHES))
    ROW_ITER = triton.cdiv(triton.cdiv(batch, BLK_BATCHES), progs)

    grid = (progs, seq_len)
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        seq_len,
        num_heads,
        batch,
        a.stride(0),
        b.stride(0),
        beta,
        threshold,
        OUTPUT_RAW_BETA=output_raw_beta,
        BLK_HEADS=BLK_HEADS,
        BLK_BATCHES=BLK_BATCHES,
        ROW_ITER=ROW_ITER,
    )
    return g, beta_output
