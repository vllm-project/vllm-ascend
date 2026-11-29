# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

UNIFIED_BUFFER_SIZE = 1572864


@triton.jit(do_not_specialize=["seq_len", "NUM_HEADS", "NUM_BATCHES", "beta", "threshold", "ROW_ITER"])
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
    beta,
    threshold,
    BLK_HEADS: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
    ROW_ITER,
):
    i_b, i_s = tl.program_id(0), tl.program_id(1)
    COL_ITER = tl.cdiv(NUM_HEADS, BLK_HEADS)

    for col_idx in range(0, COL_ITER):
        head_off = col_idx * BLK_HEADS + tl.arange(0, BLK_HEADS)
        head_mask = head_off < NUM_HEADS

        blk_A_log = tl.load(A_log + head_off, mask=head_mask, other=0.0).to(tl.float32)
        blk_bias = tl.load(dt_bias + head_off, mask=head_mask, other=0.0).to(tl.float32)
        neg_exp_A = -tl.exp(blk_A_log)

        for row_idx in range(0, ROW_ITER):
            batch_off = i_b * ROW_ITER * BLK_BATCHES + row_idx * BLK_BATCHES + tl.arange(0, BLK_BATCHES)
            off = batch_off[:, None] * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off[None, :]
            mask = head_mask[None, :] & (batch_off[:, None] < NUM_BATCHES)

            blk_a = tl.load(a + off, mask=mask, other=0.0).to(tl.float32)
            blk_b = tl.load(b + off, mask=mask, other=0.0).to(tl.float32)

            x = blk_a + blk_bias[None, :]
            softplus_x = tl.where(beta * x <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(beta * x)), x)

            blk_g = neg_exp_A[None, :] * softplus_x
            tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)

            # compute beta_output = sigmoid(b)
            blk_beta_output = tl.sigmoid(blk_b)
            tl.store(beta_output + off, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask)


def fused_gdn_gating_patch(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    if not A_log.is_contiguous():
        A_log = A_log.contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()

    batch, num_heads = a.shape
    seq_len = 1

    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)
    if batch == 0 or num_heads == 0:
        return g, beta_output

    num_cores = get_vectorcore_num()

    BLK_HEADS = min(128, triton.next_power_of_2(num_heads))

    progs = num_cores
    row_per_core = triton.cdiv(batch, progs)
    BLK_BATCHES = 64
    ROW_ITER = triton.cdiv(row_per_core, BLK_BATCHES)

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
        beta,
        threshold,
        BLK_HEADS=BLK_HEADS,
        BLK_BATCHES=BLK_BATCHES,
        ROW_ITER=ROW_ITER,
    )
    return g, beta_output
