# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fla/ops/l2norm.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["eps", "M", "NUM_CHUNKS"])
def l2norm_fwd_kernel2_loop(X, Y, eps, M, N: tl.constexpr, BD: tl.constexpr, MBLOCK: tl.constexpr, NUM_CHUNKS):
    base_row = tl.program_id(0) * (NUM_CHUNKS * MBLOCK)
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < N

    for chunk in range(NUM_CHUNKS):
        # int64 so that N * row_idx does not overflow int32 for large batches.
        row_idx = (base_row + chunk * MBLOCK + tl.arange(0, MBLOCK)[:, None]).to(tl.int64)
        mask = (row_idx < M) & cmask

        xs = tl.load(X + (rindex + N * row_idx), mask=mask, other=0.0).to(tl.float32)
        square = xs * xs
        square_sum = tl.sum(square, 1)[:, None]
        rsqrt = tl.rsqrt(square_sum + eps)

        tl.store(Y + (rindex + N * row_idx), (xs * rsqrt).to(Y.dtype.element_ty), mask)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    D = x.shape[-1]
    if x.numel() == 0:
        return torch.empty(x_shape_og, dtype=output_dtype or x.dtype, device=x.device)
    if not x.is_contiguous():
        x = x.contiguous()
    x = x.view(-1, D)
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    T = x.shape[0]
    # The kernel upcasts rows to fp32 (4 bytes/elem) and pads columns to
    # BD = next_power_of_2(D). Enforce the 64 KiB budget in fp32 (16384 elements
    # for fp32/fp16/bf16) against the padded width BD so bf16/fp16 inputs with
    # D=16385..32768 (BD=32768 = 128 KiB in fp32) raise RuntimeError before
    # Triton compilation instead of failing with a UB overflow.
    MAX_FUSED_SIZE = 65536 // max(x.element_size(), 4)
    BD = triton.next_power_of_2(D)
    if BD > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"l2norm_fwd: This layer doesn't support feature dim > {MAX_FUSED_SIZE} "
            f"(64KB in fp32; padded BD={BD}), got {D}."
        )

    # Keep one FP32 [MBLOCK, BD] tile within 32 KiB so concurrent live tiles
    # (input, square, output), cast staging, masks, and double-buffering fit
    # comfortably in the 192 KiB VectorCore UB on Atlas A2/A3.
    max_ub_rows = max(1, 32768 // (BD * 4))
    max_ub_rows = 1 << (max_ub_rows.bit_length() - 1)
    init_device_properties_triton()
    num_core = get_vectorcore_num()
    small_mblock = min(32, max_ub_rows)
    if x.shape[0] <= num_core * small_mblock:
        # Single-wave tiled launch avoids dispatching idle vector cores and
        # persistent loop overhead when all rows fit within one wave.
        MBLOCK = small_mblock
        grid = (triton.cdiv(T, MBLOCK),)
        num_sub_blocks = 1
    else:
        MBLOCK = min(64, max_ub_rows)
        main_bs = triton.cdiv(T, num_core)
        num_sub_blocks = triton.cdiv(main_bs, MBLOCK)
        grid = (num_core,)
    l2norm_fwd_kernel2_loop[grid](
        X=x,
        Y=y,
        eps=eps,
        M=T,
        N=D,
        BD=BD,
        MBLOCK=MBLOCK,
        NUM_CHUNKS=num_sub_blocks,
    )

    return y.view(x_shape_og)
