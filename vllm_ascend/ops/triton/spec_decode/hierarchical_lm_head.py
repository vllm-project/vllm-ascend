# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Fused Triton-Ascend sparse logit scoring for HierarchicalLMHead."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_DEFAULT_BLOCK_K = 16


def _select_block_h(hidden_size: int) -> int:
    if hidden_size <= 64:
        return 64
    if hidden_size <= 128:
        return 128
    if hidden_size <= 256:
        return 256
    return 512


@triton.jit
def _selected_logits_kernel(
    w_ptr,
    sel_ptr,
    hidden_ptr,
    out_ptr,
    K,
    H,
    stride_wv,
    stride_wh,
    stride_st,
    stride_sk,
    stride_ht,
    stride_hh,
    stride_ot,
    stride_ok,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_kb = tl.program_id(1).to(tl.int64)

    k_offs = pid_kb * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    sel_ptrs = sel_ptr + pid_t * stride_st + k_offs.to(tl.int64) * stride_sk
    row_idx = tl.load(sel_ptrs, mask=k_mask, other=0).to(tl.int64)

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    h_base = hidden_ptr + pid_t * stride_ht
    w_row_offsets = row_idx[:, None] * stride_wv

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        h_offs_i64 = h_offs.to(tl.int64)
        h_vec = tl.load(h_base + h_offs_i64 * stride_hh, mask=h_mask, other=0.0).to(tl.float32)
        w_ptrs = w_ptr + w_row_offsets + h_offs_i64[None, :] * stride_wh
        w_tile = tl.load(
            w_ptrs,
            mask=k_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w_tile * h_vec[None, :], axis=1)

    out_ptrs = out_ptr + pid_t * stride_ot + k_offs.to(tl.int64) * stride_ok
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=k_mask)


def selected_logits(
    lm_head_weights: torch.Tensor,
    sel: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Compute fused sparse dot products ``(lm_head_weights[sel] * hidden[:, None, :]).sum(-1)``.

    Avoids materializing the intermediate ``[T, K, H]`` gathered weight tensor on Ascend NPUs.
    """
    if lm_head_weights.ndim != 2 or sel.ndim != 2 or hidden.ndim != 2:
        raise ValueError(
            "selected_logits expects 2D tensors: "
            f"lm_head_weights={tuple(lm_head_weights.shape)}, "
            f"sel={tuple(sel.shape)}, hidden={tuple(hidden.shape)}"
        )

    T, K = sel.shape
    H = hidden.shape[1]
    if hidden.shape[0] != T or lm_head_weights.shape[1] != H:
        raise ValueError(
            "Incompatible shapes for selected_logits: "
            f"lm_head_weights={tuple(lm_head_weights.shape)}, "
            f"sel={tuple(sel.shape)}, hidden={tuple(hidden.shape)}"
        )

    if T == 0 or K == 0:
        return torch.empty((T, K), device=hidden.device, dtype=hidden.dtype)
    if H == 0:
        return torch.zeros((T, K), device=hidden.device, dtype=hidden.dtype)

    if (
        not HAS_TRITON
        or hidden.device.type != "npu"
        or lm_head_weights.device.type != "npu"
        or sel.device.type != "npu"
    ):
        return (lm_head_weights[sel] * hidden[:, None, :]).sum(-1)

    out = torch.empty((T, K), device=hidden.device, dtype=hidden.dtype)
    block_k = _DEFAULT_BLOCK_K
    block_h = _select_block_h(H)
    grid = (T, triton.cdiv(K, block_k))
    _selected_logits_kernel[grid](
        lm_head_weights,
        sel,
        hidden,
        out,
        K,
        H,
        lm_head_weights.stride(0),
        lm_head_weights.stride(1),
        sel.stride(0),
        sel.stride(1),
        hidden.stride(0),
        hidden.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_K=block_k,
        BLOCK_H=block_h,
    )
    return out
