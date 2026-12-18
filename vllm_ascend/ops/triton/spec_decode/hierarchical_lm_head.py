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

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

# 16 candidate rows per K-tile pairs with BLOCK_H=512 (double-buffered) or
# BLOCK_H=1024 (single-buffered for large 16-bit hidden sizes) inside the
# 192 KiB Unified Buffer on Ascend A2/A3 while hiding MTE2 gather latency.
_DEFAULT_BLOCK_K = 16
_LARGE_HIDDEN_THRESHOLD = 4096
_DEFAULT_BLOCK_H = 512
_LARGE_BLOCK_H = 1024


def _get_vectorcore_num() -> int:
    try:
        return int(get_vectorcore_num())
    except AssertionError:
        init_device_properties_triton()
        return int(get_vectorcore_num())


def _select_tiling(hidden_size: int, element_size: int) -> tuple[int, int, bool]:
    """Select ``(BLOCK_K, BLOCK_H, multibuffer)`` fitting Ascend 192 KiB UB.

    - ``H <= 64`` / ``<= 128`` / ``<= 256``: ``BLOCK_H = 64 / 128 / 256`` with
      ``multibuffer=True``.
    - ``H >= 4096``, ``element_size <= 2``, and ``H % 512 != 0`` (e.g.
      Gemma4-31B ``H=5376``): ``BLOCK_H = 1024`` with ``multibuffer=False`` to
      halve H-loop iterations and lengthen MTE2 bursts.
    - Otherwise (e.g. Gemma4-E4B ``H=2560``, ``H=4096``): ``BLOCK_H = 512``
      with ``multibuffer=True``.
    """
    if hidden_size <= 64:
        return _DEFAULT_BLOCK_K, 64, True
    if hidden_size <= 128:
        return _DEFAULT_BLOCK_K, 128, True
    if hidden_size <= 256:
        return _DEFAULT_BLOCK_K, 256, True
    if hidden_size >= _LARGE_HIDDEN_THRESHOLD and element_size <= 2 and hidden_size % _DEFAULT_BLOCK_H != 0:
        return _DEFAULT_BLOCK_K, _LARGE_BLOCK_H, False
    return _DEFAULT_BLOCK_K, _DEFAULT_BLOCK_H, True


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_selected",
        "hidden_size",
        "num_programs",
        "stride_wv",
        "stride_wh",
        "stride_st",
        "stride_sk",
        "stride_ht",
        "stride_hh",
        "stride_ot",
        "stride_ok",
    ]
)
def _selected_logits_kernel(
    w_ptr,
    sel_ptr,
    hidden_ptr,
    out_ptr,
    num_tokens,
    num_selected,
    hidden_size,
    num_programs,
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
    EVEN_H: tl.constexpr,
    EVEN_K: tl.constexpr,
    CONTIG_INNER: tl.constexpr,
):
    # Persistent 1D balanced block partitioning over all (token, k_block) tiles.
    pid = tl.program_id(0).to(tl.int64)
    k_i64 = num_selected.to(tl.int64)
    num_kb = (k_i64 + BLOCK_K - 1) // BLOCK_K
    total_blocks = num_tokens.to(tl.int64) * num_kb
    base_cnt = total_blocks // num_programs
    rem = total_blocks % num_programs
    block_start = pid * base_cnt + tl.minimum(pid, rem)
    block_cnt = base_cnt + tl.where(pid < rem, 1, 0)
    block_end = block_start + block_cnt

    k_range = tl.arange(0, BLOCK_K)
    h_range = tl.arange(0, BLOCK_H)
    h_full = (hidden_size // BLOCK_H) * BLOCK_H

    for block_idx in range(block_start, block_end):
        t = block_idx // num_kb
        kb = block_idx - t * num_kb
        k_offs = kb * BLOCK_K + k_range
        k_offs_i64 = k_offs.to(tl.int64)
        sel_ptrs = sel_ptr + t * stride_st + (k_offs_i64 if CONTIG_INNER else k_offs_i64 * stride_sk)
        if EVEN_K:
            row_idx = tl.load(sel_ptrs).to(tl.int64)
        else:
            k_mask = k_offs < num_selected
            row_idx = tl.load(sel_ptrs, mask=k_mask, other=0).to(tl.int64)

        w_row_offsets = row_idx[:, None] * stride_wv
        h_base = hidden_ptr + t * stride_ht
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

        # Unmasked main loop over full BLOCK_H tiles enables contiguous MTE2 bursts.
        for h_start in range(0, h_full, BLOCK_H):
            h_offs = h_start + h_range
            if CONTIG_INNER:
                h_ptrs = h_base + h_offs
                w_ptrs = w_ptr + w_row_offsets + h_offs[None, :]
            else:
                h_offs_i64 = h_offs.to(tl.int64)
                h_ptrs = h_base + h_offs_i64 * stride_hh
                w_ptrs = w_ptr + w_row_offsets + h_offs_i64[None, :] * stride_wh

            h_vec = tl.load(h_ptrs).to(tl.float32)
            if EVEN_K:
                w_tile = tl.load(w_ptrs).to(tl.float32)
            else:
                w_tile = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(w_tile * h_vec[None, :], axis=1)

        # Single masked tail tile when hidden_size is not divisible by BLOCK_H.
        if not EVEN_H:
            h_offs = h_full + h_range
            h_mask = h_offs < hidden_size
            if CONTIG_INNER:
                h_ptrs = h_base + h_offs
                w_ptrs = w_ptr + w_row_offsets + h_offs[None, :]
            else:
                h_offs_i64 = h_offs.to(tl.int64)
                h_ptrs = h_base + h_offs_i64 * stride_hh
                w_ptrs = w_ptr + w_row_offsets + h_offs_i64[None, :] * stride_wh

            h_vec = tl.load(h_ptrs, mask=h_mask, other=0.0).to(tl.float32)
            if EVEN_K:
                w_tile = tl.load(w_ptrs, mask=h_mask[None, :], other=0.0).to(tl.float32)
            else:
                w_tile = tl.load(w_ptrs, mask=k_mask[:, None] & h_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w_tile * h_vec[None, :], axis=1)

        out_ptrs = out_ptr + t * stride_ot + (k_offs_i64 if CONTIG_INNER else k_offs_i64 * stride_ok)
        if EVEN_K:
            tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))
        else:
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

    num_tokens, num_selected = sel.shape
    hidden_size = hidden.shape[1]
    if hidden.shape[0] != num_tokens or lm_head_weights.shape[1] != hidden_size:
        raise ValueError(
            "Incompatible shapes for selected_logits: "
            f"lm_head_weights={tuple(lm_head_weights.shape)}, "
            f"sel={tuple(sel.shape)}, hidden={tuple(hidden.shape)}"
        )

    if num_tokens == 0 or num_selected == 0:
        return torch.empty((num_tokens, num_selected), device=hidden.device, dtype=hidden.dtype)
    if hidden_size == 0:
        return torch.zeros((num_tokens, num_selected), device=hidden.device, dtype=hidden.dtype)

    if (
        not HAS_TRITON
        or hidden.device.type != "npu"
        or lm_head_weights.device.type != "npu"
        or sel.device.type != "npu"
    ):
        return (lm_head_weights[sel] * hidden[:, None, :]).sum(-1)

    out = torch.empty((num_tokens, num_selected), device=hidden.device, dtype=hidden.dtype)
    block_k, block_h, use_multibuffer = _select_tiling(hidden_size, lm_head_weights.element_size())
    total_blocks = num_tokens * triton.cdiv(num_selected, block_k)
    num_programs = min(total_blocks, _get_vectorcore_num())
    contig_inner = (
        lm_head_weights.stride(1) == 1 and sel.stride(1) == 1 and hidden.stride(1) == 1 and out.stride(1) == 1
    )

    _selected_logits_kernel[(num_programs,)](
        lm_head_weights,
        sel,
        hidden,
        out,
        num_tokens,
        num_selected,
        hidden_size,
        num_programs,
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
        EVEN_H=(hidden_size % block_h == 0),
        EVEN_K=(num_selected % block_k == 0),
        CONTIG_INNER=contig_inner,
        multibuffer=use_multibuffer,
    )
    return out
