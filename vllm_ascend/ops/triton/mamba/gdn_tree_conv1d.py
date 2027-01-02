# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
"""Tree causal conv1d verify and multi-layer conv-state commit kernels on Ascend.

Layout matches RecoverSSM (``causal_conv1d_update_varlen`` + ``compact_conv_state``):
  - ``x``, ``out``: ``[T, D]`` (bf16/fp16/fp32, token-major, dim-last)
  - ``weight``: ``[W, D]`` (``weight[W - 1]`` multiplies the token itself)
  - ``bias``: ``[D]`` or ``None``
  - ``conv_state``: ``[num_blocks, state_len, D]`` with
    ``state_len >= (W - 1) + (max_query_len - 1)``
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
    validate_tree,
)


@triton.jit
def _gdn_tree_conv1d_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    query_start_loc_ptr,
    ancestors_ptr,
    depth_ptr,
    hist_offset_ptr,
    out_ptr,
    dim,
    null_block_id,
    stride_x_token: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_state_block: tl.constexpr,
    stride_state_tok: tl.constexpr,
    stride_state_dim: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_dim: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_state_idx: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_HIST_OFFSET: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    DMAX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_qsl).to(tl.int64)
    query_len = eos - bos
    if query_len <= 0:
        return

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim

    state_idx = tl.load(conv_state_indices_ptr + pid_b * stride_state_idx).to(tl.int64)
    if state_idx <= null_block_id:
        for i in range(query_len):
            tl.store(out_ptr + (bos + i) * stride_out_token + offs_d * stride_out_dim, 0.0, mask=mask_d)
        return

    state_base = conv_state_ptr + state_idx * stride_state_block + offs_d * stride_state_dim
    x_base = x_ptr + bos * stride_x_token + offs_d * stride_x_dim
    out_base = out_ptr + bos * stride_out_token + offs_d * stride_out_dim

    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    else:
        bias_val = tl.zeros([BLOCK_D], dtype=tl.float32)

    zeros_d = tl.zeros([BLOCK_D], dtype=tl.float32)
    w0 = tl.load(weight_ptr + 0 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + 1 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
    w2 = (
        tl.load(weight_ptr + 2 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 3
        else zeros_d
    )
    w3 = (
        tl.load(weight_ptr + 3 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 4
        else zeros_d
    )
    w4 = (
        tl.load(weight_ptr + 4 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 5
        else zeros_d
    )
    w5 = (
        tl.load(weight_ptr + 5 * stride_w_width + offs_d * stride_w_dim, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 6
        else zeros_d
    )

    if HAS_HIST_OFFSET:
        h_off = tl.load(hist_offset_ptr + pid_b).to(tl.int64)
    else:
        h_off = 0
    h0 = tl.load(state_base + (h_off + 0) * stride_state_tok, mask=mask_d, other=0.0).to(tl.float32)
    h1 = (
        tl.load(state_base + (h_off + 1) * stride_state_tok, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 3
        else zeros_d
    )
    h2 = (
        tl.load(state_base + (h_off + 2) * stride_state_tok, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 4
        else zeros_d
    )
    h3 = (
        tl.load(state_base + (h_off + 3) * stride_state_tok, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 5
        else zeros_d
    )
    h4 = (
        tl.load(state_base + (h_off + 4) * stride_state_tok, mask=mask_d, other=0.0).to(tl.float32)
        if KERNEL_WIDTH >= 6
        else zeros_d
    )

    for i in range(query_len):
        token = bos + i
        d_i = tl.load(depth_ptr + token).to(tl.int32)
        acc = bias_val
        for w in tl.static_range(KERNEL_WIDTH):
            lag = (KERNEL_WIDTH - 1) - w
            w_val = w0 if w == 0 else (w1 if w == 1 else (w2 if w == 2 else (w3 if w == 3 else (w4 if w == 4 else w5))))
            ancestors_idx = d_i - lag
            if ancestors_idx >= 0:
                mask_ancestors = ancestors_idx >= 0
                src_pos = tl.load(
                    ancestors_ptr + token * DMAX + tl.where(mask_ancestors, ancestors_idx, 0),
                    mask=mask_ancestors,
                    other=0,
                ).to(tl.int64)
                x_val = tl.load(x_base + src_pos * stride_x_token, mask=mask_d, other=0.0).to(tl.float32)
            else:
                hist_idx = (KERNEL_WIDTH - 1) + ancestors_idx
                x_val = tl.where(hist_idx == 0, h0, zeros_d)
                if KERNEL_WIDTH >= 3:
                    x_val = tl.where(hist_idx == 1, h1, x_val)
                if KERNEL_WIDTH >= 4:
                    x_val = tl.where(hist_idx == 2, h2, x_val)
                if KERNEL_WIDTH >= 5:
                    x_val = tl.where(hist_idx == 3, h3, x_val)
                if KERNEL_WIDTH >= 6:
                    x_val = tl.where(hist_idx == 4, h4, x_val)
            acc = acc + w_val * x_val

        if SILU_ACTIVATION:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_base + i * stride_out_token, acc.to(out_ptr.dtype.element_ty), mask=mask_d)

    # Write RecoverSSM-compatible shifted conv state:
    #   slots 0 .. W-3  <- h_1 .. h_{W-2}
    #   slots W-2 + i   <- x[bos + i]  for i in 0 .. query_len - 1
    if KERNEL_WIDTH >= 3:
        tl.store(state_base + 0 * stride_state_tok, h1.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
    if KERNEL_WIDTH >= 4:
        tl.store(state_base + 1 * stride_state_tok, h2.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
    if KERNEL_WIDTH >= 5:
        tl.store(state_base + 2 * stride_state_tok, h3.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
    if KERNEL_WIDTH >= 6:
        tl.store(state_base + 3 * stride_state_tok, h4.to(conv_state_ptr.dtype.element_ty), mask=mask_d)

    hist_shift = KERNEL_WIDTH - 2
    for i in range(query_len):
        xi = tl.load(x_base + i * stride_x_token, mask=mask_d, other=0.0)
        tl.store(
            state_base + (hist_shift + i) * stride_state_tok,
            xi.to(conv_state_ptr.dtype.element_ty),
            mask=mask_d,
        )


def gdn_tree_conv1d(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    parent: torch.Tensor | None = None,
    max_query_len: int,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    null_block_id: int = 0,
    out: torch.Tensor | None = None,
    ancestors: torch.Tensor | None = None,
    depth: torch.Tensor | None = None,
    hist_offset: torch.Tensor | None = None,
    validate: bool = True,
) -> torch.Tensor:
    """Tree causal conv1d verify on Ascend NPU.

    Pass precomputed device tensors ``ancestors`` (``[T, D_MAX]``) and ``depth``
    (``[T]``) with ``validate=False`` in serving so no host sync occurs per
    layer and the launch remains ACL-graph capturable.
    """
    if x.ndim != 2 or weight.ndim != 2 or conv_state.ndim != 3:
        raise ValueError("Tree conv1d requires 2D x/weight and 3D conv_state [blocks, state_len, dim]")
    tokens, dim = x.shape
    width = weight.shape[0]
    state_len = (width - 1) + (max_query_len - 1)
    if weight.shape[1] != dim or conv_state.shape[2] != dim:
        raise ValueError("Tree conv1d dim mismatch between x, weight, and conv_state")
    if not 2 <= width <= 6 or max_query_len < 1 or conv_state.shape[1] < state_len:
        raise ValueError(f"Unsupported conv width={width} or state_len={conv_state.shape[1]} < {state_len}")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported activation: {activation}")
    if max_query_len > T_MAX:
        raise ValueError(f"Tree conv1d supports at most {T_MAX} tokens per request")

    batch = conv_state_indices.numel()
    if query_start_loc.numel() != batch + 1:
        raise ValueError("query_start_loc length must equal batch + 1")

    if validate or ancestors is None or depth is None:
        if parent is None:
            raise ValueError("`parent` is required when `validate=True` or `ancestors`/`depth` are omitted")
        p_cpu, qsl_cpu = parent.cpu(), query_start_loc.cpu()
        if validate:
            validate_tree(p_cpu, qsl_cpu, t_max=max_query_len)
        if ancestors is None or depth is None:
            ancestors, depth = ancestor_table(p_cpu, qsl_cpu, max_depth=D_MAX)
    ancestors = ancestors.to(device=x.device, dtype=torch.int32)
    depth = depth.to(device=x.device, dtype=torch.int32)

    if out is None:
        out = torch.empty_like(x)
    if batch and tokens:
        block_d = 1024 if batch >= 8 else 256
        grid = (batch, triton.cdiv(dim, block_d))
        _gdn_tree_conv1d_kernel[grid](
            x_ptr=x,
            weight_ptr=weight,
            bias_ptr=bias if bias is not None else x,
            conv_state_ptr=conv_state,
            conv_state_indices_ptr=conv_state_indices,
            query_start_loc_ptr=query_start_loc,
            ancestors_ptr=ancestors,
            depth_ptr=depth,
            hist_offset_ptr=hist_offset if hist_offset is not None else query_start_loc,
            out_ptr=out,
            dim=dim,
            null_block_id=null_block_id,
            stride_x_token=x.stride(0),
            stride_x_dim=x.stride(1),
            stride_w_width=weight.stride(0),
            stride_w_dim=weight.stride(1),
            stride_state_block=conv_state.stride(0),
            stride_state_tok=conv_state.stride(1),
            stride_state_dim=conv_state.stride(2),
            stride_out_token=out.stride(0),
            stride_out_dim=out.stride(1),
            stride_qsl=query_start_loc.stride(0),
            stride_state_idx=conv_state_indices.stride(0),
            HAS_BIAS=bias is not None,
            HAS_HIST_OFFSET=hist_offset is not None,
            SILU_ACTIVATION=activation in ("silu", "swish"),
            KERNEL_WIDTH=width,
            DMAX=D_MAX,
            BLOCK_D=block_d,
        )
    return out


@triton.jit
def _tree_compact_conv_state_kernel(
    conv_state_ref_ptr,
    conv_state_base_addrs_ptr,
    conv_state_block_strides_ptr,
    conv_state_dim_strides_ptr,
    conv_state_token_strides_ptr,
    state_indices_ptr,
    accepted_pos_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    conv_dim,
    stride_state_indices,
    stride_acc_b,
    CONV_HISTORY_LEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)

    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return
    commit_len = tl.load(commit_lens_ptr + pid_b).to(tl.int32)
    if commit_len <= 0:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    if final_state_idx <= null_block_id:
        return

    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)
    block_stride = tl.load(conv_state_block_strides_ptr + pid_l)
    dim_stride = tl.load(conv_state_dim_strides_ptr + pid_l)
    token_stride = tl.load(conv_state_token_strides_ptr + pid_l)

    conv_state_ptr = base_addr.to(tl.pointer_type(conv_state_ref_ptr.dtype.element_ty))
    source_ptr = conv_state_ptr + source_state_idx * block_stride
    final_ptr = conv_state_ptr + final_state_idx * block_stride

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < conv_dim
    d_offs = offs_d * dim_stride
    acc_row = accepted_pos_ptr + pid_b * stride_acc_b
    hist_shift = CONV_HISTORY_LEN - 1  # = W - 2

    # Load all W - 1 target history rows into registers before storing so in-place
    # compaction (final_state_idx == source_state_idx) has zero overwrite hazard.
    v0 = tl.zeros([BLOCK_D], dtype=conv_state_ref_ptr.dtype.element_ty)
    v1 = tl.zeros([BLOCK_D], dtype=conv_state_ref_ptr.dtype.element_ty)
    v2 = tl.zeros([BLOCK_D], dtype=conv_state_ref_ptr.dtype.element_ty)
    v3 = tl.zeros([BLOCK_D], dtype=conv_state_ref_ptr.dtype.element_ty)
    v4 = tl.zeros([BLOCK_D], dtype=conv_state_ref_ptr.dtype.element_ty)

    for h in tl.static_range(CONV_HISTORY_LEN):
        step_idx = commit_len + h - CONV_HISTORY_LEN
        if step_idx < 0:
            src_slot = (hist_shift + step_idx).to(tl.int64)
        else:
            mask_step = step_idx >= 0
            pos = tl.load(acc_row + tl.where(mask_step, step_idx, 0), mask=mask_step, other=0).to(tl.int64)
            src_slot = hist_shift + pos
        val = tl.load(source_ptr + d_offs + src_slot * token_stride, mask=mask_d, other=0)
        if h == 0:
            v0 = val
        elif h == 1:
            v1 = val
        elif h == 2:
            v2 = val
        elif h == 3:
            v3 = val
        elif h == 4:
            v4 = val

    if ALIGN_MODE:
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b).to(tl.int32)
        if (boundary_state_idx > null_block_id) and (boundary_recovery_len > 0):
            boundary_ptr = conv_state_ptr + boundary_state_idx * block_stride
            for h in tl.static_range(CONV_HISTORY_LEN):
                b_step = boundary_recovery_len + h - CONV_HISTORY_LEN
                if b_step < 0:
                    b_slot = (hist_shift + b_step).to(tl.int64)
                else:
                    mask_b = b_step >= 0
                    b_pos = tl.load(acc_row + tl.where(mask_b, b_step, 0), mask=mask_b, other=0).to(tl.int64)
                    b_slot = hist_shift + b_pos
                b_val = tl.load(source_ptr + d_offs + b_slot * token_stride, mask=mask_d, other=0)
                tl.store(boundary_ptr + d_offs + h * token_stride, b_val, mask=mask_d)

    for h in tl.static_range(CONV_HISTORY_LEN):
        out_val = v0 if h == 0 else (v1 if h == 1 else (v2 if h == 2 else (v3 if h == 3 else v4)))
        tl.store(final_ptr + d_offs + h * token_stride, out_val, mask=mask_d)


def tree_compact_conv_state(
    conv_state_ref: torch.Tensor,
    conv_state_base_addrs: torch.Tensor,
    conv_state_block_strides: torch.Tensor,
    conv_state_dim_strides: torch.Tensor,
    conv_state_token_strides: torch.Tensor,
    state_indices: torch.Tensor,
    accepted_pos: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    conv_history_len: int,
    align_mode: bool = False,
    null_block_id: int = 0,
) -> None:
    """Single-launch multi-layer tree conv-state commit."""
    conv_state_base_addrs = conv_state_base_addrs.contiguous()
    conv_state_block_strides = conv_state_block_strides.contiguous()
    conv_state_dim_strides = conv_state_dim_strides.contiguous()
    conv_state_token_strides = conv_state_token_strides.contiguous()
    num_layers = conv_state_base_addrs.numel()
    batch = state_indices.numel()
    conv_dim = conv_state_ref.shape[-1]
    if not (1 <= conv_history_len <= 5):
        raise ValueError(f"Unsupported conv_history_len={conv_history_len}")
    if accepted_pos.ndim != 2 or accepted_pos.shape[0] != batch:
        raise ValueError("accepted_pos must have shape [batch, max_depth]")
    if batch == 0 or num_layers == 0:
        return
    block_d = 1024
    grid = (triton.cdiv(conv_dim, block_d), batch, num_layers)
    _tree_compact_conv_state_kernel[grid](
        conv_state_ref_ptr=conv_state_ref,
        conv_state_base_addrs_ptr=conv_state_base_addrs,
        conv_state_block_strides_ptr=conv_state_block_strides,
        conv_state_dim_strides_ptr=conv_state_dim_strides,
        conv_state_token_strides_ptr=conv_state_token_strides,
        state_indices_ptr=state_indices,
        accepted_pos_ptr=accepted_pos,
        commit_lens_ptr=commit_lens,
        final_state_indices_ptr=final_state_indices,
        boundary_state_indices_ptr=boundary_state_indices,
        boundary_recovery_lens_ptr=boundary_recovery_lens,
        null_block_id=null_block_id,
        conv_dim=conv_dim,
        stride_state_indices=state_indices.stride(0),
        stride_acc_b=accepted_pos.stride(0),
        CONV_HISTORY_LEN=conv_history_len,
        BLOCK_D=block_d,
        ALIGN_MODE=align_mode,
    )
