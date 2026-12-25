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
"""Fused local tree attention and prefix LSE merge kernel on Ascend (Split-KV Tree Attention).

Splitting draft-tree full attention into two stages avoids writing rejected
draft branches into the paged KV cache and bypasses FIA's ``sparse_mode=0``
custom-mask limitation with TND paged KV caches:
  1. Prefix attention via stock ``npu_fused_infer_attention_score`` over the
     already-committed prefix KV cache (``atten_mask=None``, ``sparse_mode=0``,
     ``softmax_lse_flag=True``).
  2. Single-launch BF16 Cube GQA-grouped local tree attention + exact FP32
     online-softmax LSE merge (``fused_tree_attn_merge``), supporting ragged
     batches mixing chains and trees up to ``T_MAX = 16``.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.worker.v2.spec_decode.tree.shapes import D_MAX, T_MAX, ancestor_table


def build_tree_attn_mask(
    parent: torch.Tensor,
    query_start_loc: torch.Tensor,
    t_max: int = T_MAX,
) -> torch.Tensor:
    """Build ``[T, t_max]`` bool mask where ``mask[bos + i, j]`` is True iff ``j`` is an ancestor of ``i``."""
    ancestors, depth = ancestor_table(parent.cpu(), query_start_loc.cpu(), max_depth=D_MAX)
    total = parent.numel()
    mask = torch.zeros((total, t_max), dtype=torch.bool)
    for t in range(total):
        d = int(depth[t])
        for k in range(d + 1):
            mask[t, int(ancestors[t, k])] = True
    return mask


@triton.jit
def _fused_local_tree_attn_merge_kernel(
    q_ptr,  # [T, H, D]
    k_ptr,  # [T, HKV, D]
    v_ptr,  # [T, HKV, D]
    out_p_ptr,  # [T, H, D] (prefix FIA output)
    lse_p_ptr,  # [T, H] (prefix FIA softmax_lse, fp32)
    mask_ptr,  # [T, TMAX] (int8/uint8: 1=allow, 0=mask)
    qsl_ptr,  # [B + 1] (cumulative token offsets)
    out_ptr,  # [T, H, D]
    scale,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_op_t: tl.constexpr,
    stride_op_h: tl.constexpr,
    stride_lse_t: tl.constexpr,
    stride_lse_h: tl.constexpr,
    stride_m_t: tl.constexpr,
    stride_out_t: tl.constexpr,
    stride_out_h: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    TMAX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    kv_h = tl.program_id(1)

    bos = tl.load(qsl_ptr + pid_b).to(tl.int64)
    eos = tl.load(qsl_ptr + pid_b + 1).to(tl.int64)
    qlen = eos - bos
    if qlen <= 0:
        return

    offs_q = tl.arange(0, TMAX)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_q = offs_q < qlen
    q_mask_2d = valid_q[:, None]
    tok_offs = tl.where(valid_q, bos + offs_q, bos)

    # Load K_new, V_new, and tree mask once and reuse across all GQA_GROUP query heads.
    k_blk = tl.load(
        k_ptr + tok_offs[:, None] * stride_k_t + kv_h * stride_k_h + offs_d[None, :],
        mask=q_mask_2d,
        other=0.0,
    )
    v_blk = tl.load(
        v_ptr + tok_offs[:, None] * stride_v_t + kv_h * stride_v_h + offs_d[None, :],
        mask=q_mask_2d,
        other=0.0,
    )
    k_blk_t = tl.trans(k_blk)
    allow = tl.load(
        mask_ptr + tok_offs[:, None] * stride_m_t + offs_q[None, :],
        mask=q_mask_2d & valid_q[None, :],
        other=0,
    )
    allow_bool = allow != 0

    base_h = kv_h * GQA_GROUP
    for g in tl.static_range(GQA_GROUP):
        pid_h = base_h + g
        q_blk = tl.load(
            q_ptr + tok_offs[:, None] * stride_q_t + pid_h * stride_q_h + offs_d[None, :],
            mask=q_mask_2d,
            other=0.0,
        )
        scores = tl.dot(q_blk, k_blk_t, out_dtype=tl.float32) * scale
        scores = tl.where(allow_bool, scores, -1.0e30)

        row_max = tl.max(scores, axis=1)
        exp_s = tl.exp(scores - row_max[:, None])
        exp_s = tl.where(allow_bool, exp_s, 0.0)
        sum_exp = tl.sum(exp_s, axis=1)
        lse_t = row_max + tl.log(sum_exp)
        probs_t = (exp_s / sum_exp[:, None]).to(v_blk.dtype)

        out_t = tl.dot(probs_t, v_blk, out_dtype=tl.float32)

        out_p = tl.load(
            out_p_ptr + tok_offs[:, None] * stride_op_t + pid_h * stride_op_h + offs_d[None, :],
            mask=q_mask_2d,
            other=0.0,
        ).to(tl.float32)
        lse_p = tl.load(
            lse_p_ptr + tok_offs * stride_lse_t + pid_h * stride_lse_h,
            mask=valid_q,
            other=-1.0e30,
        ).to(tl.float32)

        m = tl.maximum(lse_p, lse_t)
        w_p = tl.exp(lse_p - m)
        w_t = tl.exp(lse_t - m)
        inv_denom = 1.0 / (w_p + w_t)
        out = (out_p * (w_p * inv_denom)[:, None] + out_t * (w_t * inv_denom)[:, None]).to(out_ptr.dtype.element_ty)

        tl.store(
            out_ptr + tok_offs[:, None] * stride_out_t + pid_h * stride_out_h + offs_d[None, :],
            out,
            mask=q_mask_2d,
        )


def fused_tree_attn_merge(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    out_prefix: torch.Tensor,
    lse_prefix: torch.Tensor,
    tree_mask: torch.Tensor,
    query_start_loc: torch.Tensor,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused local tree attention + prefix LSE merge (ACL-graph capturable, ragged-safe)."""
    if q.ndim != 3 or k_new.ndim != 3 or v_new.ndim != 3:
        raise ValueError("fused_tree_attn_merge requires 3D q [T,H,D] and k_new/v_new [T,HKV,D]")
    tokens, num_heads, head_dim = q.shape
    num_kv_heads = k_new.shape[1]
    if k_new.shape != (tokens, num_kv_heads, head_dim) or v_new.shape != k_new.shape:
        raise ValueError("k_new and v_new must have matching shape [T, HKV, D]")
    if out_prefix.shape != q.shape:
        raise ValueError("out_prefix must match q shape [T, H, D]")
    if num_kv_heads < 1 or num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}")
    if head_dim < 1 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    if tree_mask.ndim != 2 or tree_mask.shape != (tokens, T_MAX):
        raise ValueError(f"tree_mask must have shape [{tokens}, {T_MAX}], got {tuple(tree_mask.shape)}")
    if query_start_loc.ndim != 1 or query_start_loc.numel() < 1:
        raise ValueError("query_start_loc must be a 1D tensor with at least one element")
    if lse_prefix.numel() != tokens * num_heads:
        raise ValueError("lse_prefix must contain T * H elements")

    batch = query_start_loc.numel() - 1
    lse_2d = lse_prefix.reshape(tokens, num_heads)
    mask_i8 = tree_mask.to(torch.int8) if tree_mask.dtype == torch.bool else tree_mask
    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape:
        raise ValueError("out must match q shape [T, H, D]")
    if batch and tokens:
        grid = (batch, num_kv_heads)
        _fused_local_tree_attn_merge_kernel[grid](
            q_ptr=q,
            k_ptr=k_new,
            v_ptr=v_new,
            out_p_ptr=out_prefix,
            lse_p_ptr=lse_2d,
            mask_ptr=mask_i8,
            qsl_ptr=query_start_loc,
            out_ptr=out,
            scale=scale,
            stride_q_t=q.stride(0),
            stride_q_h=q.stride(1),
            stride_k_t=k_new.stride(0),
            stride_k_h=k_new.stride(1),
            stride_v_t=v_new.stride(0),
            stride_v_h=v_new.stride(1),
            stride_op_t=out_prefix.stride(0),
            stride_op_h=out_prefix.stride(1),
            stride_lse_t=lse_2d.stride(0),
            stride_lse_h=lse_2d.stride(1),
            stride_m_t=mask_i8.stride(0),
            stride_out_t=out.stride(0),
            stride_out_h=out.stride(1),
            GQA_GROUP=num_heads // num_kv_heads,
            TMAX=T_MAX,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    return out


def split_kv_tree_attn_fused(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache_3d: torch.Tensor,
    v_cache_3d: torch.Tensor,
    block_table: torch.Tensor,
    actual_seq_q: list[int],
    actual_seq_kv: list[int],
    query_start_loc: torch.Tensor,
    tree_mask_i8: torch.Tensor,
    block_size: int,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """End-to-end Split-KV tree attention: stock prefix FIA + single-kernel fused tree merge."""
    import torch_npu

    _, num_heads, _ = q.shape
    num_kv_heads = k_new.shape[1]
    out_p, lse_p = torch_npu.npu_fused_infer_attention_score(
        query=q,
        key=k_cache_3d,
        value=v_cache_3d,
        atten_mask=None,
        block_table=block_table,
        input_layout="TND",
        block_size=block_size,
        actual_seq_lengths=actual_seq_q,
        actual_seq_lengths_kv=actual_seq_kv,
        num_key_value_heads=num_kv_heads,
        num_heads=num_heads,
        scale=scale,
        sparse_mode=0,
        softmax_lse_flag=True,
    )
    return fused_tree_attn_merge(
        q=q,
        k_new=k_new,
        v_new=v_new,
        out_prefix=out_p,
        lse_prefix=lse_p,
        tree_mask=tree_mask_i8,
        query_start_loc=query_start_loc,
        scale=scale,
        out=out,
    )


def split_kv_tree_attn_fav3(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    prefix_seq_lens: torch.Tensor,
    tree_mask_i8: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    *,
    window_size: tuple[int, int] = (-1, -1),
    scheduler_metadata: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read-only Split-KV tree attention using FAV3 prefix + fused Triton merge.

    Supports both global attention (``window_size=(-1, -1)``) and sliding-window
    attention (e.g., ``window_size=(2047, -1)`` for ``W = 2048``) without requiring
    custom-mask FAV3 extensions or writing rejected draft tokens into paged KV.
    """
    from flash_attn_npu_3 import flash_attn_varlen_func

    out_p, lse_p = flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        cu_seqlens_q=query_start_loc,
        cu_seqlens_k=None,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=prefix_seq_lens,
        softmax_scale=scale,
        causal=False,
        window_size=window_size,
        block_table=block_table,
        return_softmax_lse=True,
        scheduler_metadata=scheduler_metadata,
    )
    # flash_attn_varlen_func returns lse_p with shape [H, T]; transpose to [T, H].
    lse_th = lse_p.transpose(0, 1).contiguous() if lse_p.ndim == 2 and lse_p.shape[0] == q.shape[1] else lse_p
    return fused_tree_attn_merge(
        q=q,
        k_new=k_new,
        v_new=v_new,
        out_prefix=out_p,
        lse_prefix=lse_th,
        tree_mask=tree_mask_i8,
        query_start_loc=query_start_loc,
        scale=scale,
        out=out,
    )
