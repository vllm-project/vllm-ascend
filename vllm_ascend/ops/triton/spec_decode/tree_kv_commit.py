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
"""Single-launch multi-layer paged KV-cache commit for Split-KV Tree Attention on Ascend.

Because Split-KV Tree Attention attends over the already-committed prefix KV
cache and handles intra-tree attention locally, rejected draft branches are
never written to the paged KV cache. After ``greedy_accept_tree_device``
produces ``(accepted_pos, num_accepted)``, this single Triton kernel writes
only the accepted tokens' K and V into the paged KV cache across all full-
attention layers in one launch, eliminating KV-cache compaction completely.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _tree_commit_kv_cache_kernel(
    k_src_ref_ptr,  # reference for dtype [T, HKV, D]
    k_src_addrs_ptr,  # [num_layers] int64 data_ptr of k_new per layer
    v_src_addrs_ptr,  # [num_layers] int64 data_ptr of v_new per layer
    k_cache_addrs_ptr,  # [num_layers] int64 data_ptr of k_cache [num_blocks, block_size, HKV, D]
    v_cache_addrs_ptr,  # [num_layers] int64 data_ptr of v_cache [num_blocks, block_size, HKV, D]
    qsl_ptr,  # [B + 1] int32 cumulative token offsets
    accepted_pos_ptr,  # [B, D_MAX] int32 request-relative accepted positions
    num_accepted_ptr,  # [B] int32 accepted count per request
    prefix_lens_ptr,  # [B] int32 committed KV length before this step
    block_table_ptr,  # [B, max_blocks] int32 paged KV block ids (fallback)
    block_table_addrs_ptr,  # [num_layers] int64 per-layer block_table data_ptr
    stride_src_t: tl.constexpr,
    stride_src_h: tl.constexpr,
    stride_cache_blk: tl.constexpr,
    stride_cache_off: tl.constexpr,
    stride_cache_h: tl.constexpr,
    stride_acc_b: tl.constexpr,
    stride_bt_b: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DMAX: tl.constexpr,
    USE_PER_LAYER_BT: tl.constexpr,
):
    pid_l = tl.program_id(0)  # layer index (0 .. num_attn_layers - 1)
    pid_b = tl.program_id(1)  # request index (0 .. B - 1)
    pid_h = tl.program_id(2)  # kv head index (0 .. HKV - 1)

    n_acc = tl.load(num_accepted_ptr + pid_b).to(tl.int32)
    if n_acc <= 0:
        return

    bos = tl.load(qsl_ptr + pid_b).to(tl.int64)
    prefix_len = tl.load(prefix_lens_ptr + pid_b).to(tl.int64)

    elem_ty = k_src_ref_ptr.dtype.element_ty
    k_src = tl.load(k_src_addrs_ptr + pid_l).to(tl.pointer_type(elem_ty))
    v_src = tl.load(v_src_addrs_ptr + pid_l).to(tl.pointer_type(elem_ty))
    k_dst = tl.load(k_cache_addrs_ptr + pid_l).to(tl.pointer_type(elem_ty))
    v_dst = tl.load(v_cache_addrs_ptr + pid_l).to(tl.pointer_type(elem_ty))

    offs_d = tl.arange(0, HEAD_DIM)
    acc_row = accepted_pos_ptr + pid_b * stride_acc_b
    if USE_PER_LAYER_BT:
        bt_base = tl.load(block_table_addrs_ptr + pid_l).to(tl.pointer_type(tl.int32))
        bt_row = bt_base + pid_b * stride_bt_b
    else:
        bt_row = block_table_ptr + pid_b * stride_bt_b

    for step in tl.static_range(DMAX):
        if step < n_acc:
            pos = tl.load(acc_row + step).to(tl.int64)
            src_tok = bos + pos
            kv_pos = prefix_len + step
            blk_idx = kv_pos // BLOCK_SIZE
            blk_off = kv_pos % BLOCK_SIZE
            phys_blk = tl.load(bt_row + blk_idx).to(tl.int64)

            src_off = src_tok * stride_src_t + pid_h * stride_src_h + offs_d
            dst_off = phys_blk * stride_cache_blk + blk_off * stride_cache_off + pid_h * stride_cache_h + offs_d

            k_val = tl.load(k_src + src_off)
            v_val = tl.load(v_src + src_off)
            tl.store(k_dst + dst_off, k_val)
            tl.store(v_dst + dst_off, v_val)


def tree_commit_kv_cache(
    k_src_ref: torch.Tensor,
    k_cache_ref: torch.Tensor,
    k_src_addrs: torch.Tensor,
    v_src_addrs: torch.Tensor,
    k_cache_addrs: torch.Tensor,
    v_cache_addrs: torch.Tensor,
    query_start_loc: torch.Tensor,
    accepted_pos: torch.Tensor,
    num_accepted: torch.Tensor,
    prefix_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_table_addrs: torch.Tensor | None = None,
) -> None:
    """Write only accepted tree tokens' K/V to paged KV cache across all attention layers in one launch."""
    if k_src_ref.ndim != 3 or k_cache_ref.ndim != 4:
        raise ValueError("tree_commit_kv_cache requires 3D k_src_ref [T,HKV,D] and 4D k_cache_ref [P,BS,HKV,D]")
    _, hkv, head_dim = k_src_ref.shape
    block_size = k_cache_ref.shape[1]
    if k_cache_ref.shape[2:] != (hkv, head_dim):
        raise ValueError("k_cache_ref head dimensions must match k_src_ref")
    if head_dim < 1 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    k_src_addrs = k_src_addrs.contiguous()
    v_src_addrs = v_src_addrs.contiguous()
    k_cache_addrs = k_cache_addrs.contiguous()
    v_cache_addrs = v_cache_addrs.contiguous()
    num_layers = k_src_addrs.numel()
    if any(t.numel() != num_layers for t in (v_src_addrs, k_cache_addrs, v_cache_addrs)):
        raise ValueError("All per-layer pointer tables must have equal length num_layers")
    batch = num_accepted.numel()
    if query_start_loc.numel() != batch + 1:
        raise ValueError("query_start_loc length must equal batch + 1")
    if accepted_pos.ndim != 2 or accepted_pos.shape[0] != batch:
        raise ValueError("accepted_pos must have shape [batch, max_depth]")
    if prefix_lens.shape != (batch,) or block_table.ndim != 2 or block_table.shape[0] != batch:
        raise ValueError("prefix_lens [batch] and block_table [batch, max_blocks] must match batch size")
    if num_layers == 0 or batch == 0:
        return

    if block_table_addrs is not None:
        use_per_layer_bt = True
        block_table_addrs = block_table_addrs.contiguous()
        if block_table_addrs.numel() != num_layers:
            raise ValueError("block_table_addrs length must equal num_layers")
        bt_addrs_arg = block_table_addrs
    else:
        use_per_layer_bt = False
        bt_addrs_arg = k_cache_addrs

    dmax = accepted_pos.shape[1]
    grid = (num_layers, batch, hkv)
    _tree_commit_kv_cache_kernel[grid](
        k_src_ref_ptr=k_src_ref,
        k_src_addrs_ptr=k_src_addrs,
        v_src_addrs_ptr=v_src_addrs,
        k_cache_addrs_ptr=k_cache_addrs,
        v_cache_addrs_ptr=v_cache_addrs,
        qsl_ptr=query_start_loc,
        accepted_pos_ptr=accepted_pos,
        num_accepted_ptr=num_accepted,
        prefix_lens_ptr=prefix_lens,
        block_table_ptr=block_table,
        block_table_addrs_ptr=bt_addrs_arg,
        stride_src_t=k_src_ref.stride(0),
        stride_src_h=k_src_ref.stride(1),
        stride_cache_blk=k_cache_ref.stride(0),
        stride_cache_off=k_cache_ref.stride(1),
        stride_cache_h=k_cache_ref.stride(2),
        stride_acc_b=accepted_pos.stride(0),
        stride_bt_b=block_table.stride(0),
        BLOCK_SIZE=block_size,
        NUM_KV_HEADS=hkv,
        HEAD_DIM=head_dim,
        DMAX=dmax,
        USE_PER_LAYER_BT=use_per_layer_bt,
    )
