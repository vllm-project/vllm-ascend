# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU-friendly Triton paged tree verification attention for DFlash-2 Tree-16.

Implements exact logical-depth tree attention with int64 ancestor bitmasks and
logical-depth sliding-window bounds, matching upstream vLLM PR #78331
(`triton_unified_attention.py`) while natively supporting Ascend's split
NHD `(num_blocks, block_size, num_kv_heads, head_size)` and HND
`(num_blocks, num_kv_heads, block_size, head_size)` paged KV caches with zero
host synchronization (ACLGraph capture/replay safe).
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _ascend_tree_verify_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_ptr,
    block_tables_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    depths_ptr,
    anc_masks_ptr,
    sinks_ptr,
    scale,
    softcap,
    sq_tok,
    sq_head,
    so_tok,
    so_head,
    sk_blk,
    sk_tok,
    sk_head,
    sv_blk,
    sv_tok,
    sv_head,
    stride_bt_req,
    stride_depth_req,
    stride_anc_req,
    BLOCK_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_P: tl.constexpr,
    TREE_SIZE: tl.constexpr,
    KV_TILE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
):
    """One program handles one `(req, local_q_idx, q_head)` row.

    Zero host sync: reads `query_start_loc`, `seq_lens`, `depths`, and
    `anc_masks` directly from device tensors so ACLGraph capture/replay sees
    constant tensor addresses and grid dimensions.
    """
    req = tl.program_id(0)
    q_local = tl.program_id(1)
    q_head = tl.program_id(2)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int32)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int32)
    q_len = q_end - q_start
    if q_local >= q_len:
        return

    seq_len = tl.load(seq_lens_ptr + req).to(tl.int32)
    if seq_len <= 0:
        return

    prefix_len = seq_len - q_len
    tok_idx = q_start + q_local
    kv_head = q_head // (NUM_HEADS // NUM_KV_HEADS)

    is_tree_row = (q_len > 1) & (q_local < TREE_SIZE)
    q_depth = tl.load(
        depths_ptr + req * stride_depth_req + q_local,
        mask=is_tree_row,
        other=q_local,
    ).to(tl.int32)
    q_anc_mask = tl.load(
        anc_masks_ptr + req * stride_anc_req + q_local,
        mask=is_tree_row,
        other=0,
    ).to(tl.int64)
    q_logical_pos = prefix_len + q_depth

    dims = tl.arange(0, HEAD_SIZE_P)
    dim_mask = dims < HEAD_SIZE
    q_vec = tl.load(
        q_ptr + tok_idx.to(tl.int64) * sq_tok + q_head * sq_head + dims,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)
    q_scaled = q_vec * scale

    m_i = tl.full([], float("-inf"), dtype=tl.float32)
    l_i = tl.full([], 0.0, dtype=tl.float32)
    if USE_SINKS:
        m_i = tl.load(sinks_ptr + q_head).to(tl.float32)
        l_i = tl.full([], 1.0, dtype=tl.float32)
    acc = tl.zeros([HEAD_SIZE_P], dtype=tl.float32)

    kv_offs = tl.arange(0, KV_TILE)
    one_i64 = tl.full([], 1, dtype=tl.int64)

    for kv_start in range(0, seq_len, KV_TILE):
        k_pos = kv_start + kv_offs
        in_seq = k_pos < seq_len

        in_prefix = k_pos < prefix_len
        tree_col = k_pos - prefix_len
        in_tree = (~in_prefix) & in_seq

        if q_len > 1:
            # Ancestor bitmask visibility within the tree suffix.
            safe_col = tl.where(in_tree & (tree_col < TREE_SIZE), tree_col, 0)
            tree_vis = ((q_anc_mask >> safe_col.to(tl.int64)) & one_i64) != 0
            vis = in_prefix | (in_tree & (tree_col < TREE_SIZE) & tree_vis)
            if SLIDING_WINDOW > 0:
                k_depth = tl.load(
                    depths_ptr + req * stride_depth_req + safe_col,
                    mask=in_tree & (tree_col < TREE_SIZE),
                    other=0,
                ).to(tl.int32)
                k_logical_pos = tl.where(in_prefix, k_pos, prefix_len + k_depth)
                vis = vis & ((q_logical_pos - k_logical_pos) < SLIDING_WINDOW)
        else:
            # Standard causal single-token decode or non-tree row.
            vis = in_seq & (k_pos <= (prefix_len + q_local))
            if SLIDING_WINDOW > 0:
                vis = vis & (((prefix_len + q_local) - k_pos) < SLIDING_WINDOW)

        safe_k_pos = tl.where(in_seq, k_pos, 0)
        blk_idx = safe_k_pos // BLOCK_SIZE
        blk_off = safe_k_pos % BLOCK_SIZE
        phys_blk = tl.load(
            block_tables_ptr + req * stride_bt_req + blk_idx,
            mask=in_seq,
            other=0,
        ).to(tl.int64)

        k_ptrs = (
            k_cache_ptr
            + phys_blk[:, None] * sk_blk
            + blk_off[:, None].to(tl.int64) * sk_tok
            + kv_head * sk_head
            + dims[None, :]
        )
        k_tile = tl.load(
            k_ptrs, mask=in_seq[:, None] & dim_mask[None, :], other=0.0
        ).to(tl.float32)

        scores = tl.sum(k_tile * q_scaled[None, :], axis=1)
        if USE_SOFTCAP:
            # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1), avoiding libdevice tanh on NPU
            scaled = scores / softcap
            e2 = tl.exp(2.0 * tl.minimum(tl.maximum(scaled, -20.0), 20.0))
            scores = softcap * ((e2 - 1.0) / (e2 + 1.0))
        scores = tl.where(vis, scores, float("-inf"))

        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.where(m_new > float("-inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(vis & (m_new > float("-inf")), tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_ptrs = (
            v_cache_ptr
            + phys_blk[:, None] * sv_blk
            + blk_off[:, None].to(tl.int64) * sv_tok
            + kv_head * sv_head
            + dims[None, :]
        )
        v_tile = tl.load(
            v_ptrs, mask=vis[:, None] & dim_mask[None, :], other=0.0
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    out_vec = acc / denom
    tl.store(
        out_ptr + tok_idx.to(tl.int64) * so_tok + q_head * so_head + dims,
        out_vec.to(out_ptr.dtype.element_ty),
        mask=dim_mask,
    )


def _resolve_kv_strides(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Resolve `(stride_blk, stride_tok, stride_head)` for NHD or HND KV cache."""
    if k_cache.dim() != 4 or v_cache.dim() != 4:
        raise ValueError(
            f"Expected 4D split K/V caches, got K={k_cache.shape}, V={v_cache.shape}"
        )
    if k_cache.shape[1] == block_size and k_cache.shape[2] == num_kv_heads:
        # NHD: (num_blocks, block_size, num_kv_heads, head_size)
        return (
            (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)),
            (v_cache.stride(0), v_cache.stride(1), v_cache.stride(2)),
        )
    if k_cache.shape[1] == num_kv_heads and k_cache.shape[2] == block_size:
        # HND: (num_blocks, num_kv_heads, block_size, head_size)
        return (
            (k_cache.stride(0), k_cache.stride(2), k_cache.stride(1)),
            (v_cache.stride(0), v_cache.stride(2), v_cache.stride(1)),
        )
    raise ValueError(
        f"Unsupported Ascend KV cache layout {k_cache.shape} for "
        f"block_size={block_size}, num_kv_heads={num_kv_heads}."
    )


def _ascend_tree_verify_attention_torch(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    spec_tree_depths: torch.Tensor,
    spec_tree_anc_masks: torch.Tensor,
    scale: float,
    num_kv_heads: int,
    block_size: int,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference implementation for CPU testing and fallback."""
    num_heads = query.shape[1]
    group = num_heads // num_kv_heads
    num_reqs = int(query_start_loc.shape[0]) - 1
    is_hnd = k_cache.shape[1] == num_kv_heads and k_cache.shape[2] == block_size
    tree_size = int(spec_tree_anc_masks.shape[1])

    for req in range(num_reqs):
        q_start = int(query_start_loc[req].item())
        q_end = int(query_start_loc[req + 1].item())
        q_len = q_end - q_start
        seq_len = int(seq_lens[req].item())
        if q_len <= 0 or seq_len <= 0:
            continue
        prefix_len = seq_len - q_len

        k_positions = torch.arange(seq_len, device=query.device, dtype=torch.long)
        blk_ids = block_tables[req, k_positions // block_size].to(torch.long)
        blk_offs = k_positions % block_size
        if is_hnd:
            # (num_blocks, num_kv_heads, block_size, head_size) -> (seq_len, num_kv_heads, head_size)
            k_seq = k_cache[blk_ids, :, blk_offs, :].float()
            v_seq = v_cache[blk_ids, :, blk_offs, :].float()
        else:
            # (num_blocks, block_size, num_kv_heads, head_size) -> (seq_len, num_kv_heads, head_size)
            k_seq = k_cache[blk_ids, blk_offs, :, :].float()
            v_seq = v_cache[blk_ids, blk_offs, :, :].float()

        if group > 1:
            k_seq = k_seq.repeat_interleave(group, dim=1)
            v_seq = v_seq.repeat_interleave(group, dim=1)

        q_seq = query[q_start:q_end].float()  # [q_len, num_heads, head_size]
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * scale
        if logits_soft_cap is not None and logits_soft_cap > 0:
            scores = logits_soft_cap * torch.tanh(scores / logits_soft_cap)

        # Build exact [q_len, seq_len] visibility mask
        vis = torch.zeros((q_len, seq_len), dtype=torch.bool, device=query.device)
        for qi in range(q_len):
            if q_len > 1 and qi < tree_size:
                q_depth = int(spec_tree_depths[req, qi].item())
                anc_mask = int(spec_tree_anc_masks[req, qi].item())
                q_lpos = prefix_len + q_depth
                for kp in range(prefix_len):
                    if sliding_window is None or (q_lpos - kp) < sliding_window:
                        vis[qi, kp] = True
                for kj in range(min(q_len, tree_size)):
                    if (anc_mask >> kj) & 1:
                        k_depth = int(spec_tree_depths[req, kj].item())
                        if sliding_window is None or (q_depth - k_depth) < sliding_window:
                            vis[qi, prefix_len + kj] = True
            else:
                q_lpos = prefix_len + qi
                for kp in range(min(seq_len, q_lpos + 1)):
                    if sliding_window is None or (q_lpos - kp) < sliding_window:
                        vis[qi, kp] = True

        scores = scores.masked_fill(~vis.unsqueeze(0), float("-inf"))
        if sinks is not None:
            sink_col = sinks.float().view(num_heads, 1, 1).expand(num_heads, q_len, 1)
            logits_cat = torch.cat([scores, sink_col], dim=-1)
            probs = torch.softmax(logits_cat, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
        out_req = torch.einsum("hqk,khd->qhd", probs, v_seq)
        output[q_start:q_end].copy_(out_req.to(output.dtype))

    return output


def ascend_tree_verify_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    spec_tree_depths: torch.Tensor,
    spec_tree_anc_masks: torch.Tensor,
    *,
    max_query_len: int,
    scale: float,
    num_kv_heads: int,
    block_size: int,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute paged tree-verification attention on Ascend NPU (or CPU fallback)."""
    num_reqs = int(spec_tree_anc_masks.shape[0])
    if num_reqs == 0 or max_query_len <= 0:
        return output

    if query.device.type == "cpu":
        return _ascend_tree_verify_attention_torch(
            query=query,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            block_tables=block_tables,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            spec_tree_depths=spec_tree_depths,
            spec_tree_anc_masks=spec_tree_anc_masks,
            scale=scale,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            sinks=sinks,
        )

    (sk_blk, sk_tok, sk_head), (sv_blk, sv_tok, sv_head) = _resolve_kv_strides(
        k_cache, v_cache, num_kv_heads, block_size
    )
    num_heads, head_size = query.shape[1], query.shape[2]
    head_size_p = 1 << (head_size - 1).bit_length()
    tree_size = int(spec_tree_anc_masks.shape[1])
    kv_tile = min(64, max(16, 1 << (min(block_size, 64) - 1).bit_length()))
    sw = int(sliding_window) if sliding_window is not None and sliding_window > 0 else 0
    use_softcap = logits_soft_cap is not None and float(logits_soft_cap) > 0.0
    use_sinks = sinks is not None

    grid = (num_reqs, max_query_len, num_heads)
    _ascend_tree_verify_attn_kernel[grid](
        query,
        k_cache,
        v_cache,
        output,
        block_tables,
        query_start_loc,
        seq_lens,
        spec_tree_depths,
        spec_tree_anc_masks,
        sinks if sinks is not None else query,
        float(scale),
        float(logits_soft_cap) if use_softcap else 0.0,
        query.stride(0),
        query.stride(1),
        output.stride(0),
        output.stride(1),
        sk_blk,
        sk_tok,
        sk_head,
        sv_blk,
        sv_tok,
        sv_head,
        block_tables.stride(0),
        spec_tree_depths.stride(0),
        spec_tree_anc_masks.stride(0),
        BLOCK_SIZE=block_size,
        NUM_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size,
        HEAD_SIZE_P=head_size_p,
        TREE_SIZE=tree_size,
        KV_TILE=kv_tile,
        SLIDING_WINDOW=sw,
        USE_SOFTCAP=use_softcap,
        USE_SINKS=use_sinks,
    )
    return output


__all__ = ["ascend_tree_verify_attention"]
