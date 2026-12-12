# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Page-granular Triton decode attention for Ascend.

The kernel reads ``seq_lens`` and the block table from device memory, so it can
be captured by the ACL graph as an ordinary node: replay needs no host-side
task re-submission (unlike FIA, whose ``actual_seq_lengths_*`` are host lists).

Production shape: one program per (token, local kv_head); it walks the whole
context in one pass and writes the group of query heads directly to ``out``.
No split / no combine kernel.
"""

import torch
import triton
import triton.language as tl

# [num_blocks, block_size, num_kv_heads, head_size]
KV_LAYOUT_BSND = 0
# [num_blocks, num_kv_heads, block_size, head_size]
KV_LAYOUT_BNSD = 1


def kv_layout(key_cache: torch.Tensor, num_kv_heads: int, block_size: int) -> int | None:
    """Return the KV cache layout id, or ``None`` when it is unsupported.

    Callers that run inside ACL-graph capture must use this (instead of
    ``_kv_strides``) so an unexpected layout falls back to FIA instead of
    raising while a graph is being recorded.
    """
    if key_cache.dim() != 4:
        return None
    if key_cache.shape[1] == block_size and key_cache.shape[2] == num_kv_heads:
        return KV_LAYOUT_BSND
    if key_cache.shape[1] == num_kv_heads and key_cache.shape[2] == block_size:
        return KV_LAYOUT_BNSD
    return None


@triton.jit
def _paged_decode_attn_kernel(
    Q, K, V, BT, CTX, OUT,
    stride_qb, stride_qh,
    stride_kp, stride_kt, stride_kh,
    stride_vp, stride_vt, stride_vh,
    stride_ob, stride_oh,
    sm_scale,
    NBLK: tl.constexpr, MAXP: tl.constexpr,
    PG: tl.constexpr, D: tl.constexpr, G: tl.constexpr, GH: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)

    ctx = tl.load(CTX + b)
    npages = tl.cdiv(ctx, PG)

    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, GH)
    q = tl.load(
        Q + b * stride_qb + (hkv * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
        mask=(offs_g < G)[:, None],
        other=0.0,
    )

    m_i = tl.full((GH,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((GH,), dtype=tl.float32)
    acc = tl.zeros((GH, D), dtype=tl.float32)
    offs_t = tl.arange(0, PG)

    # Static trip count: pages >= npages are skipped by a scalar guard, which
    # costs a compare + branch and issues no DMA.
    for k in range(0, NBLK):
        if k < npages:
            pg = tl.load(BT + b * MAXP + k).to(tl.int64)
            kb = pg * stride_kp + hkv * stride_kh
            kk = tl.load(K + kb + offs_t[:, None] * stride_kt + offs_d[None, :])
            s = tl.dot(q, tl.trans(kk)) * sm_scale
            s = tl.where((k * PG + offs_t)[None, :] < ctx, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            vb = pg * stride_vp + hkv * stride_vh
            vv = tl.load(V + vb + offs_t[:, None] * stride_vt + offs_d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
            m_i = m_new

    denom = tl.where(l_i > 0, l_i, 1.0)
    out = acc / denom[:, None]
    tl.store(
        OUT + b * stride_ob + (hkv * G + offs_g)[:, None] * stride_oh + offs_d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=(offs_g < G)[:, None],
    )


def _kv_strides(cache: torch.Tensor, num_kv_heads: int, block_size: int):
    """Return (page_stride, token_stride, head_stride) for BSND and BNSD caches."""
    layout = kv_layout(cache, num_kv_heads, block_size)
    if layout == KV_LAYOUT_BSND:
        return cache.stride(0), cache.stride(1), cache.stride(2)
    if layout == KV_LAYOUT_BNSD:
        return cache.stride(0), cache.stride(2), cache.stride(1)
    raise ValueError(
        f"unexpected KV cache shape {tuple(cache.shape)} for num_kv_heads={num_kv_heads}, "
        f"block_size={block_size}"
    )


def paged_decode_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    max_pages: int,
    block_size: int = 128,
) -> torch.Tensor:
    """Single-pass paged decode attention.

    ``max_pages`` is the static page bound compiled into the kernel and must be
    at least ``ceil(max_model_len / block_size)``; it is normally the block
    table width. Setting it lower silently drops context beyond that bound, so
    callers must not expose it as a tunable smaller than the block table width.
    """
    assert block_table.dim() == 2, f"block_table must be 2D, got {block_table.dim()}D"
    assert block_table.dtype == torch.int32, f"block_table must be int32, got {block_table.dtype}"
    assert seq_lens.dtype == torch.int32, f"seq_lens must be int32, got {seq_lens.dtype}"

    num_tokens = seq_lens.numel()
    assert query.shape[0] == num_tokens, f"query rows {query.shape[0]} != seq_lens {num_tokens}"
    if max_pages > block_table.shape[1]:
        raise ValueError(f"max_pages {max_pages} exceeds block_table width {block_table.shape[1]}")
    assert key_cache.shape == value_cache.shape, "key/value cache shapes differ"
    assert key_cache.dtype == value_cache.dtype, "key/value cache dtypes differ"

    head_size = query.shape[-1]
    assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
    group = num_heads // num_kv_heads
    group_pad = triton.next_power_of_2(group)

    if out.dim() == 2:
        out = out.view(num_tokens, num_heads, head_size)
    query = query.view(num_tokens, num_heads, head_size)

    kp, kt, kh = _kv_strides(key_cache, num_kv_heads, block_size)
    vp, vt, vh = _kv_strides(value_cache, num_kv_heads, block_size)

    grid = (num_tokens, num_kv_heads)
    _paged_decode_attn_kernel[grid](
        query, key_cache, value_cache, block_table, seq_lens, out,
        query.stride(0), query.stride(1),
        kp, kt, kh,
        vp, vt, vh,
        out.stride(0), out.stride(1),
        scale,
        NBLK=max_pages, MAXP=block_table.shape[1],
        PG=block_size, D=head_size, G=group, GH=group_pad,
    )
    return out
