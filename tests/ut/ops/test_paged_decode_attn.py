# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Correctness tests for the Ascend Triton paged decode attention kernel."""

from __future__ import annotations

import pytest
import torch

from vllm_ascend.ops.triton.paged_decode_attn import (
    KV_LAYOUT_BNSD,
    KV_LAYOUT_BSND,
    kv_layout,
    paged_decode_attention,
)

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover - import guard for CPU-only CI
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="requires an Ascend NPU")


def _reference(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    layout: int,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
) -> torch.Tensor:
    head_dim = query.shape[-1]
    group = num_heads // num_kv_heads
    out = torch.empty_like(query, dtype=torch.float32)
    for b in range(query.shape[0]):
        ctx = int(seq_lens[b].item())
        npages = (ctx + block_size - 1) // block_size
        pages = block_table[b, :npages].to(torch.int64)
        if layout == KV_LAYOUT_BSND:
            k = key_cache[pages].reshape(-1, num_kv_heads, head_dim)[:ctx]
            v = value_cache[pages].reshape(-1, num_kv_heads, head_dim)[:ctx]
        else:
            k = key_cache[pages].permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[:ctx]
            v = value_cache[pages].permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[:ctx]
        for h in range(num_kv_heads):
            qh = query[b, h * group : (h + 1) * group].float()
            scores = qh @ k[:, h].float().t() * scale
            probs = torch.softmax(scores, dim=-1)
            out[b, h * group : (h + 1) * group] = probs @ v[:, h].float()
    return out.to(query.dtype)


def _make_inputs(
    batch: int,
    ctxs: tuple[int, ...],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    table_width: int,
    num_pages: int,
    layout: int,
    dtype: torch.dtype,
):
    device = "npu"
    pages_per_req = max((c + block_size - 1) // block_size for c in ctxs)
    assert pages_per_req <= table_width <= num_pages
    page_shape = (
        (num_pages, block_size, num_kv_heads, head_dim)
        if layout == KV_LAYOUT_BSND
        else (num_pages, num_kv_heads, block_size, head_dim)
    )
    key_cache = torch.randn(page_shape, dtype=dtype, device=device)
    value_cache = torch.randn(page_shape, dtype=dtype, device=device)
    block_table = torch.zeros((batch, table_width), dtype=torch.int32, device=device)
    for b in range(batch):
        block_table[b] = torch.randperm(num_pages, device=device)[:table_width].to(torch.int32)
    seq_lens = torch.tensor(ctxs, dtype=torch.int32, device=device)
    query = torch.randn((batch, num_heads, head_dim), dtype=dtype, device=device)
    return query, key_cache, value_cache, block_table, seq_lens


@pytest.mark.parametrize("num_heads,num_kv_heads", [(8, 8), (12, 2), (4, 1)])
@pytest.mark.parametrize("layout", [KV_LAYOUT_BSND, KV_LAYOUT_BNSD])
@pytest.mark.parametrize("ctxs", [(1,), (127, 128, 129), (300, 17)])
def test_matches_reference(num_heads: int, num_kv_heads: int, layout: int, ctxs: tuple[int, ...]):
    block_size = 128
    head_dim = 128
    table_width = 8
    query, key_cache, value_cache, block_table, seq_lens = _make_inputs(
        len(ctxs), ctxs, num_heads, num_kv_heads, head_dim, block_size, table_width, 16, layout, torch.bfloat16
    )
    scale = head_dim**-0.5
    out = torch.empty_like(query)
    paged_decode_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        out=out,
        scale=scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_pages=table_width,
        block_size=block_size,
    )
    ref = _reference(
        query, key_cache, value_cache, block_table, seq_lens, block_size, layout, num_heads, num_kv_heads, scale
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


def test_matches_reference_small_pages_fp16():
    block_size = 16
    head_dim = 128
    table_width = 8
    query, key_cache, value_cache, block_table, seq_lens = _make_inputs(
        2, (16, 65), 12, 2, head_dim, block_size, table_width, 8, KV_LAYOUT_BSND, torch.float16
    )
    scale = head_dim**-0.5
    out = torch.empty_like(query)
    paged_decode_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        out=out,
        scale=scale,
        num_heads=12,
        num_kv_heads=2,
        max_pages=table_width,
        block_size=block_size,
    )
    ref = _reference(
        query, key_cache, value_cache, block_table, seq_lens, block_size, KV_LAYOUT_BSND, 12, 2, scale
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


def test_kv_layout_detection():
    head_dim = 128
    assert kv_layout(torch.empty(4, 128, 2, head_dim), 2, 128) == KV_LAYOUT_BSND
    assert kv_layout(torch.empty(4, 2, 128, head_dim), 2, 128) == KV_LAYOUT_BNSD
    assert kv_layout(torch.empty(4, 64, 2, head_dim), 2, 128) is None
    assert kv_layout(torch.empty(4, 128, head_dim), 2, 128) is None


def test_rejects_max_pages_beyond_block_table():
    query, key_cache, value_cache, block_table, seq_lens = _make_inputs(
        1, (128,), 8, 8, 128, 128, 2, 8, KV_LAYOUT_BSND, torch.bfloat16
    )
    with pytest.raises(ValueError):
        paged_decode_attention(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            out=torch.empty_like(query),
            scale=128**-0.5,
            num_heads=8,
            num_kv_heads=8,
            max_pages=4,
            block_size=128,
        )
