# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card NPU accuracy tests for Inkling2 DSpark Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.inkling2.dspark_ops import (
    _apply_neox_rope_torch,
    add_softcap,
    block_decode_attention,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    scatter_kv_cache,
    silu_and_mul,
)

DEVICE = "npu"

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu")
    or not torch.npu.is_available()
    or get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5 NPU",
)


def _cos_sin_cache(head_dim: int, max_pos: int, theta: float = 1_000_000.0) -> torch.Tensor:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=DEVICE) / head_dim))
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32, device=DEVICE), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


@pytest.mark.parametrize("rows,taps,hidden,strided", [(8, 4, 2304, True), (17, 4, 4608, True)])
def test_mix_rmsnorm_npu(rows: int, taps: int, hidden: int, strided: bool) -> None:
    g = torch.Generator().manual_seed(851)
    raw = torch.randn(rows, taps, hidden * 2, generator=g).bfloat16().to(DEVICE)
    feat = raw[..., ::2] if strided else raw[..., :hidden]
    alpha = torch.randn(taps, generator=g).softmax(-1).float().to(DEVICE)
    weight = (0.5 + torch.rand(hidden, generator=g)).bfloat16().to(DEVICE)

    out = mix_rmsnorm(feat, alpha, weight, 1e-6)
    mixed = (feat.float() * alpha[None, :, None]).sum(dim=1)
    ref = (mixed * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + 1e-6) * weight.float()).bfloat16()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


def test_dspark_elementwise_and_rope_ops_npu() -> None:
    g = torch.Generator().manual_seed(852)
    T, Hq, Hk, D = 16, 24, 8, 128
    cs = _cos_sin_cache(D, 1024)
    pos = torch.randint(0, 1024, (T,), generator=g, dtype=torch.int64).to(DEVICE)
    qkv = torch.randn(T, (Hq + 2 * Hk) * D, generator=g).bfloat16().to(DEVICE)
    qw = (0.5 + torch.rand(D, generator=g)).bfloat16().to(DEVICE)
    kw = (0.5 + torch.rand(D, generator=g)).bfloat16().to(DEVICE)
    qkv_ref = qkv.clone()
    qk_norm_rope_(qkv, pos, qw, kw, cs, Hq, Hk, 1e-6)
    qr = qkv_ref[:, : Hq * D].view(T, Hq, D)
    kr = qkv_ref[:, Hq * D : (Hq + Hk) * D].view(T, Hk, D)
    qn = (qr.float() * torch.rsqrt(qr.float().square().mean(-1, keepdim=True) + 1e-6) * qw.float()).bfloat16()
    kn = (kr.float() * torch.rsqrt(kr.float().square().mean(-1, keepdim=True) + 1e-6) * kw.float()).bfloat16()
    qr.copy_(_apply_neox_rope_torch(qn, pos, cs))
    kr.copy_(_apply_neox_rope_torch(kn, pos, cs))
    torch.testing.assert_close(qkv, qkv_ref, atol=2e-2, rtol=1e-2)

    k_ctx = torch.randn(T, Hk, D, generator=g).bfloat16().to(DEVICE)
    k_ctx_ref = _apply_neox_rope_torch(k_ctx, pos, cs)
    rope_(k_ctx, pos, cs)
    torch.testing.assert_close(k_ctx, k_ctx_ref, atol=2e-2, rtol=1e-2)

    x_sm = torch.randn(16, 18432, generator=g).bfloat16().to(DEVICE)
    gate, up = x_sm.float().chunk(2, dim=-1)
    torch.testing.assert_close(silu_and_mul(x_sm), (F.silu(gate) * up).bfloat16(), atol=2e-2, rtol=1e-2)

    a = (torch.randn(4, 201024, generator=g) * 20.0).bfloat16().to(DEVICE)
    b = torch.randn(4, 201024, generator=g).bfloat16().to(DEVICE)
    ref_sc = (torch.tanh((a + b).float() / 30.0) * 30.0).bfloat16()
    torch.testing.assert_close(add_softcap(a, b, 30.0), ref_sc, atol=2e-1, rtol=1e-2)

    raw = (torch.randn(64, 768, generator=g) * 4.0).float().to(DEVICE)
    state = torch.randn(64, 256, generator=g).bfloat16().to(DEVICE)
    ns, lat = markov_gate(raw, state)
    gr, cr, or_ = raw.bfloat16().chunk(3, dim=-1)
    gv = torch.sigmoid(gr)
    torch.testing.assert_close(ns, gv * state + (1.0 - gv) * torch.tanh(cr), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lat, torch.tanh(or_), atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("num_heads,num_kv_heads,page", [(24, 8, 16), (48, 8, 128)])
@pytest.mark.parametrize("is_local", [True, False])
@pytest.mark.parametrize("layout", ["BSHD", "BNSD"])
def test_block_decode_attention_npu(num_heads: int, num_kv_heads: int, page: int, is_local: bool, layout: str) -> None:
    g = torch.Generator().manual_seed(854)
    block, window, head_dim = 8, 64, 128
    ctx_lens = [5, 70, 150, 300]
    num_pages = max(4, (max(ctx_lens) + block + page - 1) // page)
    num_reqs = len(ctx_lens) + 1
    k_bshd = torch.randn(num_reqs * num_pages, page, num_kv_heads, head_dim, generator=g).bfloat16().to(DEVICE)
    v_bshd = torch.randn(num_reqs * num_pages, page, num_kv_heads, head_dim, generator=g).bfloat16().to(DEVICE)
    if layout == "BNSD":
        k_view = k_bshd.transpose(1, 2).contiguous().transpose(1, 2)
        v_view = v_bshd.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        k_view, v_view = k_bshd, v_bshd
    bt = torch.arange(num_reqs * num_pages, dtype=torch.int32, device=DEVICE).view(num_reqs, num_pages)
    seqlens = torch.tensor([n + block for n in ctx_lens] + [0], dtype=torch.int32, device=DEVICE)
    q = torch.randn(num_reqs * block, num_heads, head_dim, generator=g).bfloat16().to(DEVICE)
    out = torch.full((q.shape[0], num_heads * head_dim), float("nan"), dtype=torch.bfloat16, device=DEVICE)

    block_decode_attention(
        q,
        k_view,
        v_view,
        out,
        block_table=bt,
        cache_seqlens=seqlens,
        block=block,
        window=(window + block) if is_local else 0,
    )
    out3 = out.view(-1, num_heads, head_dim)
    assert torch.all(out3[len(ctx_lens) * block :] == 0)
    group = num_heads // num_kv_heads
    for i, n in enumerate(ctx_lens):
        start = max(0, n - window) if is_local else 0
        flat = slice(i * num_pages * page + start, i * num_pages * page + n + block)
        keys = k_bshd.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        vals = v_bshd.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        rows = slice(i * block, (i + 1) * block)
        scores = torch.einsum("qhd,khd->hqk", q[rows].float(), keys) * head_dim**-0.5
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vals)
        torch.testing.assert_close(out3[rows].float(), ref, atol=2.5e-2, rtol=2e-2)


@pytest.mark.parametrize("page", [16, 128])
@pytest.mark.parametrize("layout", ["BSHD", "BNSD"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_scatter_kv_cache_strided_unified_npu(page: int, layout: str, slot_dtype: torch.dtype) -> None:
    g = torch.Generator().manual_seed(856)
    num_blocks, num_heads, num_kv_heads, head_dim = 3, 24, 8, 128
    comp_elems = page * num_kv_heads * head_dim
    pad_elems = 256
    block_stride_elems = 2 * comp_elems + pad_elems
    backing = torch.full((num_blocks * block_stride_elems,), -5.0, dtype=torch.bfloat16, device=DEVICE)

    if layout == "BNSD":
        raw_k = torch.as_strided(
            backing,
            (num_blocks, num_kv_heads, page, head_dim),
            (block_stride_elems, page * head_dim, head_dim, 1),
            storage_offset=0,
        )
        raw_v = torch.as_strided(
            backing,
            (num_blocks, num_kv_heads, page, head_dim),
            (block_stride_elems, page * head_dim, head_dim, 1),
            storage_offset=comp_elems,
        )
        k_cache, v_cache = raw_k.transpose(1, 2), raw_v.transpose(1, 2)
    else:
        k_cache = torch.as_strided(
            backing,
            (num_blocks, page, num_kv_heads, head_dim),
            (block_stride_elems, num_kv_heads * head_dim, head_dim, 1),
            storage_offset=0,
        )
        v_cache = torch.as_strided(
            backing,
            (num_blocks, page, num_kv_heads, head_dim),
            (block_stride_elems, num_kv_heads * head_dim, head_dim, 1),
            storage_offset=comp_elems,
        )

    cap = num_blocks * page
    num_tokens = 14
    qkv = torch.randn(num_tokens, (num_heads + 2 * num_kv_heads) * head_dim, generator=g).bfloat16().to(DEVICE)
    q_sz, kv_sz = num_heads * head_dim, num_kv_heads * head_dim
    k = qkv[:, q_sz : q_sz + kv_sz].view(num_tokens, num_kv_heads, head_dim)
    v = qkv[:, q_sz + kv_sz :].view(num_tokens, num_kv_heads, head_dim)
    slots = torch.tensor(
        [0, 1, 2, 3, -1, page - 1, page, page + 3, cap, 2 * page, 2 * page + 5, -1, 4, 5],
        dtype=slot_dtype,
        device=DEVICE,
    )
    scatter_kv_cache(k, v, k_cache, v_cache, slots)

    written = set()
    for tok, s in enumerate(slots.cpu().tolist()):
        if 0 <= s < cap:
            blk, pos = divmod(s, page)
            written.add((blk, pos))
            assert torch.equal(k_cache[blk, pos], k[tok])
            assert torch.equal(v_cache[blk, pos], v[tok])
    for blk in range(num_blocks):
        guard_start = blk * block_stride_elems + 2 * comp_elems
        assert torch.all(backing[guard_start : guard_start + pad_elems] == -5.0)
    assert (0, 6) not in written
    assert torch.all(k_cache[0, 6] == -5.0) and torch.all(v_cache[0, 6] == -5.0)

    # Round-trip: verify `block_decode_attention` reads back the scattered unified KV slots accurately.
    block = 4
    q = torch.randn(block, num_heads, head_dim, generator=g).bfloat16().to(DEVICE)
    out = torch.full((block, num_heads * head_dim), float("nan"), dtype=torch.bfloat16, device=DEVICE)
    bt = torch.tensor([[0]], dtype=torch.int32, device=DEVICE)
    seqlens = torch.tensor([6], dtype=torch.int32, device=DEVICE)
    block_decode_attention(q, k_cache, v_cache, out, block_table=bt, cache_seqlens=seqlens, block=block, window=0)
    group = num_heads // num_kv_heads
    keys = k_cache[0, :6].float().repeat_interleave(group, dim=1)
    vals = v_cache[0, :6].float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), keys) * head_dim**-0.5
    ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vals)
    torch.testing.assert_close(out.view(block, num_heads, head_dim).float(), ref, atol=2.5e-2, rtol=2e-2)
