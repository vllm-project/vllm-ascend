# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 Qwen C8 preparation and gated output for local 8:1 GQA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _mx_groups(x):
    # Default DynamicMxQuant scale_alg=0. Extract floor(log2(amax))
    # directly from FP32, then subtract E4M3's maximum exponent.
    peak = tl.max(tl.abs(x), axis=1)
    exponent = tl.maximum((peak.to(tl.int32, bitcast=True) >> 23) - 8, 1)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    normalized = x / scale[:, None]
    data = tl.minimum(tl.maximum(normalized, -448.0), 448.0).to(tl.float8e4nv)
    return data.to(tl.uint8, bitcast=True), tl.where(peak == 0, 0, exponent).to(tl.uint8)


@triton.jit(do_not_specialize=["tokens", "pages"])
def _qfa_prepare_kernel(
    q, k, v, reciprocal, slots, quant_q, q_scale, key_cache, scale_cache, value_cache,
    tokens, pages, KV_HEADS: tl.constexpr, PITCH: tl.constexpr, DECODE: tl.constexpr,
):
    # One contiguous 8-head Q group or one KV head per program.
    pid = tl.program_id(0)
    token = pid // (2 * KV_HEADS)
    head = pid % KV_HEADS
    lane = tl.arange(0, 32)
    if pid % (2 * KV_HEADS) < KV_HEADS:
        rows = tl.arange(0, 64)
        src = (token * KV_HEADS + head) * 64 + rows
        offsets = src[:, None] * 32 + lane[None, :]
        x = tl.load(q + offsets).to(tl.float32)
        q_bytes, q_scales = _mx_groups(x)
        tl.store(quant_q + offsets, q_bytes)
        if DECODE:
            tl.store(q_scale + (head * tokens + token) * 64 + rows, q_scales)
        else:
            tl.store(q_scale + src, q_scales)
    else:
        slot = tl.load(slots + token).to(tl.int64)
        if (slot >= 0) & (slot < pages * 512):
            base = (slot >> 9) * PITCH
            pos = (slot & 511).to(tl.int32)
            group = tl.arange(0, 8)
            channel = (head * 8 + group)[:, None] * 32 + lane[None, :]
            index = token * (KV_HEADS * 256) + channel
            key = tl.load(k + index).to(tl.float32)
            value = tl.load(v + index).to(tl.float32)
            key_bytes, k_scales = _mx_groups(key)
            scaled = value * tl.load(reciprocal + channel).to(tl.float32)
            value_bytes = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
            dst = ((head * 8 + group) * 512 + pos)[:, None] * 32 + lane[None, :]
            tl.store(key_cache + base + dst, key_bytes)
            tl.store(value_cache + base + dst, value_bytes.to(tl.uint8, bitcast=True))
            row = ((head * 32 + pos // 16) * 4 + group // 2) * 16 + pos % 16
            tl.store(scale_cache + base + row * 2 + group % 2, k_scales)


@triton.jit(do_not_specialize=["tokens", "pages"])
def _qfa_prepare_tiled_kernel(
    q, k, v, reciprocal, slots, quant_q, q_scale, key_cache, scale_cache, value_cache,
    tokens, pages, KV_HEADS: tl.constexpr, PITCH: tl.constexpr, DECODE: tl.constexpr,
    TILE: tl.constexpr,
):
    # A program owns TILE tokens of one local head. Each row is an MX group.
    head = tl.program_id(1)
    rows = tl.arange(0, TILE * 8)
    token = tl.program_id(0) * TILE + rows // 8
    group = rows % 8
    lane = tl.arange(0, 32)
    valid = token < tokens
    if head < KV_HEADS * 8:
        q_row = (token * (KV_HEADS * 8) + head) * 8 + group
        index = q_row[:, None] * 32 + lane[None, :]
        query = tl.load(q + index, mask=valid[:, None], other=0.0).to(tl.float32)
        q_bytes, scales = _mx_groups(query)
        tl.store(quant_q + index, q_bytes, mask=valid[:, None])
        if DECODE:
            q_row = ((head // 8 * tokens + token) * 8 + head % 8) * 8 + group
        tl.store(q_scale + q_row, scales, mask=valid)
    else:
        kv_head = head - KV_HEADS * 8
        slot = tl.load(slots + token, mask=valid, other=-1).to(tl.int64)
        page = tl.maximum(slot, 0) // 512
        pos = tl.maximum(slot, 0) % 512
        live = valid & (slot >= 0) & (page < pages)
        channel = (kv_head * 8 + group)[:, None] * 32 + lane[None, :]
        index = token[:, None] * (KV_HEADS * 256) + channel
        key = tl.load(k + index, mask=live[:, None], other=0.0).to(tl.float32)
        value = tl.load(v + index, mask=live[:, None], other=0.0).to(tl.float32)
        key_bytes, scales = _mx_groups(key)
        scaled = value * tl.load(reciprocal + channel).to(tl.float32)
        value_bytes = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
        # Packet pitches may be padded. Widen slot arithmetic before multiplying.
        base = page * PITCH
        payload = base + ((kv_head * 8 + group) * 512 + pos) * 32
        dst = payload[:, None] + lane[None, :]
        tl.store(key_cache + dst, key_bytes, mask=live[:, None])
        tl.store(value_cache + dst, value_bytes.to(tl.uint8, bitcast=True), mask=live[:, None])
        scale_row = ((kv_head * 32 + pos // 16) * 4 + group // 2) * 16 + pos % 16
        tl.store(scale_cache + (base + scale_row * 2 + group % 2), scales, mask=live)


def prepare_qfa(q, k, v, reciprocal, slots, cache, decode):
    """Return Q and packed scale bytes, or None for the native fallback."""
    kc, ks, vc, _ = cache
    tokens, heads, dim = q.shape
    kv_heads = heads // 8
    pages = kc.shape[0]
    if (
        (heads, dim) not in ((8, 256), (16, 256))
        or tokens == 0
        or k.shape != (tokens, kv_heads, dim)
        or v.shape != k.shape
        or any(x.dtype != torch.bfloat16 for x in (q, k, v))
        or reciprocal.shape != (kv_heads * dim,)
        or reciprocal.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or slots.shape != (tokens,)
        or slots.dtype not in (torch.int32, torch.int64)
        or any(not x.is_contiguous() for x in (q, k, v, reciprocal, slots))
        or any(x.device != q.device for x in (k, v, reciprocal, slots, kc, ks, vc))
        or kc.shape != (pages, kv_heads, 8, 512, 32)
        or vc.shape != kc.shape
        or ks.shape != (pages, kv_heads, 32, 4, 16, 2)
        or kc.dtype != torch.float8_e4m3fn
        or vc.dtype != kc.dtype
        or ks.dtype != torch.uint8
        or ks.stride(0) != kc.stride(0)
        or kc.stride()[1:] != (131072, 16384, 32, 1)
        or vc.stride() != kc.stride()
        or ks.stride()[1:] != (4096, 128, 32, 2, 1)
    ):
        return None
    out = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    shape = (kv_heads, tokens, 8, 4, 2) if decode else (tokens, heads, 4, 2)
    scales = torch.empty(shape, dtype=torch.uint8, device=q.device)
    args = (
        q, k, v, reciprocal, slots, out.view(torch.uint8), scales,
        kc.view(torch.uint8), ks.view(torch.uint8), vc.view(torch.uint8),
        tokens, pages, kv_heads, kc.stride(0), decode,
    )
    if kv_heads == 2 and decode:
        _qfa_prepare_kernel[(tokens * kv_heads * 2,)](*args)
    else:
        tile = 4
        _qfa_prepare_tiled_kernel[(triton.cdiv(tokens, tile), heads + kv_heads)](*args, tile)
    return out, scales


@triton.jit(do_not_specialize=["size"])
def _qfa_sigmoid_mul_kernel(x, gate, out, size, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < size
    values = tl.load(x + index, mask=valid, other=0.0)
    logits = tl.load(gate + index, mask=valid, other=0.0)
    # Match the original BF16 sigmoid boundary before multiplying.
    weight = tl.sigmoid(logits.to(tl.float32)).to(logits.dtype)
    tl.store(out + index, values * weight, mask=valid)


def gate_qfa_output(x, gate, out):
    """Write the live prefix of the caller-owned attention output."""
    block = 2048
    if not (x.is_contiguous() and gate.is_contiguous() and out.is_contiguous()):
        out[: x.shape[0]].copy_(x * gate[: x.shape[0]].view_as(x).sigmoid())
        return
    if x.numel():
        _qfa_sigmoid_mul_kernel[(triton.cdiv(x.numel(), block),)](x, gate, out, x.numel(), block)


@triton.jit(do_not_specialize=["num_tokens"])
def _sanitize_qfa_lengths_kernel(
    query_starts, seq_lens, cu_seqlens_q, seqused_kv, num_tokens,
    NUM_REQUESTS: tl.constexpr, PREFIX_SIZE: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, PREFIX_SIZE)
    starts = tl.load(query_starts + cols, mask=cols <= NUM_REQUESTS, other=0)
    starts = tl.minimum(tl.maximum(starts, 0), num_tokens)
    # Preserve clamp().cummax() semantics for stale and padded boundaries.
    prefix = tl.max(tl.where(cols[None, :] <= rows[:, None], starts[None, :], 0), axis=1)
    tl.store(cu_seqlens_q + rows, prefix, mask=rows <= NUM_REQUESTS)
    lengths = tl.load(seq_lens + rows, mask=rows < NUM_REQUESTS, other=1)
    tl.store(seqused_kv + rows, tl.maximum(lengths, 1), mask=rows < NUM_REQUESTS)


def sanitize_qfa_lengths(
    query_starts: torch.Tensor, seq_lens: torch.Tensor, num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Bounded tiles cover typical decode batches. The reference path handles
    # larger batches and other input representations.
    num_requests = seq_lens.numel()
    if (
        query_starts.device.type != "npu"
        or query_starts.shape != (num_requests + 1,)
        or seq_lens.shape != (num_requests,)
        or query_starts.device != seq_lens.device
        or query_starts.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or not query_starts.is_contiguous()
        or not seq_lens.is_contiguous()
        or num_requests > 512
    ):
        return query_starts.clamp(min=0, max=num_tokens).cummax(dim=0).values, seq_lens.clamp(min=1)
    cu_seqlens_q = torch.empty_like(query_starts)
    seqused_kv = torch.empty_like(seq_lens)
    block_rows = 16
    _sanitize_qfa_lengths_kernel[(triton.cdiv(num_requests + 1, block_rows),)](
        query_starts, seq_lens, cu_seqlens_q, seqused_kv, num_tokens,
        num_requests, triton.next_power_of_2(num_requests + 1), block_rows,
    )
    return cu_seqlens_q, seqused_kv
