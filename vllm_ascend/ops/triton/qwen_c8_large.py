"""Block-vectorized MXFP8 KV preparation for Ascend PA_NZ cache pages."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen_c8 import _mx_groups


@triton.jit(do_not_specialize=["tokens", "pages"])
def _qfa_slot_runs_kernel(slots, runs, tokens, pages, TILE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * TILE
    offset = tl.arange(0, TILE)
    slot = tl.load(slots + start + offset, mask=start + offset < tokens, other=-1).to(tl.int32)
    first = tl.load(slots + start).to(tl.int32)
    continuous = (
        start + TILE <= tokens
        and first >= 0
        and first // 512 < pages
        and first % 512 + TILE <= 512
        and tl.sum((slot == first + offset).to(tl.int32), 0) == TILE
    )
    tl.store(runs + pid, tl.where(continuous, first, -1))


def build_qfa_slot_runs(slots, pages, tile):
    runs = torch.empty(triton.cdiv(slots.numel(), tile), dtype=torch.int32, device=slots.device)
    _qfa_slot_runs_kernel[(runs.numel(),)](slots, runs, slots.numel(), pages, tile)
    return runs


@triton.jit(do_not_specialize=["tokens", "pages"])
def _qfa_kv_prepare_run_kernel(
    k,
    v,
    reciprocal,
    slots,
    runs,
    kc,
    ks,
    vc,
    tokens,
    pages,
    KV_HEADS: tl.constexpr,
    PITCH: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    head_group = pid % (KV_HEADS * 8)
    tile_id = pid // (KV_HEADS * 8)
    start = tile_id * TILE
    row = tl.arange(0, TILE)
    lane = tl.arange(0, 32)
    first = tl.load(runs + tile_id)
    src = (start + row[:, None]) * (KV_HEADS * 256) + head_group * 32 + lane[None, :]
    inv = tl.load(reciprocal + head_group * 32 + lane).to(tl.float32)
    if first >= 0:
        key = tl.load(k + src).to(tl.float32)
        value = tl.load(v + src).to(tl.float32)
        key_bytes, scales = _mx_groups(key)
        scaled = value * inv[None, :]
        value_bytes = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        page_base = (first // 512).to(tl.int64) * PITCH
        pos = first % 512 + row
        dst = page_base + (head_group * 512 + first % 512) * 32 + tl.arange(0, TILE * 32)
        tl.store(kc + dst, tl.reshape(key_bytes, (TILE * 32,)))
        tl.store(vc + dst, tl.reshape(value_bytes, (TILE * 32,)))
        scale_row = ((head_group // 8 * 32 + pos // 16) * 4 + head_group % 8 // 2) * 16 + pos % 16
        tl.store(ks + page_base + scale_row * 2 + head_group % 2, scales)
    else:
        slot = tl.load(slots + start + row, mask=start + row < tokens, other=-1).to(tl.int32)
        page = tl.maximum(slot, 0) // 512
        fallback_pos = tl.maximum(slot, 0) % 512
        live = (slot >= 0) & (page < pages)
        fallback_key = tl.load(k + src, mask=live[:, None], other=0.0).to(tl.float32)
        fallback_value = tl.load(v + src, mask=live[:, None], other=0.0).to(tl.float32)
        fallback_key_bytes, fallback_scales = _mx_groups(fallback_key)
        fallback_value *= inv[None, :]
        fallback_value_bytes = (
            tl.minimum(tl.maximum(fallback_value, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        )
        base = page.to(tl.int64) * PITCH
        payload = base[:, None] + (head_group * 512 + fallback_pos[:, None]) * 32 + lane[None, :]
        tl.store(kc + payload, fallback_key_bytes, mask=live[:, None])
        tl.store(vc + payload, fallback_value_bytes, mask=live[:, None])
        fallback_scale_row = (
            (head_group // 8 * 32 + fallback_pos // 16) * 4 + head_group % 8 // 2
        ) * 16 + fallback_pos % 16
        tl.store(ks + base + fallback_scale_row * 2 + head_group % 2, fallback_scales, mask=live)


def prepare_kv_block(k, v, reciprocal, slots, cache, *, tile, runs):
    kc, ks, vc, _ = cache
    tokens, kv_heads, dim = k.shape
    assert dim == 256 and v.shape == k.shape
    _qfa_kv_prepare_run_kernel[(triton.cdiv(tokens, tile) * kv_heads * 8,)](
        k,
        v,
        reciprocal,
        slots,
        runs,
        kc.view(torch.uint8),
        ks.view(torch.uint8),
        vc.view(torch.uint8),
        tokens,
        kc.shape[0],
        kv_heads,
        kc.stride(0),
        tile,
    )
