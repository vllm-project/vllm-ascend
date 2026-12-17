# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV compressed page views, cache writes and attention merging."""

import torch
from vllm.triton_utils import tl, triton


def planar_cache_views(cache):
    """Reinterpret allocator-owned pages, preserving padding between pages."""
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.stride(-1) != 1:
        raise ValueError("NOVA-KV requires a four-dimensional packed byte cache")
    pages, page, heads, packet = cache.shape
    payload = (packet - 6) // 2
    if packet != 2 * payload + 6 or payload != 64 or page % 32:
        raise ValueError("compressed kernel requires dim=256 and page divisible by 32")
    stride = cache.stride(0)
    content = page * heads * packet
    if stride < content or stride % 2 or cache.storage_offset() % 2:
        raise ValueError("cache page stride must fit content and BF16 alignment")
    code_bytes = heads * payload * page
    shape = (pages, heads, payload, page)
    strides = (stride, payload * page, page, 1)
    base = cache.storage_offset()
    key = torch.as_strided(cache, shape, strides, base)
    value = torch.as_strided(cache, shape, strides, base + code_bytes)
    scale_bytes = torch.as_strided(cache, (pages, heads * 6 * page), (stride, 1), base + 2 * code_bytes)
    scales = scale_bytes.view(torch.bfloat16).view(pages, heads, 3, page)
    return key, value, scales


@triton.jit
def _write_planar(
    K,
    V,
    S,
    SLOTS,
    KEY_ADDR,
    VALUE_ADDR,
    SCALE_ADDR,
    H: tl.constexpr,
    PAYLOAD: tl.constexpr,
    PAGE: tl.constexpr,
    CODE_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + row)
    if slot >= 0:
        page = (slot // PAGE).to(tl.int64)
        token = (slot % PAGE).to(tl.int32)
        # Form the absolute page address before casting to a pointer. The
        # Ascend strided-store lowering can truncate a large tensor offset.
        key_page = (KEY_ADDR + page * CODE_STRIDE).to(tl.pointer_type(tl.uint8))
        value_page = (VALUE_ADDR + page * CODE_STRIDE).to(tl.pointer_type(tl.uint8))
        scale_page = (SCALE_ADDR + page * (SCALE_STRIDE * 2)).to(tl.pointer_type(tl.bfloat16))
        group = tl.arange(0, PAYLOAD)
        src = (row * H + head) * PAYLOAD + group
        dst = (head * PAYLOAD + group) * PAGE + token
        tl.store(key_page + dst, tl.load(K + src))
        tl.store(value_page + dst, tl.load(V + src))
        component = tl.arange(0, 4)
        scale = tl.load(S + (row * H + head) * 3 + component, component < 3, 0)
        tl.store(scale_page + (head * 3 + component) * PAGE + token, scale, component < 3)


def write_planar_packets(views, slots, key_codes, value_codes, scales):
    key, value, scale_cache = views
    rows, heads, payload = key_codes.shape
    if not all(x.is_contiguous() for x in (slots, key_codes, value_codes, scales)):
        raise ValueError("packet writer requires contiguous encoded input")
    if value_codes.shape != key_codes.shape or scales.shape != (rows, heads, 3):
        raise ValueError("invalid packet component geometry")
    if slots.numel() != rows or key.shape[1:3] != (heads, payload):
        raise ValueError("slots or cache geometry does not match packets")
    if rows:
        _write_planar[(rows, heads)](
            key_codes,
            value_codes,
            scales,
            slots,
            key.data_ptr(),
            value.data_ptr(),
            scale_cache.data_ptr(),
            heads,
            payload,
            key.shape[-1],
            key.stride(0),
            scale_cache.stride(0),
        )


def merge_attention_segments(cold, cold_lse, exact, exact_lse):
    """Combine normalized segment outputs, including empty/padded requests."""
    maximum = torch.maximum(cold_lse, exact_lse)
    finite = torch.isfinite(maximum)
    safe_maximum = torch.where(finite, maximum, torch.zeros_like(maximum))
    cold_weight = torch.exp(cold_lse - safe_maximum)
    exact_weight = torch.exp(exact_lse - safe_maximum)
    total = (cold_weight + exact_weight).clamp_min(torch.finfo(torch.float32).tiny)
    out = (cold * cold_weight[..., None] + exact * exact_weight[..., None]) / total[..., None]
    lse = torch.where(finite, safe_maximum + total.log(), -torch.inf)
    return out, lse
