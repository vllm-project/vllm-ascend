# SPDX-License-Identifier: Apache-2.0
"""ModelSlim FA3 MXFP4 quantization for Qwen QSA."""

import torch
from vllm.triton_utils import tl, triton

from .qsa_layout import GBSA_PAGE_SIZE


@triton.jit
def _e2m1_round_away(x):
    # ModelSlim rounds the magnitude up at the E2M1 midpoints.
    a = tl.abs(x)
    code = (a >= 0.25).to(tl.uint8) + (a >= 0.75).to(tl.uint8)
    code += (a >= 1.25).to(tl.uint8) + (a >= 1.75).to(tl.uint8)
    code += (a >= 2.5).to(tl.uint8) + (a >= 3.5).to(tl.uint8) + (a >= 5.0).to(tl.uint8)
    sign = ((x.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    return sign | code


@triton.jit
def _pack_qk_row(
    input_ptr,
    packed_ptr,
    scales_ptr,
    input_stride,
    packed_stride,
    scale_stride,
    GROUP_COUNT: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
):
    group = tl.arange(0, PADDED_GROUPS)
    # Each scale covers 32 elements. Each byte contains two consecutive elements.
    even = group[:, None] * 32 + tl.arange(0, 16)[None, :] * 2
    active = group < GROUP_COUNT
    x_even = tl.load(input_ptr + even * input_stride, active[:, None], other=0).to(tl.float32)
    x_odd = tl.load(input_ptr + (even + 1) * input_stride, active[:, None], other=0).to(tl.float32)
    block_max = tl.max(tl.maximum(tl.abs(x_even), tl.abs(x_odd)), axis=1)

    # FA3 uses floor(log2(amax * 8/7 + eps)) - 2. Its tensor operations
    # round the division, addition, and log2 to the activation dtype.
    source_dtype: tl.constexpr = input_ptr.dtype.element_ty
    adjusted = tl.div_rn(block_max, 0.875).to(source_dtype).to(tl.float32)
    adjusted = (adjusted + 9.6e-7).to(source_dtype).to(tl.float32)
    log_max = tl.log2(adjusted).to(source_dtype).to(tl.float32)
    exponent = tl.minimum(tl.floor(log_max) - 2.0, 125.0).to(tl.int32)
    # Construct the exact power of two. A rounded exp2 result can move an
    # E2M1 midpoint below its threshold on device.
    inverse_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    low = _e2m1_round_away(x_even * inverse_scale[:, None])
    high = _e2m1_round_away(x_odd * inverse_scale[:, None])
    tl.store(packed_ptr + (even // 2) * packed_stride, low | (high << 4), active[:, None])
    tl.store(scales_ptr + group * scale_stride, (exponent + 127).to(tl.uint8), active)


@triton.jit
def _pack_dynamic_qk(input_ptr, packed_ptr, scales_ptr, DIM: tl.constexpr, PADDED_GROUPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    _pack_qk_row(
        input_ptr + row * DIM,
        packed_ptr + row * (DIM // 2),
        scales_ptr + row * (DIM // 32),
        1,
        1,
        1,
        DIM // 32,
        PADDED_GROUPS,
    )


def quantize_qsa_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Q/K rows as E2M1 bytes with two E8M0 scales per 64 elements."""
    dim = x.shape[-1]
    if dim not in (128, 192, 256):
        raise ValueError("QSA MXFP4 Q/K requires head dimension 128, 192, or 256")
    packed = torch.empty((*x.shape[:-1], dim // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((*x.shape[:-1], dim // 64, 2), dtype=torch.uint8, device=x.device)
    rows = x.numel() // dim
    if rows:
        # For a large four-head indexer query, pack the four contiguous heads
        # together. Group boundaries stay at 32 elements within each head.
        if x.ndim == 3 and x.shape[0] >= 1024 and x.shape[1:] == (4, 128):
            rows, dim = x.shape[0], 512
        _pack_dynamic_qk[(rows,)](x.contiguous(), packed, scales, dim, triton.next_power_of_2(dim // 32))
    return packed, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _store_indexer_keys(
    rows,
    keys,
    scales,
    slots,
    capacity,
    slot_stride,
    row_stride,
    channel_stride,
    key_page,
    key_row,
    key_byte,
    scale_page,
    scale_row,
    scale_byte,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    if (slot >= 0) & (slot < capacity):
        page, offset = slot // PAGE, slot % PAGE
        _pack_qk_row(
            rows + row * row_stride,
            keys + page * key_page + offset * key_row,
            scales + page * scale_page + offset * scale_row,
            channel_stride,
            key_byte,
            scale_byte,
            4,
            4,
        )


def store_mxfp4_indexer_keys(rows: torch.Tensor, keys: torch.Tensor, scales: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize compressed D128 keys into the writer's original page layout."""
    pages, page_size = keys.shape[:2]
    if (
        rows.shape[1:] not in ((128,), (1, 128))
        or keys.shape[2:] != (1, 64)
        or keys.dtype != torch.uint8
        or scales.shape != (pages, page_size, 1, 2, 2)
        or scales.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("QSA MXFP4 indexer requires one D128 head and four E8M0 scales per row")
    slots = slots.reshape(-1)
    count = min(rows.shape[0], slots.numel())
    if count and pages and page_size:
        keys = keys.squeeze(2)
        scales = scales.view(torch.uint8).view(pages, page_size, 4)
        _store_indexer_keys[(count,)](
            rows,
            keys,
            scales,
            slots,
            pages * page_size,
            slots.stride(0),
            rows.stride(0),
            rows.stride(-1),
            *keys.stride(),
            *scales.stride(),
            PAGE=page_size,
        )


@triton.jit
def _pack_value_row(channels, inv, packed_ptr, channel_stride, packed_stride, DIM: tl.constexpr, PAIRS: tl.constexpr):
    pair = tl.arange(0, PAIRS)
    even = pair * 2
    valid = even < DIM
    x_even = tl.load(channels + even * channel_stride, valid, other=0).to(tl.float32)
    x_odd = tl.load(channels + (even + 1) * channel_stride, valid, other=0).to(tl.float32)
    lo = _e2m1_round_away(x_even * tl.load(inv + even, valid, other=1).to(tl.float32))
    hi = _e2m1_round_away(x_odd * tl.load(inv + even + 1, valid, other=1).to(tl.float32))
    tl.store(packed_ptr + pair * packed_stride, lo | (hi << 4), valid)


@triton.jit
def _store_mxfp4_kv_kernel(
    key,
    value,
    inverse_scale,
    k_cache,
    v_cache,
    scales,
    slots,
    capacity,
    slot_stride,
    key_token,
    key_head,
    key_channel,
    value_token,
    value_head,
    value_channel,
    k_page,
    k_row,
    k_head,
    k_byte,
    v_page,
    v_row,
    v_head,
    v_byte,
    scale_page,
    scale_row,
    scale_head,
    scale_byte,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token, head = row // HEADS, row % HEADS
    slot = tl.load(slots + token * slot_stride).to(tl.int64)
    if (slot >= 0) & (slot < capacity):
        page, offset = slot // PAGE, slot % PAGE
        _pack_qk_row(
            key + token * key_token + head * key_head,
            k_cache + page * k_page + offset * k_row + head * k_head,
            scales + page * scale_page + offset * scale_row + head * scale_head,
            key_channel,
            k_byte,
            scale_byte,
            DIM // 32,
            PADDED_GROUPS,
        )
        _pack_value_row(
            value + token * value_token + head * value_head,
            inverse_scale + head * DIM,
            v_cache + page * v_page + offset * v_row + head * v_head,
            value_channel,
            v_byte,
            DIM,
            PADDED_GROUPS * 16,
        )


def store_qsa_mxfp4_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    inverse_scale: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    is_hnd: bool,
) -> None:
    """Quantize each live C4 row directly into its paged K, V and K-scale destinations."""
    tokens, heads, dim = key.shape
    if dim not in (192, 256) or value.shape != key.shape or inverse_scale.numel() != heads * dim:
        raise ValueError("QSA MXFP4 requires matching D192/D256 K/V and one V scale per local KV channel")
    caches = (key_cache, value_cache, scale_cache)
    # Use logical NHD strides for both layouts. Interleaved slabs can have different page pitches.
    if is_hnd:
        caches = tuple(cache.transpose(1, 2) for cache in caches)
    pages = key_cache.shape[0]
    for cache, width in zip(caches, (dim // 2, dim // 2, dim // 32)):
        if cache.shape != (pages, GBSA_PAGE_SIZE, heads, width) or cache.dtype != torch.uint8:
            raise ValueError("QSA MXFP4 requires packed byte pages with matching K/V and K-scale shapes")
    slots = slots.reshape(-1)
    rows = min(tokens, slots.numel()) * heads
    if rows and pages:
        _store_mxfp4_kv_kernel[(rows,)](
            key,
            value,
            inverse_scale.contiguous(),
            *caches,
            slots,
            pages * GBSA_PAGE_SIZE,
            slots.stride(0),
            *key.stride(),
            *value.stride(),
            *caches[0].stride(),
            *caches[1].stride(),
            *caches[2].stride(),
            HEADS=heads,
            DIM=dim,
            PAGE=GBSA_PAGE_SIZE,
            PADDED_GROUPS=triton.next_power_of_2(dim // 32),
        )
