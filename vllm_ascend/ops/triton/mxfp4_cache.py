# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 V quantization and paged K/V and K scale writes."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_MAX_CHANNEL_TILE = 8192
# Keep the K-scale scatter's 64-bit address vectors within the A5 VF stack.
_K_SCALE_SCATTER_TILE = 64


@triton.jit
def _encode_e2m1(x):
    a = tl.abs(x)
    # A balanced selection tree keeps midpoint ties on even codes.
    small = tl.where(a >= 0.75, tl.where(a > 1.25, 3, 2), tl.where(a > 0.25, 1, 0))
    large = tl.where(a >= 3.5, tl.where(a > 5.0, 7, 6), tl.where(a > 2.5, 5, 4))
    code = tl.where(a >= 1.75, large, small)
    sign = (x.to(tl.int32, bitcast=True) >> 28) & 8
    return code | sign


@triton.jit(do_not_specialize=["num_tokens"])
def _quantize_mxfp4_v_contiguous_kernel(
    value_ptr,
    reciprocal_ptr,
    packed_ptr,
    num_tokens,
    WIDTH: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
):
    start = tl.program_id(1) * CHANNEL_TILE if WIDTH > CHANNEL_TILE else 0
    channels = start + tl.arange(0, CHANNEL_TILE)
    scale = tl.load(reciprocal_ptr + channels, channels < WIDTH, other=0).to(tl.float32)
    even_scale, odd_scale = tl.split(tl.reshape(scale, (CHANNEL_TILE // 2, 2)))
    columns = start // 2 + tl.arange(0, CHANNEL_TILE // 2)[None, :]
    # Reuse each program's channel scales across its token tiles.
    for block in range(tl.program_id(0), tl.cdiv(num_tokens, TOKEN_TILE), tl.num_programs(0)):
        tokens = block.to(tl.int64) * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
        valid_tokens = tokens[:, None] < num_tokens
        values = tl.load(
            value_ptr + tokens[:, None] * WIDTH + channels[None, :],
            valid_tokens & (channels[None, :] < WIDTH),
            other=0,
        )
        # Split the input pairs before widening to FP32 and encoding each nibble.
        even_v, odd_v = tl.split(tl.reshape(values, (TOKEN_TILE, CHANNEL_TILE // 2, 2)))
        even = _encode_e2m1(even_v.to(tl.float32) * even_scale[None, :])
        odd = _encode_e2m1(odd_v.to(tl.float32) * odd_scale[None, :])
        offsets = tokens[:, None] * (WIDTH // 2) + columns
        tl.store(packed_ptr + offsets, (even | (odd << 4)).to(tl.uint8), valid_tokens & (columns < WIDTH // 2))


def quantize_mxfp4_v(value: torch.Tensor, reciprocal: torch.Tensor) -> torch.Tensor:
    """Apply fixed per-channel scales and pack pairs of E2M1 values as [T,H,D/2] bytes."""
    if value.ndim != 3:
        raise ValueError("MXFP4 V quantization expects [T,H,D] input")
    tokens, heads, dim = value.shape
    if heads <= 0 or dim <= 0 or dim % 2 or reciprocal.numel() != heads * dim:
        raise ValueError("MXFP4 V quantization requires positive H, positive even D and one scale per channel")
    if value.device != reciprocal.device or not (value.is_floating_point() and reciprocal.is_floating_point()):
        raise ValueError("MXFP4 V and reciprocals must be floating-point tensors on the same device")
    packed = torch.empty((tokens, heads, dim // 2), dtype=torch.uint8, device=value.device)
    if not packed.numel():
        return packed

    width = heads * dim
    channel_tile = min(triton.next_power_of_2(width), _MAX_CHANNEL_TILE)
    # Smaller tiles expose parallelism for decode. Larger tiles amortize the loop over long inputs.
    elements = tokens * channel_tile
    tile_elements = 4096
    if elements <= 16 * 1024:
        tile_elements = 2048
    elif elements >= 2 * 1024 * 1024:
        tile_elements = 8192
    token_tile = max(1, tile_elements // channel_tile)
    init_device_properties_triton()
    grid = (min(triton.cdiv(tokens, token_tile), get_vectorcore_num()), triton.cdiv(width, channel_tile))
    _quantize_mxfp4_v_contiguous_kernel[grid](
        value.contiguous(), reciprocal.contiguous(), packed, tokens, width, channel_tile, token_tile
    )
    return packed


@triton.jit(do_not_specialize=["num_scales"])
def _scatter_mxfp4_k_scale_kernel(
    scale_ptr,
    slots_ptr,
    cache_ptr,
    num_scales,
    slot_capacity,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * TILE
    lane = tl.arange(0, TILE)
    index = base + lane
    valid = index < num_scales
    SCALES_PER_TOKEN: tl.constexpr = HEADS * GROUPS
    local = (base % SCALES_PER_TOKEN).to(tl.int32) + lane
    token = base // SCALES_PER_TOKEN + local // SCALES_PER_TOKEN
    head, group = (local // GROUPS) % HEADS, local % GROUPS
    slot = tl.load(slots_ptr + token * SLOT_STRIDE, mask=valid, other=-1).to(tl.int64)
    valid = valid & (slot >= 0) & (slot < slot_capacity)
    safe_slot = tl.where(valid, slot, 0)
    page = safe_slot // BLOCK_TOKENS
    offset = (safe_slot % BLOCK_TOKENS).to(tl.int32)
    # K scale lays out [head, token segment, channel group, token within segment, pair].
    scale_segment = head * (BLOCK_TOKENS // 16) + offset // 16
    scale_group = scale_segment * (GROUPS // 2) + group // 2
    scale_offset = (scale_group * 16 + offset % 16) * 2 + group % 2
    scale = tl.load(scale_ptr + index, mask=valid, other=0)
    tl.store(cache_ptr + page * PAGE_STRIDE + scale_offset, scale, mask=valid)


# Token count only bounds the scatter. Share the kernel across decode and prefill.
@triton.jit(do_not_specialize=["tokens"])
def _scatter_mxfp4_dense_rows(
    src_ptr,
    dst_ptr,
    slots_ptr,
    tokens,
    slot_capacity,
    slot_stride,
    BLOCK_TOKENS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
    TILE: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    token = index // (HEADS * WIDTH)
    head = index // WIDTH % HEADS
    slot = tl.load(slots_ptr + token * slot_stride, mask=token < tokens, other=-1).to(tl.int64)
    valid = (slot >= 0) & (slot < slot_capacity)
    row = head * BLOCK_TOKENS + slot % BLOCK_TOKENS if HEAD_MAJOR else (slot % BLOCK_TOKENS) * HEADS + head
    offset = slot // BLOCK_TOKENS * PAGE_STRIDE + row * WIDTH + index % WIDTH
    data = tl.load(src_ptr + index, mask=valid, other=0)
    tl.store(dst_ptr + offset, data, mask=valid)


def write_mxfp4_cache(key, value, key_scale, reciprocal, kv_cache, slot_mapping, *, kv_layout="PA_NZ"):
    """Quantize V and update packed K/V and per-token K scales in their paged layout."""
    tokens, heads, dim = value.shape
    if dim not in (128, 256):
        raise ValueError("MXFP4 writer requires D=128 or D=256")
    if tuple(key.shape) != (tokens, heads, dim // 2) or not key.is_contiguous():
        raise ValueError("MXFP4 K must be contiguous packed [T,H,D/2]")
    if tuple(key_scale.shape) != (tokens, heads, dim // 64, 2) or not key_scale.is_contiguous():
        raise ValueError("MXFP4 K scale must be contiguous [T,H,D/64,2]")
    if slot_mapping.ndim != 1 or slot_mapping.numel() != tokens:
        raise ValueError("MXFP4 slots must provide one entry per token")
    if not tokens:
        return
    k, v, ks = kv_cache
    packed_value = quantize_mxfp4_v(value, reciprocal)
    tile = _K_SCALE_SCATTER_TILE
    if kv_layout in ("PA_BBND", "PA_BNBD"):
        head_major = kv_layout == "PA_BNBD"
        page_tokens = k.shape[2 if head_major else 1]
        for source, target, width in ((key, k, dim // 2), (packed_value, v, dim // 2), (key_scale, ks, dim // 32)):
            _scatter_mxfp4_dense_rows[(triton.cdiv(source.numel(), tile),)](
                source.view(torch.uint8),
                target.view(torch.uint8),
                slot_mapping,
                tokens,
                k.shape[0] * page_tokens,
                slot_mapping.stride(0),
                page_tokens,
                target.stride(0),
                heads,
                width,
                head_major,
                tile,
            )
        return
    if kv_layout != "PA_NZ":
        raise ValueError(f"Unsupported MXFP4 cache layout: {kv_layout}")
    from vllm_ascend.attention.attention_c8_mxfp import scatter_mxfp_pa_nz_kv_cache

    block_tokens = k.shape[3]
    scatter_mxfp_pa_nz_kv_cache(key.view(torch.int8), packed_value, k, v, slot_mapping)
    _scatter_mxfp4_k_scale_kernel[(triton.cdiv(key_scale.numel(), tile),)](
        key_scale.view(torch.uint8),
        slot_mapping,
        ks,
        key_scale.numel(),
        ks.shape[0] * block_tokens,
        heads,
        dim // 32,
        slot_mapping.stride(0),
        block_tokens,
        ks.stride(0),
        TILE=tile,
    )
