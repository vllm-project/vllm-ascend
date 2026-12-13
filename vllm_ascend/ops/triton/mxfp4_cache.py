# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 V quantization and paged K/V and scale writes."""

import torch
from vllm.triton_utils import tl, triton

_DENSE_MIN_TOKENS = 8192
_DENSE_TILE_ELEMENTS = 8192
_STRIDED_TILE_BYTES = 1024
# Keep the K-scale scatter's 64-bit address vectors within the A5 VF stack.
_K_SCALE_SCATTER_TILE = 64
TOKENS_PER_SCALE_PAIR = 64
PREFILL_TOKEN_TILE = 128
PREFILL_TILE_THRESHOLD = 1024


@triton.jit
def _encode_e2m1(x):
    a = tl.abs(x)
    # Alternating strict/inclusive midpoints implement ties-to-even.
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    sign = (x.to(tl.int32, bitcast=True) >> 28) & 8
    return (code | sign).to(tl.uint8)


@triton.jit(do_not_specialize=["num_tokens"])
def _quantize_mxfp4_v_contiguous_kernel(
    value_ptr,
    reciprocal_ptr,
    packed_ptr,
    num_tokens,
    WIDTH: tl.constexpr,
    PADDED_WIDTH: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
):
    tokens = tl.program_id(0).to(tl.int64) * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
    channels = tl.arange(0, PADDED_WIDTH)
    valid_tokens = tokens[:, None] < num_tokens
    values = tl.load(
        value_ptr + tokens[:, None] * WIDTH + channels[None, :],
        valid_tokens & (channels[None, :] < WIDTH),
        other=0,
    )
    scale = tl.load(reciprocal_ptr + channels, channels < WIDTH, other=0)
    codes = _encode_e2m1(values.to(tl.float32) * scale[None, :].to(tl.float32))
    even, odd = tl.split(tl.reshape(codes, (TOKEN_TILE, PADDED_WIDTH // 2, 2)))
    columns = tl.arange(0, PADDED_WIDTH // 2)[None, :]
    offsets = tokens[:, None] * (WIDTH // 2) + columns
    tl.store(packed_ptr + offsets, even | (odd << 4), valid_tokens & (columns < WIDTH // 2))


@triton.jit(do_not_specialize=["num_bytes"])
def _quantize_mxfp4_v_kernel(
    value_ptr,
    reciprocal_ptr,
    packed_ptr,
    num_bytes,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TOKEN_STRIDE,
    HEAD_STRIDE: tl.constexpr,
    CHANNEL_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    valid = index < num_bytes
    row = index // (DIM // 2)
    token, head = row // HEADS, row % HEADS
    channel = 2 * (index % (DIM // 2))
    offset = token * TOKEN_STRIDE + head * HEAD_STRIDE + channel * CHANNEL_STRIDE
    even = tl.load(value_ptr + offset, mask=valid, other=0).to(tl.float32)
    odd = tl.load(value_ptr + offset + CHANNEL_STRIDE, mask=valid, other=0).to(tl.float32)
    scale_index = head * DIM + channel
    r0 = tl.load(reciprocal_ptr + scale_index).to(tl.float32)
    r1 = tl.load(reciprocal_ptr + scale_index + 1).to(tl.float32)
    packed = _encode_e2m1(even * r0) | (_encode_e2m1(odd * r1) << 4)
    tl.store(packed_ptr + index, packed, mask=valid)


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
    reciprocal = reciprocal.contiguous()
    # Load a dense tile once and split the nibbles in registers for large prefills.
    # The smaller tile in the strided kernel exposes more blocks for short batches.
    if tokens >= _DENSE_MIN_TOKENS and value.is_contiguous() and width <= _DENSE_TILE_ELEMENTS:
        padded_width = triton.next_power_of_2(width)
        token_tile = _DENSE_TILE_ELEMENTS // padded_width
        _quantize_mxfp4_v_contiguous_kernel[(triton.cdiv(tokens, token_tile),)](
            value, reciprocal, packed, tokens, width, padded_width, token_tile
        )
    else:
        tile = _STRIDED_TILE_BYTES
        _quantize_mxfp4_v_kernel[(triton.cdiv(packed.numel(), tile),)](
            value, reciprocal, packed, packed.numel(), heads, dim, *value.stride(), TILE=tile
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
    scales_per_token: tl.constexpr = HEADS * GROUPS
    local = (base % scales_per_token).to(tl.int32) + lane
    token = base // scales_per_token + local // scales_per_token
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


@triton.jit
def _scatter_mxfp4_dense_rows(
    src,
    dst,
    slots,
    tokens,
    slot_capacity,
    slot_stride,
    page_tokens: tl.constexpr,
    pitch: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    head_major: tl.constexpr,
    TILE: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    token = index // (heads * width)
    head = index // width % heads
    slot = tl.load(slots + token * slot_stride, mask=token < tokens, other=-1).to(tl.int64)
    valid = (slot >= 0) & (slot < slot_capacity)
    row = head * page_tokens + slot % page_tokens if head_major else (slot % page_tokens) * heads + head
    offset = slot // page_tokens * pitch + row * width + index % width
    data = tl.load(src + index, mask=valid, other=0)
    tl.store(dst + offset, data, mask=valid)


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
    k, v, ks = kv_cache[:3]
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


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_v_scale_kernel(
    source,
    cache,
    slots,
    num_tokens,
    slot_capacity,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    DIM_GROUP_STRIDE: tl.constexpr,
    TOKEN_GROUP_STRIDE: tl.constexpr,
    DIM_INNER_STRIDE: tl.constexpr,
    PAIR_STRIDE: tl.constexpr,
    DIM_FRAGMENT: tl.constexpr,
    TOKENS_PER_PAIR: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.arange(0, CHANNELS)
    slot = tl.load(slots + token * SLOT_STRIDE).to(tl.int64)
    previous = tl.load(slots + (token - 1) * SLOT_STRIDE, mask=token > 0, other=-1).to(tl.int64)
    # Consecutive tokens in one 64-token scale pair need only one constant write.
    # A chunk beginning inside a group still writes its first token's scale.
    write = (
        (token < num_tokens)
        & (slot >= 0)
        & (slot < slot_capacity)
        & ((token == 0) | (previous < 0) | (slot // TOKENS_PER_PAIR != previous // TOKENS_PER_PAIR))
    )
    safe_slot = tl.maximum(slot, 0)
    block, position = safe_slot // BLOCK_TOKENS, safe_slot % BLOCK_TOKENS
    head, dim = channel // DIM, channel % DIM
    offset = (
        block * BLOCK_STRIDE
        + head * HEAD_STRIDE
        + (dim // DIM_FRAGMENT) * DIM_GROUP_STRIDE
        + (position // TOKENS_PER_PAIR) * TOKEN_GROUP_STRIDE
        + (dim % DIM_FRAGMENT) * DIM_INNER_STRIDE
    )
    value = tl.load(source + channel, mask=channel < HEADS * DIM, other=0)
    # QFA consumes both 32-token descales even when only half the pair is valid.
    # A stale 255 byte in the unused half otherwise propagates NaN through PV.
    tl.store(cache + offset, value, mask=write & (channel < HEADS * DIM))
    tl.store(cache + offset + PAIR_STRIDE, value, mask=write & (channel < HEADS * DIM))


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_v_scale_tiled_kernel(
    source_ptr,
    cache_ptr,
    slots_ptr,
    num_tokens,
    slot_capacity,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    DIM_GROUP_STRIDE: tl.constexpr,
    TOKEN_GROUP_STRIDE: tl.constexpr,
    DIM_INNER_STRIDE: tl.constexpr,
    PAIR_STRIDE: tl.constexpr,
    DIM_FRAGMENT: tl.constexpr,
    TOKENS_PER_PAIR: tl.constexpr,
    CHANNELS: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
):
    lane = tl.arange(0, TOKEN_TILE)
    first_token = tl.program_id(0) * TOKEN_TILE
    token = (first_token + lane).to(tl.int64)
    slot = tl.load(slots_ptr + token * SLOT_STRIDE, mask=token < num_tokens, other=-1)
    previous = tl.load(slots_ptr + (token - 1) * SLOT_STRIDE, mask=(token > 0) & (token < num_tokens), other=-1)
    # Look one element behind even at tile boundaries and when a chunk starts
    # inside a pair. Padding terminates a run, so a later valid slot can lead.
    write = (
        (slot >= 0)
        & (slot < slot_capacity)
        & ((previous < 0) | (slot // TOKENS_PER_PAIR != previous // TOKENS_PER_PAIR))
    )

    channel = tl.arange(0, CHANNELS)
    dim = channel % DIM
    channel_offsets = (
        (channel // DIM).to(tl.int64) * HEAD_STRIDE
        + (dim // DIM_FRAGMENT).to(tl.int64) * DIM_GROUP_STRIDE
        + (dim % DIM_FRAGMENT).to(tl.int64) * DIM_INNER_STRIDE
    )
    valid_channels = channel < HEADS * DIM
    scales = tl.load(source_ptr + channel, mask=valid_channels, other=0)
    pairs_per_page: tl.constexpr = BLOCK_TOKENS // TOKENS_PER_PAIR
    leader = tl.min(tl.where(write, lane, TOKEN_TILE), axis=0)
    while leader < TOKEN_TILE:
        leader_slot = tl.load(slots_ptr + (first_token + leader).to(tl.int64) * SLOT_STRIDE).to(tl.int64)
        scale_pair = leader_slot // TOKENS_PER_PAIR
        page, pair_in_page = scale_pair // pairs_per_page, scale_pair % pairs_per_page
        offset = page * PAGE_STRIDE + pair_in_page * TOKEN_GROUP_STRIDE + channel_offsets
        # Write both descales because QFA can read an unused half of the pair.
        tl.store(cache_ptr + offset, scales, mask=valid_channels)
        tl.store(cache_ptr + offset + PAIR_STRIDE, scales, mask=valid_channels)
        leader = tl.min(tl.where(write & (lane > leader), lane, TOKEN_TILE), axis=0)


def scatter_v_scales(
    value_scale: torch.Tensor, cache: torch.Tensor, slot_mapping: torch.Tensor, *, kv_layout: str | None = None
) -> None:
    """Update both E8M0 descales per channel in each addressed 64-token pair.

    Handles PA_NZ, PA_BBND and explicit PA_BNBD views, including padded physical pages.
    Negative padding slots never write. No host synchronization or dynamic
    tensor shapes are needed, so current slot mappings also work on graph replay.
    """
    if cache.ndim == 6 and kv_layout in (None, "PA_NZ"):
        heads, dim = cache.shape[1], cache.shape[2] * cache.shape[4]
        pairs_per_page, fragment = cache.shape[3], cache.shape[4]
        pitch, head_stride, dim_group, token_group, dim_inner, pair = cache.stride()
    elif cache.ndim == 5 and kv_layout == "PA_BNBD":
        heads, pairs_per_page, dim = cache.shape[1:4]
        fragment = dim
        pitch, head_stride, token_group, dim_inner, pair = cache.stride()
        dim_group = 0
    elif cache.ndim == 5 and kv_layout in (None, "PA_BBND"):
        heads, dim = cache.shape[2], cache.shape[3]
        pairs_per_page, fragment = cache.shape[1], cache.shape[3]
        pitch, token_group, head_stride, dim_inner, pair = cache.stride()
        dim_group = 0
    else:
        raise ValueError("Static MXFP V scale cache requires PA_NZ, PA_BBND, or PA_BNBD")
    if value_scale.numel() != heads * dim or not value_scale.is_contiguous():
        raise ValueError("Static MXFP V scales must be contiguous per-channel bytes")
    if value_scale.element_size() != 1 or cache.element_size() != 1 or slot_mapping.ndim != 1:
        raise ValueError("Static MXFP V scale cache requires byte scales and 1-D slots")
    num_tokens = slot_mapping.numel()
    if not num_tokens:
        return
    value_scale = value_scale.view(torch.uint8)
    cache = cache.view(torch.uint8)
    # Keep one program per token for small, potentially fragmented decode steps.
    # Large prefills launch one program per tile and visit only the pair leaders.
    kernel = _scatter_v_scale_kernel
    grid_size = num_tokens
    launch_options = {}
    if num_tokens >= PREFILL_TILE_THRESHOLD:
        kernel = _scatter_v_scale_tiled_kernel
        grid_size = triton.cdiv(num_tokens, PREFILL_TOKEN_TILE)
        launch_options["TOKEN_TILE"] = PREFILL_TOKEN_TILE
    kernel[(grid_size,)](
        value_scale,
        cache,
        slot_mapping,
        num_tokens,
        cache.shape[0] * pairs_per_page * TOKENS_PER_SCALE_PAIR,
        heads,
        dim,
        pairs_per_page * TOKENS_PER_SCALE_PAIR,
        slot_mapping.stride(0),
        pitch,
        head_stride,
        dim_group,
        token_group,
        dim_inner,
        pair,
        fragment,
        TOKENS_PER_PAIR=TOKENS_PER_SCALE_PAIR,
        CHANNELS=triton.next_power_of_2(heads * dim),
        num_warps=4,
        **launch_options,
    )
