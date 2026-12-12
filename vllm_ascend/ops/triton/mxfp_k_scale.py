# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Write packed MXFP scales without copying back unrelated cache pages."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_elements"])
def _scatter_k_scale_kernel(
    source,
    cache,
    block_ids,
    segment_ids,
    fragment_ids,
    num_elements,
    num_heads: tl.constexpr,
    num_groups: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    segment_stride: tl.constexpr,
    group_stride: tl.constexpr,
    fragment_stride: tl.constexpr,
    pair_stride: tl.constexpr,
    block_index_stride: tl.constexpr,
    segment_index_stride: tl.constexpr,
    fragment_index_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = index < num_elements
    token = index // (num_heads * num_groups * 2)
    head = index // (num_groups * 2) % num_heads
    group = index // 2 % num_groups
    pair = index % 2
    block = tl.load(block_ids + token * block_index_stride, mask=valid, other=0).to(tl.int64)
    segment = tl.load(segment_ids + token * segment_index_stride, mask=valid, other=0).to(tl.int64)
    fragment = tl.load(fragment_ids + token * fragment_index_stride, mask=valid, other=0).to(tl.int64)
    offset = (
        block * block_stride
        + head.to(tl.int64) * head_stride
        + segment * segment_stride
        + group.to(tl.int64) * group_stride
        + fragment * fragment_stride
        + pair.to(tl.int64) * pair_stride
    )
    value = tl.load(source + index, mask=valid, other=0)
    tl.store(cache + offset, value, mask=valid)


def scatter_k_scales(
    key_scale: torch.Tensor,
    cache: torch.Tensor,
    slot_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Update only the addressed token/head/group bytes of a PA_NZ view."""
    block_ids, segment_ids, fragment_ids = slot_index
    if block_ids.numel() == 0:
        return
    num_heads, num_groups = cache.shape[1], cache.shape[3]
    source = key_scale.view(torch.uint8).contiguous()
    num_elements = source.numel()
    expected_elements = block_ids.numel() * num_heads * num_groups * 2
    if num_elements != expected_elements:
        raise ValueError(f"K-scale source contains {num_elements} elements; expected {expected_elements}.")
    block_size = 256
    _scatter_k_scale_kernel[(triton.cdiv(num_elements, block_size),)](
        source,
        cache,
        block_ids,
        segment_ids,
        fragment_ids,
        num_elements,
        num_heads,
        num_groups,
        *cache.stride(),
        block_ids.stride(0),
        segment_ids.stride(0),
        fragment_ids.stride(0),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_v_scale_kernel(
    scale_ptr,
    cache_ptr,
    slots_ptr,
    num_tokens,
    slot_capacity,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DIM_FRAGMENT: tl.constexpr,
    PAIRS_PER_PAGE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    DIM_GROUP_STRIDE: tl.constexpr,
    TOKEN_GROUP_STRIDE: tl.constexpr,
    DIM_INNER_STRIDE: tl.constexpr,
    PAIR_STRIDE: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
):
    lane = tl.arange(0, TOKEN_TILE)
    first_token = tl.program_id(0) * TOKEN_TILE
    token = first_token + lane
    slot = tl.load(slots_ptr + token * SLOT_STRIDE, mask=token < num_tokens, other=-1)
    previous = tl.load(
        slots_ptr + (token - 1) * SLOT_STRIDE,
        mask=(token > 0) & (token < num_tokens),
        other=-1,
    )
    # A run of consecutive slots in the same 64-token pair needs one write.
    # Look behind the tile boundary so its first lane follows the same rule.
    write = (slot >= 0) & (slot < slot_capacity) & ((previous < 0) | (slot // 64 != previous // 64))

    channel = tl.arange(0, CHANNEL_TILE)
    dim = channel % HEAD_DIM
    channel_offset = (
        (channel // HEAD_DIM).to(tl.int64) * HEAD_STRIDE
        + (dim // DIM_FRAGMENT).to(tl.int64) * DIM_GROUP_STRIDE
        + (dim % DIM_FRAGMENT).to(tl.int64) * DIM_INNER_STRIDE
    )
    valid_channel = channel < HEADS * HEAD_DIM
    scale = tl.load(scale_ptr + channel, mask=valid_channel, other=0)
    leader = tl.min(tl.where(write, lane, TOKEN_TILE), axis=0)
    while leader < TOKEN_TILE:
        leader_slot = tl.load(slots_ptr + (first_token + leader) * SLOT_STRIDE).to(tl.int64)
        scale_pair = leader_slot // 64
        page = scale_pair // PAIRS_PER_PAGE
        pair_in_page = scale_pair % PAIRS_PER_PAGE
        offset = page * PAGE_STRIDE + pair_in_page * TOKEN_GROUP_STRIDE + channel_offset
        # QFA may read the other 32-token half of a partially filled pair.
        tl.store(cache_ptr + offset, scale, mask=valid_channel)
        tl.store(cache_ptr + offset + PAIR_STRIDE, scale, mask=valid_channel)
        leader = tl.min(tl.where(write & (lane > leader), lane, TOKEN_TILE), axis=0)


def scatter_v_scales(value_scale: torch.Tensor, cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """Write the owning layer's channel scales into addressed PA_NZ token pairs."""
    num_tokens = slot_mapping.numel()
    if num_tokens == 0:
        return
    pages, heads, dim_groups, pairs_per_page, dim_fragment, _ = cache.shape
    head_dim = dim_groups * dim_fragment
    token_tile = 128 if num_tokens >= 1024 else 1
    _scatter_v_scale_kernel[(triton.cdiv(num_tokens, token_tile),)](
        value_scale.view(torch.uint8),
        cache.view(torch.uint8),
        slot_mapping,
        num_tokens,
        pages * pairs_per_page * 64,
        heads,
        head_dim,
        dim_fragment,
        pairs_per_page,
        slot_mapping.stride(0),
        *cache.stride(),
        CHANNEL_TILE=triton.next_power_of_2(heads * head_dim),
        TOKEN_TILE=token_tile,
        num_warps=4,
    )
