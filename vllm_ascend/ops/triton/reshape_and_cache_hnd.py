# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_tokens", "num_blocks", "slots"])
def _reshape_and_cache_hnd_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slots,
    num_tokens,
    num_blocks,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_TOKEN_STRIDE: tl.constexpr,
    KEY_HEAD_STRIDE: tl.constexpr,
    VALUE_TOKEN_STRIDE: tl.constexpr,
    VALUE_HEAD_STRIDE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
):
    features = tl.arange(0, HEAD_SIZE)
    for row in range(tl.program_id(0), num_tokens * NUM_HEADS, tl.num_programs(0)):
        token = row // NUM_HEADS
        head = row % NUM_HEADS
        slot = tl.load(slots + token * SLOT_STRIDE).to(tl.int64)
        if (slot >= 0) & (slot < num_blocks.to(tl.int64) * BLOCK_SIZE):
            block = slot // BLOCK_SIZE
            offset = slot % BLOCK_SIZE
            within_page = (head * BLOCK_SIZE + offset) * HEAD_SIZE + features
            k = tl.load(key + token * KEY_TOKEN_STRIDE + head * KEY_HEAD_STRIDE + features)
            v = tl.load(value + token * VALUE_TOKEN_STRIDE + head * VALUE_HEAD_STRIDE + features)
            tl.store(key_cache + block * K_PAGE_STRIDE + within_page, k)
            tl.store(value_cache + block * V_PAGE_STRIDE + within_page, v)


def reshape_and_cache_hnd(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    """Try an in-place BF16 HND cache write with device-resident slot mapping."""
    if (
        key.device.type != "npu"
        or key.ndim != 3
        or key.shape != value.shape
        or key_cache.ndim != 4
        or key_cache.shape != value_cache.shape
        or any(t.device != key.device or t.dtype != torch.bfloat16 for t in (key, value, key_cache, value_cache))
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or slots.device != key.device
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.shape != (key.shape[0],)
    ):
        return False

    num_tokens, num_heads, head_size = key.shape
    num_blocks, cache_heads, block_size, cache_head_size = key_cache.shape
    if (num_heads, head_size) != (cache_heads, cache_head_size) or head_size not in (64, 128) or not block_size:
        return False
    # MRV2 can place both planes in each physical page. Each HND page
    # is dense, but the next page starts after the other plane and padding.
    for cache in (key_cache, value_cache):
        if (
            cache.stride(-1) != 1
            or (block_size > 1 and cache.stride(2) != head_size)
            or (num_heads > 1 and cache.stride(1) != block_size * head_size)
            or (num_blocks > 1 and cache.stride(0) < num_heads * block_size * head_size)
        ):
            return False
    if not num_tokens or not num_heads:
        return True

    # Operands are already on the current stream. Scalar launch arguments are
    # shape metadata, and padding slots are tested inside the kernel.
    init_device_properties_triton()
    grid = (min(num_tokens * num_heads, get_vectorcore_num()),)
    _reshape_and_cache_hnd_kernel[grid](
        key,
        value,
        key_cache,
        value_cache,
        slots,
        num_tokens,
        num_blocks,
        num_heads,
        head_size,
        block_size,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        key_cache.stride(0),
        value_cache.stride(0),
        slots.stride(0),
    )
    return True
