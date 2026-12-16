# SPDX-License-Identifier: Apache-2.0
"""Device-side KV cache updates for Inkling 2 Mini."""

from vllm.triton_utils import tl, triton


@triton.jit
def _write_kv_kernel(
    keys_ptr,
    values_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    k0,
    k1,
    k2,
    v0,
    v1,
    v2,
    b0,
    b1,
    b2,
    b3,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (col < HEADS * WIDTH)
    head, channel = col // WIDTH, col % WIDTH
    k = tl.load(keys_ptr + row * k0 + head * k1 + channel * k2, valid, 0)
    v = tl.load(values_ptr + row * v0 + head * v1 + channel * v2, valid, 0)
    destination = (slot // PAGE) * b0 + (slot % PAGE) * b1 + head * b2 + channel * b3
    tl.store(key_cache_ptr + destination, k, valid)
    tl.store(value_cache_ptr + destination, v, valid)


def write_kv(keys, values, key_cache, value_cache, slots):
    """Write [token, head, width] K/V in place to matching strided cache views.

    The views have shape [page, offset, head, width] and the same strides.
    Negative slots are padded rows and leave the cache untouched.
    """
    rows, heads, width = keys.shape
    _write_kv_kernel[(rows, triton.cdiv(heads * width, 512))](
        keys,
        values,
        key_cache,
        value_cache,
        slots,
        *keys.stride(),
        *values.stride(),
        *key_cache.stride(),
        key_cache.shape[1],
        heads,
        width,
        512,
        num_warps=4,
    )
