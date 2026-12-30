# SPDX-License-Identifier: Apache-2.0
"""Read and write only requested hidden-state rows, including padded KV pages."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _cache_rows(
    cache,
    rows,
    slots,
    count,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
    layers: tl.constexpr,
    block: tl.constexpr,
    width: tl.constexpr,
    tile: tl.constexpr,
    write: tl.constexpr,
):
    col = tl.arange(0, tile)
    for i in range(tl.program_id(0), count, tl.num_programs(0)):
        row = i.to(tl.int64)
        slot = tl.load(slots + row // layers).to(tl.int64)
        dst = (slot // block) * s0 + (row % layers) * s1 + (slot % block) * s2
        valid = (col < width) & (slot >= 0)
        if write:
            value = tl.load(rows + row * width + col, mask=valid, other=0)
            tl.store(cache + dst + col, value, mask=valid)
        else:
            value = tl.load(cache + dst + col, mask=valid, other=0)
            tl.store(rows + row * width + col, value, mask=col < width)


def transfer_rows(cache, slots, values=None):
    _, layers, block, width = cache.shape
    n = slots.numel()
    assert cache.stride(3) == 1 and slots.is_contiguous()
    if values is None:
        rows = torch.empty((n, layers, width), device=cache.device, dtype=cache.dtype)
    else:
        assert values.shape == (n, layers, width) and values.dtype == cache.dtype
        rows = values.contiguous()
    if n:
        _cache_rows[(min(96, n * layers),)](
            cache,
            rows,
            slots,
            n * layers,
            *cache.stride()[:3],
            layers,
            block,
            width,
            triton.next_power_of_2(width),
            values is not None,
        )
    return rows
