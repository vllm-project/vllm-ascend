# SPDX-License-Identifier: Apache-2.0
"""Single-format FP4 pages; no persistent FP8 mirror.

One K/V plane stores [packed E2M1 data][BF16 group-16 scales]. The
allocator's FP8 tensor is only a byte container, not an FP8 representation.
Logical D128 needs 64 + 16 = 80 bytes per token/head. Native FP8 fallback
layers use the ordinary D128 cache and never call these helpers.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

A8C4_TOKENS_PER_PAGE = 128
A8C4_HEAD_DIM = 128
A8C4_QUANT_GROUP_SIZE = 16
A8C4_PACKED_BYTES_PER_HEAD = A8C4_HEAD_DIM // 2
A8C4_SCALES_PER_HEAD = A8C4_HEAD_DIM // A8C4_QUANT_GROUP_SIZE
A8C4_SCALE_BYTES = 2  # BF16
COMPACT_A8C4_PHYSICAL_HEAD_SIZE = A8C4_PACKED_BYTES_PER_HEAD + A8C4_SCALES_PER_HEAD * A8C4_SCALE_BYTES


def cached_compact_a8c4_cache_views(owner, caches):
    """Reuse views for a layer's allocation and invalidate them on rebinding."""
    previous = getattr(owner, "_compact_a8c4_planes", None)
    if isinstance(caches, (tuple, list)):
        planes = tuple(caches[:2])
        changed = not isinstance(previous, tuple) or any(old is not new for old, new in zip(previous, planes))
    else:
        # Slicing a stacked cache creates fresh Tensor aliases on each call;
        # compare the owning allocation itself, not those temporary aliases.
        planes = caches
        changed = previous is not caches
    if changed:
        owner._compact_a8c4_views = compact_a8c4_cache_views(caches)
        owner._compact_a8c4_planes = planes
    return owner._compact_a8c4_views


def compact_a8c4_cache_views(caches):
    k, v = caches[:2]
    if (
        k.ndim != 4
        or k.shape != v.shape
        or k.dtype != torch.float8_e4m3fn
        or v.dtype != k.dtype
        or k.shape[1] != A8C4_TOKENS_PER_PAGE
        or k.shape[-1] != COMPACT_A8C4_PHYSICAL_HEAD_SIZE
    ):
        raise ValueError("Compact A8C4 requires matching byte-container [blocks, 128, heads, 80] K/V planes")
    blocks, tokens, heads, _ = k.shape
    views = []
    for cache in (k, v):
        expected = (heads * COMPACT_A8C4_PHYSICAL_HEAD_SIZE, COMPACT_A8C4_PHYSICAL_HEAD_SIZE, 1)
        actual = cache.stride()[1:]
        if actual[0] != expected[0] or actual[2] != expected[2] or (heads > 1 and actual[1] != expected[1]):
            raise ValueError("Compact A8C4 requires contiguous token/head dimensions")
        raw = cache.view(torch.uint8)
        stride, start = raw.stride(0), raw.storage_offset()
        data_bytes = tokens * heads * A8C4_PACKED_BYTES_PER_HEAD
        if (
            stride < tokens * heads * COMPACT_A8C4_PHYSICAL_HEAD_SIZE
            or start % A8C4_SCALE_BYTES
            or stride % A8C4_SCALE_BYTES
        ):
            raise ValueError("Compact A8C4 requires disjoint blocks and BF16-aligned storage")
        data = torch.as_strided(
            raw,
            (blocks, tokens, heads, A8C4_PACKED_BYTES_PER_HEAD),
            (stride, heads * A8C4_PACKED_BYTES_PER_HEAD, A8C4_PACKED_BYTES_PER_HEAD, 1),
            start,
        )
        scale = torch.as_strided(
            raw.view(torch.bfloat16),
            (blocks, tokens, heads, A8C4_SCALES_PER_HEAD),
            (stride // A8C4_SCALE_BYTES, heads * A8C4_SCALES_PER_HEAD, A8C4_SCALES_PER_HEAD, 1),
            (start + data_bytes) // A8C4_SCALE_BYTES,
        )
        views.append((data, scale))
    return views


@triton.jit
def _fp4_codes(x):
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.where(amax > 0, amax / 6.0, 1.0).to(tl.bfloat16).to(tl.float32)
    y = tl.minimum(tl.abs(x / scale[:, None]), 6.0)
    code = (
        (y >= 0.25).to(tl.int32)
        + (y >= 0.75).to(tl.int32)
        + (y >= 1.25).to(tl.int32)
        + (y >= 1.75).to(tl.int32)
        + (y >= 2.5).to(tl.int32)
        + (y >= 3.5).to(tl.int32)
        + (y >= 5.0).to(tl.int32)
    )
    even_lower_tie = (y == 0.25) | (y == 1.25) | (y == 2.5) | (y == 5.0)
    code = code - even_lower_tie.to(tl.int32)
    code = code | ((x < 0).to(tl.int32) << 3)
    return code, scale


@triton.jit(do_not_specialize=["num_tokens"])
def _store_prefill_fp4_kernel(
    src,
    key,
    value,
    key_scale,
    value_scale,
    slots,
    num_tokens,
    KEY_BLOCK: tl.constexpr,
    VALUE_BLOCK: tl.constexpr,
    KS_BLOCK: tl.constexpr,
    VS_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # A token-at-a-time FP4 reduction stalls the normalization loop on long prefills.
    # Pair K/V programs and vectorize across independent 16-element groups.
    pid = tl.program_id(0)
    tokens = (pid // 2) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots + tokens, tokens < num_tokens, other=-1).to(tl.int64)
    offset = (tokens + (pid % 2) * num_tokens)[:, None] * 128 + tl.arange(0, 128)[None, :]
    values = tl.load(src + offset, slot[:, None] >= 0, other=0.0)
    code, scale = _fp4_codes(values.to(tl.float32).reshape(TILE * 8, 16))
    # Split the innermost pair explicitly. A reduction over the packed
    # byte dimension can broadcast the low nibble on multi-row tiles.
    low, high = tl.split(code.reshape(TILE * 64, 2))
    packed = (low | (high << 4)).to(tl.uint8)
    block = slot // 128
    row = slot % 128
    if pid % 2 == 0:
        tl.store(
            key + (block * KEY_BLOCK + row * 64)[:, None] + tl.arange(0, 64)[None, :],
            tl.reshape(packed, (TILE, 64)),
            slot[:, None] >= 0,
        )
        tl.store(
            key_scale + (block * KS_BLOCK + row * 8)[:, None] + tl.arange(0, 8)[None, :],
            tl.reshape(scale, (TILE, 8)),
            slot[:, None] >= 0,
        )
    else:
        tl.store(
            value + (block * VALUE_BLOCK + row * 64)[:, None] + tl.arange(0, 64)[None, :],
            tl.reshape(packed, (TILE, 64)),
            slot[:, None] >= 0,
        )
        tl.store(
            value_scale + (block * VS_BLOCK + row * 8)[:, None] + tl.arange(0, 8)[None, :],
            tl.reshape(scale, (TILE, 8)),
            slot[:, None] >= 0,
        )


@triton.jit
def _store_fp4_head(
    values,
    data,
    scales,
    slot,
    ROW_HEADS: tl.constexpr,
    DATA_BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    TOKENS_PER_PAGE: tl.constexpr = A8C4_TOKENS_PER_PAGE,
    PACKED_BYTES: tl.constexpr = A8C4_PACKED_BYTES_PER_HEAD,
    SCALES_PER_HEAD: tl.constexpr = A8C4_SCALES_PER_HEAD,
    GROUP_SIZE: tl.constexpr = A8C4_QUANT_GROUP_SIZE,
):
    x = values.to(tl.float32).reshape(SCALES_PER_HEAD, GROUP_SIZE)
    code, scale = _fp4_codes(x)
    pair = code.reshape(PACKED_BYTES, 2)
    packed = tl.sum(pair << (tl.arange(0, 2)[None, :] * 4), axis=1).to(tl.uint8)
    row = slot % TOKENS_PER_PAGE
    block = slot // TOKENS_PER_PAGE
    tl.store(data + block * DATA_BLOCK + row * ROW_HEADS * PACKED_BYTES + tl.arange(0, PACKED_BYTES), packed)
    tl.store(scales + block * SCALE_BLOCK + row * ROW_HEADS * SCALES_PER_HEAD + tl.arange(0, SCALES_PER_HEAD), scale)


@triton.jit
def _store_fp4(
    values,
    data,
    scales,
    slot,
    HEADS: tl.constexpr,
    DATA_BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr = A8C4_HEAD_DIM,
    PACKED_BYTES: tl.constexpr = A8C4_PACKED_BYTES_PER_HEAD,
    SCALES_PER_HEAD: tl.constexpr = A8C4_SCALES_PER_HEAD,
):
    # Quantize one head per tile. The Ascend lowering of a multi-head tile
    # broadcasts FP4 magnitudes across packed bytes; the one-head tile is exact.
    for head in tl.static_range(HEADS):
        if HEADS == 1:
            one = values
        else:
            one = tl.gather(values, tl.full((1, HEAD_DIM), head, tl.int32), axis=0)
        _store_fp4_head(
            one, data + head * PACKED_BYTES, scales + head * SCALES_PER_HEAD, slot, HEADS, DATA_BLOCK, SCALE_BLOCK
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _compact_scatter_kernel(
    k,
    v,
    kp,
    vp,
    ks,
    vs,
    slots,
    num_tokens,
    H: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    PBK: tl.constexpr,
    PBV: tl.constexpr,
    SBK: tl.constexpr,
    SBV: tl.constexpr,
    HEAD_DIM: tl.constexpr = A8C4_HEAD_DIM,
):
    program = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    h = tl.arange(0, H)
    d = tl.arange(0, HEAD_DIM)
    for token in range(program, num_tokens, programs):
        slot = tl.load(slots + token).to(tl.int64)
        if slot >= 0:
            key = tl.load(k + token * K0 + h[:, None] * K1 + d[None, :]).to(tl.float32)
            value = tl.load(v + token * V0 + h[:, None] * V1 + d[None, :]).to(tl.float32)
            _store_fp4(key, kp, ks, slot, H, PBK, SBK)
            _store_fp4(value, vp, vs, slot, H, PBV, SBV)


def compact_cache_scatter(key, value, caches, slots, *, views=None):
    if views is None:
        views = compact_a8c4_cache_views(caches)
    if (
        key.ndim != 3
        or key.shape != value.shape
        or key.dtype != torch.bfloat16
        or value.dtype != key.dtype
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or key.device != caches[0].device
        or value.device != key.device
        or slots.device != key.device
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or key.shape[1:] != (caches[0].shape[2], A8C4_HEAD_DIM)
        or slots.ndim != 1
        or slots.numel() > key.shape[0]
    ):
        raise ValueError("Compact A8C4 scatter requires BF16 [tokens, heads, 128] K/V and active-token slots")
    (kp, ks), (vp, vs) = views
    num_tokens = slots.numel()
    if num_tokens:
        init_device_properties_triton()
        num_programs = min(num_tokens, get_vectorcore_num())
        _compact_scatter_kernel[(num_programs,)](
            key,
            value,
            kp,
            vp,
            ks,
            vs,
            slots,
            num_tokens,
            key.shape[1],
            *key.stride()[:2],
            *value.stride()[:2],
            kp.stride(0),
            vp.stride(0),
            ks.stride(0),
            vs.stride(0),
            enable_fp_fusion=False,
        )
