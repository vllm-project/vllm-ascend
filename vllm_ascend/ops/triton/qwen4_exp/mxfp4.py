# SPDX-License-Identifier: Apache-2.0
"""ModelSlim FA3 MXFP4 quantization for Qwen QSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

from .qsa_layout import (
    GBSA_PAGE_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
    MXFP4_VALUES_PER_BYTE,
)

# Each indexer head contains whole MX groups, so a token can share one packing tile.
_INDEXER_FUSED_HEADS = 4
_KV_HEAD_DIMS = (192, 256)

# Keep the kernel offsets in sync with the host-side cache layout.
_CHANNELS_PER_SCALE = tl.constexpr(MX_GROUP_SIZE)
_VALUES_PER_BYTE = tl.constexpr(MXFP4_VALUES_PER_BYTE)
_E2M1_BITS = tl.constexpr(4)


def _mxfp4_grid(rows: int) -> tuple[int]:
    # Keep the grid bounded even on backends without automatic grid mapping.
    # Standalone quantization can run before the worker initializes the device.
    init_device_properties_triton()
    return (min(rows, get_vectorcore_num()),)


@triton.jit
def _e2m1_round_away(x):
    # The E2M1 code is the number of midpoints reached. Ties round away from zero.
    ROUND_TO_HALF: tl.constexpr = 0.25
    ROUND_TO_ONE: tl.constexpr = 0.75
    ROUND_TO_ONE_AND_HALF: tl.constexpr = 1.25
    ROUND_TO_TWO: tl.constexpr = 1.75
    ROUND_TO_THREE: tl.constexpr = 2.5
    ROUND_TO_FOUR: tl.constexpr = 3.5
    ROUND_TO_SIX: tl.constexpr = 5.0
    a = tl.abs(x)
    code = (a >= ROUND_TO_HALF).to(tl.uint8) + (a >= ROUND_TO_ONE).to(tl.uint8)
    code += (a >= ROUND_TO_ONE_AND_HALF).to(tl.uint8) + (a >= ROUND_TO_TWO).to(tl.uint8)
    code += (a >= ROUND_TO_THREE).to(tl.uint8) + (a >= ROUND_TO_FOUR).to(tl.uint8) + (a >= ROUND_TO_SIX).to(tl.uint8)
    # Move the FP32 sign into the high bit of the E2M1 nibble, preserving negative zero.
    FP32_BITS: tl.constexpr = 32
    SIGN_SHIFT: tl.constexpr = FP32_BITS - _E2M1_BITS
    SIGN_MASK: tl.constexpr = 1 << (_E2M1_BITS - 1)
    sign = ((x.to(tl.uint32, bitcast=True) >> SIGN_SHIFT) & SIGN_MASK).to(tl.uint8)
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
):
    PADDED_GROUPS: tl.constexpr = triton.next_power_of_2(GROUP_COUNT)
    group = tl.arange(0, PADDED_GROUPS)
    BYTES_PER_SCALE: tl.constexpr = _CHANNELS_PER_SCALE // _VALUES_PER_BYTE
    even = group[:, None] * _CHANNELS_PER_SCALE + tl.arange(0, BYTES_PER_SCALE)[None, :] * _VALUES_PER_BYTE
    active = group < GROUP_COUNT
    x_even = tl.load(input_ptr + even * input_stride, active[:, None], other=0).to(tl.float32)
    x_odd = tl.load(input_ptr + (even + 1) * input_stride, active[:, None], other=0).to(tl.float32)
    block_max = tl.max(tl.maximum(tl.abs(x_even), tl.abs(x_odd)), axis=1)

    # FA3 uses floor(log2(amax * 8/7 + eps)) - 2. Its tensor operations
    # round the division, addition, and log2 to the activation dtype.
    FA3_CLIP: tl.constexpr = 0.875  # 7 / 8
    FA3_EPS: tl.constexpr = 9.6e-7
    FA3_EXP_SHIFT: tl.constexpr = 2.0
    # Bound the adjusted log2 by the largest finite FP32 binade before the FA3 shift.
    # BF16 rounding of log2 near its upper limit can otherwise produce 128.
    FP32_MAX_EXPONENT: tl.constexpr = 127.0
    source_dtype: tl.constexpr = input_ptr.dtype.element_ty
    adjusted = tl.div_rn(block_max, FA3_CLIP).to(source_dtype).to(tl.float32)
    adjusted = (adjusted + FA3_EPS).to(source_dtype).to(tl.float32)
    if source_dtype == tl.float16:
        # For finite FP16 amax, every overflowing amax / FA3_CLIP lies in [2**16, 2**17).
        # Substitute the lower bound in FP32 so floor(log2) still returns 16.
        FP16_OVERFLOW_LOG2_INPUT: tl.constexpr = 2.0**16
        adjusted = tl.minimum(adjusted, FP16_OVERFLOW_LOG2_INPUT)
    log_max = tl.log2(adjusted).to(source_dtype).to(tl.float32)
    exponent = (tl.minimum(tl.floor(log_max), FP32_MAX_EXPONENT) - FA3_EXP_SHIFT).to(tl.int32)
    # Construct the exact power of two. A rounded exp2 result can move an
    # E2M1 midpoint below its threshold on device.
    # FP32 and E8M0 use the same exponent bias.
    EXPONENT_BIAS: tl.constexpr = 127
    FP32_MANTISSA_BITS: tl.constexpr = 23
    inverse_scale = ((EXPONENT_BIAS - exponent) << FP32_MANTISSA_BITS).to(tl.float32, bitcast=True)
    low = _e2m1_round_away(x_even * inverse_scale[:, None])
    high = _e2m1_round_away(x_odd * inverse_scale[:, None])
    tl.store(packed_ptr + (even // _VALUES_PER_BYTE) * packed_stride, low | (high << _E2M1_BITS), active[:, None])
    tl.store(scales_ptr + group * scale_stride, (exponent + EXPONENT_BIAS).to(tl.uint8), active)


@triton.jit(do_not_specialize=("num_rows",))
def _pack_dynamic_qk(input_ptr, packed_ptr, scales_ptr, num_rows, DIM: tl.constexpr):
    GROUP_COUNT: tl.constexpr = DIM // _CHANNELS_PER_SCALE
    for idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = tl.cast(idx, tl.int64)
        _pack_qk_row(
            input_ptr + row * DIM,
            packed_ptr + row * (DIM // _VALUES_PER_BYTE),
            scales_ptr + row * GROUP_COUNT,
            1,
            1,
            1,
            GROUP_COUNT,
        )


def quantize_qsa_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Q/K rows as E2M1 bytes with two E8M0 scales per 64 elements."""
    dim = x.shape[-1]
    if dim not in (INDEXER_HEAD_DIM, *_KV_HEAD_DIMS):
        raise ValueError("QSA MXFP4 Q/K requires head dimension 128, 192, or 256")
    packed = torch.empty((*x.shape[:-1], dim // MXFP4_VALUES_PER_BYTE), dtype=torch.uint8, device=x.device)
    scale_packs = dim // MX_GROUP_SIZE // MX_SCALE_PACK_SIZE
    scales = torch.empty((*x.shape[:-1], scale_packs, MX_SCALE_PACK_SIZE), dtype=torch.uint8, device=x.device)
    rows = x.numel() // dim
    if rows:
        if x.shape[1:] == (_INDEXER_FUSED_HEADS, INDEXER_HEAD_DIM):
            rows, dim = x.shape[0], x.shape[1] * dim
        _pack_dynamic_qk[_mxfp4_grid(rows)](x.contiguous(), packed, scales, rows, dim)
    return packed, scales.view(torch.float8_e8m0fnu)


@triton.jit(do_not_specialize=("num_rows",))
def _store_indexer_keys(
    rows,
    keys,
    scales,
    slots,
    num_rows,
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
    SCALE_COUNT: tl.constexpr,
):
    for idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = tl.cast(idx, tl.int64)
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
                SCALE_COUNT,
            )


def store_mxfp4_indexer_keys(rows: torch.Tensor, keys: torch.Tensor, scales: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize compressed D128 keys into the writer's original page layout."""
    pages, page_size = keys.shape[:2]
    if (
        rows.shape[1:] not in ((INDEXER_HEAD_DIM,), (1, INDEXER_HEAD_DIM))
        or keys.shape[2:] != (1, INDEXER_MXFP4_KEY_BYTES)
        or keys.dtype != torch.uint8
        or scales.shape != (pages, page_size, 1, INDEXER_MXFP4_SCALE_BYTES // MX_SCALE_PACK_SIZE, MX_SCALE_PACK_SIZE)
        or scales.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("QSA MXFP4 indexer requires one D128 head and four E8M0 scales per row")
    slots = slots.reshape(-1)
    count = slots.numel()
    if rows.shape[0] != count:
        raise ValueError("QSA MXFP4 indexer requires one slot per compressed key row")
    if count and pages and page_size:
        keys = keys.squeeze(2)
        scales = scales.view(torch.uint8).view(pages, page_size, INDEXER_MXFP4_SCALE_BYTES)
        _store_indexer_keys[_mxfp4_grid(count)](
            rows,
            keys,
            scales,
            slots,
            count,
            pages * page_size,
            slots.stride(0),
            rows.stride(0),
            rows.stride(-1),
            *keys.stride(),
            *scales.stride(),
            PAGE=page_size,
            SCALE_COUNT=INDEXER_MXFP4_SCALE_BYTES,
        )


@triton.jit
def _pack_value_row(channels, inv, packed_ptr, channel_stride, packed_stride, DIM: tl.constexpr, PAIRS: tl.constexpr):
    pair = tl.arange(0, PAIRS)
    even = pair * _VALUES_PER_BYTE
    valid = even < DIM
    x_even = tl.load(channels + even * channel_stride, valid, other=0).to(tl.float32)
    x_odd = tl.load(channels + (even + 1) * channel_stride, valid, other=0).to(tl.float32)
    lo = _e2m1_round_away(x_even * tl.load(inv + even, valid, other=1).to(tl.float32))
    hi = _e2m1_round_away(x_odd * tl.load(inv + even + 1, valid, other=1).to(tl.float32))
    tl.store(packed_ptr + pair * packed_stride, lo | (hi << _E2M1_BITS), valid)


@triton.jit(do_not_specialize=("num_rows",))
def _store_mxfp4_kv_kernel(
    key,
    value,
    inverse_scale,
    k_cache,
    v_cache,
    scales,
    slots,
    channel_scale,
    v_scales,
    num_rows,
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
    V_SCALE_PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
):
    PAIRS: tl.constexpr = triton.next_power_of_2(DIM // _VALUES_PER_BYTE)
    for idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = tl.cast(idx, tl.int64)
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
                DIM // _CHANNELS_PER_SCALE,
            )
            _pack_value_row(
                value + token * value_token + head * value_head,
                inverse_scale + head * DIM,
                v_cache + page * v_page + offset * v_row + head * v_head,
                value_channel,
                v_byte,
                DIM,
                PAIRS,
            )
            if V_SCALE_PAGE:
                # Pool blocks can be recycled across layer types. A run of
                # consecutive writes to a page initializes its V scales once.
                previous = tl.load(slots + tl.maximum(token - 1, 0) * slot_stride).to(tl.int64)
                if (token == 0) | (previous < 0) | (previous // PAGE != page):
                    channels = tl.load(channel_scale + tl.arange(0, DIM))
                    pairs = tl.join(channels, channels).reshape(DIM * 2)
                    dst = v_scales + page * V_SCALE_PAGE + tl.arange(0, DIM * 2)
                    tl.store(dst, pairs)
                    tl.store(dst + DIM * 2, pairs)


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
    v_scale: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> None:
    """Quantize each live C4 row directly into its paged K, V and K-scale destinations."""
    tokens, heads, dim = key.shape
    if dim not in _KV_HEAD_DIMS or value.shape != key.shape or inverse_scale.numel() != heads * dim:
        raise ValueError("QSA MXFP4 requires matching D192/D256 K/V and one V scale per local KV channel")
    caches = (key_cache, value_cache, scale_cache)
    # Use logical NHD strides for both layouts. Interleaved slabs can have different page pitches.
    if is_hnd:
        caches = tuple(cache.transpose(1, 2) for cache in caches)
    pages = key_cache.shape[0]
    packed_width = dim // MXFP4_VALUES_PER_BYTE
    for cache, width in zip(caches, (packed_width, packed_width, dim // MX_GROUP_SIZE)):
        if cache.shape != (pages, GBSA_PAGE_SIZE, heads, width) or cache.dtype != torch.uint8:
            raise ValueError("QSA MXFP4 requires packed byte pages with matching K/V and K-scale shapes")
    slots = slots.reshape(-1)
    # The builder trims slots to the live batch. Projections may retain graph padding.
    if tokens < slots.numel():
        raise ValueError("QSA MXFP4 requires a K/V row for every slot")
    scale_page = 0
    if v_scale is not None or v_scale_cache is not None:
        if (
            is_hnd
            or heads != 1
            or dim != 256
            or v_scale is None
            or v_scale_cache is None
            or v_scale.numel() != dim
            or v_scale.element_size() != 1
            or not v_scale.is_contiguous()
            or v_scale_cache.shape != (pages, 2, 1, dim, 2)
            or v_scale_cache.element_size() != 1
            or not v_scale_cache[:1].is_contiguous()
            or v_scale_cache.stride(0) < 4 * dim
            or v_scale.device != key.device
            or v_scale_cache.device != key.device
        ):
            raise ValueError("HiSparse MXFP4 V scales require single-head native D256 pages")
        scale_page = v_scale_cache.stride(0)
    rows = slots.numel() * heads
    if rows and pages:
        _store_mxfp4_kv_kernel[_mxfp4_grid(rows)](
            key,
            value,
            inverse_scale.contiguous(),
            *caches,
            slots,
            v_scale.view(torch.uint8) if v_scale is not None else scale_cache,
            v_scale_cache.view(torch.uint8) if v_scale_cache is not None else scale_cache,
            rows,
            pages * GBSA_PAGE_SIZE,
            slots.stride(0),
            *key.stride(),
            *value.stride(),
            *caches[0].stride(),
            *caches[1].stride(),
            *caches[2].stride(),
            V_SCALE_PAGE=scale_page,
            HEADS=heads,
            DIM=dim,
            PAGE=GBSA_PAGE_SIZE,
        )
