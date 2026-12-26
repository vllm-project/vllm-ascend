# SPDX-License-Identifier: Apache-2.0
"""Pack A3 QLIv2 signed INT4 queries or scatter compressed keys with FP16 scales."""

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

from .c8_utils import round_c8_symmetric
from .prepare_qli_query import QLI_V2_MAX_QUERY_HEADS, qli_padded_query_heads
from .qsa_layout import INDEXER_HEAD_DIM, INDEXER_INT4_KEY_BYTES

_MAX_HEAD_BLOCK = 16


@triton.jit
def _quantize_pack_int4_rows(values, ROWS: tl.constexpr):
    """Pack [ROWS, 128] into [ROWS, 64] bytes and return one FP32 scale per row."""
    QUANT_MAX: tl.constexpr = 7.0
    SCALE_MIN: tl.constexpr = 2.0**-23
    values = values.to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
    rounded = round_c8_symmetric(values, scale[:, None])
    codes = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int32)
    # Even channels occupy the low nibble of each byte.
    low, high = tl.split(tl.reshape(codes, (ROWS, 64, 2)))
    packed = ((low & 15) | ((high & 15) << 4)).to(tl.uint8)
    return packed, scale


@triton.jit(do_not_specialize=("num_rows", "slot_stride", "capacity"))
def _pack_int4_rows(
    rows_ptr,
    slots_ptr,
    codes_ptr,
    scales_ptr,
    weights_ptr,
    num_rows,
    slot_stride,
    capacity,
    HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_WEIGHT: tl.constexpr,
    SCATTER: tl.constexpr,
):
    channels = tl.arange(0, 2 * WIDTH)
    pairs = tl.arange(0, WIDTH)
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        dest = row.to(tl.int64)
        if SCATTER:
            dest = tl.load(slots_ptr + dest * slot_stride).to(tl.int64)
        if (dest >= 0) & (dest < capacity):
            for tile in tl.static_range(PADDED_HEADS // HEAD_BLOCK):
                heads = tile * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
                src = (row.to(tl.int64) * HEADS + heads)[:, None] * (2 * WIDTH) + channels[None, :]
                active = heads < HEADS
                if HEADS == PADDED_HEADS:
                    values = tl.load(rows_ptr + src)
                else:
                    values = tl.load(rows_ptr + src, active[:, None], other=0.0)
                packed, scale = _quantize_pack_int4_rows(values, HEAD_BLOCK)
                output = dest * PADDED_HEADS + heads
                tl.store(codes_ptr + output[:, None] * WIDTH + pairs[None, :], packed)
                tl.store(scales_ptr + output, tl.where(active, scale, 1.0).to(tl.float16))
                if not SCATTER:
                    tl.store(weights_ptr + output, tl.where(active, HEAD_WEIGHT, 0.0).to(tl.float16))


def prepare_qli_int4_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize D128 queries, zeroing weights for heads added to fill the hardware tile."""
    tokens, heads, dim = query.shape
    if dim != INDEXER_HEAD_DIM or not 1 <= heads <= QLI_V2_MAX_QUERY_HEADS:
        raise ValueError("QSA INT4 requires D128 and 1..64 query heads")
    padded = qli_padded_query_heads(heads)
    codes = torch.empty((tokens, padded, INDEXER_INT4_KEY_BYTES), dtype=torch.uint8, device=query.device)
    scales = torch.empty((tokens, padded), dtype=torch.float16, device=query.device)
    weights = torch.empty_like(scales)
    if tokens:
        # Without padding, adjacent tokens form one contiguous tile of independent
        # heads. Keep the original token boundaries for partial tiles and padding.
        rows = tokens
        if heads == padded and heads < _MAX_HEAD_BLOCK and tokens * heads % _MAX_HEAD_BLOCK == 0:
            rows = tokens * heads // _MAX_HEAD_BLOCK
            heads = padded = _MAX_HEAD_BLOCK
        _pack_int4_rows[(min(rows, get_vectorcore_num()),)](
            query.contiguous(),
            None,
            codes,
            scales,
            weights,
            rows,
            0,
            rows,
            HEADS=heads,
            PADDED_HEADS=padded,
            HEAD_BLOCK=min(padded, _MAX_HEAD_BLOCK),
            WIDTH=INDEXER_INT4_KEY_BYTES,
            HEAD_WEIGHT=1.0 / math.sqrt(dim),
            SCATTER=False,
        )
    return codes, scales, weights


def store_qli_int4_keys(rows: torch.Tensor, keys: torch.Tensor, scales: torch.Tensor, slots: torch.Tensor) -> None:
    """Scatter normalized keys into dense, separate byte and FP16 planes. Skip invalid slots."""
    if rows.ndim != 3 or rows.shape[1:] != (1, INDEXER_HEAD_DIM):
        raise ValueError("QSA INT4 keys require [tokens, 1, 128]")
    if (
        keys.dtype != torch.uint8
        or scales.dtype != torch.float16
        or keys.device != scales.device
        or keys.shape[-1] != INDEXER_INT4_KEY_BYTES
        or keys.numel() != scales.numel() * INDEXER_INT4_KEY_BYTES
        or not keys.is_contiguous()
        or not scales.is_contiguous()
    ):
        raise ValueError("QSA INT4 key scatter requires contiguous UINT8 key and FP16 scale planes")
    slots = slots.reshape(-1)
    count = min(slots.numel(), rows.shape[0])
    if count:
        _pack_int4_rows[(min(count, get_vectorcore_num()),)](
            rows.contiguous(),
            slots,
            keys,
            scales,
            None,
            count,
            slots.stride(0),
            scales.numel(),
            HEADS=1,
            PADDED_HEADS=1,
            HEAD_BLOCK=1,
            WIDTH=INDEXER_INT4_KEY_BYTES,
            HEAD_WEIGHT=1.0,
            SCATTER=True,
        )
