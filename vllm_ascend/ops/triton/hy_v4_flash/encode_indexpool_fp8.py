# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash encode indexpool fp8."""

import torch
from vllm.models.hy_v4_flash.amd.indexpool_ops import fwht_quantize
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import _MIN_AMAX, FP8_MAX, INDEX_DIM

_E4M3_MIN_NORMAL = tl.constexpr(2.0**-6)

_E4M3_FRACTION_BITS = tl.constexpr(3)

_FP32_FRACTION_BITS = tl.constexpr(23)

_FP32_EXPONENT_BIAS = tl.constexpr(127)


def indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Hadamard transform and E4M3 row rounding."""
    if not vectors.numel():
        return vectors.float()
    quantized, scale = fwht_quantize(vectors.reshape(-1, INDEX_DIM))
    return (quantized.float() * scale[:, None]).reshape_as(vectors)


encode_prefill_pool_fp8 = indexpool_fp8


def indexpool_fp8_in_fp32(vectors: torch.Tensor) -> torch.Tensor:
    """Compute the dequantized E4M3 IndexPool rows without a float8 cast."""
    if not vectors.numel():
        return vectors.float()
    values = vectors.reshape(-1, INDEX_DIM).float()
    for level in range(INDEX_DIM.bit_length() - 1):
        left, right = values.reshape(-1, 2, 1 << level).unbind(1)
        values = torch.stack((left + right, left - right), dim=1).reshape(-1, INDEX_DIM)
    values = values * INDEX_DIM**-0.5
    scale = torch.exp2(torch.ceil(torch.log2(values.abs().amax(-1, keepdim=True).clamp_min(_MIN_AMAX) / FP8_MAX)))
    normalized = (values / scale).clamp(-FP8_MAX, FP8_MAX)
    exponent = torch.floor(torch.log2(normalized.abs().clamp_min(2**-6)))
    step = torch.exp2(exponent - 3)
    return (torch.round(normalized / step) * step * scale).reshape_as(vectors)


@triton.jit
def _indexpool_hadamard(
    vectors,
    transformed,
    maxima,
    WIDTH: tl.constexpr,
    LEVELS: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    offset = row * WIDTH + lane
    values = tl.load(vectors + offset).to(tl.float32)
    for level in tl.static_range(LEVELS):
        stride = 1 << level
        partner = tl.gather(values, lane ^ stride, 0)
        values = tl.where((lane & stride) == 0, values + partner, partner - values)
    values = values * NORMALIZE

    magnitude = tl.abs(values)
    nonfinite = tl.max(tl.where(magnitude < float("inf"), 0, 1), 0) != 0
    amax = tl.where(nonfinite, float("nan"), tl.max(magnitude, 0))
    tl.store(transformed + offset, values)
    tl.store(maxima + row, amax)


@triton.jit
def _indexpool_round_e4m3(
    transformed,
    normalized,
    scales,
    WIDTH: tl.constexpr,
    QUANT_MAX: tl.constexpr,
):
    row = tl.program_id(0)
    offset = row * WIDTH + tl.arange(0, WIDTH)
    values = tl.load(transformed + offset)
    scale = tl.load(scales + row)
    magnitude = tl.minimum(tl.abs(tl.load(normalized + offset)), QUANT_MAX)
    # The FP32 exponent gives the normal E4M3 spacing. Clamping at the
    # smallest normal magnitude also gives the fixed subnormal spacing.
    magnitude_bits = tl.maximum(magnitude, _E4M3_MIN_NORMAL).to(tl.int32, bitcast=True)
    exponent = (magnitude_bits >> _FP32_FRACTION_BITS) - _FP32_EXPONENT_BIAS - _E4M3_FRACTION_BITS
    unit = ((exponent + _FP32_EXPONENT_BIAS) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    inverse_unit = ((_FP32_EXPONENT_BIAS - exponent) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(magnitude * inverse_unit)
    sign = tl.where(values > 0, 1.0, tl.where(values < 0, -1.0, 0.0))
    result = tl.where(scale == scale, rounded * unit * sign * scale, float("nan"))
    tl.store(normalized + offset, result)


def encode_indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Return the FP32, E4M3-rounded IndexPool rows used by the scorer."""
    rows = vectors.numel() // INDEX_DIM
    transformed = torch.empty_like(vectors, dtype=torch.float32)
    maxima = vectors.new_empty((*vectors.shape[:-1], 1), dtype=torch.float32)
    _indexpool_hadamard[(rows,)](
        vectors,
        transformed,
        maxima,
        INDEX_DIM,
        INDEX_DIM.bit_length() - 1,
        INDEX_DIM**-0.5,
        num_warps=1,
        enable_fp_fusion=False,
    )
    # Keep CANN's scale and division rounding at exponent and E4M3 bin boundaries.
    scale = torch.exp2(torch.ceil(torch.log2(maxima.clamp_min(_MIN_AMAX) / FP8_MAX)))
    normalized = transformed / scale
    _indexpool_round_e4m3[(rows,)](
        transformed, normalized, scale, INDEX_DIM, FP8_MAX, num_warps=1, enable_fp_fusion=False
    )
    return normalized


@triton.jit
def _indexpool_encode_fused(
    vectors, output, width: tl.constexpr, levels: tl.constexpr, quant_max: tl.constexpr, min_amax: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, width)
    value = tl.load(vectors + row * width + lane).to(tl.float32)
    for level in tl.static_range(levels):
        stride = 1 << level
        partner = tl.gather(value, lane ^ stride, 0)
        value = tl.where((lane & stride) == 0, value + partner, partner - value)
    value = value * (width**-0.5)
    maximum = tl.maximum(tl.max(tl.abs(value), 0), min_amax)
    scale = tl.exp2(tl.ceil(tl.log2(maximum / quant_max)))
    magnitude = tl.minimum(tl.abs(value / scale), quant_max)
    bits = tl.maximum(magnitude, _E4M3_MIN_NORMAL).to(tl.int32, bitcast=True)
    exponent = (bits >> _FP32_FRACTION_BITS) - _FP32_EXPONENT_BIAS - _E4M3_FRACTION_BITS
    unit = ((exponent + _FP32_EXPONENT_BIAS) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    inverse_unit = ((_FP32_EXPONENT_BIAS - exponent) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(magnitude * inverse_unit)
    sign = tl.where(value > 0, 1.0, tl.where(value < 0, -1.0, 0.0))
    tl.store(output + row * width + lane, rounded * unit * sign * scale)


def encode_indexpool_fp8_fused(vectors):
    output = torch.empty_like(vectors, dtype=torch.float32)
    _indexpool_encode_fused[(vectors.numel() // INDEX_DIM,)](
        vectors.contiguous(),
        output,
        INDEX_DIM,
        INDEX_DIM.bit_length() - 1,
        FP8_MAX,
        _MIN_AMAX,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows"])
def _round_prefill_fp8_rows(
    transformed,
    output,
    rows,
    TILE_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    NORMALIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_AMAX: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    lane = tl.arange(0, WIDTH)
    offset = row[:, None] * WIDTH + lane[None, :]
    data = tl.load(transformed + offset, row[:, None] < rows, other=0) * NORMALIZE
    magnitude = tl.abs(data)
    valid = tl.sum((~(magnitude < float("inf"))).to(tl.int32), axis=1) == 0
    amax = tl.maximum(tl.max(magnitude, axis=1), MIN_AMAX)
    exponent = tl.ceil(tl.log2(tl.div_rn(amax, FP8_MAX))).to(tl.int32)
    scale = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
    inverse_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)

    scaled = tl.minimum(magnitude * inverse_scale[:, None], FP8_MAX)
    # E4M3 uses three fraction bits and a fixed step below the smallest normal.
    normal = tl.maximum(scaled, 2.0**-6).to(tl.int32, bitcast=True)
    unit_exponent = (normal >> 23) - 127 - 3
    unit = ((unit_exponent + 127) << 23).to(tl.float32, bitcast=True)
    inverse_unit = ((127 - unit_exponent) << 23).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(scaled * inverse_unit)
    restored = rounded * unit * scale[:, None]
    sign = data.to(tl.int32, bitcast=True) & -2147483648
    signed = (restored.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    result = tl.where(valid[:, None], signed, float("nan"))
    tl.store(output + offset, result, row[:, None] < rows)


def round_prefill_fp8_rows(transformed: torch.Tensor, *, output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Round the FP32 Hadamard output to the IndexPool E4M3 grid."""
    rows = transformed.shape[0]
    result = torch.empty_like(transformed, dtype=output_dtype)
    tile_rows = 32
    _round_prefill_fp8_rows[(triton.cdiv(rows, tile_rows),)](
        transformed,
        result,
        rows,
        tile_rows,
        INDEX_DIM,
        INDEX_DIM**-0.5,
        FP8_MAX,
        _MIN_AMAX,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return result


_C8_MIN_AMAX = tl.constexpr(_MIN_AMAX)


_C8_FP8_MAX = tl.constexpr(FP8_MAX)


@triton.jit
def _store_c8_rows(values, data, scales, rows, lanes, live, width: tl.constexpr):
    # Match the BF16 scorer's inputs and the Prefill LIC8 scale convention.
    values = values.to(tl.bfloat16).to(tl.float32)
    largest = tl.maximum(tl.max(tl.abs(values), 1), _C8_MIN_AMAX)
    scale = tl.exp2(tl.ceil(tl.log2(largest / _C8_FP8_MAX)))
    encoded = tl.clamp(values / scale[:, None], -_C8_FP8_MAX, _C8_FP8_MAX).to(tl.float8e4nv)
    tl.store(data + rows[:, None] * width + lanes[None, :], encoded, live[:, None])
    tl.store(scales + rows, scale, live)


@triton.jit(do_not_specialize=["num_rows"])
def _pack_c8_queries(query, output, scales, num_rows, WIDTH: tl.constexpr, TILE: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lanes = tl.arange(0, WIDTH)
    live = rows < num_rows
    values = tl.load(query + rows[:, None] * WIDTH + lanes[None, :], live[:, None], 0)
    _store_c8_rows(values, output, scales, rows, lanes, live, WIDTH)


def pack_c8_queries(query):
    """Pack one Decode tile's already-rounded IndexPool query vectors."""
    width = query.shape[-1]
    rows = query.numel() // width
    output = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    scales = torch.empty(query.shape[:-1], dtype=torch.float32, device=query.device)
    tile = 8
    _pack_c8_queries[(triton.cdiv(rows, tile),)](query, output, scales, rows, width, tile, num_warps=1)
    return output, scales
