# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndexPool encoding, paged scoring and candidate expansion on Ascend."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950

INDEX_DIM = 128
FP8_MAX = 448.0
RATIO = 4
BUDGET = 511


_GROUPS_PER_PROGRAM = 16


@triton.jit
def pool_key_addresses(
    block_table,
    group,
    lane,
    live,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
):
    token = group * RATIO
    block = tl.load(block_table + token // BLOCK_SIZE, mask=live, other=0).to(tl.int64)
    slot = block * BLOCK_SIZE + token % BLOCK_SIZE
    # Spread each key across the spare lanes of its group's token rows.
    return (
        (slot[:, None] + lane[None, :] // LANES_PER_ROW) * ROW_WIDTH
        + ROW_WIDTH
        - LANES_PER_ROW
        + lane[None, :] % LANES_PER_ROW
    )


@triton.jit(do_not_specialize=["first_group", "num_groups"])
def _copy_pool_keys(
    cache,
    block_table,
    keys,
    pages,
    scales,
    first_group,
    num_groups,
    end_group,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    WRITE: tl.constexpr,
    DEVICE_START: tl.constexpr,
    DEVICE_END: tl.constexpr,
    WRITE_C8: tl.constexpr,
):
    row = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    lane = tl.arange(0, WIDTH)
    start = tl.load(first_group) if DEVICE_START else first_group
    group = row + start
    live = row < num_groups
    if DEVICE_END:
        live = live & (group < tl.load(end_group))
    address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, BLOCK_SIZE, RATIO, LANES_PER_ROW)
    key_address = row[:, None] * WIDTH + lane[None, :]
    mask = live[:, None]
    if WRITE:
        values = tl.load(keys + key_address, mask=mask, other=0)
        tl.store(cache + address, values, mask=mask)
        if WRITE_C8:
            page_groups = BLOCK_SIZE // RATIO
            block = tl.load(block_table + group // page_groups, live, 0).to(tl.int64)
            target = block * page_groups + group % page_groups
            _store_c8_rows(values, pages, scales, target, lane, live, WIDTH)
    else:
        values = tl.load(cache + address, mask=mask, other=0).to(tl.float32)
        tl.store(keys + key_address, values, mask=row[:, None] < num_groups)


def copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None, c8_pages=None):
    # The rounded E4M3 values have power-of-two row scales and fit exactly in BF16.
    cache = cache.view(torch.bfloat16)
    pages, scales = c8_pages if c8_pages is not None else (None, None)
    _copy_pool_keys[(triton.cdiv(keys.shape[0], _GROUPS_PER_PROGRAM),)](
        cache,
        block_table,
        keys,
        pages,
        scales,
        first_group,
        keys.shape[0],
        end_group,
        cache.shape[-1],
        block_size,
        ratio,
        INDEX_DIM // ratio,
        INDEX_DIM,
        _GROUPS_PER_PROGRAM,
        write,
        isinstance(first_group, torch.Tensor),
        end_group is not None,
        c8_pages is not None,
        num_warps=1,
    )


WIDTH = 128
COPY_GROUPS = 16
_MIN_AMAX = 1e-4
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


@triton.jit(do_not_specialize=["end_group"])
def _refresh_pages(
    cache,
    pages,
    scales,
    table,
    end_group,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    QUANTIZED: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    group = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    lane = tl.arange(0, WIDTH)
    live = group < end_group
    address = pool_key_addresses(table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    row = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    key = tl.load(cache + address, live[:, None], 0)
    if QUANTIZED:
        _store_c8_rows(key, pages, scales, row, lane, live, WIDTH)
    else:
        tl.store(pages + row[:, None] * WIDTH + lane[None, :], key, live[:, None])


@triton.jit(do_not_specialize=["count"])
def _write_pages(
    keys,
    pages,
    table,
    first,
    end,
    count,
    PAGE_SIZE: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    row = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    group = tl.load(first) + row
    live = (row < count) & (group < tl.load(end))
    lane = tl.arange(0, WIDTH)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    target = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    value = tl.load(keys + row[:, None] * WIDTH + lane[None, :], live[:, None], 0)
    tl.store(pages + target[:, None] * WIDTH + lane[None, :], value, live[:, None])


def supports_c8_page_layout(block_size, ratio):
    groups_per_page, remainder = divmod(block_size, ratio)
    # CANN paged QLI requires 16-aligned key pages measured in compressed groups.
    return remainder == 0 and 16 <= groups_per_page <= 1024 and groups_per_page % 16 == 0


def refresh_pages(cache, pages, table, block_size, sequence_length, *, scales=None, ratio=RATIO):
    """Seed local scoring pages from the authoritative, transferable IndexPool."""
    groups = sequence_length // ratio
    if groups:
        cache = cache.view(torch.bfloat16)
        _refresh_pages[(triton.cdiv(groups, COPY_GROUPS),)](
            cache,
            pages,
            scales,
            table,
            groups,
            cache.shape[-1],
            block_size,
            scales is not None,
            WIDTH=pages.shape[-1],
            RATIO=ratio,
            num_warps=1,
        )


def write_pages(keys, pages, table, first, end, block_size):
    count = keys.shape[0]
    if count:
        _write_pages[(triton.cdiv(count, COPY_GROUPS),)](keys, pages, table, first, end, count, block_size, num_warps=1)


_E4M3_MIN_NORMAL = tl.constexpr(2.0**-6)
_E4M3_FRACTION_BITS = tl.constexpr(3)
_FP32_FRACTION_BITS = tl.constexpr(23)
_FP32_EXPONENT_BIAS = tl.constexpr(127)


def _normalized_hadamard(vectors: torch.Tensor) -> torch.Tensor:
    x = vectors.float()
    width = x.shape[-1]
    stride = 1
    while stride < width:
        left, right = x.reshape(-1, 2, stride).unbind(1)
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    return x * width**-0.5


def indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Hadamard transform and E4M3 row rounding."""
    x = _normalized_hadamard(vectors)
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-4) / FP8_MAX)))
    magnitude = (x / scale).abs().clamp_max(FP8_MAX)
    # E4M3FN has three mantissa bits and subnormals spaced at 2**-9.
    unit = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
    return (magnitude / unit).round() * unit * x.sign() * scale


def encode_prefill_pool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Return FP32 Hadamard rows rounded to the original E4M3 bins."""
    fp32_fraction_bits = 23
    fp32_exponent_bias = 127
    e4m3_fraction_bits = 3
    if not vectors.numel():
        return vectors.float()
    values = _normalized_hadamard(vectors)
    magnitude = values.abs()
    maxima = magnitude.amax(dim=-1, keepdim=True)
    maxima = maxima.masked_fill(~(magnitude < torch.inf).all(dim=-1, keepdim=True), torch.nan)
    scale = torch.exp2(torch.ceil(torch.log2(maxima.clamp_min(_MIN_AMAX) / FP8_MAX)))
    magnitude = (values / scale).abs().clamp_max(FP8_MAX)
    bits = magnitude.clamp_min(2.0**-6).contiguous().view(torch.int32)
    exponent = (bits >> fp32_fraction_bits) - fp32_exponent_bias - e4m3_fraction_bits
    unit = ((exponent + fp32_exponent_bias) << fp32_fraction_bits).view(torch.float32)
    inverse_unit = ((fp32_exponent_bias - exponent) << fp32_fraction_bits).view(torch.float32)
    sign = (values > 0).float() - (values < 0).float()
    result = (magnitude * inverse_unit).round() * unit * sign * scale
    return result.masked_fill(scale.isnan(), torch.nan)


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


def pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps):
    values = F.linear(raw.float(), value_weight)
    gates = F.linear(raw.float(), gate_weight)
    pooled = (values * (gates + ape).softmax(dim=1)).sum(dim=1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight, eps).to(raw.dtype)


@triton.jit
def _pool_norm_kernel(projected, ape, gamma, output, ratio: tl.constexpr, width: tl.constexpr, epsilon: tl.constexpr):
    group = tl.program_id(0)
    token = tl.arange(0, ratio)
    col = tl.arange(0, width)
    offset = (group * ratio + token[:, None]) * (2 * width) + col[None, :]
    value = tl.load(projected + offset)
    gate = tl.load(projected + offset + width) + tl.load(ape + token[:, None] * width + col[None, :])
    probability = tl.exp(gate - tl.max(gate, 0)[None, :])
    probability = probability / tl.sum(probability, 0)[None, :]
    pooled = tl.sum(value * probability, 0)
    inverse = tl.rsqrt(tl.sum(pooled * pooled, 0) / width + epsilon)
    gain = tl.load(gamma + col)
    tl.store(output + group * width + col, (pooled * inverse) * gain)


def pool_norm(raw, projection, ape, gamma, epsilon):
    groups, ratio, width = raw.shape
    projected = torch.nn.functional.linear(raw.flatten(0, 1).float(), projection)
    output = torch.empty((groups, width), device=raw.device, dtype=raw.dtype)
    _pool_norm_kernel[(groups,)](
        projected,
        ape,
        gamma,
        output,
        ratio,
        width,
        epsilon,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_mean_square(keys, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    valid = row < rows
    key = tl.load(keys + row[:, None] * 128 + channel[None, :], valid[:, None], other=0).to(tl.float32)
    mean = tl.sum(key * key, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)


def token_key_norm_inverse(keys, epsilon):
    rows = keys.shape[0]
    stats = torch.empty(rows, dtype=torch.float32, device=keys.device)
    tile = 16
    _index_pool_mean_square[(triton.cdiv(rows, tile),)](keys, stats, rows, epsilon, tile, enable_fp_fusion=False)
    return stats.rsqrt()


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_weighted_stats(values, probabilities, output, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    source = row[:, None] * 512 + channel[None, :]
    valid = row < rows
    live = valid[:, None]
    p0 = tl.load(values + source, live, other=0) * tl.load(probabilities + source, live, other=0)
    p1 = tl.load(values + source + 128, live, other=0) * tl.load(probabilities + source + 128, live, other=0)
    p2 = tl.load(values + source + 256, live, other=0) * tl.load(probabilities + source + 256, live, other=0)
    p3 = tl.load(values + source + 384, live, other=0) * tl.load(probabilities + source + 384, live, other=0)
    # The four-lane CANN reduction pairs opposite lanes before the final add.
    pooled = (p0 + p2) + (p1 + p3)
    mean = tl.sum(pooled * pooled, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)
    tl.store(output + row[:, None] * 128 + channel[None, :], pooled, live)


def pool_with_inverse_norm(values, probabilities, epsilon):
    rows = values.shape[0]
    pooled = torch.empty((rows, 128), dtype=torch.float32, device=values.device)
    stats = torch.empty(rows, dtype=torch.float32, device=values.device)
    tile = 16
    _index_pool_weighted_stats[(triton.cdiv(rows, tile),)](
        values, probabilities, pooled, stats, rows, epsilon, tile, enable_fp_fusion=False
    )
    return pooled, stats.rsqrt()


_QUERIES = 6
_GROUP_TILE = 128
_GROUP_MAJOR_TILE = 64
_GROUP_MAJOR_HEADS = 16
_GROUP_MAJOR_INDEX_DIM = 128
_GROUP_MAJOR_RATIO = 4
_GROUP_MAJOR_BUDGET = 511


def sparse_candidates(query, weights, keys, positions, ratio, history_budget):
    """Recall complete groups and the causally visible part of the current group."""
    offsets = torch.arange(ratio, device=positions.device)
    group_at_query = positions // ratio
    num_groups = keys.shape[-2]
    if num_groups:
        if keys.ndim == 3:
            per_head = torch.bmm(query, keys.transpose(1, 2))
            scores = (per_head.relu() * weights.unsqueeze(-1)).sum(1)
        else:
            per_head = torch.matmul(query.transpose(0, 1), keys.T)
            scores = (per_head.relu() * weights.T.unsqueeze(-1)).sum(0)
        groups = torch.arange(num_groups, device=keys.device)
        scores = scores.masked_fill(groups >= group_at_query[:, None], -torch.inf)
        count = min(history_budget, num_groups)
        scores, selected = scores.topk(count, dim=-1)
        selected = selected.masked_fill(scores == -torch.inf, num_groups)
        selected = selected.sort(dim=-1).values
        history = selected.unsqueeze(-1) * ratio + offsets
        history = history.masked_fill(selected.unsqueeze(-1) >= group_at_query[:, None, None], -1)
        history = history.flatten(1)
    else:
        history = positions.new_empty((positions.shape[0], 0))
    tail = group_at_query[:, None] * ratio + offsets
    return torch.cat((history, tail.masked_fill(tail > positions[:, None], -1)), dim=-1)


@triton.jit
def _score_query_block(
    query,
    head_weight,
    visible,
    scores,
    key,
    group,
    QUERY_START: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
):
    qid = QUERY_START + tl.arange(0, QUERY_BLOCK)
    q_head = QUERY_START * HEADS + tl.arange(0, QUERY_BLOCK * HEADS)
    lane = tl.arange(0, WIDTH)
    # IndexPool encodes E4M3 values with power-of-two row scales. The
    # reconstructed query values, like the pooled keys, fit in BF16.
    q = tl.load(query + q_head[:, None] * WIDTH + lane[None, :]).to(tl.bfloat16)
    weight = tl.load(head_weight + q_head)
    if GROUP_MAJOR:
        # Keep the head axis contiguous through the vector epilogue. Only the
        # reduced [group, query] tensor is transposed for query-major stores.
        qk = tl.dot(key, tl.trans(q), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[None, :]
        score = tl.trans(tl.sum(weighted.reshape((GROUP_TILE, QUERY_BLOCK, HEADS)), axis=2))
    else:
        qk = tl.dot(q, tl.trans(key), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[:, None]
        score = tl.sum(weighted.reshape((QUERY_BLOCK, HEADS, GROUP_TILE)), axis=1)
    end_group = tl.load(visible + qid) // RATIO
    recall = (end_group[:, None] > BUDGET) & (group[None, :] < end_group[:, None])
    tl.store(
        scores + qid[:, None] * MAX_GROUPS + group[None, :],
        tl.where(recall, score, float("-inf")),
        group[None, :] < MAX_GROUPS,
    )


@triton.jit
def _score_paged_pool(
    query,
    head_weight,
    cache,
    block_table,
    visible,
    scores,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    QUERIES: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
):
    start = tl.program_id(0) * GROUP_TILE
    group = start + tl.arange(0, GROUP_TILE)
    qid = tl.arange(0, QUERY_TILE)
    end_group = tl.load(visible + qid, qid < QUERIES, -1) // RATIO
    recall = (end_group > BUDGET) & (qid < QUERIES)
    max_visible = tl.max(tl.where(recall, end_group, 0), axis=0)
    if start < max_visible:
        lane = tl.arange(0, WIDTH)
        live = (group < max_visible) & (group < MAX_GROUPS)
        address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
        key = tl.load(cache + address, live[:, None], 0)
        # Both layouts share one key tile across the same 4+2 query split.
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            0,
            4,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            4,
            2,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )
    else:
        tl.store(
            scores + qid[:, None] * MAX_GROUPS + group[None, :],
            float("-inf"),
            (qid[:, None] < QUERIES) & (group[None, :] < MAX_GROUPS),
        )


def write_pool_scores(query, weights, cache, table, visible, page_size, max_groups, ratio, budget, scores):
    """Write one request's scores into a contiguous FP32 destination."""
    cache = cache.view(torch.bfloat16)
    # Specialize the measured six-query/16-head path. Other shapes retain the
    # original query-major layout and 128-group tile. The smaller group-major
    # tile limits live key/accumulator storage without padding extra queries.
    group_major = (
        query.device.type == "npu"
        and query.shape == (_QUERIES, _GROUP_MAJOR_HEADS, INDEX_DIM)
        and weights.shape == (_QUERIES, _GROUP_MAJOR_HEADS)
        and visible.shape == (_QUERIES,)
        and query.is_contiguous()
        and weights.is_contiguous()
        and visible.is_contiguous()
        and scores.is_contiguous()
        and INDEX_DIM == _GROUP_MAJOR_INDEX_DIM
        and ratio == _GROUP_MAJOR_RATIO
        and budget == _GROUP_MAJOR_BUDGET
    )
    group_tile = _GROUP_MAJOR_TILE if group_major else _GROUP_TILE
    _score_paged_pool[(triton.cdiv(max_groups, group_tile),)](
        query,
        weights,
        cache,
        table,
        visible,
        scores,
        max_groups,
        INDEX_DIM,
        query.shape[1],
        cache.shape[-1],
        page_size,
        ratio,
        budget,
        group_tile,
        _QUERIES,
        triton.next_power_of_2(_QUERIES),
        group_major,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
    )


def select_pool_candidates(scores, visible, max_groups, ratio, budget):
    cutoff = visible // ratio
    offsets = torch.arange(ratio, device=visible.device)
    values, selected = scores.topk(budget, dim=-1)
    selected = selected.masked_fill(values == -torch.inf, max_groups).sort(dim=-1).values.unsqueeze(-1)
    history = selected * ratio + offsets
    history = history.masked_fill(selected >= cutoff[:, None, None], -1).flatten(1)
    tail = cutoff[:, None] * ratio + offsets
    sparse = torch.cat((history, tail.masked_fill(tail > visible[:, None], -1)), dim=-1)
    # Short rows have no sparse scores, but still need their complete history.
    dense = torch.arange(sparse.shape[-1], device=visible.device).expand_as(sparse)
    dense = dense.masked_fill(dense > visible[:, None], -1)
    return torch.where((cutoff > budget)[:, None], sparse, dense)


def prepare_paged_indexpool_selection(
    visible,
    max_groups,
    *,
    quantized,
    num_heads=16,
    head_dim=INDEX_DIM,
    ratio=RATIO,
    budget=BUDGET,
    fuse_postprocess=False,
):
    from cann_ops_transformer import ops

    batch, queries = visible.shape
    # CANN aligns Q to the right edge of the captured query window. A trailing
    # padded query still occupies a slot in that window.
    if fuse_postprocess:
        lengths, residual = paged_indexer_lengths(visible)
    else:
        offsets = torch.arange(queries - 1, -1, -1, device=visible.device)
        right_edge = (visible + offsets).masked_fill(visible < 0, 0).amax(dim=1)
        lengths = (right_edge // ratio).to(torch.int32).clamp_min(budget + 1)
        residual = (right_edge % ratio).to(torch.int32) if ratio != 1 else None
    metadata_op = ops.quant_lightning_indexer_metadata if quantized else ops.lightning_indexer_metadata
    metadata = metadata_op(
        num_heads,
        1,
        head_dim,
        budget,
        *((1,) if quantized else ()),
        seqused_k=lengths,
        cmp_residual_k=residual,
        batch_size=batch,
        max_seqlen_q=queries,
        max_seqlen_k=max_groups,
        layout_q="BSND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return lengths, residual, metadata


def select_pages(
    query,
    weights,
    pages,
    table,
    visible,
    max_groups,
    *,
    scales=None,
    selection_state=None,
    ratio=RATIO,
    budget=BUDGET,
    fuse_postprocess=False,
):
    """Score rank-local physical pages using the consumer's logical block table.

    CANN QLI V2 ranks BF16-rounded scores on the quantized path. Near-cutoff
    ties can therefore select different groups from the FP32-score LI path.
    """
    from cann_ops_transformer import ops

    batch, queries = visible.shape
    num_heads, head_dim = query.shape[-2:]
    fuse_postprocess = fuse_postprocess and scales is None and (ratio, budget) == (RATIO, BUDGET)
    if selection_state is None:
        selection_state = prepare_paged_indexpool_selection(
            visible,
            max_groups,
            quantized=scales is not None,
            num_heads=num_heads,
            head_dim=head_dim,
            ratio=ratio,
            budget=budget,
            fuse_postprocess=fuse_postprocess,
        )
    lengths, residual, metadata = selection_state
    args = dict(
        seqused_k=lengths,
        cmp_residual_k=residual,
        block_table=table.contiguous(),
        metadata=metadata,
        max_seqlen_q=queries,
        layout_q="BSND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
        return_value=0,
    )
    weights = weights.reshape(batch, queries, num_heads)
    if scales is not None:
        encoded, query_scales = pack_c8_queries(query)
        groups, _ = ops.quant_lightning_indexer(
            encoded.reshape(batch, queries, num_heads, head_dim),
            pages,
            weights,
            query_scales.reshape(batch, queries, num_heads),
            scales,
            budget,
            1,
            **args,
        )
        return _expand_paged_c8_candidates(groups.reshape(-1, budget), visible, max_groups, ratio, budget)
    else:
        groups, _ = ops.lightning_indexer(
            query.to(torch.bfloat16).reshape(batch, queries, num_heads, head_dim), pages, weights, budget, **args
        )
    groups = groups.view(batch, queries, budget)
    if fuse_postprocess:
        return paged_indexer_candidates(groups, visible, max_groups)
    cutoff = visible // ratio
    ordered = groups.masked_fill((groups < 0) | (groups >= cutoff[..., None]), max_groups).sort(dim=-1).values
    offsets = torch.arange(ratio, device=query.device)
    history = ordered[..., None] * ratio + offsets
    history.masked_fill_(ordered[..., None] == max_groups, -1)
    tail = cutoff[..., None] * ratio + offsets
    tail.masked_fill_(tail > visible[..., None], -1)
    sparse = torch.cat((history.flatten(-2), tail), dim=-1)
    # Keep the latest PR's dense short-context and padding contract.
    dense = torch.arange((budget + 1) * ratio, device=query.device).expand(batch, queries, -1)
    dense = dense.masked_fill(dense > visible[..., None], -1)
    return torch.where((cutoff > budget)[..., None], sparse, dense)


@triton.jit(do_not_specialize=["rows"])
def _expand_paged_c8_positions(
    groups,
    visible,
    output,
    rows,
    TILE: tl.constexpr,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
):
    width = (BUDGET + 1) * RATIO
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index // width
    column = index % width
    group_slot = column // RATIO
    lane = column % RATIO
    live = row < rows
    position = tl.load(visible + row, live, -1).to(tl.int64)
    cutoff = position // RATIO
    group = tl.load(groups + row * BUDGET + group_slot, live & (group_slot < BUDGET), -1).to(tl.int64)
    history = tl.where((group >= 0) & (group < cutoff), group * RATIO + lane, -1)
    tail = cutoff * RATIO + lane
    sparse = tl.where(group_slot < BUDGET, history, tl.where(tail <= position, tail, -1))
    tl.store(output + index, tl.where(cutoff > BUDGET, sparse, tl.where(column <= position, column, -1)), live)


def _expand_paged_c8_candidates(groups, visible, max_groups, ratio, budget):
    # Float32 represents these group IDs exactly and keeps Sort on AI Core.
    ordered = mask_group_ids(groups, max_groups, torch.float32).sort(dim=-1).values
    output = visible.new_empty((*visible.shape, (budget + 1) * ratio), dtype=torch.int64)
    tile = 1024
    _expand_paged_c8_positions[(triton.cdiv(output.numel(), tile),)](
        ordered,
        visible.contiguous(),
        output,
        visible.numel(),
        tile,
        budget,
        ratio,
        num_warps=1,
    )
    return output


@triton.jit(do_not_specialize=["key_rows", "key_tiles", "query_rows"])
def _fuse_partial_index_scores(
    per_head,
    weights,
    positions,
    output,
    key_rows,
    key_tiles,
    query_rows,
    TILE: tl.constexpr,
):
    program = tl.program_id(0)
    query = program // key_tiles
    key = (program % key_tiles) * TILE + tl.arange(0, TILE)
    head = tl.arange(0, 16)
    live = key < key_rows
    head_scores = tl.load(
        per_head + (head[:, None] * query_rows + query) * key_rows + key[None, :],
        live[None, :],
        other=0,
    )
    head_weight = tl.load(weights + query * 16 + head)
    scores = tl.sum(tl.maximum(head_scores, 0.0) * head_weight[:, None], axis=0)
    visible_group = tl.load(positions + query).to(tl.int32) >> 2
    scores = tl.where(key < visible_group, scores, -float("inf"))
    tl.store(output + query * key_rows + key, scores, live)


@triton.jit(do_not_specialize=["count", "sentinel"])
def _mask_partial_topk_indices(values, selected, masked, count, sentinel, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = index < count
    score = tl.load(values + index, live, other=0)
    group = tl.load(selected + index, live, other=0)
    tl.store(masked + index, tl.where(score == -float("inf"), sentinel, group), live)


@triton.jit(do_not_specialize=["rows"])
def _expand_partial_index_candidates(ordered, positions, output, rows, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index >> 11
    group = (index & 2047) >> 2
    lane = index & 3
    live = row < rows
    history = group < 511
    position = tl.load(positions + row, live, other=0).to(tl.int64)
    cutoff = position >> 2
    group_id = tl.load(ordered + row * 511 + group, live & history, other=0)
    history_id = tl.where(group_id < cutoff, (group_id << 2) + lane, -1)
    tail = (cutoff << 2) + lane
    candidate = tl.where(history, history_id, tl.where(tail <= position, tail, -1))
    tl.store(output + index, candidate, live)


def _select_partial_candidates(scores, positions, num_keys):
    values, selected = scores.topk(511, dim=-1)
    masked = torch.empty_like(selected)
    rows, budget = selected.shape
    tile = 512
    count = rows * budget
    _mask_partial_topk_indices[(triton.cdiv(count, tile),)](
        values,
        selected,
        masked,
        count,
        num_keys,
        tile,
    )
    ordered = masked.sort(dim=-1).values
    output = torch.empty((rows, 2048), dtype=selected.dtype, device=selected.device)
    _expand_partial_index_candidates[(triton.cdiv(rows * 2048, tile),)](
        ordered,
        positions,
        output,
        rows,
        tile,
    )
    return output


def select_partial_prefill_pool(query, weights, keys, positions, ratio, budget):
    """Select candidates for a partial Prefill chunk with the native TopK and Sort."""
    if (
        HAS_TRITON
        and query.device.type == "npu"
        and is_950()
        and ratio == 4
        and budget == 511
        and query.dtype == weights.dtype == keys.dtype == torch.float32
        and query.ndim == 3
        and query.shape[1:] == (16, INDEX_DIM)
        and 2 <= query.shape[0] < 16
        and query.is_contiguous()
        and weights.shape == query.shape[:2]
        and weights.is_contiguous()
        and keys.ndim == 2
        and keys.shape[1] == INDEX_DIM
        and keys.shape[0] >= 8192
        and keys.is_contiguous()
        and positions.shape == (query.shape[0],)
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and query.device == weights.device == keys.device == positions.device
    ):
        rows, num_keys = query.shape[0], keys.shape[0]
        per_head = torch.matmul(query.transpose(0, 1), keys.T)
        if per_head.is_contiguous():
            scores = torch.empty((rows, num_keys), device=query.device, dtype=torch.float32)
            tile = 512
            tiles = triton.cdiv(num_keys, tile)
            _fuse_partial_index_scores[(rows * tiles,)](
                per_head,
                weights,
                positions,
                scores,
                num_keys,
                tiles,
                rows,
                tile,
                enable_fp_fusion=False,
            )
            return _select_partial_candidates(scores, positions, num_keys)
    return sparse_candidates(query, weights, keys, positions, ratio, budget)


@triton.jit(do_not_specialize=["rows"])
def _build_li_tail(positions, output, rows, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    pos = tl.load(positions + row, row < rows, other=0).to(tl.int32)
    lane = tl.arange(0, 4)
    group_start = pos & -4
    candidates = group_start[:, None] + lane[None, :]
    tail = tl.where(candidates <= pos[:, None], candidates, -1)
    tl.store(output + row[:, None] * 4 + lane[None, :], tail, row[:, None] < rows)


def build_li_tail(positions):
    rows = positions.shape[0]
    output = torch.empty((rows, 4), dtype=torch.int32, device=positions.device)
    tile = 128
    _build_li_tail[(triton.cdiv(rows, tile),)](positions, output, rows, tile)
    return output


@triton.jit(do_not_specialize=["count", "sentinel"])
def _mask_group_ids(groups, output, count, sentinel, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = index < count
    group = tl.load(groups + index, valid, other=-1)
    sortable = tl.where(group >= 0, group, sentinel)
    tl.store(output + index, sortable, valid)


def mask_group_ids(groups, sentinel, dtype):
    count = groups.numel()
    result = torch.empty_like(groups, dtype=dtype)
    tile = 4096
    _mask_group_ids[(triton.cdiv(count, tile),)](groups, result, count, sentinel, tile)
    return result


@triton.jit(do_not_specialize=["rows", "sentinel"])
def _expand_group_tile(groups, tail, output, rows, sentinel, ROW_TILE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.arange(0, 512)
    lane = tl.arange(0, 4)
    group = tl.load(
        groups + row[:, None] * 511 + column[None, :], (row[:, None] < rows) & (column[None, :] < 511), other=sentinel
    ).to(tl.int32)
    current = tl.load(tail + row[:, None] * 4 + lane[None, :], row[:, None] < rows, other=-1)
    history = tl.where(group[:, :, None] == sentinel, -1, group[:, :, None] * 4 + lane[None, None, :])
    index = tl.where(column[None, :, None] < 511, history, current[:, None, :])
    out = row[:, None, None] * 2048 + column[None, :, None] * 4 + lane[None, None, :]
    tl.store(output + out, index, row[:, None, None] < rows)


@triton.jit(do_not_specialize=["rows", "sentinel"])
def _expand_group_rows(groups, tail, output, rows, sentinel, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, 512)
    valid_row = row < rows
    history = col < 511
    valid = valid_row[:, None] & history[None, :]
    group = tl.load(groups + row[:, None] * 511 + col[None, :], valid, other=sentinel).to(tl.int32)
    start = group * 4
    has_group = group != sentinel
    tail0 = tl.load(tail + row * 4, valid_row, other=-1)
    tail1 = tl.load(tail + row * 4 + 1, valid_row, other=-1)
    tail2 = tl.load(tail + row * 4 + 2, valid_row, other=-1)
    tail3 = tl.load(tail + row * 4 + 3, valid_row, other=-1)
    p0 = tl.where(history[None, :], tl.where(has_group, start, -1), tail0[:, None])
    p1 = tl.where(history[None, :], tl.where(has_group, start + 1, -1), tail1[:, None])
    p2 = tl.where(history[None, :], tl.where(has_group, start + 2, -1), tail2[:, None])
    p3 = tl.where(history[None, :], tl.where(has_group, start + 3, -1), tail3[:, None])
    packed = tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(TILE, 2048)
    lane = tl.arange(0, 2048)
    tl.store(output + row[:, None] * 2048 + lane[None, :], packed, valid_row[:, None])


def expand_sorted_group_ids(groups, sentinel, tail):
    rows = groups.shape[0]
    output = torch.empty((rows, 2048), dtype=torch.int32, device=groups.device)
    row_tile = 8
    kernel = _expand_group_rows if rows >= 768 else _expand_group_tile
    kernel[(triton.cdiv(rows, row_tile),)](groups, tail, output, rows, sentinel, row_tile)
    return output


@triton.jit(do_not_specialize=["first", "rows"])
def _build_full_recall_rows(output, first, rows, BUDGET: tl.constexpr, RATIO: tl.constexpr, TILE: tl.constexpr):
    width = (BUDGET + 1) * RATIO
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, column = index // width, index % width
    position = first + row
    cutoff = position // RATIO * RATIO
    tail = cutoff + column - BUDGET * RATIO
    candidate = tl.where(
        column < BUDGET * RATIO, tl.where(column < cutoff, column, -1), tl.where(tail <= position, tail, -1)
    )
    tl.store(output + index, candidate, row < rows)


def build_full_recall_rows(first, rows, budget, ratio, device, dtype):
    """Emit the same sorted history, padding and current tail as TopK."""
    output = torch.empty((rows, (budget + 1) * ratio), device=device, dtype=dtype)
    tile = 512
    _build_full_recall_rows[(triton.cdiv(output.numel(), tile),)](
        output,
        first,
        rows,
        budget,
        ratio,
        tile,
    )
    return output


@triton.jit
def _paged_indexer_lengths(
    visible,
    lengths,
    residual,
    BATCH: tl.constexpr,
    QUERIES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    MIN_USED: tl.constexpr,
    BLOCK: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    column = tl.arange(0, QUERY_BLOCK)
    position = tl.load(
        visible + row[:, None] * ROW_STRIDE + column[None, :] * COLUMN_STRIDE,
        (row[:, None] < BATCH) & (column[None, :] < QUERIES),
        other=-1,
    ).to(tl.int64)
    # CANN aligns all captured query slots, including trailing padding.
    right = tl.where((column[None, :] < QUERIES) & (position >= 0), position + QUERIES - 1 - column[None, :], 0)
    position = tl.max(right, axis=1)
    # Preserve conversion to int32 before the used-length clamp.
    used = (position >> LOG2_RATIO).to(tl.int32)
    tl.store(lengths + row, tl.maximum(used, MIN_USED), row < BATCH)
    tl.store(residual + row, (position & (RATIO - 1)).to(tl.int32), row < BATCH)


@triton.jit
def _mask_paged_indexer_groups(
    groups,
    visible,
    output,
    ROWS: tl.constexpr,
    QUERIES: tl.constexpr,
    VISIBLE_ROW_STRIDE: tl.constexpr,
    VISIBLE_COLUMN_STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    group = tl.load(groups + row * BUDGET + lane, lane < BUDGET, other=0)
    position = tl.load(visible + row // QUERIES * VISIBLE_ROW_STRIDE + row % QUERIES * VISIBLE_COLUMN_STRIDE)
    # Arithmetic shift preserves floor division for negative padding positions.
    cutoff = position >> LOG2_RATIO
    value = tl.where((group < 0) | (group >= cutoff), SENTINEL, group)
    tl.store(output + row * BUDGET + lane, value, lane < BUDGET)


@triton.jit
def _expand_paged_indexer_groups(
    ordered,
    visible,
    output,
    QUERIES: tl.constexpr,
    VISIBLE_ROW_STRIDE: tl.constexpr,
    VISIBLE_COLUMN_STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
    LOG2_RATIO: tl.constexpr,
    SENTINEL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(visible + row // QUERIES * VISIBLE_ROW_STRIDE + row % QUERIES * VISIBLE_COLUMN_STRIDE)
    cutoff = position >> LOG2_RATIO
    group_lane = lane // RATIO
    group = tl.load(ordered + row * BUDGET + group_lane, group_lane < BUDGET, other=SENTINEL)
    history = (group * RATIO).to(tl.int64) + lane % RATIO
    history = tl.where(group == SENTINEL, -1, history)
    tail = (cutoff * RATIO).to(tl.int64) + lane % RATIO
    tail = tl.where(tail > position, -1, tail)
    sparse = tl.where(group_lane < BUDGET, history, tail)
    dense = tl.where(lane > position, -1, lane.to(tl.int64))
    value = tl.where(cutoff > BUDGET, sparse, dense)
    tl.store(output + row * WIDTH + lane, value, lane < WIDTH)


def paged_indexer_lengths(visible):
    batch, queries = visible.shape
    lengths = torch.empty((batch,), dtype=torch.int32, device=visible.device)
    residual = torch.empty_like(lengths)
    # Bound each program's work; the grid covers the entire request batch.
    block = min(triton.next_power_of_2(batch), 128)
    _paged_indexer_lengths[(triton.cdiv(batch, block),)](
        visible,
        lengths,
        residual,
        batch,
        queries,
        *visible.stride(),
        RATIO,
        RATIO.bit_length() - 1,
        BUDGET + 1,
        block,
        triton.next_power_of_2(queries),
        num_warps=1,
    )
    return lengths, residual


def paged_indexer_candidates(groups, visible, max_groups):
    batch, queries = visible.shape
    masked = torch.empty_like(groups)
    _mask_paged_indexer_groups[(batch * queries,)](
        groups,
        visible,
        masked,
        batch * queries,
        queries,
        *visible.stride(),
        BUDGET,
        RATIO.bit_length() - 1,
        max_groups,
        triton.next_power_of_2(BUDGET),
        num_warps=1,
    )
    ordered = masked.sort(dim=-1).values
    width = (BUDGET + 1) * RATIO
    output = torch.empty((batch, queries, width), dtype=torch.int64, device=visible.device)
    _expand_paged_indexer_groups[(batch * queries,)](
        ordered,
        visible,
        output,
        queries,
        *visible.stride(),
        BUDGET,
        RATIO,
        RATIO.bit_length() - 1,
        max_groups,
        width,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return output
