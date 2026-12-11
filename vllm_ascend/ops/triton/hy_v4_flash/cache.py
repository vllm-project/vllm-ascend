# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash cache."""

from typing import NamedTuple

import torch
from torch.nn.functional import pad
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_ops import INDEX_DIM, copy_pool_keys


class PackedC8KV(NamedTuple):
    """Stable-packed BF16 [query, candidate, 576] KV with its invalid mask."""

    values: torch.Tensor
    mask: torch.Tensor


def compact_kv_rows(selected, nope, rope):
    """Stable-pack valid KV rows and zero padding for attention readers.

    Sliding windows have leading padding; sparse selections can have internal
    holes. Dropping the mask without this permutation changes attention.
    All operations stay on device and are capturable.
    """
    order = torch.argsort((selected < 0).to(torch.int32), dim=-1, stable=True)
    valid = selected.gather(1, order) >= 0

    def pack(value):
        index = order[:, :, None, None].expand(-1, -1, value.shape[2], value.shape[3])
        return torch.gather(value, 1, index).masked_fill(~valid[:, :, None, None], 0).contiguous()

    return pack(nope), pack(rope)


_LATENT = 512
_ROPE = 64
_ROPE_BYTES = 128
_SCALE_BYTES = 16
_ROWS_PER_PROGRAM = 8
_MAX_COMPACT_CANDIDATES = 8192
_QK_HEAD_TILE = 16
_QK_CANDIDATE_TILE = 32


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((_LATENT, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(torch.float8_e4m3fn).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)


@triton.jit
def _decode_e4m3fn(bits):
    bits = bits.to(tl.int32)
    exponent = (bits >> 3) & 15
    fraction = bits & 7
    # E4M3FN normal numbers embed exactly in FP32. The smallest
    # E4M3FN subnormal is 2**-9.
    normal = (((exponent + 120) << 23) | (fraction << 20)).to(tl.float32, bitcast=True)
    magnitude = tl.where(exponent == 0, fraction.to(tl.float32) * (2.0**-9), normal)
    value = tl.where(bits & 128 != 0, -magnitude, magnitude)
    return tl.where(bits & 127 == 127, float("nan"), value)


@triton.jit(do_not_specialize=["count"])
def _read_c8_rows(
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    output,
    count,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    ROWS: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr = 0,
    TABLE_COLUMN_STRIDE: tl.constexpr = 1,
    POSITIONS_PER_REQUEST: tl.constexpr = 1,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_bounds = i < count
    position = tl.load(positions + i, in_bounds, -1)
    live = in_bounds & (position >= 0)
    table_offset = (position // PAGE_SIZE) * TABLE_COLUMN_STRIDE
    if TABLE_ROW_STRIDE:
        table_offset += (i // POSITIONS_PER_REQUEST) * TABLE_ROW_STRIDE
    page = tl.load(block_table + table_offset, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    lane = tl.arange(0, LATENT)
    bits = tl.load(cache + slot[:, None] * ROW_BYTES + lane[None, :], live[:, None], 0)
    groups = tl.arange(0, LATENT // SCALE_TILE)
    scale = tl.load(
        scale_cache + slot[:, None] * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + groups[None, :],
        live[:, None],
        0.0,
    )
    # Read each scale once and broadcast it in the vector buffer to its 128 values.
    value = _decode_e4m3fn(bits).reshape((ROWS, LATENT // SCALE_TILE, SCALE_TILE))
    latent = (value * scale[:, :, None]).reshape((ROWS, LATENT))
    dst = i[:, None] * (LATENT + ROPE)
    tl.store(output + dst + lane[None, :], latent, in_bounds[:, None])
    r = tl.arange(0, ROPE)
    rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + r[None, :], live[:, None], 0.0).to(
        tl.float32
    )
    tl.store(output + dst + LATENT + r[None, :], rope, in_bounds[:, None])


def gather_c8_rows(cache, block_table, block_size, positions, *, output=None):
    shape = (*positions.shape, _LATENT + _ROPE)
    if output is None:
        output = torch.empty(shape, dtype=torch.float32, device=cache.device)
    elif (
        output.shape != shape
        or output.dtype != torch.float32
        or output.device != cache.device
        or not output.is_contiguous()
    ):
        raise ValueError("C8 output must be contiguous FP32 with the requested shape and device")
    count = positions.numel()
    if count:
        _read_c8_rows[(triton.cdiv(count, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            positions.contiguous(),
            output,
            count,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            num_warps=1,
        )
    return output


def cache_slots(block_table, block_size, positions):
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


def gather_c8_rows_torch(cache, block_table, block_size, positions, *, padding_mask=None):
    """Read selected C8 rows through the page table, zeroing padded positions."""
    if not positions.numel():
        return cache.new_empty((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    if not block_table.numel() or not cache.shape[0]:
        return cache.new_zeros((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    logical = positions.clamp_min(0).long().flatten()
    slots = cache_slots(block_table, block_size, logical)
    if padding_mask is None:
        padding_mask = positions < 0
    else:
        # An all-padding Decode row can have a stale first block-table entry.
        slots.masked_fill_(padding_mask.flatten(), 0)
    packed = cache.index_select(0, slots)[:, :C8_ROW_BYTES].contiguous()
    rows = dequantize_c8_rows(packed).view(*positions.shape, _LATENT + _ROPE)
    return rows.masked_fill(padding_mask[..., None], 0)


@triton.jit(do_not_specialize=["count"])
def _read_c8_banded(
    cache,
    rope_cache,
    scale_cache,
    block_table,
    key,
    value,
    count,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = row < count
    page = tl.load(block_table + row // PAGE_SIZE, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + row % PAGE_SIZE
    lane = tl.arange(0, LATENT)
    group = tl.arange(0, LATENT // SCALE_TILE)
    bits = tl.load(cache + slot[:, None] * ROW_BYTES + lane[None, :], live[:, None], 0)
    scales = tl.load(
        scale_cache + slot[:, None] * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + group[None, :],
        live[:, None],
        0.0,
    )
    decoded = _decode_e4m3fn(bits).reshape((ROWS, LATENT // SCALE_TILE, SCALE_TILE))
    latent = (decoded * scales[:, :, None]).reshape((ROWS, LATENT)).to(tl.bfloat16)
    key_row = key + row[:, None] * (LATENT + ROPE)
    tl.store(key_row + lane[None, :], latent, live[:, None])
    tl.store(value + row[:, None] * LATENT + lane[None, :], latent, live[:, None])
    rope_lane = tl.arange(0, ROPE)
    rope = tl.load(
        rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + rope_lane[None, :],
        live[:, None],
        0.0,
    )
    tl.store(key_row + LATENT + rope_lane[None, :], rope, live[:, None])


def read_c8_banded(cache, block_table, block_size, rows):
    """Build contiguous BF16 K and V for the CANN banded attention path."""
    key = torch.empty((rows, _LATENT + _ROPE), device=cache.device, dtype=torch.bfloat16)
    value = torch.empty((rows, _LATENT), device=cache.device, dtype=torch.bfloat16)
    _read_c8_banded[(triton.cdiv(rows, _ROWS_PER_PROGRAM),)](
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        block_table,
        key,
        value,
        rows,
        cache.shape[-1],
        block_size,
        _ROWS_PER_PROGRAM,
        _LATENT,
        _ROPE,
        SFA_QSFA_TILE_SIZE,
        num_warps=1,
    )
    return key, value


@triton.jit
def _read_c8_qk(
    query,
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    scores,
    values,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    CANDIDATE_TILE: tl.constexpr,
):
    qi = tl.program_id(0)
    row = tl.program_id(1) * CANDIDATE_TILE + tl.arange(0, CANDIDATE_TILE)
    head = tl.arange(0, HEAD_TILE)
    position = tl.load(positions + qi * TOPK + row, row < TOPK, -1)
    live = position >= 0
    page = tl.load(block_table + position // PAGE_SIZE, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    q_base = (qi * HEADS + head[:, None]) * (LATENT + ROPE)
    value_base = (qi * TOPK + row[:, None]) * LATENT
    acc = tl.zeros((HEAD_TILE, CANDIDATE_TILE), tl.float32)

    lane = tl.arange(0, SCALE_TILE)
    for group in tl.static_range(LATENT // SCALE_TILE):
        col = group * SCALE_TILE + lane
        q = tl.load(query + q_base + col[None, :], head[:, None] < HEADS, 0).to(tl.float32)
        bits = tl.load(cache + slot[:, None] * ROW_BYTES + col[None, :], live[:, None], 0)
        scale = tl.load(scale_cache + slot * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + group, live, 0)
        k = _decode_e4m3fn(bits) * scale[:, None]
        tl.store(values + value_base + col[None, :], k, row[:, None] < TOPK)
        acc = tl.dot(q, tl.trans(k), acc, input_precision="ieee")

    rope = tl.arange(0, ROPE)
    q_rope = tl.load(query + q_base + LATENT + rope[None, :], head[:, None] < HEADS, 0).to(tl.float32)
    k_rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + rope[None, :], live[:, None], 0).to(
        tl.float32
    )
    acc = tl.dot(q_rope, tl.trans(k_rope), acc, input_precision="ieee")
    tl.store(
        scores + (qi * HEADS + head[:, None]) * TOPK + row[None, :],
        acc,
        (head[:, None] < HEADS) & (row[None, :] < TOPK),
    )


def supports_c8_qk_heads(heads: int) -> bool:
    return 0 < heads <= _QK_HEAD_TILE


def gather_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK and the 512 latent values needed by PV for each candidate."""
    queries, heads, _ = query.shape
    topk = positions.shape[1]
    scores = torch.empty((queries, heads, topk), dtype=torch.float32, device=query.device)
    values = torch.empty((queries, topk, _LATENT), dtype=torch.float32, device=query.device)
    _read_c8_qk[(queries, triton.cdiv(topk, _QK_CANDIDATE_TILE))](
        query,
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        block_table,
        positions.contiguous(),
        scores,
        values,
        cache.shape[-1],
        block_size,
        _LATENT,
        _ROPE,
        SFA_QSFA_TILE_SIZE,
        heads,
        topk,
        _QK_HEAD_TILE,
        _QK_CANDIDATE_TILE,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return scores, values


_WORD_BYTES = torch.int32.itemsize
_LATENT_WORDS = 512 // _WORD_BYTES
_ROPE_END = (512 + 64 * torch.bfloat16.itemsize) // _WORD_BYTES
_C8_END = C8_ROW_BYTES // _WORD_BYTES
_INDEX_END = _C8_END + INDEX_DIM * torch.bfloat16.itemsize // _WORD_BYTES
_POSITIONS_END = _INDEX_END + 3 * torch.int64.itemsize // _WORD_BYTES
_DECODE_ROWS = 4
_PREFILL_ROWS = 16
_PREFILL_THRESHOLD = 256


@triton.jit(do_not_specialize=["tokens", "position_axis_stride"])
def _write_c8_rows(
    cache,
    slots,
    latent,
    rope,
    scales,
    keys,
    positions,
    tokens,
    position_axis_stride,
    POSITION_TOKEN_STRIDE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    LATENT_WORDS: tl.constexpr,
    ROPE_END: tl.constexpr,
    C8_END: tl.constexpr,
    INDEX_END: tl.constexpr,
    POSITIONS_END: tl.constexpr,
    norm_weight,
    norm_inverse,
    normalized_keys,
    APPLY_NORM: tl.constexpr,
):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.load(slots + token, token < tokens, -1).to(tl.int64)
    valid = (token < tokens) & (slot >= 0)
    word = tl.arange(0, triton.next_power_of_2(ROW_WIDTH))
    row = token[:, None]
    live = valid[:, None]
    lane = word[None, :]

    bits = tl.load(latent + row * LATENT_WORDS + lane, live & (lane < LATENT_WORDS), 0)
    bits |= tl.load(
        rope + row * (ROPE_END - LATENT_WORDS) + lane - LATENT_WORDS,
        live & (lane >= LATENT_WORDS) & (lane < ROPE_END),
        0,
    )
    bits |= tl.load(
        scales + row * (C8_END - ROPE_END) + lane - ROPE_END,
        live & (lane >= ROPE_END) & (lane < C8_END),
        0,
    )
    if HAS_INDEXER:
        if APPLY_NORM:
            channel = tl.arange(0, 128)
            coord = row * 128 + channel[None, :]
            token_valid = token[:, None] < tokens
            key = tl.load(keys + coord, token_valid, other=0).to(tl.float32)
            weight = tl.load(norm_weight + channel).to(tl.float32)
            inverse = tl.load(norm_inverse + token, token < tokens, other=0)
            key = tl.cast((key * inverse[:, None]) * weight[None, :], tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(normalized_keys + coord, key, token_valid)
            low, high = tl.split(tl.reshape(key, (ROWS, 64, 2)))
            low = low.to(tl.uint16, bitcast=True).to(tl.uint32)
            high = high.to(tl.uint16, bitcast=True).to(tl.uint32)
            channels = tl.arange(0, 64)
            tl.store(cache + slot[:, None] * ROW_WIDTH + C8_END + channels[None, :], low | (high << 16), live)
        else:
            bits |= tl.load(
                keys + row * (INDEX_END - C8_END) + lane - C8_END,
                live & (lane >= C8_END) & (lane < INDEX_END),
                0,
            )
        position_lane = lane - INDEX_END
        bits |= tl.load(
            positions + row * POSITION_TOKEN_STRIDE + position_lane // 2 * position_axis_stride + position_lane % 2,
            live & (lane >= INDEX_END) & (lane < POSITIONS_END),
            0,
        )
    write = live & (lane < ROW_WIDTH)
    if APPLY_NORM:
        write &= (lane < C8_END) | (lane >= INDEX_END)
    tl.store(cache + slot[:, None] * ROW_WIDTH + lane, bits, write)


@triton.jit(do_not_specialize=["tokens", "position_axis_stride"])
def _write_c8_segments(
    cache,
    slots,
    latent,
    rope,
    scales,
    keys,
    positions,
    tokens,
    position_axis_stride,
    POSITION_TOKEN_STRIDE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    LATENT_WORDS: tl.constexpr,
    ROPE_END: tl.constexpr,
    C8_END: tl.constexpr,
    INDEX_END: tl.constexpr,
    POSITIONS_END: tl.constexpr,
    norm_weight,
    norm_inverse,
    normalized_keys,
    APPLY_NORM: tl.constexpr,
):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    present = token < tokens
    slot = tl.load(slots + token, present, -1).to(tl.int64)
    live = (present & (slot >= 0))[:, None]
    dst = cache + slot[:, None] * ROW_WIDTH
    row = token[:, None]

    latent_lane = tl.arange(0, LATENT_WORDS)[None, :]
    payload = tl.load(latent + row * LATENT_WORDS + latent_lane, live, 0)
    tl.store(dst + latent_lane, payload, live)

    rope_lane = tl.arange(0, ROPE_END - LATENT_WORDS)[None, :]
    rotary = tl.load(rope + row * (ROPE_END - LATENT_WORDS) + rope_lane, live, 0)
    tl.store(dst + LATENT_WORDS + rope_lane, rotary, live)

    scale_lane = tl.arange(0, C8_END - ROPE_END)[None, :]
    scale = tl.load(scales + row * (C8_END - ROPE_END) + scale_lane, live, 0)
    tl.store(dst + ROPE_END + scale_lane, scale, live)

    key_lane = tl.arange(0, INDEX_END - C8_END)[None, :]
    if HAS_INDEXER:
        if APPLY_NORM:
            channel = tl.arange(0, (INDEX_END - C8_END) * 2)
            coord = row * ((INDEX_END - C8_END) * 2) + channel[None, :]
            index_key = tl.load(keys + coord, present[:, None], other=0).to(tl.float32)
            weight = tl.load(norm_weight + channel).to(tl.float32)
            inverse = tl.load(norm_inverse + token, present, other=0)
            index_key = tl.cast(
                (index_key * inverse[:, None]) * weight[None, :], tl.bfloat16, fp_downcast_rounding="rtne"
            )
            tl.store(normalized_keys + coord, index_key, present[:, None])
            low, high = tl.split(tl.reshape(index_key, (ROWS, INDEX_END - C8_END, 2)))
            low = low.to(tl.uint16, bitcast=True).to(tl.uint32)
            high = high.to(tl.uint16, bitcast=True).to(tl.uint32)
            key_bits = low | (high << 16)
        else:
            key_bits = tl.load(keys + row * (INDEX_END - C8_END) + key_lane, live, 0)
        tl.store(dst + C8_END + key_lane, key_bits, live)
    else:
        tl.store(dst + C8_END + key_lane, 0, live)

    if ROW_WIDTH > INDEX_END:
        tail = tl.arange(0, triton.next_power_of_2(ROW_WIDTH - INDEX_END))[None, :]
        if HAS_INDEXER:
            coord = row * POSITION_TOKEN_STRIDE + tail // 2 * position_axis_stride + tail % 2
            tail_bits = tl.load(positions + coord, live & (tail < POSITIONS_END - INDEX_END), 0)
        else:
            tail_bits = 0
        tl.store(dst + INDEX_END + tail, tail_bits, live & (tail < ROW_WIDTH - INDEX_END))


def write_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, prefill=False, index_norm=None):
    """Pack the quantizer outputs and token metadata directly into unique cache slots."""
    tokens = slots.numel()
    row_width = cache.shape[-1] // _WORD_BYTES
    rows = _PREFILL_ROWS if tokens >= _PREFILL_THRESHOLD else _DECODE_ROWS
    has_indexer = keys is not None
    if has_indexer:
        assert positions is not None
        positions = positions.to(torch.int64)
        if positions.stride(-1) != 1:
            positions = positions.contiguous()
        token_stride = positions.stride(-1) * 2
        axis_stride = positions.stride(0) * 2 if positions.ndim == 2 else 0
        position_words = positions.view(torch.int32)
    else:
        token_stride = 0
        axis_stride = 0
        position_words = None
    output_keys = None
    key_data = keys.contiguous().view(torch.int32) if has_indexer else None
    norm_weight = norm_inverse = None
    if index_norm is not None:
        assert has_indexer
        norm_weight, norm_inverse = index_norm
        output_keys = torch.empty_like(keys)
        key_data = keys
    # Keep the sparse-row path for small batches and layouts outside a 256-word tile.
    kernel = _write_c8_rows
    if prefill and _POSITIONS_END <= row_width <= 256 and tokens >= (512 if has_indexer else 1024):
        kernel = _write_c8_segments
        rows = 32
    kernel[(triton.cdiv(tokens, rows),)](
        cache.view(torch.int32),
        slots.contiguous(),
        latent.view(torch.int32),
        rope.contiguous().view(torch.int32),
        scales.view(torch.int32),
        key_data,
        position_words,
        tokens,
        axis_stride,
        token_stride,
        has_indexer,
        row_width,
        rows,
        _LATENT_WORDS,
        _ROPE_END,
        _C8_END,
        _INDEX_END,
        _POSITIONS_END,
        norm_weight,
        norm_inverse,
        output_keys,
        index_norm is not None,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output_keys


@triton.jit
def _compact_c8_positions_and_mask(
    positions, output, mask, candidates: tl.constexpr, input_stride: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(positions + row * input_stride + col, col < candidates, -1)
    valid = (col < candidates) & (value >= 0)
    destination = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(output + row * candidates + col, -1, (col < candidates) & (col >= count))
    tl.store(output + row * candidates + destination, value, valid)
    tl.store(mask + row * candidates + col, col >= count, col < candidates)


def empty_packed_c8_rows(queries, candidates, device):
    return PackedC8KV(
        torch.empty((queries, candidates, _LATENT + _ROPE), dtype=torch.bfloat16, device=device),
        torch.empty((queries, 1, 1, candidates), dtype=torch.bool, device=device),
    )


def gather_compact_c8_packed_rows(cache, block_table, block_size, positions, *, output=None):
    """Read stable-packed BF16 KV with its invalid mask for attention."""

    queries, candidates = positions.shape
    if output is None:
        output = empty_packed_c8_rows(queries, candidates, cache.device)
    values, mask = output
    if (
        values.shape != (queries, candidates, _LATENT + _ROPE)
        or mask.shape != (queries, 1, 1, candidates)
        or values.dtype != torch.bfloat16
        or mask.dtype != torch.bool
        or values.device != cache.device
        or mask.device != cache.device
        or not values.is_contiguous()
        or not mask.is_contiguous()
    ):
        raise ValueError("Packed C8 output must be contiguous BF16 KV and a matching boolean mask")
    use_direct_layout = (
        cache.device.type == "npu"
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= _LATENT + 2 * _ROPE + 4 * (_LATENT // SFA_QSFA_TILE_SIZE)
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_size > 0
        and block_table.ndim == 1
        and block_table.is_contiguous()
        and block_table.dtype in (torch.int32, torch.int64)
        and block_table.device == cache.device
        and positions.device == cache.device
        and positions.stride(1) == 1
        and positions.dtype in (torch.int32, torch.int64)
        and candidates <= _MAX_COMPACT_CANDIDATES
    )
    if not use_direct_layout:
        # Compact indices before reading 576-wide rows so holes and leading padding
        # have the same layout as in the fused reader. Dequantization stays in FP32.
        order = torch.argsort((positions < 0).to(torch.int32), dim=1, stable=True)
        packed = positions.gather(1, order)
        invalid = packed < 0
        values.copy_(gather_c8_rows_torch(cache, block_table, block_size, packed, padding_mask=invalid))
        mask.copy_(invalid[:, None, None, :])
        return PackedC8KV(values, mask)
    packed = torch.empty((queries, candidates), dtype=positions.dtype, device=positions.device)
    if queries and candidates:
        _compact_c8_positions_and_mask[(queries,)](
            positions,
            packed,
            mask,
            candidates,
            positions.stride(0),
            triton.next_power_of_2(candidates),
            num_warps=1,
        )
        # Retain FP32 dequantization, then round once on the BF16 output store.
        _read_c8_rows[(triton.cdiv(packed.numel(), _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            packed,
            values,
            packed.numel(),
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            num_warps=1,
            enable_fp_fusion=False,
            enable_graph_optimize=False,
        )
    return PackedC8KV(values, mask)


def write_packed_cache_rows(cache, slots, payload, keys, positions):
    """Store KV and optional IndexPool state in the physical row's storage dtype."""
    if keys is not None:
        assert positions is not None
        positions = positions[..., : slots.numel()]
        coords = positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T
        coords = coords.to(torch.int64).contiguous().view(payload.dtype)
        payload = torch.cat((payload, keys.contiguous().view(payload.dtype), coords), dim=-1)
    rows = pad(payload, (0, cache.shape[-1] - payload.shape[-1]))
    # Padding slots must leave the reserved row zero unchanged.
    rows = torch.where(slots[:, None] >= 0, rows, cache[:1])
    cache.index_copy_(0, slots.long().clamp_min(0), rows)


def write_prefill_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, index_norm=None):
    """Pack quantizer outputs and write them to their unique physical slots."""
    if not slots.numel():
        return
    if HAS_TRITON and cache.device.type == "npu" and cache.is_contiguous():
        if keys is not None:
            assert positions is not None
            positions = positions.to(torch.int64)
            if positions.stride(-1) != 1:
                # A singleton slice can report contiguous with a non-unit stride.
                positions = positions.clone(memory_format=torch.contiguous_format)
        return write_c8_rows(cache, slots, latent, rope, scales, keys, positions, prefill=True, index_norm=index_norm)

    if index_norm is not None:
        weight, inverse = index_norm
        keys = ((keys.float() * inverse[:, None]) * weight).bfloat16()
    payload = pack_c8_components(latent, rope.contiguous(), scales)
    write_packed_cache_rows(cache, slots, payload, keys, positions)
    if index_norm is not None:
        return keys


def gather_prefill_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK scores and the selected 512-wide latent values."""
    rows = gather_c8_rows_torch(cache, block_table, block_size, positions)
    scores = torch.bmm(query.float(), rows.transpose(1, 2))
    return scores, rows[..., :_LATENT].contiguous()


_PAGE_ROWS = 64
_CACHE_ROW_BYTES = 1000


@triton.jit
def _gather_paged_field(
    cache,
    table,
    positions,
    out,
    count,
    per_batch,
    table_stride,
    page_size: tl.constexpr,
    row_words: tl.constexpr,
    first: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, cols)
    pos = tl.load(positions + i, mask=i < count, other=0)
    page = tl.load(table + (i // per_batch) * table_stride + pos // page_size, mask=i < count, other=0)
    slot = page.to(tl.int64) * page_size + pos % page_size
    mask = (i[:, None] < count) & (j[None, :] < width)
    values = tl.load(cache + slot[:, None] * row_words + first + j[None, :], mask=mask, other=0)
    tl.store(out + i[:, None] * width + j[None, :], values, mask=mask)


def gather_paged_field(cache, table, positions, page_size, start, end):
    width = (end - start) // 4
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    if positions.numel():
        _gather_paged_field[(triton.cdiv(positions.numel(), 16),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            page_size,
            cache.shape[-1] // 4,
            start // 4,
            width,
            16,
            triton.next_power_of_2(width),
        )
    return output.view(torch.uint8)


def supports_paged_cache_copy(cache, table, block_size):
    return (
        HAS_TRITON
        and cache.device.type == "npu"
        and is_950()
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.size(-1) == _CACHE_ROW_BYTES
        and cache.storage_offset() % _WORD_BYTES == 0
        and block_size == _PAGE_ROWS
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 1
        and table.is_contiguous()
        and table.device == cache.device
    )


@triton.jit(do_not_specialize=["rows"])
def _copy_paged_cache_lanes(
    cache,
    table,
    output,
    rows,
    PAGE_ROWS: tl.constexpr,
    CACHE_WORDS: tl.constexpr,
    FIRST_WORD: tl.constexpr,
    WORDS: tl.constexpr,
    TILE_WORDS: tl.constexpr,
):
    logical_page = tl.program_id(0)
    physical_page = tl.load(table + logical_page).to(tl.int64)
    in_page = tl.arange(0, PAGE_ROWS)
    logical_row = logical_page * PAGE_ROWS + in_page
    physical_row = physical_page * PAGE_ROWS + in_page
    word = tl.arange(0, TILE_WORDS)
    mask = (logical_row[:, None] < rows) & (word[None, :] < WORDS)
    data = tl.load(cache + physical_row[:, None] * CACHE_WORDS + FIRST_WORD + word[None, :], mask, other=0)
    tl.store(output + logical_row[:, None] * WORDS + word[None, :], data, mask)


def copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes):
    output = torch.empty((rows, row_bytes), device=cache.device, dtype=torch.uint8)
    words = row_bytes // _WORD_BYTES
    _copy_paged_cache_lanes[(triton.cdiv(rows, _PAGE_ROWS),)](
        cache.view(torch.int32),
        table,
        output.view(torch.int32),
        rows,
        _PAGE_ROWS,
        _CACHE_ROW_BYTES // _WORD_BYTES,
        first_byte // _WORD_BYTES,
        words,
        triton.next_power_of_2(words),
        num_warps=1,
    )
    return output


@triton.jit(do_not_specialize=["First", "Past", "Current", "Rows", "Destination", "HistoryIndex"])
def _assemble_index_pool_groups(
    Keys,
    CacheKeys,
    CachePositions,
    BlockTable,
    Raw,
    GroupMap,
    HistoryPositions,
    First,
    Past,
    Current,
    Rows,
    Destination,
    HistoryIndex,
    PAGE_ROWS: tl.constexpr,
    KEY_ROW: tl.constexpr,
    POSITION_ROW: tl.constexpr,
    KEY_START: tl.constexpr,
    POSITION_START: tl.constexpr,
    AXES: tl.constexpr,
    WITH_HISTORY: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    if WITH_HISTORY and tile == 0:
        is_history = row < Past
        token = First + row
        page = tl.load(BlockTable + token // PAGE_ROWS, is_history, other=0).to(tl.int64)
        slot = page * PAGE_ROWS + token % PAGE_ROWS
        history = tl.load(
            CacheKeys + slot[:, None] * KEY_ROW + KEY_START + channel[None, :],
            is_history[:, None],
            other=0,
        )
        current = tl.load(
            Keys + (Current + row[:, None] - Past) * 128 + channel[None, :],
            ((row < Rows) & ~is_history)[:, None],
            other=0,
        )
        key = tl.where(is_history[:, None], history, current)
        first_page = tl.load(BlockTable + First // PAGE_ROWS).to(tl.int64)
        first_slot = first_page * PAGE_ROWS + First % PAGE_ROWS
        axis = tl.arange(0, 1 if AXES == 1 else 4)
        coordinate = tl.load(
            CachePositions + first_slot * POSITION_ROW + POSITION_START + axis,
            axis < AXES,
            other=0,
        )
        tl.store(HistoryPositions + HistoryIndex * AXES + axis, coordinate, axis < AXES)
    else:
        key = tl.load(
            Keys + (Current + row[:, None] - Past) * 128 + channel[None, :],
            row[:, None] < Rows,
            other=0,
        )
    tl.store(Raw + (Destination + row[:, None]) * 128 + channel[None, :], key.to(tl.float32), row[:, None] < Rows)

    group = tile * (TILE // 4) + tl.arange(0, TILE // 4)
    first_row = group * 4
    # Negative entries address the compact history instead of the current batch.
    source = tl.where(first_row < Past, -1 - HistoryIndex, Current + first_row - Past)
    tl.store(GroupMap + Destination // 4 + group, source, first_row < Rows)


def assemble_index_pool_groups(cache, block_table, block_size, key_offset, keys, positions_ndim, segments):
    axes = 1 if positions_ndim == 1 else 3
    total_rows = sum(rows for _, _, _, _, rows in segments)
    history_count = sum(past > 0 for _, _, past, _, _ in segments)
    raw = torch.empty((total_rows, 128), dtype=torch.float32, device=keys.device)
    group_map = torch.empty(total_rows // 4, dtype=torch.int32, device=keys.device)
    history = torch.empty((history_count, axes), dtype=torch.int64, device=keys.device)
    key_cache = cache.view(torch.bfloat16)
    position_cache = cache.view(torch.int64)
    tile = 32
    destination = history_index = 0
    for request, first_token, past, first_new, rows in segments:
        _assemble_index_pool_groups[(triton.cdiv(rows, tile),)](
            keys,
            key_cache,
            position_cache,
            block_table[request],
            raw,
            group_map,
            history,
            first_token,
            past,
            first_new,
            rows,
            destination,
            history_index,
            block_size,
            key_cache.stride(0),
            position_cache.stride(0),
            key_offset // 2,
            (key_offset + 256) // 8,
            axes,
            past > 0,
            tile,
        )
        destination += rows
        history_index += past > 0
    return raw, group_map, history[:, 0] if axes == 1 else history.T


def _pool_key_addresses(cache, block_table, groups, live, block_size, ratio):
    lanes_per_row = INDEX_DIM // ratio
    lane = torch.arange(INDEX_DIM, device=cache.device)
    token = (groups * ratio).masked_fill(~live, 0)
    slot = cache_slots(block_table, block_size, token)
    row_width = cache.shape[-1]
    row = slot[:, None] + lane[None, :] // lanes_per_row
    column = row_width - lanes_per_row + lane % lanes_per_row
    return row * row_width + column


def read_prefill_pool(cache, block_table, groups, block_size, ratio):
    """Read full IndexPool groups from the BF16 lanes at the end of each cache row."""
    lanes_per_row = INDEX_DIM // ratio
    groups_per_page = block_size // ratio
    if (
        ratio == 4
        and 0 < groups <= block_table.numel() * groups_per_page
        and supports_paged_cache_copy(cache, block_table, block_size)
    ):
        row_bytes = lanes_per_row * torch.bfloat16.itemsize
        packed = copy_paged_cache_lanes(cache, block_table, groups * ratio, cache.size(-1) - row_bytes, row_bytes)
        return packed.view(torch.bfloat16).view(groups, INDEX_DIM)
    cache = cache.view(torch.bfloat16)
    pages_to_read = (groups + groups_per_page - 1) // groups_per_page
    page_lanes = cache.view(-1, block_size, cache.shape[-1])[..., -lanes_per_row:]
    pages = page_lanes.index_select(0, block_table[:pages_to_read])
    return pages.reshape(-1, INDEX_DIM)[:groups]


def gather_pool_keys(cache, block_table, groups, live, block_size, ratio):
    """Gather the IndexPool lanes that are spread across each group's rows."""
    cache = cache.view(torch.bfloat16)
    addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
    addresses = addresses.masked_fill(~live[:, None], 0)
    values = cache.flatten().index_select(0, addresses.flatten()).view(-1, INDEX_DIM)
    return values.masked_fill(~live[:, None], 0)


def copy_prefill_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None):
    if not keys.shape[0]:
        return
    if (
        write
        and end_group is None
        and ratio == 4
        and isinstance(first_group, int)
        and first_group >= 0
        and (first_group + keys.shape[0]) * ratio <= block_table.numel() * block_size
        and keys.ndim == 2
        and keys.shape[1] == INDEX_DIM
        and keys.is_contiguous()
        and keys.dtype in (torch.bfloat16, torch.float32)
        and keys.device == cache.device
        and supports_paged_cache_copy(cache, block_table, block_size)
    ):
        copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, write=True)
        return
    groups = torch.arange(keys.shape[0], device=cache.device) + first_group
    live = groups >= 0 if end_group is None else (groups >= 0) & (groups < end_group)
    if write:
        cache = cache.view(torch.bfloat16)
        addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
        # Offset zero is outside the IndexPool lanes, even on a dummy page.
        addresses = addresses.masked_fill(~live[:, None], 0)
        flat = cache.flatten()
        values = torch.where(live[:, None], keys.bfloat16(), flat[:1])
        flat.index_copy_(0, addresses.flatten(), values.flatten())
    else:
        keys.copy_(gather_pool_keys(cache, block_table, groups, live, block_size, ratio))


@triton.jit(do_not_specialize=["first_token"])
def _read_index_history(
    cache,
    table,
    keys,
    positions,
    first_token,
    PAGE_ROWS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    KEY_WORDS: tl.constexpr,
):
    row = tl.program_id(0)
    token = first_token + row
    page = tl.load(table + token // PAGE_ROWS).to(tl.int64)
    slot = page * PAGE_ROWS + token % PAGE_ROWS
    source = cache + slot * ROW_WORDS + KEY_OFFSET
    key = tl.arange(0, KEY_WORDS)
    tl.store(keys + row * KEY_WORDS + key, tl.load(source + key))
    coord = tl.arange(0, 8)
    valid_coord = coord < 6
    coord_words = tl.load(source + KEY_WORDS + coord, valid_coord, other=0)
    tl.store(positions + row * 6 + coord, coord_words, valid_coord)


def read_index_history(cache, table, block_size, first_token, count, key_offset, position_ndim):
    keys = torch.empty((count, 128), dtype=torch.bfloat16, device=cache.device)
    positions = torch.empty((count, 3), dtype=torch.int64, device=cache.device)
    _read_index_history[(count,)](
        cache.view(torch.int32),
        table,
        keys.view(torch.int32),
        positions.view(torch.int32),
        first_token,
        block_size,
        cache.size(1) // 4,
        key_offset // 4,
        64,
    )
    return keys, positions[:, 0] if position_ndim == 1 else positions.T


@triton.jit
def _gather_packed_c8_rows(
    cache,
    table,
    positions,
    output,
    ROWS: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    CACHE_ROW_STRIDE: tl.constexpr,
    CACHE_COLUMN_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_COLUMN_STRIDE: tl.constexpr,
    POSITION_ROW_STRIDE: tl.constexpr,
    POSITION_COLUMN_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FIELD_BYTES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COLUMN_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.arange(0, COLUMN_TILE)
    request = row // ROWS_PER_REQUEST
    offset = row % ROWS_PER_REQUEST
    position = tl.load(
        positions + request * POSITION_ROW_STRIDE + offset * POSITION_COLUMN_STRIDE,
        row < ROWS,
        other=0,
    )
    # Match the caller's clamp before page lookup, including padded candidates.
    position = tl.maximum(position, 0).to(tl.int64)
    page = position // BLOCK_SIZE
    block = tl.load(
        table + request * TABLE_ROW_STRIDE + page * TABLE_COLUMN_STRIDE,
        row < ROWS,
        other=0,
    ).to(tl.int64)
    slot = block * BLOCK_SIZE + position % BLOCK_SIZE
    live = (row[:, None] < ROWS) & (column[None, :] < FIELD_BYTES)
    value = tl.load(
        cache + slot[:, None] * CACHE_ROW_STRIDE + column[None, :] * CACHE_COLUMN_STRIDE,
        live,
        other=0,
    )
    tl.store(output + row[:, None] * FIELD_BYTES + column[None, :], value, live)


def gather_packed_c8_rows(cache, table, block_size, positions):
    """Copy CANN's raw C8 field directly from paged rows into its final layout."""
    batch = 1 if table.ndim == 1 else positions.shape[0]
    selected = positions.reshape(batch, -1)
    output = torch.empty((*positions.shape, C8_ROW_BYTES), device=cache.device, dtype=cache.dtype)
    row_tile = 64
    _gather_packed_c8_rows[(triton.cdiv(selected.numel(), row_tile),)](
        cache,
        table,
        selected,
        output,
        selected.numel(),
        selected.shape[1],
        *cache.stride(),
        0 if table.ndim == 1 else table.stride(0),
        table.stride(-1),
        *selected.stride(),
        block_size,
        C8_ROW_BYTES,
        row_tile,
        triton.next_power_of_2(C8_ROW_BYTES),
        num_warps=4,
    )
    return output


def gather_compact_c8_batch(cache, block_table, block_size, positions, queries_per_request, *, output):
    """Stable-compact each query and read request-specific paged BF16 KV in two launches.

    Retain the single-request reader for unsupported layouts or oversized rows.
    Existing FP32 dequantization and the final BF16 store stay unchanged.
    """

    queries, candidates = positions.shape
    values, mask = output
    if queries_per_request <= 0 or queries % queries_per_request or block_table.ndim != 2:
        raise ValueError("Batched C8 rows require equal query counts and a rank-wide page table")
    batch = queries // queries_per_request
    if block_table.shape[0] != batch:
        raise ValueError("Batched C8 page table does not match the query batch")
    if (
        values.shape != (queries, candidates, _LATENT + _ROPE)
        or mask.shape != (queries, 1, 1, candidates)
        or values.dtype != torch.bfloat16
        or mask.dtype != torch.bool
        or values.device != cache.device
        or mask.device != cache.device
        or not values.is_contiguous()
        or not mask.is_contiguous()
    ):
        raise ValueError("Batched C8 output must be contiguous BF16 KV and a matching boolean mask")
    direct = (
        cache.device.type == "npu"
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.storage_offset() % 4 == 0
        and cache.shape[-1] >= _LATENT + 2 * _ROPE + 4 * (_LATENT // SFA_QSFA_TILE_SIZE)
        and cache.shape[-1] % 4 == 0
        and block_size > 0
        and block_table.dtype in (torch.int32, torch.int64)
        and block_table.device == cache.device
        and positions.device == cache.device
        and positions.dtype in (torch.int32, torch.int64)
        and candidates <= _MAX_COMPACT_CANDIDATES
    )
    if not direct:
        for request in range(batch):
            slots = slice(request * queries_per_request, (request + 1) * queries_per_request)
            gather_compact_c8_packed_rows(
                cache,
                block_table[request],
                block_size,
                positions[slots],
                output=PackedC8KV(values[slots], mask[slots]),
            )
        return PackedC8KV(values, mask)
    contiguous = positions.contiguous()
    packed = torch.empty_like(contiguous)
    if queries and candidates:
        _compact_c8_positions_and_mask[(queries,)](
            contiguous,
            packed,
            mask,
            candidates,
            contiguous.stride(0),
            triton.next_power_of_2(candidates),
            num_warps=1,
        )
        _read_c8_rows[(triton.cdiv(packed.numel(), _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            packed,
            values,
            packed.numel(),
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            block_table.stride(0),
            block_table.stride(1),
            queries_per_request * candidates,
            num_warps=1,
            enable_fp_fusion=False,
            enable_graph_optimize=False,
        )
    return PackedC8KV(values, mask)
