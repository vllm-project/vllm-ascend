# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 rotary positions, factors and input layouts."""

from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def has_prefill_rope_row(linear, req, is_prefill):
    if linear is not None:
        is_prefill = is_prefill & (tl.load(linear + req) == 0)
    return is_prefill


@triton.jit
def prefill_rope_position(row, absolute, delta, mask, use_table):
    if use_table:
        pos = tl.load(row + tl.maximum(absolute, 0), mask=mask, other=0).to(tl.int64)
    else:
        pos = absolute.to(tl.int64) + delta
    return pos


@triton.jit
def _prepare_hy4_rope_positions(
    positions,
    table,
    deltas,
    linear,
    mapping,
    starts,
    prefill_lens,
    input_positions,
    DIMS: tl.constexpr,
    STRIDE: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    req = tl.load(mapping + batch)
    first = tl.load(starts + batch)
    end = tl.load(starts + batch + 1)
    first_position = tl.load(input_positions + first, mask=first < end, other=0)
    delta = tl.load(deltas + req)
    use_table = has_prefill_rope_row(linear, req, first_position < tl.load(prefill_lens + req))
    row = table + req.to(tl.int64) * DIMS * ROW
    for offset in range(0, end - first, BLOCK):
        lane = offset + tl.arange(0, BLOCK)
        mask = first + lane < end
        absolute = tl.load(input_positions + first + lane, mask=mask, other=0)
        for dim in tl.static_range(DIMS):
            pos = prefill_rope_position(row + dim * ROW, absolute, delta, mask, use_table)
            tl.store(positions + dim * STRIDE + first + lane, pos, mask)


class Hy4PrefillRopeState:
    """Preserve the upstream RoPE buffers and omit position writes for text requests."""

    def __init__(self, base):
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self._base = base
        self.prefill_linear = UvaBackedTensor(base.max_num_reqs, dtype=torch.int32)
        self._linear_dirty = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
        # The model state has already filtered out prompt_embeds passthrough features.
        linear = not mm_features and not position_delta
        self._set_linear(req_idx, linear)
        if not linear:
            self._base.init_prefill_positions(
                req_idx, model, prefill_token_ids, mm_features, position_delta=position_delta
            )
        else:
            self.prefill_delta.np[req_idx] = 0

    def apply_staged_writes(self):
        self._base.apply_staged_writes()
        if self._linear_dirty:
            self.prefill_linear.copy_to_uva()
            self._linear_dirty = False

    def _set_linear(self, req_idx, linear):
        if self.prefill_linear.np[req_idx] != linear:
            self.prefill_linear.np[req_idx] = linear
            self._linear_dirty = True

    def read_prefill_positions(self, req_idx, length):
        if self.prefill_linear.np[req_idx]:
            pos = torch.arange(length, dtype=self.prefill_positions.dtype, device=self.device)
            return pos.expand(self.num_dims, -1)
        return self._base.read_prefill_positions(req_idx, length)

    def update_prefill_positions(self, req_idx, positions, delta):
        self._base.update_prefill_positions(req_idx, positions, delta)
        self._set_linear(req_idx, False)

    def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
        _prepare_hy4_rope_positions[(idx_mapping.shape[0],)](
            self.positions,
            self.prefill_positions.gpu,
            self.prefill_delta.gpu,
            self.prefill_linear.gpu,
            idx_mapping,
            query_start_loc,
            prefill_lens,
            input_positions,
            DIMS=self.num_dims,
            STRIDE=self.positions.stride(0),
            ROW=self.max_model_len,
            BLOCK=1024,
        )


@triton.jit(do_not_specialize=["rows"])
def _gather_mrope_factors(
    cache,
    positions,
    cosine,
    sine,
    rows,
    POS_SIZE: tl.constexpr,
    POS_AXIS: tl.constexpr,
    POS_ROW: tl.constexpr,
    HEIGHT_BITS: tl.constexpr,
    WIDTH_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 64)
    channel = lane // 2
    hbits = tl.full((), HEIGHT_BITS, tl.uint32)
    wbits = tl.full((), WIDTH_BITS, tl.uint32)
    axis = ((hbits >> channel) & 1) + 2 * ((wbits >> channel) & 1)
    position = tl.load(positions + axis[None, :] * POS_AXIS + row[:, None] * POS_ROW, row[:, None] < rows, other=0)
    position = tl.where(position < 0, position + POS_SIZE, position).to(tl.int32)
    index = position * 64 + channel[None, :]
    cos = tl.load(cache + index, row[:, None] < rows, other=0)
    sin = tl.load(cache + index + 32, row[:, None] < rows, other=0)
    offset = row[:, None] * 64 + lane[None, :]
    tl.store(cosine + offset, cos, row[:, None] < rows)
    tl.store(sine + offset, sin, row[:, None] < rows)


def mrope_channel_bits(section):
    return tuple(sum(1 << col for col in range(32) if col % 3 == axis and col < section[axis] * 3) for axis in (1, 2))


def gather_mrope_factors(cache, positions, channel_bits):
    rows = positions.shape[1]
    cosine = torch.empty((1, rows, 1, 64), dtype=cache.dtype, device=cache.device)
    sine = torch.empty_like(cosine)
    block = 16
    _gather_mrope_factors[(triton.cdiv(rows, block),)](
        cache,
        positions,
        cosine,
        sine,
        rows,
        cache.shape[0],
        *positions.stride(),
        *channel_bits,
        block,
    )
    return cosine, sine


@triton.jit
def _pack_rope_inputs(
    even,
    odd,
    cos,
    sin,
    packed,
    packed_cos,
    packed_sin,
    count,
    heads: tl.constexpr,
    half: tl.constexpr,
    even_row: tl.constexpr,
    even_head: tl.constexpr,
    even_col: tl.constexpr,
    odd_row: tl.constexpr,
    odd_head: tl.constexpr,
    odd_col: tl.constexpr,
    cos_row: tl.constexpr,
    cos_col: tl.constexpr,
    sin_row: tl.constexpr,
    sin_col: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    live = i < count
    col = i % (2 * half)
    head = (i // (2 * half)) % heads
    row = i // (heads * 2 * half)
    lane = col % half
    a = tl.load(even + row * even_row + head * even_head + lane * even_col, live & (col < half), 0)
    b = tl.load(odd + row * odd_row + head * odd_head + lane * odd_col, live & (col >= half), 0)
    tl.store(packed + i, tl.where(col < half, a, b), live)
    c = tl.load(cos + row * cos_row + lane * cos_col, live & (head == 0), 0)
    s = tl.load(sin + row * sin_row + lane * sin_col, live & (head == 0), 0)
    tl.store(packed_cos + row * (2 * half) + col, c, live & (head == 0))
    tl.store(packed_sin + row * (2 * half) + col, s, live & (head == 0))


def pack_rope_inputs(even, odd, cos, sin):
    """Return the same three FP32 concatenations, or None for fallback."""
    if (
        even.device.type != "npu"
        or even.ndim not in (2, 3)
        or odd.shape != even.shape
        or not even.shape[-1]
        or any(t.dtype != torch.float32 or t.device != even.device for t in (even, odd, cos, sin))
    ):
        return None
    rows, half = even.shape[0], even.shape[-1]
    heads = even.shape[1] if even.ndim == 3 else 1
    if not heads:
        return None
    factor_shape = (rows, 1, half) if even.ndim == 3 else (rows, half)
    if cos.shape != factor_shape or sin.shape != factor_shape:
        return None
    packed = torch.empty((*even.shape[:-1], 2 * half), dtype=even.dtype, device=even.device)
    packed_cos = torch.empty((rows, 1, 1, 2 * half), dtype=cos.dtype, device=cos.device)
    packed_sin = torch.empty_like(packed_cos)
    if packed.numel():
        _pack_rope_inputs[(triton.cdiv(packed.numel(), 256),)](
            even,
            odd,
            cos,
            sin,
            packed,
            packed_cos,
            packed_sin,
            packed.numel(),
            heads,
            half,
            even.stride(0),
            even.stride(1) if even.ndim == 3 else 0,
            even.stride(-1),
            odd.stride(0),
            odd.stride(1) if odd.ndim == 3 else 0,
            odd.stride(-1),
            cos.stride(0),
            cos.stride(-1),
            sin.stride(0),
            sin.stride(-1),
            256,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return packed, packed_cos, packed_sin


@lru_cache(maxsize=32)
def rope_constants(device, stream, theta, rotary_dim, sections, interleaved):
    frequency = theta ** (-torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    if sections and interleaved:
        channels = torch.arange(rotary_dim // 2, device=device)
        height = (channels % 3 == 1) & (channels < sections[1] * 3)
        width = (channels % 3 == 2) & (channels < sections[2] * 3)
        return frequency, height, width
    return frequency, None, None


def _make_factors(positions, theta, rotary_dim, sections, interleaved, stream):
    frequency, height, width = rope_constants(positions.device, stream, theta, rotary_dim, sections, interleaved)
    phase = positions.float().unsqueeze(-1) * frequency
    if positions.ndim == 2:
        if interleaved:
            phase = torch.where(width, phase[2], torch.where(height, phase[1], phase[0]))
        else:
            phase = torch.cat([part[axis] for axis, part in enumerate(phase.split(sections, dim=-1))], dim=-1)
    return phase.cos(), phase.sin()


@triton.jit(do_not_specialize=["rows"])
def _index_pool_rope_phase(
    positions,
    frequency,
    phase,
    rows,
    ROW_STRIDE: tl.constexpr,
    AXIS_STRIDE: tl.constexpr,
    HEIGHT_LIMIT: tl.constexpr,
    WIDTH_LIMIT: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, 32)
    axis = tl.where((col % 3 == 2) & (col < WIDTH_LIMIT), 2, tl.where((col % 3 == 1) & (col < HEIGHT_LIMIT), 1, 0))
    position = tl.load(
        positions + row[:, None] * ROW_STRIDE + axis[None, :] * AXIS_STRIDE,
        row[:, None] < rows,
        other=0,
    ).to(tl.float32)
    inverse = tl.load(frequency + col)
    tl.store(phase + row[:, None] * 32 + col[None, :], position * inverse[None, :], row[:, None] < rows)


def make_indexpool_rope_factors(positions, theta, rotary_dim, sections, interleaved, stream):
    if (
        positions.device.type != "npu"
        or positions.dtype not in (torch.int32, torch.int64)
        or rotary_dim != 64
        or not 0 < positions.shape[-1] <= 4096
        or not (positions.ndim == 2 and positions.shape[0] == 3 and interleaved and sections)
    ):
        return _make_factors(positions, theta, rotary_dim, sections, interleaved, stream)
    frequency = rope_constants(positions.device, stream, theta, rotary_dim, sections, interleaved)[0]
    rows = positions.shape[-1]
    phase = torch.empty((rows, 32), dtype=torch.float32, device=positions.device)
    tile = 32
    _index_pool_rope_phase[(triton.cdiv(rows, tile),)](
        positions,
        frequency,
        phase,
        rows,
        positions.stride(-1),
        positions.stride(0),
        sections[1] * 3,
        sections[2] * 3,
        tile,
    )
    return phase.cos(), phase.sin()


@triton.jit(do_not_specialize=["Rows", "Start"])
def _index_pool_rotate_rows(
    Vectors,
    Cos,
    Sin,
    Out,
    Rows,
    Heads: tl.constexpr,
    Start,
    Step: tl.constexpr,
    Block: tl.constexpr,
    GroupMap,
    HistoryCos,
    HistorySin,
    MAPPED: tl.constexpr,
    WITH_HISTORY: tl.constexpr,
    NormWeight,
    NormInverse,
    APPLY_NORM: tl.constexpr,
):
    row = tl.program_id(0) * Block + tl.arange(0, Block)
    col = tl.arange(0, 64)
    angle = tl.arange(0, 32)
    base = row[:, None] * 128
    mask = row[:, None] < Rows
    rope = tl.load(Vectors + base + 64 + col[None, :], mask, other=0).to(tl.float32)
    if APPLY_NORM:
        inverse = tl.load(NormInverse + row, row < Rows, other=0)
        rotary_weight = tl.load(NormWeight + 64 + col)
        rope = (rope * inverse[:, None]) * rotary_weight[None, :]
        rope = tl.cast(rope, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    even, odd = tl.split(tl.reshape(rope, (Block, 32, 2)))
    if MAPPED:
        pos = tl.load(GroupMap + row, row < Rows, other=0)
    else:
        pos = Start + row // Heads * Step
    offset = pos[:, None] * 32 + angle[None, :]
    if WITH_HISTORY:
        is_history = pos[:, None] < 0
        history_offset = (-1 - pos[:, None]) * 32 + angle[None, :]
        cos = tl.load(Cos + offset, mask & ~is_history, other=0)
        sin = tl.load(Sin + offset, mask & ~is_history, other=0)
        old_cos = tl.load(HistoryCos + history_offset, mask & is_history, other=0)
        old_sin = tl.load(HistorySin + history_offset, mask & is_history, other=0)
        cos = tl.where(is_history, old_cos, cos)
        sin = tl.where(is_history, old_sin, sin)
    else:
        cos = tl.load(Cos + offset, mask, other=0)
        sin = tl.load(Sin + offset, mask, other=0)
    even_rotated = even * cos - odd * sin
    odd_rotated = odd * cos + even * sin
    nope = tl.load(Vectors + base + col[None, :], mask, other=0)
    if APPLY_NORM:
        nope_weight = tl.load(NormWeight + col)
        nope = (nope * inverse[:, None]) * nope_weight[None, :]
    tl.store(Out + base + col[None, :], nope, mask)
    tl.store(Out + base + 64 + angle[None, :], even_rotated, mask)
    tl.store(Out + base + 96 + angle[None, :], odd_rotated, mask)


def apply_indexpool_rope_factors(
    vectors, factors, start=0, step=1, *, group_map=None, history_factors=None, normalization=None
):
    out = torch.empty_like(vectors) if normalization is None else torch.empty_like(vectors, dtype=torch.bfloat16)
    heads = vectors.shape[1] if vectors.ndim == 3 else 1
    rows = vectors.shape[0] * heads
    block = 128 if rows >= 32768 else 32
    _index_pool_rotate_rows[(triton.cdiv(rows, block),)](
        vectors,
        *factors,
        out,
        rows,
        heads,
        start,
        step,
        block,
        vectors if group_map is None else group_map,
        *(factors if history_factors is None else history_factors),
        group_map is not None,
        history_factors is not None,
        *(normalization if normalization is not None else (vectors, vectors)),
        normalization is not None,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _pack_decode_rotary_inputs(
    query,
    key,
    query_out,
    key_out,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_COL: tl.constexpr,
    K_ROW: tl.constexpr,
    K_COL: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    col = tl.arange(0, WIDTH)
    value = tl.load(
        query + row * Q_ROW + head[:, None] * Q_HEAD + col[None, :] * Q_COL,
        head[:, None] < HEADS,
        other=0,
    )
    tl.store(
        query_out + row * HEADS * WIDTH + head[:, None] * WIDTH + col[None, :],
        value,
        head[:, None] < HEADS,
    )
    if tl.program_id(1) == 0:
        key_value = tl.load(key + row * K_ROW + col * K_COL)
        tl.store(key_out + row * WIDTH + col, key_value)


def pack_decode_rotary_inputs(query, key):
    """Pack the two BF16 rotary views without changing either projection or norm.

    The Prefill projection packer also copies the non-rotary and latent fields.
    Decode keeps those original views, including the RMSNorm input strides,
    and only combines its two existing contiguous copies into one launch.
    Already-contiguous views retain the original no-copy path and its strides
    and aliases, including singleton rows.
    """
    if (
        query.device.type != "npu"
        or query.ndim != 3
        or key.ndim != 2
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or key.device != query.device
        or query.is_contiguous()
        or key.is_contiguous()
        or query.shape[0] == 0
        or not 0 < query.shape[1] <= _DECODE_ROTARY_MAX_HEADS
        or query.shape[2] != _DECODE_ROTARY_WIDTH
        or key.shape != (query.shape[0], _DECODE_ROTARY_WIDTH)
    ):
        return None
    rows, heads, width = query.shape
    query_out = query.new_empty((rows, heads * width))
    key_out = key.new_empty((rows, width))
    _pack_decode_rotary_inputs[(rows, triton.cdiv(heads, _DECODE_ROTARY_HEAD_BLOCK))](
        query,
        key,
        query_out,
        key_out,
        rows,
        heads,
        width,
        *query.stride(),
        *key.stride(),
        _DECODE_ROTARY_HEAD_BLOCK,
    )
    return query_out, key_out


def pack_indexpool_rope_output(nope, rotary):
    """Write both fields to their final layout with native copy/cast semantics.

    native_indexpool_rope supplies non-rotary and rotated fields;
    the original vector dtype is owned by nope. Keep native conversion when
    copying the FP32 rotary result into the final output's rotary slice.
    """
    prefix_width = nope.shape[-1]
    output = nope.new_empty((*nope.shape[:-1], prefix_width + rotary.shape[-1]))
    output[..., :prefix_width].copy_(nope)
    output[..., prefix_width:].copy_(rotary)
    return output


_DECODE_ROTARY_WIDTH = 64
_DECODE_ROTARY_MAX_HEADS = 128
_DECODE_ROTARY_HEAD_BLOCK = 32
