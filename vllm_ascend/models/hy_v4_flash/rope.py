# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 rotary positions, factors and input layouts."""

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
