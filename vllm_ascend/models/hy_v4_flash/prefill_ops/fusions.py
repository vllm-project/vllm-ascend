# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash Prefill attention fusions."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

from ..attention_ops import build_mla_logits as _build_window_logits
from ..attention_ops import logical_positions, reuse_prefill_metadata
from .engram import (
    apply_lookup_norm as apply_lookup_norm,
    engram_batched_dots as engram_batched_dots,
    engram_gate_epilogue as engram_gate_epilogue,
    engram_gate_residual as engram_gate_residual,
    engram_gates as engram_gates,
    engram_normalized_dot as engram_normalized_dot,
    engram_residual as engram_residual,
    engram_value_inverse as engram_value_inverse,
    gate_dot as gate_dot,
    gate_value_inverse as gate_value_inverse,
)
from .moe import mask_local_experts as mask_local_experts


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
def _split_rope_projection(projection, main, rotary, rows, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    q_tile = heads * 8
    kv_tile = 8
    _pack_attention_projections[(triton.cdiv(rows, kv_tile), 2)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        heads,
        nope_dim,
        latent_dim,
        rope_dim,
        q_tile,
        kv_tile,
    )
    return q_nope, q_pe, latent, k_pe


def build_mla_logits(scores, candidates, sink, scale):
    """Build FP32 logits with the learned sink in the last column."""
    logits = (scores.float() * scale).masked_fill(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(scores.shape[0], -1, -1)
    return torch.cat((logits, sink_logits), dim=-1)


def gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply BF16 sigmoid and multiplication before CANN's MXFP8 quantizer."""
    product = value * gate_logits.sigmoid()
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        product, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
    )
    return quantized, scale.view(torch.uint8)


# Bound the live QK/PV intermediates to four existing attention chunks.
_SOFTMAX_BATCH_CHUNKS = 4
_MAX_GATHER_BYTES = 72 * 1024 * 1024


def _window_geometry(device, first, rows, history_start, width, group_rows):
    def build():
        positions = logical_positions(first, first + rows, device)
        offsets = torch.arange(1 - width, 1, device=device)
        selected = (positions[:, None] + offsets).clamp_min(-1)
        indices = selected - history_start if history_start else selected
        indices = indices.clamp_min(0).flatten()
        return tuple(zip(selected.split(group_rows), indices.split(group_rows * width)))

    return reuse_prefill_metadata(device, ("early_swa", first, rows, history_start, width, group_rows), build)


def attend_window_chunks(query, keys, first, history_start, width, sink, scale, latent_dim, chunk, dtype):
    """Keep each QK/PV matrix size and batch the independent softmax rows."""
    rows, heads, dim = query.shape
    keys = keys.float()
    chunk_bytes = chunk * width * dim * keys.element_size()
    group_chunks = min(_SOFTMAX_BATCH_CHUNKS, max(1, _MAX_GATHER_BYTES // chunk_bytes))
    group_rows = group_chunks * chunk
    geometry = _window_geometry(query.device, first, rows, history_start, width, group_rows)
    for group, (selected, indices) in enumerate(geometry):
        first_row = group * group_rows
        count = selected.size(0)
        gathered = keys.index_select(0, indices).view(count, width, dim)
        scores = torch.empty((count, heads, width), dtype=torch.float32, device=query.device)
        key_chunks = gathered.split(chunk)
        for j, (score_rows, selected_kv) in enumerate(zip(scores.split(chunk), key_chunks)):
            offset = j * chunk
            q = query[first_row + offset : first_row + offset + score_rows.size(0)]
            torch.bmm(q, selected_kv.transpose(1, 2), out=score_rows)
        logits = _build_window_logits(scores, selected, sink, scale)
        probabilities = logits.softmax(dim=-1)
        for j, selected_kv in enumerate(key_chunks):
            offset = j * chunk
            probs = probabilities[offset : offset + selected_kv.size(0), :, :-1]
            context = torch.bmm(probs, selected_kv[..., :latent_dim]).to(dtype)
            yield first_row + offset, context
