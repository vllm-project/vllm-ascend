# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash Prefill attention fusions."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

from .attention_ops import build_mla_logits as _build_window_logits
from .attention_ops import logical_positions, reuse_prefill_metadata
from .cache import gather_c8_rows_torch as gather_c8_rows
from .cache import gather_prefill_c8_qk as gather_c8_qk
from .cache import write_prefill_c8_rows as write_c8_rows
from .indexer_prefill import copy_pool_keys, encode_indexpool_fp8, read_prefill_pool

__all__ = [
    "build_mla_logits",
    "gather_c8_qk",
    "gather_c8_rows",
    "write_c8_rows",
    "copy_pool_keys",
    "read_prefill_pool",
    "encode_indexpool_fp8",
    "gate_dynamic_mx_quant",
    "attend_window_chunks",
    "pack_attention_projections",
]


@triton.jit
def _split_rope_projection(
    projection, main, rotary, rows, program, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr
):
    row = program * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows", "q_programs"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    q_programs,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < q_programs:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, program, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, program - q_programs, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    kv_tile = 8
    # Keep each Q tile at most as large as the 16-head path.
    q_tile = min(triton.next_power_of_2(heads), 16) * kv_tile
    q_programs = triton.cdiv(rows * heads, q_tile)
    _pack_attention_projections[(q_programs + triton.cdiv(rows, kv_tile),)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        q_programs,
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
