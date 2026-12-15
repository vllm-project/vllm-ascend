# SPDX-License-Identifier: Apache-2.0
"""Write KDA's gated RMSNorm in the PCP ReduceScatter row order."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["source_tokens", "output_tokens", "eps"])
def _norm_pack(
    x,
    gate,
    weight,
    indices,
    output,
    source_tokens,
    output_tokens,
    eps,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channels = tl.arange(0, DIM)
    tokens = rows // HEADS
    valid = tokens < output_tokens
    source = tl.load(indices + tokens, valid, other=0).to(tl.int32)
    source = tl.where(source < 0, source + source_tokens, source)
    source_rows = source * HEADS + rows % HEADS
    offsets = source_rows[:, None] * DIM + channels[None, :]
    values = tl.load(x + offsets, valid[:, None], other=0).to(tl.float32)
    gates = tl.load(gate + offsets, valid[:, None], other=0).to(tl.float32)
    weights = tl.load(weight + channels).to(tl.float32)
    variance = tl.sum(values * values, axis=1) / DIM
    normalized = values * (1 / tl.sqrt(variance + eps))[:, None]
    result = normalized * weights[None, :] * tl.sigmoid(gates)
    tl.store(output + rows[:, None] * DIM + channels[None, :], result, valid[:, None])


def packed_gated_rms_norm(x, gate, weight, indices, eps):
    """Normalize contiguous [1,T,H,D] and [T,H,D] from the GLM KDA prefill path."""
    _, tokens, heads, dim = x.shape
    assert gate.shape == (tokens, heads, dim) and dim == 128
    assert x.is_contiguous() and gate.is_contiguous() and weight.is_contiguous() and indices.is_contiguous()
    out = torch.empty((indices.numel(), heads * dim), dtype=x.dtype, device=x.device)
    if indices.numel():
        tile = 32
        _norm_pack[(triton.cdiv(indices.numel() * heads, tile),)](
            x,
            gate,
            weight,
            indices,
            out,
            tokens,
            indices.numel(),
            eps,
            HEADS=heads,
            DIM=dim,
            TILE=tile,
        )
    return out
