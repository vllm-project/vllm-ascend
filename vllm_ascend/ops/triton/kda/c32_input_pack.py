# SPDX-License-Identifier: Apache-2.0
"""Prepare dense C32 inputs from token-strided KDA projection views."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "q_stride", "k_stride", "v_stride", "gate_stride", "beta_stride"])
def _pack_c32(
    q, k, v, gate, beta, row_indices,
    q_out, k_out, v_out, gate_out, beta_out,
    tokens, q_stride, k_stride, v_stride, gate_stride, beta_stride,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr, REMAP: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channels = tl.arange(0, WIDTH)
    mask = rows[:, None] < tokens
    dense = rows[:, None] * WIDTH + channels[None, :]
    source = tl.load(row_indices + rows, rows < tokens, other=0) if REMAP else rows

    q_row = tl.load(q + source[:, None] * q_stride + channels[None, :], mask, other=0)
    tl.store(q_out + dense, q_row, mask)
    k_row = tl.load(k + source[:, None] * k_stride + channels[None, :], mask, other=0)
    tl.store(k_out + dense, k_row, mask)
    v_row = tl.load(v + source[:, None] * v_stride + channels[None, :], mask, other=0)
    tl.store(v_out + dense, v_row, mask)
    gate_row = tl.load(gate + source[:, None] * gate_stride + channels[None, :], mask, other=0)
    tl.store(gate_out + dense, gate_row.to(tl.float32), mask)

    heads = tl.arange(0, HEADS)
    beta_row = tl.load(beta + source[:, None] * beta_stride + heads[None, :], mask, other=0)
    tl.store(beta_out + rows[:, None] * HEADS + heads[None, :], beta_row.to(tl.float32), mask)


def pack_c32_inputs(q, k, v, raw_gate, raw_beta, row_indices=None):
    """Keep the original adapter for inputs outside the fused layout contract."""
    vectors = (q, k, v, raw_gate)
    layout_supported = (
        q.device.type == "npu"
        and q.ndim == 4
        and q.shape[0] == 1
        and (q.shape[1] >= 128 or row_indices is not None)
        and q.shape[2] in (4, 8)
        and q.shape[3] == 128
        and all(x.shape == q.shape and x.stride()[2:] == (128, 1) and x.device == q.device for x in vectors)
        and raw_beta.shape == q.shape[:3]
        and raw_beta.stride(-1) == 1
        and raw_beta.device == q.device
    )
    already_packed = (
        all(x.is_contiguous() for x in vectors)
        and raw_beta.is_contiguous()
        and raw_gate.dtype == raw_beta.dtype == torch.float32
    )
    if not layout_supported or (already_packed and row_indices is None):
        if row_indices is not None:
            q, k, v, raw_gate, raw_beta = (x.index_select(1, row_indices) for x in (*vectors, raw_beta))
        return q.contiguous(), k.contiguous(), v.contiguous(), raw_gate.float().contiguous(), raw_beta.float().contiguous()

    _, tokens, heads, dim = q.shape
    if row_indices is not None:
        assert row_indices.device == q.device and row_indices.is_contiguous()
        tokens = row_indices.numel()
    shape = (1, tokens, heads, dim)
    q_out, k_out, v_out = (torch.empty(shape, dtype=x.dtype, device=x.device) for x in vectors[:3])
    gate_out = torch.empty(shape, dtype=torch.float32, device=q.device)
    beta_out = torch.empty(shape[:3], dtype=torch.float32, device=q.device)
    rows = 8 if heads == 4 else 4
    _pack_c32[(triton.cdiv(tokens, rows),)](
        *vectors, raw_beta, row_indices if row_indices is not None else raw_beta,
        q_out, k_out, v_out, gate_out, beta_out,
        tokens, *(x.stride(1) for x in (*vectors, raw_beta)),
        HEADS=heads, WIDTH=heads * dim, ROWS=rows, REMAP=row_indices is not None,
    )
    return q_out, k_out, v_out, gate_out, beta_out
