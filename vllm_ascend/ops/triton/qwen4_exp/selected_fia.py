# SPDX-License-Identifier: Apache-2.0
"""Gather selected Qwen4 KV rows and compute attention with FIA."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton


def _selected_tokens(packed, requests, positions, lengths):
    req = requests.long().clamp(0, lengths.shape[0] - 1)
    visible = torch.minimum(positions + 1, lengths[req]).unsqueeze(-1)
    groups, tail = packed[:, :-3], packed[:, -3:]
    tail_valid = (tail >= 0) & (tail < visible)
    tail_end = torch.where(tail_valid, tail + 1, 0).amax(dim=1, keepdim=True)
    group_end = torch.where(tail_end > 0, tail_end, visible) // 4
    offsets = torch.arange(4, device=packed.device, dtype=packed.dtype)
    groups = torch.where((groups >= 0) & (groups < group_end), groups, -1)
    expanded = (groups.unsqueeze(-1) * 4 + offsets).flatten(1)
    tokens = torch.cat((expanded, torch.where(tail_valid, tail, -1)), dim=1)
    # Adjacent equal IDs can then be excluded before the softmax.
    return torch.sort(tokens, dim=1).values.contiguous()


@triton.jit
def _gather_selected(
    K,
    V,
    TOK,
    REQ,
    TABLE,
    OK,
    OV,
    MASK,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    K3: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    V3: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE: tl.constexpr,
    NREQ: tl.constexpr,
    NCOL: tl.constexpr,
    WIDTH: tl.constexpr,
    PAD: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    row, head = tl.program_id(1), tl.program_id(2)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    dims = tl.arange(0, DIM)
    req = tl.load(REQ + row)
    token = tl.load(TOK + row * WIDTH + col, col < WIDTH, other=-1)
    prev = tl.load(TOK + row * WIDTH + tl.maximum(col - 1, 0), (col > 0) & (col < WIDTH), other=-1)
    valid = (req >= 0) & (req < NREQ) & (token >= 0) & (token != prev) & (token // PAGE < NCOL)
    logical = tl.where(valid, token, 0)
    safe_req = tl.where((req >= 0) & (req < NREQ), req, 0)
    page = tl.load(TABLE + safe_req * T0 + (logical // PAGE) * T1, valid, other=-1)
    valid &= (page >= 0) & (page < PAGES)
    page = tl.where(valid, page, 0).to(tl.int64)
    slot = logical % PAGE
    k = tl.load(K + (page * K0 + slot * K1 + head * K2)[:, None] + dims[None, :] * K3, valid[:, None], 0.0)
    v = tl.load(V + (page * V0 + slot * V1 + head * V2)[:, None] + dims[None, :] * V3, valid[:, None], 0.0)
    dest = (((row * HEADS + head) * PAD + col) * DIM)[:, None] + dims[None, :]
    tl.store(OK + dest, k)
    tl.store(OV + dest, v)
    if head == 0:
        tl.store(MASK + row * PAD + col, ~valid)


def selected_fia(query, key, value, packed, table, requests, positions, lengths, output):
    """Bound scratch by the indexer's token budget even for million-token block tables."""
    rows, heads, dim = query.shape
    pages, page_size, kv_heads, _ = key.shape
    # Two BF16 K/V buffers take about 32 MiB for 8 rows at the official 2048-token budget.
    for start in range(0, rows, 8):
        span = slice(start, min(start + 8, rows))
        req = requests[span].contiguous()
        tokens = _selected_tokens(packed[span], req, positions[span], lengths)
        batch, width = tokens.shape
        pad = triton.cdiv(width, 16) * 16
        keys = torch.empty((batch, kv_heads, pad, dim), device=key.device, dtype=key.dtype)
        values = torch.empty_like(keys)
        mask = torch.empty((batch, 1, 1, pad), device=key.device, dtype=torch.bool)
        _gather_selected[(pad // 16, batch, kv_heads)](
            key,
            value,
            tokens,
            req,
            table,
            keys,
            values,
            mask,
            *key.stride(),
            *value.stride(),
            *table.stride(),
            pages,
            page_size,
            *table.shape,
            width,
            pad,
            kv_heads,
            dim,
            16,
        )
        result = torch_npu.npu_fused_infer_attention_score(
            query[span].unsqueeze(2).contiguous(),
            keys,
            values,
            num_heads=heads,
            num_key_value_heads=kv_heads,
            input_layout="BNSD",
            atten_mask=mask,
            sparse_mode=0,
            scale=dim**-0.5,
        )[0]
        output[span].copy_(torch.where(mask.all(-1).reshape(batch, 1, 1), 0, result.squeeze(2)))
    return output
