# SPDX-License-Identifier: Apache-2.0
"""Single-request QSA using CANN fused attention and a compact paged KV view."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_pages(
    K,
    V,
    TABLE,
    LENGTH,
    OUT_K,
    OUT_V,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    K3: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    V3: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    CAP: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each aligned tile maps to one physical page. Validate it before forming K/V addresses.
    tl.static_assert(PAGE % TILE == 0)
    tile_start = tl.program_id(0) * TILE
    pos = tile_start + tl.arange(0, TILE)
    h = tl.program_id(1)
    dim = tl.arange(0, D)
    # Descriptor cache pages for different layers can be interleaved in one pool.
    page = tl.load(TABLE + tile_start // PAGE)
    valid_page = (page >= 0) & (page < PAGES)
    safe_page = tl.where(valid_page, page, 0).to(tl.int64)
    active = valid_page & (pos < tl.load(LENGTH))
    slot = pos % PAGE
    k_base = safe_page * K0 + slot * K1 + h * K2
    v_base = safe_page * V0 + slot * V1 + h * V2
    key = tl.load(K + k_base[:, None] + dim[None, :] * K3, active[:, None], other=0.0)
    val = tl.load(V + v_base[:, None] + dim[None, :] * V3, active[:, None], other=0.0)
    dst = ((h * CAP + pos) * D)[:, None] + dim[None, :]
    tl.store(OUT_K + dst, key)
    tl.store(OUT_V + dst, val)


def fused_qsa(query, key, value, packed, table, requests, positions, lengths, output, cap):
    """Expand only the group mask per query. K/V are read once for this request."""
    rows, heads, dim = query.shape
    num_pages, page_size, kv_heads, _ = key.shape
    cap = min(table.shape[1], (max(1, cap) + page_size - 1) // page_size) * page_size
    keys = torch.empty((1, kv_heads, cap, dim), dtype=key.dtype, device=key.device)
    values = torch.empty_like(keys)
    _gather_pages[(cap // 16, kv_heads)](
        key,
        value,
        table[0].contiguous(),
        lengths,
        keys,
        values,
        *key.stride(),
        *value.stride(),
        page_size,
        num_pages,
        cap,
        dim,
        16,
    )
    visible = torch.minimum(positions + 1, lengths[:1]).reshape(rows, 1)
    tail = packed[:, -3:]
    tvalid = (tail >= 0) & (tail < visible) & (tail < cap)
    tail_end = torch.where(tvalid, tail + 1, 0).amax(1, keepdim=True)
    group_end = torch.where(tail_end > 0, tail_end, visible) // 4
    groups = packed[:, :-3]
    gvalid = (groups >= 0) & (groups < group_end) & (groups < cap // 4)
    # Invalid IDs write to the last column, which is excluded from attention.
    group_mask = torch.zeros((rows, cap // 4 + 1), dtype=torch.int32, device=query.device)
    group_mask.scatter_(1, torch.where(gvalid, groups, cap // 4).long(), 1)
    tail_mask = torch.zeros((rows, cap + 1), dtype=torch.int32, device=query.device)
    tail_mask.scatter_(1, torch.where(tvalid, tail, cap).long(), 1)
    valid_pages = (table[0, : cap // page_size] >= 0) & (table[0, : cap // page_size] < num_pages)
    allowed = (group_mask[:, :-1].repeat_interleave(4, dim=1) | tail_mask[:, :-1]) != 0
    allowed &= valid_pages.repeat_interleave(page_size)[None, :]
    allowed &= (requests == 0)[:, None]
    q = query.transpose(0, 1).unsqueeze(0).contiguous()
    attention = torch_npu.npu_fused_infer_attention_score(
        q,
        keys,
        values,
        num_heads=heads,
        num_key_value_heads=kv_heads,
        input_layout="BNSD",
        atten_mask=(~allowed)[None, None, :, :],
        sparse_mode=0,
        scale=dim**-0.5,
    )[0]
    result = attention.squeeze(0).transpose(0, 1)
    output.copy_(torch.where(allowed.any(1)[:, None, None], result, 0))
    return output


def fused_qsa_by_request(query, key, value, packed, table, requests, positions, lengths, output, spans):
    """Gather once per request using the scheduler's packed query boundaries."""
    for index, (start, end, capacity) in enumerate(spans):
        rows = slice(start, end)
        fused_qsa(
            query[rows],
            key,
            value,
            packed[rows],
            table[index : index + 1],
            requests[rows] - index,
            positions[rows],
            lengths[index : index + 1],
            output[rows],
            capacity,
        )
    return output
