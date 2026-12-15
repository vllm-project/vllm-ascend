"""Prepare explicit sparse-token GBSA inputs in one pass over the selected groups."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.gbsa import generic_block_sparse_attention, generic_block_sparse_attention_metadata
from q4_gbsa_whole_rows import whole_rows
from q4_v8_schedule import supports_whole_query_reuse

_SHARE_V8 = supports_whole_query_reuse()


@triton.jit
def _prepare(ids, table, request, pos, lengths, pages, selected, count, rows, nreq, cols,
             ir, ic, tr, tc, sr, sp, sl):
    row = tl.program_id(0)
    p = tl.load(pos + row * sp, mask=row < rows, other=-1)
    req = tl.load(request + row * sr, mask=row < rows, other=0)
    req = tl.where(req < 0, req + nreq, req)
    limit = tl.minimum(p + 1, tl.load(lengths + req * sl, mask=row < rows, other=0))
    i = tl.arange(0, 512)
    g = tl.load(ids + row * ir + i * ic, mask=p >= 2048, other=-1)
    live = (g >= 0) & (g < limit // 4)
    bits = tl.where(live, g + 0x00800000, 0x7f000000).to(tl.float32, bitcast=True)
    sorted_bits = tl.extra.cann.extension.sort(bits[None, :], dim=1, descending=False)
    g = sorted_bits.reshape((512,)).to(tl.int32, bitcast=True) - 0x00800000
    col = g // 32
    physical = tl.load(table + req * tr + col * tc, mask=(g >= 0) & (g < limit // 4) & (col < cols), other=-1)
    live = physical >= 0
    tl.store(pages + row * 515 + i, tl.maximum(physical, 0))
    prefix = tl.cumsum(live.to(tl.int32), 0) - 1
    base = i * 128 + (g % 32) * 4
    for j in tl.static_range(4):
        tl.store(selected + row * 2051 + prefix * 4 + j, base + j, mask=live)
    groups = tl.sum(live.to(tl.int32), 0)
    tail = tl.arange(0, 4)
    token = tl.load(ids + row * ir + (512 + tail) * ic, mask=(p >= 2048) & (tail < 3), other=-1)
    col = token // 128
    physical = tl.load(table + req * tr + col * tc, mask=(token >= 0) & (token < limit) & (col < cols), other=-1)
    live_tail = physical >= 0
    tl.store(pages + row * 515 + 512 + tail, tl.maximum(physical, 0), mask=tail < 3)
    prefix = tl.cumsum(live_tail.to(tl.int32), 0) - 1
    tl.store(selected + row * 2051 + groups * 4 + prefix, (512 + tail) * 128 + token % 128, mask=live_tail)
    total = groups * 4 + tl.sum(live_tail.to(tl.int32), 0)
    j = tl.arange(0, 4096)
    tl.store(selected + row * 2051 + j, tl.where((total == 0) & (j == 0), 0, -1),
             mask=(j >= total) & (j < 2051))
    tl.store(count + row, tl.maximum(total, 1))


def direct_sparse(query, k, v, ids, table, req, pos, lengths, output, batch=32, *, long_only=False):
    n, heads, dim = query.shape
    assert dim == 256 and heads == 4 and k.shape[1:3] == (128, 1) and ids.shape == (n, 515)
    device = query.device
    from q4_dense_decode import decode_scope
    bank = decode_scope.get()
    key = ("explicit_qsa_coordinates", device, batch)
    coords = bank.get(key) if bank is not None else None
    if coords is None:
        coords = (torch.arange(batch + 1, device=device, dtype=torch.int64),
                  torch.full((batch,), 515 * 128, device=device, dtype=torch.int32),
                  query.new_zeros(()))
        if bank is not None:
            bank[key] = coords
    cu, visible, zero = coords
    common = dict(cu_seqlens_q=cu, seqused_kv=visible, mask_mode=0, softmax_precision=0,
                  layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4, residual_block_mode=0)
    for start in range(0, n, batch):
        cut = slice(start, min(start + batch, n))
        q, idx, r, p, dst = (t[cut] for t in (query, ids, req, pos, output))
        rows = len(q)
        page = torch.empty((batch, 515), device=device, dtype=torch.int32)
        selected = torch.empty((1, batch, 2051), device=device, dtype=torch.int32)
        count = torch.empty((1, batch), device=device, dtype=torch.int32)
        _prepare[(batch,)](idx, table, r, p, lengths, page, selected, count, rows, len(lengths),
                           table.shape[1], *idx.stride(), *table.stride(), r.stride(0), p.stride(0), lengths.stride(0))
        # The captured BF16 regular kernel consumes whole-query tasks. The
        # flash-decode flat task count is unused when the FD flag is clear.
        # Per-layer sparse indices and counts still come from the actual layer.
        schedule_key = ("explicit_qsa_whole_queries_v8", device, batch, heads, dim)
        shared = bank if _SHARE_V8 and long_only and batch in (32, 64) and query.dtype == torch.bfloat16 else None
        meta = shared.get(schedule_key) if shared is not None else None
        if meta is None:
            meta = generic_block_sparse_attention_metadata(selected, count, heads, 1, dim, [1, 1],
                       max_seqlen_q=1, max_seqlen_kv=515 * 128, **common)
            meta = whole_rows(meta)
            if shared is not None:
                shared[schedule_key] = meta
        padded = q.contiguous() if rows == batch else F.pad(q, (0, 0, 0, 0, 0, batch - rows)).contiguous()
        direct = long_only and rows == batch and dst.is_contiguous()
        result = dst if direct else torch.empty_like(padded)
        generic_block_sparse_attention(padded, k, v, selected, count, [1, 1], metadata=meta,
                        block_table=page, softmax_scale=0.0625, out=result, **common)
        # A long graph may still contain padding rows. Keep the old zero result for them.
        active = p[:, None, None] >= 2048
        if long_only:
            torch.where(active, result[:rows], zero, out=dst)
        else:
            torch.where(active, result[:rows], dst, out=dst)
    return output
