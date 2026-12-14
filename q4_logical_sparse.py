"""Run native explicit-token GBSA with the actual request page tables."""

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from q4_gbsa_whole_rows import whole_rows


@triton.jit
def _logical(ids, tab, req, pos, lens, out, counts, nreq, cols, ir, ic, tr, tc, rr, pr, lr):
    row = tl.program_id(0)
    r = tl.load(req + row * rr)
    r = tl.where(r < 0, r + nreq, r)
    p = tl.load(pos + row * pr)
    limit = tl.minimum(p + 1, tl.load(lens + r * lr))
    i = tl.arange(0, 512)
    g = tl.load(ids + row * ir + i * ic, mask=p >= 2048, other=-1)
    valid = (g >= 0) & (g < limit // 4)
    bits = tl.where(valid, g + 0x00800000, 0x7F000000).to(tl.float32, bitcast=True)
    s = tl.extra.cann.extension.sort(bits[None, :], dim=1, descending=False)
    g = s.reshape((512,)).to(tl.int32, bitcast=True) - 0x00800000
    pg = tl.load(
        tab + r * tr + g // 32 * tc, mask=(g >= 0) & (g < limit // 4) & (g // 32 < cols), other=-1
    )
    valid = pg >= 0
    dst = tl.cumsum(valid.to(tl.int32), 0) - 1
    for j in tl.static_range(4):
        tl.store(out + row * 2051 + dst * 4 + j, g * 4 + j, mask=valid)
    offset = 4 * tl.sum(valid.to(tl.int32), 0)
    j = tl.arange(0, 4)
    tail = tl.load(ids + row * ir + (512 + j) * ic, mask=(p >= 2048) & (j < 3), other=-1)
    pg = tl.load(
        tab + r * tr + tail // 128 * tc,
        mask=(tail >= 0) & (tail < limit) & (tail // 128 < cols),
        other=-1,
    )
    ok = pg >= 0
    dst = tl.cumsum(ok.to(tl.int32), 0) - 1
    tl.store(out + row * 2051 + offset + dst, tail, mask=ok)
    total = offset + tl.sum(ok.to(tl.int32), 0)
    z = tl.arange(0, 4096)
    tl.store(
        out + row * 2051 + z,
        tl.where((total == 0) & (z == 0), 0, -1),
        mask=(z >= total) & (z < 2051),
    )
    tl.store(counts + row, tl.maximum(total, 1))


def logical(q, k, v, ids, table, req, pos, lens, output, *, cu, max_query, all_sparse=True):
    if (
        len(q)
        and q.dtype == torch.bfloat16
        and q.shape[1:] == (4, 256)
        and k.shape[1:3] == (128, 1)
        and ids.shape[1] == 515
    ):
        from q4_response_union import response

        return response(q, k, v, ids, table, req, pos, lens, output, all_sparse=all_sparse)
    n, heads, dim = q.shape
    sel = torch.empty((1, n, 2051), device=q.device, dtype=torch.int32)
    counts = torch.empty((1, n), device=q.device, dtype=torch.int32)
    _logical[(n,)](
        ids,
        table,
        req,
        pos,
        lens,
        sel,
        counts,
        len(lens),
        table.shape[1],
        *ids.stride(),
        *table.stride(),
        req.stride(0),
        pos.stride(0),
        lens.stride(0),
    )
    common = dict(
        cu_seqlens_q=cu,
        seqused_kv=lens,
        mask_mode=0,
        softmax_precision=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        residual_block_mode=0,
    )
    meta = generic_block_sparse_attention_metadata(
        sel,
        counts,
        heads,
        1,
        dim,
        [1, 1],
        max_seqlen_q=max_query,
        max_seqlen_kv=128 * table.shape[1],
        **common,
    )
    direct = all_sparse and output.is_contiguous()
    tmp = output if direct else torch.empty_like(q)
    generic_block_sparse_attention(
        q.contiguous(),
        k,
        v,
        sel,
        counts,
        [1, 1],
        metadata=whole_rows(meta),
        block_table=table.contiguous(),
        softmax_scale=0.0625,
        out=tmp,
        **common,
    )
    if not direct:
        output.copy_(tmp if all_sparse else torch.where(pos[:, None, None] >= 2048, tmp, output))
    return output
