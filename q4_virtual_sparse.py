"""Run the inference GBSA on the original KV cache using a fixed virtual page layout."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from q4_sparse_attention import _slots
from q4_gbsa_whole_rows import whole_rows


@triton.jit
def _virtual(
    slots,
    positions,
    pages,
    indices,
    counts,
    rows,
    stride,
    B: tl.constexpr,
    TOKEN_IDS: tl.constexpr,
    COLUMNS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row * stride, mask=row < rows, other=-1)
    col = tl.arange(0, 1024)
    addr = tl.load(slots + row * 515 + col, mask=(pos >= 2048) & (col < COLUMNS), other=-1)
    tl.store(pages + row * COLUMNS + col, tl.maximum(addr, 0) // 128, mask=col < COLUMNS)
    if TOKEN_IDS:
        j = tl.arange(0, 4096)
        g = tl.where(j < 2048, j // 4, 512 + j - 2048)
        a = tl.load(slots + row * 515 + g, mask=(pos >= 2048) & (j < WIDTH), other=-1)
        valid = (j < WIDTH) & (a >= 0)
        # Each logical group has a virtual page pointing to its original physical page.
        key = g * 128 + tl.maximum(a, 0) % 128 + tl.where(j < 2048, j % 4, 0)
    else:
        j = tl.arange(0, 512)
        a = tl.load(slots + row * 515 + j, mask=pos >= 2048, other=-1)
        valid = a >= 0
        key = j * 32 + tl.maximum(a, 0) % 128 // 4
    count = tl.sum(valid.to(tl.int32), 0)
    prefix = tl.cumsum(valid.to(tl.int32), 0)
    dest = tl.where(valid, prefix - 1, count + j - prefix)
    value = tl.where(valid, key, tl.where((count == 0) & (j == 0), 0, -1))
    tl.store(indices + row * WIDTH + dest, value, mask=j < WIDTH)
    tl.store(counts + row, tl.maximum(count, 1))


@triton.jit
def _append_tail(
    q,
    k,
    v,
    slots,
    prefix,
    lse,
    pos,
    dest,
    rows,
    stride,
    qr,
    qh,
    qd,
    kp,
    kt,
    kh,
    kd,
    vp,
    vt,
    vh,
    vd,
    yr,
    yh,
    yd,
    HEADS: tl.constexpr,
    D: tl.constexpr,
):
    row, h = tl.program_id(0), tl.program_id(1)
    p = tl.load(pos + row * stride)
    if p >= 2048:
        j = tl.arange(0, 4)
        d = tl.arange(0, D)
        a = tl.load(slots + row * 515 + 512 + j, mask=j < 3, other=-1)
        valid = a >= 0
        pg, off = (tl.maximum(a, 0) // 128).to(tl.int64), (tl.maximum(a, 0) % 128).to(tl.int64)
        query = tl.load(q + row * qr + h * qh + d * qd).to(tl.float32)
        keys = tl.load(
            k + (pg * kp + off * kt)[:, None] + d[None, :] * kd, mask=valid[:, None], other=0
        ).to(tl.float32)
        scores = tl.where(valid, tl.sum(keys * query[None, :], 1) * 0.0625, -float("inf"))
        has_prefix = tl.load(slots + row * 515) >= 0
        prefix_lse = tl.where(has_prefix, tl.load(lse + row * HEADS + h), -float("inf"))
        peak = tl.maximum(prefix_lse, tl.max(scores, 0))
        peak = tl.where(peak == -float("inf"), 0.0, peak)
        w0 = tl.exp(prefix_lse - peak)
        wt = tl.where(valid, tl.exp(scores - peak), 0.0)
        values = tl.load(
            v + (pg * vp + off * vt)[:, None] + d[None, :] * vd, mask=valid[:, None], other=0
        ).to(tl.float32)
        py = tl.load(prefix + (row * HEADS + h) * D + d).to(tl.float32)
        den = w0 + tl.sum(wt, 0)
        y = (w0 * py + tl.sum(wt[:, None] * values, 0)) / tl.where(den > 0.0, den, 1.0)
        tl.store(dest + row * yr + h * yh + d * yd, y)


def virtual_sparse(
    query, k, v, ids, table, req, pos, lengths, output, compact=False, token_ids=True, batch=32
):
    n, heads, dim = query.shape
    assert dim == 256 and heads == 4 and k.shape[1:3] == (128, 1)
    assert batch in (32, 128, 256)
    width, cols, block = (2051, 515, 1) if token_ids else (512, 512, 4)
    device = query.device
    cu = torch.arange(batch + 1, device=device, dtype=torch.int64)
    visible = torch.full((batch,), cols * 128, device=device, dtype=torch.int32)
    common = dict(
        cu_seqlens_q=cu,
        seqused_kv=visible,
        mask_mode=0,
        softmax_precision=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        residual_block_mode=0,
    )
    for start in range(0, n, batch):
        cut = slice(start, min(start + batch, n))
        q, idx, r, p, dst = (t[cut] for t in (query, ids, req, pos, output))
        rows = len(q)
        slots = torch.empty((batch, 515), device=device, dtype=torch.int32)
        _slots[(rows,)](
            idx,
            table,
            r,
            p,
            lengths,
            slots,
            *idx.stride(),
            *table.stride(),
            r.stride(0),
            p.stride(0),
            lengths.stride(0),
            len(lengths),
            table.shape[1],
            512,
            515,
        )
        page = torch.empty((batch, cols), device=device, dtype=torch.int32)
        selected = torch.empty((1, batch, width), device=device, dtype=torch.int32)
        count = torch.empty((1, batch), device=device, dtype=torch.int32)
        _virtual[(batch,)](
            slots, p, page, selected, count, rows, p.stride(0), batch, token_ids, cols, width
        )
        metadata = generic_block_sparse_attention_metadata(
            selected,
            count,
            heads,
            1,
            dim,
            [1, block],
            max_seqlen_q=1,
            max_seqlen_kv=cols * 128,
            **common,
        )
        padded = F.pad(q, (0, 0, 0, 0, 0, batch - rows)).contiguous()
        value = torch.empty_like(padded)
        _, lse = generic_block_sparse_attention(
            padded,
            k,
            v,
            selected,
            count,
            [1, block],
            metadata=whole_rows(metadata),
            block_table=page,
            softmax_scale=0.0625,
            return_softmax_lse=not token_ids,
            out=value,
            **common,
        )
        if token_ids:
            dst.copy_(torch.where(p[:, None, None] >= 2048, value[:rows], dst))
        else:
            if lse.numel() != batch * heads or lse.shape[:2] != (batch, heads):
                raise ValueError(f"Unexpected native log-sum-exp layout: {lse.shape}")
            _append_tail[(rows, heads)](
                q,
                k,
                v,
                slots,
                value,
                lse.contiguous(),
                p,
                dst,
                rows,
                p.stride(0),
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *dst.stride(),
                heads,
                dim,
            )
    return output
