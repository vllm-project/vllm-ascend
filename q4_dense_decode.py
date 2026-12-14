"""Reuse the layer-independent dense GBSA inputs within a single captured decode forward."""

from contextvars import ContextVar

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)

decode_scope = ContextVar("qwen4_dense_decode_scope", default=None)
_reported_capture = set()


@triton.jit
def _geometry(
    positions,
    lengths,
    requests,
    table,
    indices,
    counts,
    visible,
    cu_q,
    pages,
    s_pos,
    s_len,
    s_req,
    s_tr,
    s_tc,
    nreq,
    real_rows,
    rows,
    COLUMNS: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
    KV_HEADS: tl.constexpr,
):
    row = tl.program_id(0)
    src = row % real_rows
    request = tl.load(requests + src * s_req)
    request = tl.where(request < 0, request + nreq, request)
    pos = tl.load(positions + src * s_pos)
    n = tl.minimum(tl.maximum(pos + 1, 0), tl.load(lengths + request * s_len))
    n = tl.where(pos < 2048, n, 0)
    group = tl.arange(0, 512)
    for h in tl.static_range(KV_HEADS):
        tl.store(indices + (h * rows + row) * 512 + group, tl.where(group < n // 4, group, -1))
        tl.store(counts + h * rows + row, n // 4)
    tl.store(visible + row, n)
    tl.store(cu_q + row, row)
    if row == 0:
        tl.store(cu_q + rows, rows)
    col = tl.arange(0, TABLE_BLOCK)
    page = tl.load(table + request * s_tr + col * s_tc, mask=col < COLUMNS, other=0)
    tl.store(pages + row * COLUMNS + col, page, mask=col < COLUMNS)


def build_geometry(query, key_cache, table, requests, positions, lengths, minimum_rows):
    n, heads, dim = query.shape
    kv = key_cache.shape[2]
    rows = max(n, minimum_rows)
    # The dense call sees at most 2,048 tokens. Sparse rows use the untouched full page table.
    cols = min(table.shape[1], 16)
    device = query.device
    indices = torch.empty((kv, rows, 512), dtype=torch.int32, device=device)
    counts = torch.empty((kv, rows), dtype=torch.int32, device=device)
    visible = torch.empty(rows, dtype=torch.int32, device=device)
    cu_q = torch.empty(rows + 1, dtype=torch.int64, device=device)
    pages = torch.empty((rows, cols), dtype=table.dtype, device=device)
    _geometry[(rows,)](
        positions,
        lengths,
        requests,
        table,
        indices,
        counts,
        visible,
        cu_q,
        pages,
        positions.stride(0),
        lengths.stride(0),
        requests.stride(0),
        *table.stride(),
        len(lengths),
        n,
        rows,
        cols,
        triton.next_power_of_2(cols),
        kv,
    )
    args = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=visible,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    meta = generic_block_sparse_attention_metadata(
        indices, counts, heads, kv, dim, [1, 4], max_seqlen_q=1, max_seqlen_kv=cols * 128, **args
    )
    return indices, counts, pages, meta, args


def dense_decode(
    query,
    key_cache,
    value_cache,
    table,
    requests,
    positions,
    lengths,
    output,
    bank,
    minimum_rows=32,
):
    n, heads, dim = query.shape
    # Only reuse work when all layout inputs refer to the same live device buffers.
    tensors = (table, requests, positions, lengths)
    key = (
        query.device,
        n,
        heads,
        dim,
        key_cache.shape[2],
        minimum_rows,
        tuple((t.data_ptr(), tuple(t.shape), t.stride()) for t in tensors),
    )
    reused = key in bank
    if not reused:
        bank[key] = build_geometry(
            query, key_cache, table, requests, positions, lengths, minimum_rows
        )
    if torch.npu.is_current_stream_capturing() and (n, reused) not in _reported_capture:
        print(
            f"Q4_DENSE_DECODE_CAPTURE rows={n} reuse={reused} table_columns={table.shape[1]}",
            flush=True,
        )
        _reported_capture.add((n, reused))
    indices, counts, pages, meta, args = bank[key]
    rows = counts.shape[1]
    if n < rows:
        q = query.repeat((rows + n - 1) // n, 1, 1)[:rows].contiguous()
        dest = torch.empty_like(q)
    else:
        q = query.contiguous()
        dest = output if output.is_contiguous() else torch.empty_like(q)
    generic_block_sparse_attention(
        q,
        key_cache,
        value_cache,
        indices,
        counts,
        [1, 4],
        metadata=meta,
        block_table=pages,
        softmax_scale=dim**-0.5,
        out=dest,
        **args,
    )
    if dest is not output:
        output.copy_(dest[:n])
    return output
