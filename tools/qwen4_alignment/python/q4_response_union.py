"""Use the same one-query native masked attention on actor and rollout response rows."""

import torch
from vllm.triton_utils import tl, triton
from vllm_ascend.models.qwen4_exp.gbsa_union import _run_union_gbsa
from vllm_ascend.ops import gbsa


@triton.jit
def _pack(ids, pages, visible, indices, counts, bits, rows, cols, sr, sc):
    row = tl.program_id(0)
    src = row % rows
    limit = tl.load(visible + row)
    lane = tl.arange(0, 512)
    g = tl.load(ids + src * sr + lane * sc)
    allowed = (g >= 0) & (g < limit // 4) & (g // 32 < cols)
    page = tl.load(pages + row * cols + g // 32, mask=allowed, other=-1)
    valid = allowed & (page >= 0)
    count = tl.sum(valid.to(tl.int32), 0)
    # Integer sort keys fit inside the exact FP32 encoding used by Ascend sort.
    encoded = tl.where(valid, g + 0x00800000, 0x7F000000).to(tl.float32, bitcast=True)
    sorted_keys = tl.extra.cann.extension.sort(encoded[None, :], dim=1, descending=False)
    groups = sorted_keys.reshape((512,)).to(tl.int32, bitcast=True) - 0x00800000
    j = tl.arange(0, 4)
    tail = tl.load(ids + src * sr + (512 + j) * sc, mask=j < 3, other=-1)
    allowed_tail = (tail >= 0) & (tail < limit) & (tail // 128 < cols)
    tail_page = tl.load(pages + row * cols + tail // 128, mask=allowed_tail, other=-1)
    valid_tail = allowed_tail & (tail_page >= 0)
    tail_group = tl.max(tl.where(valid_tail, tail // 4, -1), 0)
    has_tail = tail_group >= 0
    tl.store(counts + row, count + has_tail.to(tl.int32))
    tl.store(
        indices + row * 513 + lane,
        tl.where(lane < count, groups, tl.where((lane == count) & has_tail, tail_group, -1)),
    )
    tl.store(indices + row * 513 + 512, tl.where((count == 512) & has_tail, tail_group, -1))
    for bit in tl.static_range(4):
        include = tl.sum((valid_tail & (tail == 4 * tail_group + bit)).to(tl.int32), 0) > 0
        value = (lane < count) | ((lane == count) & include)
        tl.store(bits + row * 2052 + lane * 4 + bit, value.to(tl.int32))
        tl.store(bits + row * 2052 + 2048 + bit, ((count == 512) & include).to(tl.int32))


def _geometry(table, req, pos, lengths, capacity):
    take = torch.arange(capacity, device=pos.device) % len(pos)
    requests = req.long()
    if len(pos) != capacity:
        requests = requests.index_select(0, take)
        pos = pos.index_select(0, take)
    requests = torch.where(requests < 0, requests + len(lengths), requests)
    pages = table.index_select(0, requests).contiguous()
    visible = (
        torch.minimum(pos + 1, lengths.index_select(0, requests))
        .clamp(0, 128 * pages.shape[1])
        .int()
        .contiguous()
    )
    cu = torch.arange(capacity + 1, dtype=torch.int64, device=pos.device)
    return take, pages, visible, cu


def _block(q, k, v, ids, table, req, pos, lengths, out, all_sparse, bank):
    rows = len(q)
    capacity = 32 if rows <= 32 else 64
    if bank is None:
        geometry = _geometry(table, req, pos, lengths, capacity)
    else:
        key = (
            "q4_response_union",
            q.device,
            capacity,
            tuple(
                (x.data_ptr(), tuple(x.shape), x.stride(), x.dtype)
                for x in (table, req, pos, lengths)
            ),
        )
        if key not in bank:
            bank[key] = _geometry(table, req, pos, lengths, capacity)
        geometry = bank[key]
    take, pages, visible, cu = geometry
    opts = dict(dtype=torch.int32, device=q.device)
    idx = torch.empty((1, capacity, 513), **opts)
    cnt = torch.empty((1, capacity), **opts)
    mask = torch.empty((1, capacity, 2052), **opts)
    _pack[(capacity,)](ids, pages, visible, idx, cnt, mask, rows, pages.shape[1], *ids.stride())
    query = q if capacity == rows else q.index_select(0, take)
    direct = capacity == rows and all_sparse and out.is_contiguous()
    dst = out if direct else torch.empty_like(query, memory_format=torch.contiguous_format)
    _run_union_gbsa(
        gbsa, query, k, v, (idx, cnt, mask), cu, visible, pages, dst, max_query_length=1
    )
    if not direct:
        out.copy_(
            dst[:rows] if all_sparse else torch.where(pos[:, None, None] >= 2048, dst[:rows], out)
        )


def response(q, k, v, ids, table, req, pos, lengths, out, *, all_sparse):
    from q4_dense_decode import decode_scope

    bank = decode_scope.get()
    for first in range(0, len(q), 64):
        s = slice(first, first + 64)
        _block(q[s], k, v, ids[s], table, req[s], pos[s], lengths, out[s], all_sparse, bank)
    return out
