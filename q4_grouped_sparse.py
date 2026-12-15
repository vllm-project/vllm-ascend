"""Load a sparse QSA key/value tile once for the query heads that share its KV head."""

import torch
from vllm.triton_utils import tl, triton
from q4_sparse_attention import _finish, _row_plan, _slots


@triton.jit
def _grouped_partials(q, kc, vc, slots, partial, plan,
                      qr, qh, qd, kp, kt, kh, kd, vp, vt, vh, vd,
                      HEADS: tl.constexpr, PER_KV: tl.constexpr, D: tl.constexpr,
                      CHUNKS: tl.constexpr, TILE: tl.constexpr, GROUP: tl.constexpr):
    task = tl.program_id(0)
    groups: tl.constexpr = HEADS // GROUP
    end = tl.load(plan) * groups * CHUNKS
    while task < end:
        row = tl.load(plan + 1 + task // (groups * CHUNKS))
        first = (task // CHUNKS % groups) * GROUP
        j = (task % CHUNKS) * TILE + tl.arange(0, TILE)
        d = tl.arange(0, D)
        col = tl.where(j < 2048, j // 4, 512 + j - 2048)
        base = tl.load(slots + row * 515 + col, mask=j < 2051, other=-1)
        valid = base >= 0
        tok = tl.maximum(base, 0) + tl.where(j < 2048, j % 4, 0)
        page, offset = (tok // 128).to(tl.int64), (tok % 128).to(tl.int64)
        kbase = page * kp + offset * kt + (first // PER_KV) * kh
        vbase = page * vp + offset * vt + (first // PER_KV) * vh
        keys = tl.load(kc + kbase[:, None] + d[None, :] * kd, mask=valid[:, None], other=0).to(tl.float32)
        values = tl.load(vc + vbase[:, None] + d[None, :] * vd, mask=valid[:, None], other=0).to(tl.float32)
        for i in tl.static_range(GROUP):
            h = first + i
            query = tl.load(q + row * qr + h * qh + d * qd).to(tl.float32)
            score = tl.where(valid, tl.sum(keys * query[None, :], axis=1) * 0.0625, -float("inf"))
            peak = tl.max(score, axis=0)
            safe = tl.where(peak == -float("inf"), 0., peak)
            prob = tl.where(valid, tl.exp(score - safe), 0.)
            value = tl.sum(prob[:, None] * values, axis=0)
            ptr = partial + ((row * HEADS + h) * CHUNKS + task % CHUNKS) * (D + 2)
            tl.store(ptr + d, value)
            tl.store(ptr + D, peak)
            tl.store(ptr + D + 1, tl.sum(prob, axis=0))
        task += tl.num_programs(0)


def grouped_sparse(query, key_cache, value_cache, indices, table, requests, positions, lengths, output, group):
    rows, heads, dim = query.shape
    per_kv = heads // key_cache.shape[2]
    assert per_kv % group == 0 and dim == 256 and key_cache.shape[1] == 128 and indices.shape == (rows, 515)
    if rows == 0:
        return output
    chunks = triton.cdiv(2051, 32)
    plan = torch.empty(rows + 1, dtype=torch.int32, device=query.device)
    slots = torch.empty((rows, 515), dtype=torch.int32, device=query.device)
    partial = torch.empty((rows, heads, chunks, dim + 2), device=query.device, dtype=torch.float32)
    _row_plan[(1,)](positions, plan, positions.stride(0), rows, triton.next_power_of_2(rows))
    _slots[(rows,)](indices, table, requests, positions, lengths, slots, *indices.stride(), *table.stride(),
                    requests.stride(0), positions.stride(0), lengths.stride(0), len(lengths), table.shape[1], 512, 515)
    _grouped_partials[(72,)](query, key_cache, value_cache, slots, partial, plan, *query.stride(),
                            *key_cache.stride(), *value_cache.stride(), heads, per_kv, dim, chunks, 32, group)
    _finish[(72,)](partial, positions, output, plan, positions.stride(0), *output.stride(),
                   heads, dim, chunks, triton.next_power_of_2(chunks), 32, True)
    return output
