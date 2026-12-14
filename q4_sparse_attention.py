"""Packed sparse QSA with fixed FP32 reductions for individual long decode rows."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _slots(
    indices,
    table,
    requests,
    positions,
    lengths,
    slots,
    s_ir,
    s_ic,
    s_tr,
    s_tc,
    s_req,
    s_pos,
    s_len,
    nreq,
    pages,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row * s_pos)
    if pos >= 2048:
        req = tl.load(requests + row * s_req)
        req = tl.where(req < 0, req + nreq, req)
        visible = tl.minimum(pos + 1, tl.load(lengths + req * s_len))
        g = tl.arange(0, GROUPS)
        group = tl.load(indices + row * s_ir + g * s_ic)
        valid = (group >= 0) & (group < visible // 4)
        bits = tl.where(valid, group + 0x00800000, 0x7F000000)
        ordered = tl.extra.cann.extension.sort(
            bits.to(tl.float32, bitcast=True)[None, :], dim=1, descending=False
        )
        group = ordered.reshape((GROUPS,)).to(tl.int32, bitcast=True) - 0x00800000
        valid = (group >= 0) & (group < visible // 4)
        col = group // 32
        physical = tl.load(table + req * s_tr + col * s_tc, mask=valid & (col < pages), other=-1)
        tl.store(
            slots + row * WIDTH + g, tl.where(physical >= 0, physical * 128 + (group % 32) * 4, -1)
        )
        i = tl.arange(0, 4)
        tail = tl.load(indices + row * s_ir + (GROUPS + i) * s_ic, mask=i < 3, other=-1)
        valid = (tail >= 0) & (tail < visible)
        col = tail // 128
        physical = tl.load(table + req * s_tr + col * s_tc, mask=valid & (col < pages), other=-1)
        tl.store(
            slots + row * WIDTH + GROUPS + i,
            tl.where(physical >= 0, physical * 128 + tail % 128, -1),
            mask=i < 3,
        )


@triton.jit
def _partial(
    q,
    kc,
    vc,
    slots,
    positions,
    partial,
    plan,
    s_qr,
    s_qh,
    s_qd,
    s_kp,
    s_kt,
    s_kh,
    s_kd,
    s_vp,
    s_vt,
    s_vh,
    s_vd,
    s_pos,
    HEADS: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    WIDTH: tl.constexpr,
    COMPACT: tl.constexpr,
):
    task = tl.program_id(0)
    if COMPACT:
        end = tl.load(plan) * HEADS * CHUNKS
    else:
        ri = tl.program_id(0)
        end = task + (tl.load(positions + ri * s_pos) >= 2048).to(tl.int32)
    while task < end:
        if COMPACT:
            row = tl.load(plan + 1 + task // (HEADS * CHUNKS))
            h, tile = (task // CHUNKS) % HEADS, task % CHUNKS
        else:
            row, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        j = tile * BLOCK + tl.arange(0, BLOCK)
        d = tl.arange(0, D)
        col = tl.where(j < 2048, j // 4, 512 + j - 2048)
        base = tl.load(slots + row * WIDTH + col, mask=j < 2051, other=-1)
        valid = base >= 0
        tok = tl.maximum(base, 0) + tl.where(j < 2048, j % 4, 0)
        # A physical page can have stride gaps. Its base and token stride are independent.
        pg = (tok // 128).to(tl.int64)
        offset = (tok % 128).to(tl.int64)
        k_base = pg * s_kp + offset * s_kt + (h // PER_KV) * s_kh
        v_base = pg * s_vp + offset * s_vt + (h // PER_KV) * s_vh
        query = tl.load(q + row * s_qr + h * s_qh + d * s_qd).to(tl.float32)
        keys = tl.load(kc + k_base[:, None] + d[None, :] * s_kd, mask=valid[:, None], other=0).to(
            tl.float32
        )
        scores = tl.where(valid, tl.sum(keys * query[None, :], axis=1) * 0.0625, -float("inf"))
        peak = tl.max(scores, axis=0)
        safe_peak = tl.where(peak == -float("inf"), 0.0, peak)
        weights = tl.where(valid, tl.exp(scores - safe_peak), 0.0)
        values = tl.load(vc + v_base[:, None] + d[None, :] * s_vd, mask=valid[:, None], other=0).to(
            tl.float32
        )
        numer = tl.sum(weights[:, None] * values, axis=0)
        ptr = partial + ((row * HEADS + h) * CHUNKS + tile) * (D + 2)
        tl.store(ptr + d, numer)
        tl.store(ptr + D, peak)
        tl.store(ptr + D + 1, tl.sum(weights, axis=0))
        task += tl.num_programs(0)


@triton.jit
def _finish(
    partial,
    positions,
    output,
    plan,
    s_pos,
    s_or,
    s_oh,
    s_od,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    CHUNKS: tl.constexpr,
    TILES: tl.constexpr,
    OUT_D: tl.constexpr,
    COMPACT: tl.constexpr,
):
    task = tl.program_id(0)
    splits: tl.constexpr = D // OUT_D
    if COMPACT:
        end = tl.load(plan) * HEADS * splits
    else:
        ri = tl.program_id(0)
        end = task + (tl.load(positions + ri * s_pos) >= 2048).to(tl.int32)
    while task < end:
        if COMPACT:
            row = tl.load(plan + 1 + task // (HEADS * splits))
            head, split = (task // splits) % HEADS, task % splits
        else:
            row, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = tl.arange(0, TILES)
        d = split * OUT_D + tl.arange(0, OUT_D)
        base = partial + ((row * HEADS + head) * CHUNKS + t) * (D + 2)
        peaks = tl.load(base + D, mask=t < CHUNKS, other=-float("inf"))
        peak = tl.max(peaks, axis=0)
        factors = tl.where(
            peaks == -float("inf"), 0.0, tl.exp(peaks - tl.where(peak == -float("inf"), 0.0, peak))
        )
        den = tl.sum(tl.load(base + D + 1, mask=t < CHUNKS, other=0.0) * factors, axis=0)
        chunks = tl.load(base[:, None] + d[None, :], mask=t[:, None] < CHUNKS, other=0.0)
        acc = tl.sum(chunks * factors[:, None], axis=0) / tl.where(den > 0.0, den, 1.0)
        tl.store(output + row * s_or + head * s_oh + d * s_od, acc)
        task += tl.num_programs(0)


@triton.jit
def _row_plan(positions, plan, stride, rows, BLOCK: tl.constexpr):
    r = tl.arange(0, BLOCK)
    valid = (r < rows) & (tl.load(positions + r * stride, mask=r < rows, other=-1) >= 2048)
    packed = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(plan + 1 + packed, r, mask=valid)
    tl.store(plan, tl.sum(valid.to(tl.int32), 0))


def _vector_sparse_rows(
    query,
    key_cache,
    value_cache,
    indices,
    table,
    requests,
    positions,
    lengths,
    output,
    compact=False,
):
    rows, heads, dim = query.shape
    assert dim == 256 and indices.shape == (rows, 515) and key_cache.shape[1] == 128
    assert (
        key_cache.shape == value_cache.shape
        and heads % key_cache.shape[2] == 0
        and output.shape == query.shape
    )
    if not rows:
        return output
    block = 32
    chunks = triton.cdiv(2051, block)
    slots = torch.empty((rows, 515), dtype=torch.int32, device=query.device)
    partial = torch.empty((rows, heads, chunks, dim + 2), dtype=torch.float32, device=query.device)
    _slots[(rows,)](
        indices,
        table,
        requests,
        positions,
        lengths,
        slots,
        *indices.stride(),
        *table.stride(),
        requests.stride(0),
        positions.stride(0),
        lengths.stride(0),
        len(lengths),
        table.shape[1],
        512,
        515,
    )
    plan = positions
    if compact:
        plan = torch.empty(rows + 1, dtype=torch.int32, device=query.device)
        _row_plan[(1,)](positions, plan, positions.stride(0), rows, triton.next_power_of_2(rows))
    partial_grid = (72,) if compact else (rows, heads, chunks)
    final_grid = (72,) if compact else (rows, heads, dim // 32)
    _partial[partial_grid](
        query,
        key_cache,
        value_cache,
        slots,
        positions,
        partial,
        plan,
        *query.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        positions.stride(0),
        heads,
        heads // key_cache.shape[2],
        dim,
        block,
        chunks,
        515,
        compact,
    )
    _finish[final_grid](
        partial,
        positions,
        output,
        plan,
        positions.stride(0),
        *output.stride(),
        heads,
        dim,
        chunks,
        triton.next_power_of_2(chunks),
        32,
        compact,
    )
    return output


def sparse_rows(
    query,
    key_cache,
    value_cache,
    indices,
    table,
    requests,
    positions,
    lengths,
    output,
    compact=False,
    *,
    long_only=False,
):
    if query.dtype != torch.bfloat16 or query.shape[1] != 4 * key_cache.shape[2]:
        if long_only:
            output.zero_()
        return _vector_sparse_rows(
            query,
            key_cache,
            value_cache,
            indices,
            table,
            requests,
            positions,
            lengths,
            output,
            compact,
        )
    if (
        len(query)
        and query.shape[1:] == (4, 256)
        and key_cache.shape[1:3] == (128, 1)
        and indices.shape[1] == 515
    ):
        from q4_response_union import response

        return response(
            query,
            key_cache,
            value_cache,
            indices,
            table,
            requests,
            positions,
            lengths,
            output,
            all_sparse=long_only,
        )
    if long_only:
        output.zero_()
    from q4_virtual_sparse import virtual_sparse

    tile = 256 if len(query) >= 256 else 32
    return virtual_sparse(
        query,
        key_cache,
        value_cache,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        batch=tile,
    )
