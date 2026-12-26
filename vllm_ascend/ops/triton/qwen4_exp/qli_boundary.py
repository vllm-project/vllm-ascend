# SPDX-License-Identifier: Apache-2.0
"""Recheck the INT8 QLI selection boundary on long prefill rows."""

from vllm.triton_utils import tl, triton

BOUNDARY_MARGIN = 8


@triton.jit
def _rerank(
    groups,
    query,
    qscale,
    weights,
    key,
    kscale,
    table,
    visible,
    positions,
    requests,
    table_stride,
    num_requests,
    key_stride,
    scale_stride,
    num_pages,
    table_width,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    MARGIN: tl.constexpr,
):
    row = tl.program_id(0)
    width: tl.constexpr = TOPK + MARGIN
    window: tl.constexpr = 2 * MARGIN
    if requests is None:
        request = row
        count = tl.load(visible + row)
    else:
        # mask_mode=3 passes one table and final compressed length per
        # request. Restrict every row to complete groups it can see.
        request = tl.load(requests + row)
        valid_request = (request >= 0) & (request < num_requests)
        length = tl.load(visible + request, mask=valid_request, other=0)
        count = tl.minimum((tl.load(positions + row) + 1) // 4, length)
    # A chunk may straddle the short-prefill boundary. Its earlier
    # rows must retain the same selection as a separate short chunk.
    if count >= width and tl.load(positions + row) >= 16384:
        lane = tl.arange(0, window)
        col = tl.arange(0, 128)
        tail = groups + row * width + TOPK - MARGIN
        ids = tl.load(tail + lane)
        page = ids // PAGE
        valid = (ids >= 0) & (ids < count) & (page < table_width)
        physical = tl.load(table + request * table_stride + page, mask=valid, other=-1)
        valid = valid & (physical >= 0) & (physical < num_pages)
        base = tl.where(valid, physical, 0).to(tl.int64)
        offset = tl.where(valid, ids % PAGE, 0)
        k = tl.load(key + (base * key_stride + offset * 128)[:, None] + col[None, :]).to(tl.float32)
        ks = tl.load(kscale + base * scale_stride + offset).to(tl.float32)
        # Each 128-element INT8 dot product is exactly representable in FP32.
        score = tl.full((window,), 0.0, tl.float32)
        for h in tl.static_range(4):
            head = row * 4 + h
            q = tl.load(query + head * 128 + col).to(tl.float32)
            dot = tl.sum(k * q[None, :], axis=1)
            factor = tl.load(qscale + head).to(tl.float32) * tl.load(weights + head).to(tl.float32)
            score = score + tl.maximum(dot, 0.0) * factor
        score = tl.where(valid, score * ks, -1.0)
        # Secondary key is the logical group id, independent of the QLI order.
        higher = score[:, None] > score[None, :]
        tied = score[:, None] == score[None, :]
        before = (ids[:, None] < ids[None, :]) | ((ids[:, None] == ids[None, :]) & (lane[:, None] < lane[None, :]))
        rank = tl.sum((higher | (tied & before)).to(tl.int32), axis=0)
        ordered = tl.sum(tl.where(rank[:, None] == lane[None, :], ids[:, None], 0), axis=0)
        tl.store(tail + lane, ordered)


def rerank_boundary(groups, query, qscale, weights, key, kscale, table, visible, positions, requests=None):
    _rerank[(query.shape[0],)](
        groups,
        query,
        qscale,
        weights,
        key,
        kscale,
        table,
        visible,
        positions,
        requests,
        table.stride(0),
        table.shape[0],
        key.stride(0),
        kscale.stride(0),
        key.shape[0],
        table.shape[1],
        TOPK=512,
        PAGE=key.shape[1],
        MARGIN=BOUNDARY_MARGIN,
    )
