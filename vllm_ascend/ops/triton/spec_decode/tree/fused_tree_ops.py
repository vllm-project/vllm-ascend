# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device candidate selection for compact draft vocabularies."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pick(values, ids, V: tl.constexpr):
    best = tl.max(values, 0)
    token = tl.min(tl.where(values == best, ids, V), 0)
    used = ids == token
    return best, token, tl.where(used, -float("inf"), values), tl.where(used, V, ids)


@triton.jit
def _partials(
    X,
    Max,
    Sum,
    Values,
    Ids,
    V: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // P
    part = pid % P
    begin = (part * (V // 16) // P) * 16
    end = ((part + 1) * (V // 16) // P) * 16
    col = begin + tl.arange(0, BLOCK)
    valid = col < end
    safe = tl.where(valid, col, 0)
    x = tl.load(X + row * V + safe, valid, other=-float("inf")).to(tl.float32)
    m = tl.max(x, 0)
    shift = tl.where(m == -float("inf"), 0.0, m)
    total = tl.sum(tl.exp(x - shift), 0)
    tl.store(Max + pid, m)
    tl.store(Sum + pid, total)
    if K > 0:
        ids = tl.where(valid, col, V)
        lane = tl.arange(0, OUT_BLOCK)
        winners = tl.full((OUT_BLOCK,), 0, tl.int32)
        vals = tl.full((OUT_BLOCK,), 0.0, tl.float32)
        for rank in range(K):
            best, token, x, ids = _pick(x, ids, V)
            winners = tl.where(lane == rank, token, winners)
            vals = tl.where(lane == rank, best, vals)
        dst = pid * K + tl.where(lane < K, lane, 0)
        tl.store(Values + dst, vals, lane < K)
        tl.store(Ids + dst, winners, lane < K)


@triton.jit
def _finish(
    Max,
    Sum,
    Values,
    Ids,
    Scores,
    Tokens,
    V: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    FUSED: tl.constexpr,
    CAND: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.arange(0, 64)
    offset = row * P + tl.where(p < P, p, 0)
    maxima = tl.load(Max + offset, p < P, other=-float("inf"))
    sums = tl.load(Sum + offset, p < P, other=0.0)
    m = tl.max(maxima, 0)
    log_denom = tl.log(tl.sum(sums * tl.exp(maxima - m), 0))
    lane = tl.arange(0, OUT_BLOCK)
    dst = row * K + tl.where(lane < K, lane, 0)
    if FUSED:
        i = tl.arange(0, CAND)
        live = i < P * K
        src = row * P * K + tl.where(live, i, 0)
        x = tl.load(Values + src, live, other=-float("inf"))
        ids = tl.load(Ids + src, live, other=V)
        winners = tl.full((OUT_BLOCK,), 0, tl.int32)
        vals = tl.full((OUT_BLOCK,), 0.0, tl.float32)
        for rank in range(K):
            best, token, x, ids = _pick(x, ids, V)
            winners = tl.where(lane == rank, token, winners)
            vals = tl.where(lane == rank, best, vals)
        tl.store(Tokens + dst, tl.where(winners < V, winners, 0).to(tl.int64), lane < K)
    else:
        vals = tl.load(Values + dst, lane < K, other=0.0).to(tl.float32)
    tl.store(Scores + dst, (vals - m) - log_denom, lane < K)


def _origin(logits, scores, ids):
    origin = logits.argmax(-1)
    matches = ids == origin.unsqueeze(-1)
    present = matches.any(-1)
    ids[..., -1] = torch.where(present, ids[..., -1], origin)
    scores[..., -1] = torch.where(present, scores[..., -1], scores[..., 0])
    return scores, ids, (ids == origin.unsqueeze(-1)).long().argmax(-1)


def _select(logits, width, keep, fused):
    v = logits.shape[-1]
    if (
        logits.device.type != "npu"
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or not logits.is_contiguous()
        or not 1 <= width <= 32
        or v % 16
        or not 48 * 32 <= v <= 48 * 4096
        or logits.numel() == 0
        or logits.numel() >= 2**31
        or (torch.is_grad_enabled() and logits.requires_grad)
    ):
        probs = torch.log_softmax(logits.float(), -1)
        scores, ids = probs.topk(width, -1)
        if keep:
            origin = logits.argmax(-1)
            present = (ids == origin.unsqueeze(-1)).any(-1)
            ids[..., -1] = torch.where(present, ids[..., -1], origin)
            scores[..., -1] = probs.gather(-1, ids[..., -1:])[..., 0]
            return scores, ids, (ids == origin.unsqueeze(-1)).long().argmax(-1)
        return scores, ids, None

    rows, parts = logits.numel() // v, 48
    shape = (*logits.shape[:-1], width)
    block = triton.next_power_of_2(triton.cdiv(v, parts))
    stats = logits.new_empty((2, rows, parts), dtype=torch.float32)
    maxima, sums = stats.unbind(0)
    scores = logits.new_empty(shape, dtype=torch.float32)
    if fused:
        values = logits.new_empty((rows, parts, width), dtype=torch.float32)
        indices = torch.empty_like(values, dtype=torch.int32)
        tokens = logits.new_empty(shape, dtype=torch.long)
    else:
        values, tokens = torch.topk(logits, width, dim=-1)
        indices = None
    out_block = max(8, triton.next_power_of_2(width))
    _partials[(rows * parts,)](logits, maxima, sums, values, indices, v, parts, block, width if fused else 0, out_block)
    _finish[(rows,)](
        maxima,
        sums,
        values,
        indices,
        scores,
        tokens,
        v,
        parts,
        width,
        fused,
        triton.next_power_of_2(parts * width),
        out_block,
    )
    return _origin(logits, scores, tokens) if keep else (scores, tokens, None)


def fast_topk_logsumexp_triton(logits, width, *, keep_origin_chain=False):
    """Native raw-logit topk and a split-vocabulary FP32 online normalizer."""
    return _select(logits, width, keep_origin_chain, False)


def fused_select_candidates(logits, width, *, keep_origin_chain=False):
    """Two launches for dense tree inference. Equal logits favor lower token IDs."""
    return _select(logits, width, keep_origin_chain, True)
