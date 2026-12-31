# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 MXFP4 joint prefix + private-ancestor Top-K selection for DSV4.1 tree verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import A5PlaneScratch


@triton.jit
def _dequant_e2m1_nibble(code):
    """Map 4-bit FP4 E2M1 code (sign<<3 | mag) to FP32 without lookup table."""
    mag = code & 0x07
    val = tl.where(mag <= 4, mag.to(tl.float32) * 0.5, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)))
    return tl.where((code & 0x08) != 0, -val, val)


@triton.jit
def _decode_pairs(packed, exponent):
    scale = (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    bits = packed.to(tl.int32)
    return _dequant_e2m1_nibble(bits & 15) * scale, _dequant_e2m1_nibble((bits >> 4) & 15) * scale


@triton.jit(do_not_specialize=["K_PAGE", "K_ROW", "S_PAGE", "S_ROW"])
def _score_private_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    ReqValid,
    Pages,
    Lanes,
    Q,
    QS,
    Weights,
    K,
    KS,
    Scores,
    Slots,
    K_PAGE,
    K_ROW,
    S_PAGE,
    S_ROW,
    ANC_STRIDE: tl.constexpr,
    MAX_Q: tl.constexpr,
    RATIO: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    HEADS: tl.constexpr,
    BA: tl.constexpr,
    BH: tl.constexpr,
    TILES: tl.constexpr = 4,
):
    pid = tl.program_id(0)
    node = pid // TILES
    tile = pid % TILES
    start = tl.load(Starts + node).to(tl.int32)
    depth = tl.load(Depths + node).to(tl.int32)
    req = tl.load(ReqIds + node).to(tl.int32)
    valid_req = tl.load(ReqValid + node) != 0
    root = tl.load(Qsl + req).to(tl.int32)
    page = tl.load(Pages + req).to(tl.int64)
    lane = tl.load(Lanes + req).to(tl.int32)

    a = tl.arange(0, BA)
    pos = start // RATIO + a
    col = (pos + 1) * RATIO - 1 - start
    valid = valid_req & (a < MAX_Q) & (col >= 0) & (col <= depth) & (col < ANC_STRIDE)
    flat = tl.load(Ancestors + node * ANC_STRIDE + tl.where(valid, col, 0), valid, other=0).to(tl.int32)
    row = tl.where(valid, lane + flat - root, 0)
    if tile == 0:
        tl.store(Slots + node * MAX_Q + tl.where(a < MAX_Q, a, 0), tl.where(valid, TAIL_BASE + row, -1), a < MAX_Q)

    pair = tl.arange(0, 64)
    kb = tl.where(valid, page * K_PAGE + row.to(tl.int64) * K_ROW, 0)
    sb = tl.where(valid, page * S_PAGE + row.to(tl.int64) * S_ROW, 0)
    kl, kh = _decode_pairs(
        tl.load(K + kb[:, None] + pair[None, :], valid[:, None], other=0),
        tl.load(KS + sb[:, None] + (pair // 16)[None, :], valid[:, None], other=0),
    )
    head_start = node * HEADS + tile * (HEADS // TILES)
    for first in range(0, HEADS // TILES, BH):
        h = head_start + first + tl.arange(0, BH)
        ql, qh = _decode_pairs(
            tl.load(Q + h[:, None] * 64 + pair[None, :]),
            tl.load(QS + h[:, None] * 4 + (pair // 16)[None, :]),
        )
        w = tl.load(Weights + h).to(tl.float32)
        dots = tl.sum(kl[:, None, :] * ql[None, :, :] + kh[:, None, :] * qh[None, :, :], axis=2)
        group = tl.sum(tl.maximum(dots, 0.0) * w[None, :], axis=1)
        tl.store(Scores + ((head_start + first) // BH) * MAX_Q + a, group, a < MAX_Q)


@triton.jit
def _merge_private_kernel(
    Starts,
    ReqValid,
    PrefixIds,
    PrefixScores,
    Slots,
    Scores,
    Selected,
    Lengths,
    RATIO: tl.constexpr,
    MAX_Q: tl.constexpr,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    BA: tl.constexpr,
):
    node = tl.program_id(0)
    lane = tl.arange(0, TOPK)
    base = node * TOPK
    valid_req = tl.load(ReqValid + node) != 0
    prefix = tl.load(Starts + node).to(tl.int32) // RATIO
    ids = tl.load(PrefixIds + base + lane).to(tl.int32)
    values = tl.load(PrefixScores + base + lane).to(tl.float32)
    valid = valid_req & (ids >= 0) & (ids < prefix)
    ids = tl.where(valid, ids, -1)
    values = tl.where(valid, values, -float("inf"))
    cols = tl.arange(0, BA)
    total = tl.full((BA,), 0.0, tl.float32)
    for group in range(0, GROUPS):
        total += tl.load(Scores + (node * GROUPS + group) * MAX_Q + cols, cols < MAX_Q, other=0.0)
    for a in range(0, MAX_Q):
        slot = tl.load(Slots + node * MAX_Q + a)
        if slot >= 0:
            score = tl.sum(tl.where(cols == a, total, 0.0), axis=0)
            low = tl.min(values, axis=0)
            first = tl.min(tl.where(values == low, lane, TOPK), axis=0)
            replace = valid_req & (lane == first) & (score > low)
            values = tl.where(replace, score, values)
            ids = tl.where(replace, slot, ids)

    live = (valid_req & (ids >= 0)).to(tl.int32)
    length = tl.where(valid_req, tl.sum(live, axis=0), 0)
    tl.store(Lengths + node, length)
    if length < TOPK:
        rank = tl.cumsum(live, axis=0)
        dst = tl.where(live != 0, rank - 1, length + lane - rank)
        tl.store(Selected + base + dst, tl.where(valid_req, ids, -1))
    else:
        tl.store(Selected + base + lane, tl.where(valid_req, ids, -1))


def merge_a5_tree_indexer_topk(
    plan: dict,
    ratio: int,
    table_width: int,
    alloc: A5PlaneScratch,
    prefix_indices: torch.Tensor,
    prefix_scores: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    s_cache: torch.Tensor,
    *,
    topk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge prefix QLI/QSLI winners+scores with emitting private tree ancestors (fixed TILES=4)."""
    n = plan["n"]
    device = q_quant.device
    max_q = int(plan["max_q"])
    n_heads = int(q_quant.shape[1])
    if n == 0:
        return (
            torch.full((0, 1, topk), -1, dtype=torch.int32, device=device),
            torch.zeros((0, 1), dtype=torch.int32, device=device),
        )
    bh = 4 if max_q <= 8 else 2 if max_q <= 16 else 1
    if topk != 512 or ratio not in (1, 2) or not 1 <= max_q <= 64 or n_heads % (4 * bh):
        raise ValueError("Unsupported packed A5 Top-K geometry")
    q_quant, q_scale, weights = (x.contiguous() for x in (q_quant, q_scale, weights))
    prefix_indices, prefix_scores = prefix_indices.contiguous(), prefix_scores.contiguous()
    groups = n_heads // bh
    ba = triton.next_power_of_2(max_q)
    anc_scores = torch.empty((n, groups, max_q), dtype=torch.float32, device=device)
    anc_slots = torch.empty((n, max_q), dtype=torch.int32, device=device)
    selected = torch.empty((n, 1, topk), dtype=torch.int32, device=device)
    lengths = torch.empty((n, 1), dtype=torch.int32, device=device)
    _score_private_kernel[(n * 4,)](
        plan["start"],
        plan["depths"],
        plan["ancestors"],
        plan["req_ids"],
        plan["query_start_loc"],
        plan["req_valid"],
        alloc.req_pages,
        alloc.req_lane_offsets,
        q_quant,
        q_scale,
        weights,
        k_cache,
        s_cache,
        anc_scores,
        anc_slots,
        k_cache.stride(0),
        k_cache.stride(1),
        s_cache.stride(0),
        s_cache.stride(1),
        ANC_STRIDE=plan["ancestors"].shape[1],
        MAX_Q=max_q,
        RATIO=ratio,
        TAIL_BASE=int(table_width) * int(alloc.storage_block_size),
        HEADS=n_heads,
        BA=ba,
        BH=bh,
        TILES=4,
    )
    _merge_private_kernel[(n,)](
        plan["start"],
        plan["req_valid"],
        prefix_indices,
        prefix_scores,
        anc_slots,
        anc_scores,
        selected,
        lengths,
        RATIO=ratio,
        MAX_Q=max_q,
        TOPK=topk,
        GROUPS=groups,
        BA=ba,
    )
    return selected, lengths
