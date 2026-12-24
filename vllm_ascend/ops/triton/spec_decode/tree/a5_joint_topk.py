# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 MXFP4 joint prefix + private-ancestor Top-K selection for DSV4.1 tree verification.

Prefix winners and their exact scores come directly from ``ops.quant_lightning_indexer`` /
``ops.quant_sparse_lightning_indexer`` with ``mask_mode=0, cmp_residual_k=None, return_value=True``.
Only the ``<= max_q`` emitting private tree ancestors per query node are dequantized from the
packed scratch pages and scored against the MXFP4-quantized query, then merged with the 512
prefix winners into chronologically-valid fixed-tail-column logical indices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import A5PlaneScratch


@triton.jit
def _dequant_e2m1_nibble(code):
    """Map 4-bit FP4 E2M1 code (sign<<3 | mag) to FP32 without lookup table."""
    mag = code & 0x07
    # mag: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    val = tl.where(
        mag <= 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
    )
    neg = (code & 0x08) != 0
    return tl.where(neg, -val, val)


@triton.jit
def _decode_pairs(packed, exponent):
    scale = (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    bits = packed.to(tl.int32)
    return _dequant_e2m1_nibble(bits & 15) * scale, _dequant_e2m1_nibble((bits >> 4) & 15) * scale


@triton.jit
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
):
    node = tl.program_id(0)
    start = tl.load(Starts + node).to(tl.int32)
    depth = tl.load(Depths + node).to(tl.int32)
    req = tl.load(ReqIds + node).to(tl.int32)
    valid_req = tl.load(ReqValid + node) != 0
    root = tl.load(Qsl + req).to(tl.int32)
    page = tl.load(Pages + req).to(tl.int64)
    lane = tl.load(Lanes + req).to(tl.int32)

    # Only completion tokens emit for C2. Ancestors are flat node IDs,
    # including the root. Preserve multiplicity just like the gather kernel.
    a = tl.arange(0, BA)
    pos = start // RATIO + a
    col = (pos + 1) * RATIO - 1 - start
    valid = valid_req & (a < MAX_Q) & (col >= 0) & (col <= depth) & (col < ANC_STRIDE)
    flat = tl.load(Ancestors + node * ANC_STRIDE + tl.where(valid, col, 0), valid, other=0).to(tl.int32)
    row = tl.where(valid, lane + flat - root, 0)
    out = node * MAX_Q + tl.where(a < MAX_Q, a, 0)
    tl.store(Slots + out, tl.where(valid, TAIL_BASE + row, -1), a < MAX_Q)

    pair = tl.arange(0, 64)
    kb = tl.where(valid, page * K_PAGE + row.to(tl.int64) * K_ROW, 0)
    sb = tl.where(valid, page * S_PAGE + row.to(tl.int64) * S_ROW, 0)
    k = tl.load(K + kb[:, None] + pair[None, :], valid[:, None], other=0)
    ks = tl.load(KS + sb[:, None] + (pair // 16)[None, :], valid[:, None], other=0)
    kl, kh = _decode_pairs(k, ks)
    # Keep low/high nibbles separate. Each broadcast product is at most
    # 8 x 4 x 64 FP32 (8 KiB), including the nine-column depth-8 gear
    # which uses 16 x 2 x 64. No matrix-core precision conversion.
    scores = tl.full((BA,), 0.0, tl.float32)
    for first in range(0, HEADS, BH):
        h = node * HEADS + first + tl.arange(0, BH)
        q = tl.load(Q + h[:, None] * 64 + pair[None, :])
        qs = tl.load(QS + h[:, None] * 4 + (pair // 16)[None, :])
        ql, qh = _decode_pairs(q, qs)
        w = tl.load(Weights + h).to(tl.float32)
        dots = tl.sum(kl[:, None, :] * ql[None, :, :] + kh[:, None, :] * qh[None, :, :], axis=2)
        scores += tl.sum(tl.maximum(dots, 0.0) * w[None, :], axis=1)
    tl.store(Scores + out, tl.where(valid, scores, -float("inf")), a < MAX_Q)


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
    for a in range(0, MAX_Q):
        slot = tl.load(Slots + node * MAX_Q + a)
        if slot >= 0:
            score = tl.load(Scores + node * MAX_Q + a)
            low = tl.min(values, axis=0)
            # Select exactly one minimum even when many lanes are padding.
            first = tl.min(tl.where(values == low, lane, TOPK), axis=0)
            replace = valid_req & (lane == first) & (score > low)
            values = tl.where(replace, score, values)
            ids = tl.where(replace, slot, ids)

    live = (valid_req & (ids >= 0)).to(tl.int32)
    length = tl.where(valid_req, tl.sum(live, axis=0), 0)
    tl.store(Lengths + node, length)
    # MLA consumes the first length entries. Compact even non-trailing
    # invalid QLI winners, with a unique destination for every padding lane.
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
    """Merge prefix QLI/QSLI winners+scores with emitting private tree ancestors.

    Returns ``(cmp_sparse_indices [n, 1, topk] int32, cmp_topk_length [n, 1] int32)``
    ready for direct consumption by ``ops.mixed_quant_sparse_flash_mla`` using the
    fixed-tail-column verification block table.
    """
    n = plan["n"]
    device = q_quant.device
    max_q = int(plan["max_q"])
    n_heads = int(q_quant.shape[1])

    if n == 0:
        return (
            torch.full((0, 1, topk), -1, dtype=torch.int32, device=device),
            torch.zeros((0, 1), dtype=torch.int32, device=device),
        )

    if topk != 512 or ratio not in (1, 2) or not 1 <= max_q <= 64 or n_heads % 4:
        raise ValueError("Unsupported packed A5 Top-K geometry")
    q_quant, q_scale, weights = (x.contiguous() for x in (q_quant, q_scale, weights))
    prefix_indices, prefix_scores = prefix_indices.contiguous(), prefix_scores.contiguous()
    anc_scores = torch.empty((n, max_q), dtype=torch.float32, device=device)
    anc_slots = torch.empty((n, max_q), dtype=torch.int32, device=device)
    selected = torch.empty((n, 1, topk), dtype=torch.int32, device=device)
    lengths = torch.empty((n, 1), dtype=torch.int32, device=device)
    _score_private_kernel[(n,)](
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
        BA=triton.next_power_of_2(max_q),
        BH=4 if max_q <= 8 else 2 if max_q <= 16 else 1,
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
    )
    return selected, lengths
