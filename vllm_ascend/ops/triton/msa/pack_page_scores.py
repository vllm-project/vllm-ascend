# SPDX-License-Identifier: Apache-2.0
"""Pack sharded C8 and BF16 candidate scores for the existing cross-rank merge."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice

# Keep each FP32 sort plane within 16 KiB, with at least eight rows to
# amortize the sort. Each result row carries two INT32 words per candidate.
_SORT_ELEMENTS = 16 * 1024 // 4
_MIN_ROWS = 8
_MAX_ROWS = 16
_MAX_PAIRS = 256 // 8  # Limit each output row to 256 bytes of (page, score) pairs.


def can_pack_page_scores(width: int, topk: int) -> bool:
    """The candidate vector uses tl.arange and must fit in a single row."""
    # The smallest sort covers 4 * K columns, at least one 32-column group.
    return 8 <= topk <= _MAX_PAIRS and topk & (topk - 1) == 0 and topk <= width <= _SORT_ELEMENTS // _MIN_ROWS


@triton.jit
def _select_page_scores(
    scores_ptr, offset, pages, STRIDE: tl.constexpr, K: tl.constexpr, R: tl.constexpr, W: tl.constexpr
):
    col = tl.arange(0, W)
    keep = (col[None, :] < pages[:, None]) & (col[None, :] < STRIDE)
    x = tl.load(scores_ptr + offset[:, None] * STRIDE + col[None, :], keep, -float("inf"))
    ordered = tl.extra.cann.extension.sort(x, dim=1, descending=True)
    cutoff = tl.max(tl.where(col[None, :] == K - 1, ordered, -float("inf")), axis=1)
    # Unique integral keys: strictly better scores precede cutoff ties.
    priority = tl.where(x > cutoff[:, None], col[None, :] - W, tl.where(x == cutoff[:, None], col[None, :], W)).to(
        tl.float32
    )
    sorted_keys = tl.extra.cann.extension.sort(priority, dim=1, descending=False)
    keys = extract_slice(sorted_keys, (0, 0), (R, K), (1, 1)).to(tl.int32)
    ids = tl.where(keys < 0, keys + W, keys)
    ids = tl.minimum(ids, W - 1)
    vals = tl.gather(x, ids, axis=1)
    return ids, vals


@triton.jit(do_not_specialize=["tokens", "qlen", "rank", "init"])
def _pack_page_scores(
    scores_ptr,
    lengths_ptr,
    limits_ptr,
    output_ptr,
    tokens,
    qlen,
    rank,
    init,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    SHARDS: tl.constexpr,
    PAGE: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
):
    head = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    valid = row < tokens
    offset = head * tokens + row
    lengths = tl.load(lengths_ptr + row // qlen, valid, 0)
    pages = (lengths + PAGE - 1) // PAGE
    limits = tl.load(limits_ptr + row, valid, 0)
    cols = tl.arange(0, K)
    peak = tl.max(pages, axis=0)
    if peak <= K:
        # The local row fits: no ordering is necessary before the global merge.
        ids = tl.broadcast_to(cols[None, :], (R, K))
        vals = tl.load(scores_ptr + offset[:, None] * STRIDE + ids, valid[:, None], -float("inf"))
    else:
        # Keep the smallest sort close to K. Round the half tile up to a full
        # 32-column sort group as well, including odd group counts.
        if peak <= K * 4:
            ids, vals = _select_page_scores(scores_ptr, offset, pages, STRIDE, K, R, min(W, 4 * K))
        elif peak <= ((W + 63) // 64) * 32:
            ids, vals = _select_page_scores(scores_ptr, offset, pages, STRIDE, K, R, max(((W + 63) // 64) * 32, K))
        else:
            ids, vals = _select_page_scores(scores_ptr, offset, pages, STRIDE, K, R, W)
    global_id = ids * SHARDS + rank
    live = (ids < tl.minimum(limits, pages)[:, None]) & (global_id >= init) & (tl.abs(vals) < float("inf"))
    id_word = tl.where(live, global_id, -1)
    score_word = tl.where(live, vals, -float("inf")).to(tl.int32, bitcast=True)
    words = tl.reshape(tl.join(id_word, score_word), (R, 2 * K))
    tl.store(output_ptr + offset[:, None] * (2 * K) + tl.arange(0, 2 * K)[None, :], words, valid[:, None])


def pack_page_scores(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    limits: torch.Tensor,
    world: int,
    rank: int,
    topk: int,
    init: int,
    page_size: int,
) -> torch.Tensor:
    """Read contiguous CANN scores and return fresh global-ID/FP32-bit pairs.

    Scoring sees the local sequence length. Per-token limits and forced
    initial pages are applied after selection, before the unchanged merge.
    """
    if scores.ndim != 3 or lengths.ndim != 1 or limits.ndim != 1:
        raise ValueError("expected scores [heads, tokens, width] and 1-D lengths and limits")
    heads, tokens, width = scores.shape
    batch = lengths.numel()
    if not heads or not tokens or not batch or tokens % batch or limits.numel() < tokens:
        raise ValueError("expected uniform nonempty queries and a page limit for every token")
    if not can_pack_page_scores(width, topk):
        raise ValueError("unsupported score width or topk")
    if not 0 <= rank < world or page_size <= 0 or init < 0:
        raise ValueError("invalid page or shard configuration")
    if scores.dtype != torch.float32 or lengths.dtype != torch.int32 or limits.dtype != torch.int32:
        raise TypeError("expected FP32 scores and INT32 lengths and limits")
    if scores.device != lengths.device or scores.device != limits.device:
        raise ValueError("all page score inputs must share a device")
    out = scores.new_empty((heads * tokens, topk, 2), dtype=torch.int32)
    # Ascend sorts 32 columns at a time. Keep the row count a power of two
    # without padding a 260-column table all the way to 512.
    tile = triton.cdiv(width, 32) * 32
    rows = min(_MAX_ROWS, _SORT_ELEMENTS // triton.next_power_of_2(tile))
    _pack_page_scores[(triton.cdiv(tokens, rows), heads)](
        scores.contiguous(),
        lengths.contiguous(),
        limits.contiguous(),
        out,
        tokens,
        tokens // batch,
        rank,
        init,
        STRIDE=width,
        K=topk,
        SHARDS=world,
        PAGE=page_size,
        R=rows,
        W=tile,
        multibuffer=False,
    )
    return out
