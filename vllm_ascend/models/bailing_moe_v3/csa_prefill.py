# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused paged Ling CSA scoring and packing for eager prefill."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.ops.lightning_indexer_v2 import lightning_indexer_v2, lightning_indexer_v2_metadata

logger = init_logger(__name__)

_GROUPS = 512
_RATIO = 4
# FP32 head reduction order differs between CANN and the reference einsum.
# Recheck ties and close cutoffs relative to the row's peak returned score.
_CUTOFF_RTOL = 2.0**-19


@triton.jit
def _ling_csa_prepare(
    Q, Cos, Sin, Gate, Seq, Tail, Out, Weights, Lengths, head_scale, dim_scale,
    COS_STRIDE: tl.constexpr, SIN_STRIDE: tl.constexpr, INTERLEAVE: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.arange(0, 32)
    channels = tl.arange(0, 128)
    base = row * 4096 + heads[:, None] * 128
    half = tl.arange(0, 32)
    if INTERLEAVE:
        x = tl.load(Q + base + channels[None, :])
        re = tl.gather(x, tl.broadcast_to((2 * half)[None, :], (32, 32)), axis=1).to(tl.float32)
        im = tl.gather(x, tl.broadcast_to((2 * half + 1)[None, :], (32, 32)), axis=1).to(tl.float32)
    else:
        re = tl.load(Q + base + half[None, :]).to(tl.float32)
        im = tl.load(Q + base + 32 + half[None, :]).to(tl.float32)
    c = tl.load(Cos + row * COS_STRIDE + half).to(tl.float32)
    s = tl.load(Sin + row * SIN_STRIDE + half).to(tl.float32)
    # Preserve the reference BF16 rounding point before FP32 Hadamard.
    real = (re * c[None, :] - im * s[None, :]).to(tl.bfloat16).to(tl.float32)
    imag = (im * c[None, :] + re * s[None, :]).to(tl.bfloat16).to(tl.float32)
    suffix = tl.arange(0, 64)
    tl.store(Out + base + half[None, :], real)
    tl.store(Out + base + 32 + half[None, :], imag)
    tl.store(Out + base + 64 + suffix[None, :], tl.load(Q + base + 64 + suffix[None, :]).to(tl.float32))
    w = tl.load(Gate + row * 32 + heads).to(tl.float32)
    # Separate runtime factors prevent folding two rounded FP32 products into w / 64.
    tl.store(Weights + row * 32 + heads, (w * head_scale) * dim_scale)
    if row == 0:
        tl.store(Lengths, tl.load(Seq).to(tl.int32))
        tl.store(Lengths + 1, tl.load(Tail).to(tl.int32))


def prepare_prefill_query(query, cos, sin, interleave, gates, hadamard, metadata):
    """Single-request A3 prefill. Produce all three LI inputs without host length reads."""
    logger.info_once("Ling CSA using fused prefill query preparation")
    rows = query.shape[0]
    rotated = torch.empty_like(query, dtype=torch.float32)
    weights = torch.empty_like(gates, dtype=torch.float32)
    lengths = torch.empty(2, dtype=torch.int32, device=query.device)
    _ling_csa_prepare[(rows,)](
        query, cos, sin, gates, metadata.seq_lens, metadata.pool_tail, rotated, weights, lengths,
        query.shape[1] ** -0.5, query.shape[2] ** -0.5, cos.stride(0), sin.stride(0), interleave,
    )
    product = torch.mm(rotated.view(-1, 128), hadamard)
    q = round_prefill_e4m3(product, scale=True).view_as(query)
    return q, weights, (lengths[:1], lengths[1:])


@triton.jit(do_not_specialize=["rows"])
def _round_e4m3_kernel(X, Out, rows, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    # Each 128-channel head has a separate power-of-two scale. Construct
    # the normal and subnormal steps from FP32 bits to keep ties exact.
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = r[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + offsets, r[:, None] < rows, other=0).to(tl.float32)
    if SCALE:
        x = (x * 0.08838834764831845).to(tl.bfloat16).to(tl.float32)
    mag = tl.abs(x)
    peak = tl.maximum(tl.max(mag, 1), 1.0e-4).to(tl.int32, bitcast=True)
    min_exp = (peak >> 23) - 17 + ((peak & 0x7FFFFF) > 0x600000).to(tl.int32)
    exp = (mag.to(tl.int32, bitcast=True) >> 23) - 3
    bits = tl.maximum(exp, min_exp[:, None]) * 8388608
    step = bits.to(tl.float32, bitcast=True)
    result = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x, step)) * step
    tl.store(Out + offsets, result.to(tl.bfloat16), r[:, None] < rows)


def round_prefill_e4m3(rotated: torch.Tensor, *, scale=False) -> torch.Tensor:
    """Round a contiguous post-Hadamard BF16 matrix on A3."""
    rows = rotated.shape[0]
    out = torch.empty_like(rotated, dtype=torch.bfloat16)
    _round_e4m3_kernel[(triton.cdiv(rows, 16),)](rotated, out, rows, 16, scale)
    return out


@triton.jit
def _pack_sparse_blocks(Groups, Positions, Output, K: tl.constexpr, RATIO: tl.constexpr):
    # Emit the ordered groups directly. Only the causal tail can occupy
    # slot K. The extra LI score was used for cutoff detection, not attention.
    row = tl.program_id(0)
    cols = tl.arange(0, K)
    visible = tl.load(Positions + row).to(tl.int32) + 1
    full = visible // RATIO
    ordered = tl.load(Groups + row * K + cols).to(tl.int32)
    selected = tl.where(full <= K, cols, ordered)
    base = row * (K + 1)
    tl.store(Output + base + cols, tl.where(cols * RATIO < visible, selected, -1))
    tail = tl.where((full >= K) & (visible % RATIO != 0), full, -1)
    tl.store(Output + base + K, tail)


@triton.jit
def _check_candidates(
    Ids, Values, Positions, Length, SortKeys, Repair, K: tl.constexpr, RATIO: tl.constexpr, RTOL: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, K)
    offset = row * (K + 1)
    groups = tl.load(Ids + offset + cols)
    values = tl.load(Values + offset + cols)
    extra = tl.load(Values + offset + K)
    extra_id = tl.load(Ids + offset + K)
    complete = (tl.load(Positions + row).to(tl.int32) + 1) // RATIO
    # LI infers a contiguous causal suffix from the sequence length.
    inferred = (tl.load(Length).to(tl.int32) - tl.num_programs(0) + row + 1) // RATIO
    # Check all K scores instead of relying on CANN's internal sort order.
    gap = tl.min(values, 0) - extra
    safe = gap > RTOL * tl.max(tl.abs(values), 0)
    valid = (tl.min(groups, 0) >= 0) & (tl.max(groups, 0) < complete)
    valid &= (extra_id >= 0) & (extra_id < complete) & (extra > -float("inf")) & (complete == inferred)
    tl.store(Repair + row, (complete > K) & ~(safe & valid))
    # Logical group IDs are exact in FP32. Float TopK sorts on the device.
    tl.store(SortKeys + row * K + cols, groups.to(tl.float32))


@triton.jit
def _expand_groups(Groups, Positions, Output, K: tl.constexpr, RATIO: tl.constexpr):
    row = tl.program_id(0)
    ids = tl.arange(0, K)
    members = tl.arange(0, RATIO)
    visible = tl.load(Positions + row).to(tl.int32) + 1
    base = row * (K * RATIO + RATIO - 1)
    groups = tl.load(Groups + row * K + ids)
    # Before the first eviction all tokens are contiguous, including the
    # partial group. This also handles invalid (-1) slots from padded TopK.
    # Gather in local memory. Broadcasting each group to four columns
    # otherwise emits hundreds of short copies on Ascend.
    cols = tl.arange(0, K * RATIO)
    repeated = tl.gather(groups, cols // RATIO, axis=0).to(tl.int32)
    tokens = tl.where(visible // RATIO <= K, cols, repeated * RATIO + cols % RATIO)
    tl.store(Output + base + cols, tl.where(tokens < visible, tokens, -1))
    tail = visible // RATIO * RATIO + members
    valid = (visible >= K * RATIO) & (tail < visible)
    tl.store(Output + base + K * RATIO + members, tl.where(valid, tail, -1), members < RATIO - 1)


def csa_block_scores(query: torch.Tensor, keys: torch.Tensor, head_gate: torch.Tensor) -> torch.Tensor:
    """Score pooled keys with the learned, pre-scaled per-query head gates."""
    dots = torch.einsum("thd,bd->thb", query.float(), keys.float())
    return (dots.relu() * head_gate.float().unsqueeze(-1)).sum(1)


@triton.jit(do_not_specialize=["blocks"])
def _stable_keys(Scores, TopValues, Keys, blocks, K: tl.constexpr, TILE: tl.constexpr):
    """Give each complete group a unique key ordered by cutoff class and position."""
    row = tl.program_id(0)
    ids = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = ids < blocks
    scores = tl.load(Scores + row * blocks + ids, valid, other=-float("inf"))
    cutoff = tl.min(tl.load(TopValues + row * K + tl.arange(0, K)), 0)
    # Fewer than K scores are strictly higher. At equality keep positive
    # zero before negative zero, then prefer the earliest logical groups.
    neg_zero = (scores == 0.0) & (scores.to(tl.int32, bitcast=True) < 0)
    tie = tl.where(neg_zero, 2, 1)
    priority = tl.where(scores > cutoff, 0, tl.where(scores == cutoff, tie, 3))
    # Even a 1M context has only 2**18 groups, so FP32 keys are exact.
    tl.store(Keys + row * blocks + ids, (priority * blocks + ids).to(tl.float32), valid)


def _repair_groups(keys, repair, tail, q, weights, cache, metadata, pages, tile):
    """Recompute only ambiguous rows and feed their groups to the shared packer."""
    page_ids = metadata.block_table[0, :pages].long().clamp(0, cache.shape[0] - 1)
    bank = cache.index_select(0, page_ids).reshape(-1, q.shape[2]).float()
    blocks = bank.shape[0]
    ids = torch.arange(blocks, device=q.device, dtype=torch.int32)

    def select(rows, scores):
        lengths = (metadata.positions.index_select(0, rows).int() + 1) // _RATIO
        scores.masked_fill_(ids[None, :] >= lengths[:, None], -torch.inf)
        top = scores.topk(_GROUPS, sorted=False).values
        rank = torch.empty_like(scores)
        _stable_keys[(rows.numel(), triton.cdiv(blocks, 1024))](scores, top, rank, blocks, _GROUPS, 1024)
        selected = rank.topk(_GROUPS, largest=False, sorted=False).indices
        keys.index_copy_(0, rows, selected.float())

    # A3 can choose a different FP32 reduction order for a smaller M. Keep
    # exactly the reference tile shape, even for a handful of uncertain rows.
    # An unpadded 25-row repair changed the last winner in a 128-row tile.
    if repair.numel():
        for rows in repair.split(tile):
            padded = torch.nn.functional.pad(rows, (0, tile - rows.numel()))
            scores = csa_block_scores(q.index_select(0, padded), bank, weights.index_select(0, padded))
            select(rows, scores[: rows.numel()])
    if tail.numel():
        start = q.shape[0] // tile * tile
        scores = csa_block_scores(q[start:], bank, weights[start:])
        select(tail, scores.index_select(0, tail - start))


def ling_csa_prefill(q, weights, cache, metadata, pages, dot_budget, *, grouped=False, li_lengths=None):
    """Return causal IDs and a fixed-size device mask for the repaired rows."""
    rows = q.shape[0]
    if li_lengths is None:
        li_lengths = metadata.seq_lens.int(), metadata.pool_tail.int()
    common = dict(
        cu_seqlens_q=metadata.query_start_loc,
        seqused_k=li_lengths[0],
        cmp_residual_k=li_lengths[1],
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=_RATIO,
    )
    # One extra candidate detects a tie crossing the selection boundary.
    count = _GROUPS + 1
    plan = lightning_indexer_v2_metadata(q.shape[1], 1, q.shape[2], count, batch_size=1, **common)
    ids, values = lightning_indexer_v2(
        q,
        canonicalize_singleton_dim_strides(cache),
        weights,
        count,
        block_table=metadata.block_table,
        metadata=plan,
        return_value=1,
        **common,
    )
    # No host count, device nonzero or data-dependent allocation. The mixed
    # kernel scans flags in device memory, including the all-ties case.
    tile = max(1, min(128, dot_budget // (q.shape[1] * pages * cache.shape[1])))
    native = (
        hasattr(torch.ops._C_ascend, "ling_csa_repair_")
        and metadata.positions.dtype == torch.int64
        and metadata.positions.is_contiguous()
        and metadata.block_table.dtype == torch.int32
        and metadata.block_table.stride(1) == 1
        and cache.stride(0) % 16 == 0
        and cache.stride(1) == 128
        and cache.stride(3) == 1
    )
    tail_size = rows % tile
    if (
        native
        and grouped
        and hasattr(torch.ops._C_ascend, "ling_csa_select")
        and not 0 < tail_size < 8
        and metadata.raw_seq_lens.dtype == torch.int32
        and metadata.raw_seq_lens.numel() == 1
        and ids.is_contiguous() and values.is_contiguous()
        and ids.dtype == torch.int32 and values.dtype == torch.float32
    ):
        logger.info_once("Ling CSA using Ascend C fused candidate check, repair and grouped pack")
        return torch.ops._C_ascend.ling_csa_select(
            q.contiguous(), weights.contiguous(), cache, metadata.block_table[:, :pages],
            metadata.positions, ids, values, metadata.raw_seq_lens,
        )
    keys = torch.empty((rows, _GROUPS), dtype=torch.float32, device=q.device)
    repair = torch.empty(rows, dtype=torch.int32, device=q.device)
    _check_candidates[(rows,)](
        ids, values, metadata.positions, metadata.raw_seq_lens, keys, repair, _GROUPS, _RATIO, _CUTOFF_RTOL
    )
    if native:
        logger.info_once("Ling CSA using device-only LightningIndexerV2 candidate repair")
        torch.ops._C_ascend.ling_csa_repair_(
            q.contiguous(), weights.contiguous(), cache, metadata.block_table[:, :pages],
            metadata.positions, repair, keys,
        )
    # Very small final M can change the A3 FP32 reduction order. Re-evaluate
    # that fixed suffix with its original shape, irrespective of flag values.
    if not native or 0 < tail_size < 8:
        begin = rows - tail_size if native else 0
        full = rows - tail_size
        whole = torch.arange(begin, full, device=q.device)
        tail = torch.arange(full, rows, device=q.device)
        exact = torch.empty_like(keys)
        _repair_groups(exact, whole, tail, q, weights, cache, metadata, pages, tile)
        keys[begin:] = torch.where(repair[begin:, None].bool(), exact[begin:], keys[begin:])
    if (
        hasattr(torch.ops._C_ascend, "ling_csa_pack")
        and metadata.positions.dtype == torch.int64
        and metadata.positions.is_contiguous()
    ):
        logger.info_once("Ling CSA using Ascend C prefill sort and pack")
        return torch.ops._C_ascend.ling_csa_pack(keys, metadata.positions, grouped), repair
    ordered = keys.topk(_GROUPS, largest=False, sorted=True).values
    if grouped:
        output = torch.empty((rows, _GROUPS + 1), dtype=torch.int32, device=q.device)
        _pack_sparse_blocks[(rows,)](ordered, metadata.positions, output, _GROUPS, _RATIO)
        return output, repair
    output = torch.empty((rows, _GROUPS * _RATIO + _RATIO - 1), dtype=torch.int32, device=q.device)
    _expand_groups[(rows,)](ordered, metadata.positions, output, _GROUPS, _RATIO)
    return output, repair
