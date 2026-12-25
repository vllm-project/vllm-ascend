# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normalize draft top-k scores with a full-vocabulary FP32 reduction."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend import envs

# Persistent per-(device, stream, m, splits) workspace for ACLGraph capture safety.
_LSE_WORKSPACES: dict[tuple, tuple[torch.Tensor, ...]] = {}


if triton is not None:

    @triton.jit
    def _candidate_key(x, offset):
        # Ascending signed key: descending BF16 numerical rank, then the
        # unmodified local ID. Both signed zeros have rank zero.
        bits = x.to(tl.int32, bitcast=True) >> 16
        rank = tl.where(bits < 0, -32768 - bits, bits)
        return ((-rank) << 16) | offset.to(tl.int32)

    @triton.jit
    def _split_topk_lse(X, PM, PS, PV, PI, V, STRIDE, S: tl.constexpr, BLOCK: tl.constexpr, K: tl.constexpr):
        pid = tl.program_id(0)
        chunk = tl.cdiv(V, S)
        start = (pid % S) * chunk
        end = tl.minimum(start + chunk, V)
        base = (pid // S) * STRIDE
        acc_m = -float("inf")
        acc_s = 0.0
        lanes = tl.arange(0, 16)
        best = tl.full((16,), 2147483647, tl.int32)
        for off in range(start, end, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < end
            x = tl.load(X + base + cols, mask, other=-float("inf")).to(tl.float32)
            # A NaN can win the signed key but cannot equal itself at merge.
            # Exclude nonfinite dummy logits from both the key and the LSE.
            magnitude = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            x = tl.where(magnitude < 0x7F800000, x, -float("inf"))
            # Keep the split geometry and FP32 reduction order of the baseline.
            nm = tl.maximum(acc_m, tl.max(x, axis=0))
            shift = tl.where(nm == -float("inf"), 0.0, nm)
            scale = tl.where(acc_m == -float("inf"), 0.0, tl.exp(acc_m - shift))
            terms = tl.where(mask & (nm != -float("inf")), tl.exp(x - shift), 0.0)
            acc_s = acc_s * scale + tl.sum(terms, axis=0)
            acc_m = nm
            keys = tl.where(mask, _candidate_key(x, cols - start), 2147483647)
            winners = tl.full((16,), 2147483647, tl.int32)
            for j in tl.static_range(K):
                winner = tl.minimum(tl.min(keys, axis=0), tl.min(best, axis=0))
                winners = tl.where(lanes == j, winner, winners)
                keys = tl.where(keys == winner, 2147483647, keys)
                best = tl.where(best == winner, 2147483647, best)
            best = winners
        rank = -(best >> 16)
        bits = tl.where(rank < 0, -32768 - rank, rank)
        vals = (bits << 16).to(tl.float32, bitcast=True)
        tl.store(PM + pid, acc_m)
        tl.store(PS + pid, acc_s)
        tl.store(PV + pid * K + lanes, vals, lanes < K)
        tl.store(PI + pid * K + lanes, start + (best & 65535), lanes < K)

    @triton.jit
    def _merge_topk_lse(
        PM,
        PS,
        PV,
        PI,
        Scores,
        Ids,
        Lse,
        Origin,
        V,
        S: tl.constexpr,
        PAD: tl.constexpr,
        K: tl.constexpr,
        C: tl.constexpr,
        KEEP: tl.constexpr,
    ):
        row = tl.program_id(0)
        split = tl.arange(0, PAD)
        pm = tl.load(PM + row * S + split, split < S, other=-float("inf"))
        ps = tl.load(PS + row * S + split, split < S, other=0.0)
        gm = tl.max(pm, axis=0)
        # Treat an entirely invalid capture row as uniform zero logits.
        empty = gm == -float("inf")
        shift = tl.where(empty, 0.0, gm)
        terms = tl.where((split < S) & (pm != -float("inf")), ps * tl.exp(pm - shift), 0.0)
        total = tl.where(empty, V * 1.0, tl.sum(terms, axis=0))
        lse = shift + tl.log(total)
        tl.store(Lse + row, lse)
        lane = tl.arange(0, C)
        offsets = row * S * K + lane
        vals = tl.load(PV + offsets, lane < S * K, other=-float("inf")).to(tl.float32)
        ids = tl.load(PI + offsets, lane < S * K, other=2147483647)
        for j in tl.static_range(K):
            value = tl.max(vals, axis=0)
            token = tl.min(tl.where(vals == value, ids, 2147483647), axis=0)
            # DSpark feeds IDs straight into markov_embed. Never publish
            # the no-match sentinel or an invalid partial index.
            safe_token = tl.where((token >= 0) & (token < V), token, j)
            tl.store(Ids + row * K + j, safe_token.to(tl.int64))
            tl.store(Scores + row * K + j, tl.where(empty, 0.0, value) - lse)
            vals = tl.where(ids == token, -float("inf"), vals)
            ids = tl.where(ids == token, 2147483647, ids)
        if KEEP:
            # The builder takes the *index* of the greedy child, not its token ID.
            # Stable lower-ID ties guarantee that ids[..., 0] is the argmax.
            tl.store(Origin + row, 0)

    @triton.jit
    def _bf16_lse_stage1(
        x_ptr,
        pm_ptr,
        ps_ptr,
        V,
        stride_m,
        NUM_SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m = pid // NUM_SPLITS
        s = pid % NUM_SPLITS
        chunk = tl.cdiv(V, NUM_SPLITS)
        start = s * chunk
        end = tl.minimum(start + chunk, V)
        row_ptr = x_ptr + m * stride_m
        acc_m = -float("inf")
        acc_s = 0.0
        for off in range(start, end, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < end
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            bm = tl.max(x, axis=0)
            nm = tl.maximum(acc_m, bm)
            # Guard -inf - (-inf) = NaN when an entire tile is -inf
            scale = tl.where(acc_m == -float("inf"), 0.0, tl.exp(acc_m - nm))
            terms = tl.where(mask & (nm != -float("inf")), tl.exp(x - nm), 0.0)
            acc_s = acc_s * scale + tl.sum(terms, axis=0)
            acc_m = nm
        tl.store(pm_ptr + m * NUM_SPLITS + s, acc_m)
        tl.store(ps_ptr + m * NUM_SPLITS + s, acc_s)

    @triton.jit
    def _bf16_lse_stage2(
        pm_ptr,
        ps_ptr,
        out_ptr,
        NUM_SPLITS: tl.constexpr,
        PAD_SPLITS: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, PAD_SPLITS)
        mask = offs < NUM_SPLITS
        pm = tl.load(pm_ptr + m * NUM_SPLITS + offs, mask=mask, other=-float("inf"))
        ps = tl.load(ps_ptr + m * NUM_SPLITS + offs, mask=mask, other=0.0)
        gm = tl.max(pm, axis=0)
        terms = tl.where(mask & (pm != -float("inf")), ps * tl.exp(pm - gm), 0.0)
        gs = tl.sum(terms, axis=0)
        tl.store(out_ptr + m, gm + tl.log(gs))

    @triton.jit
    def _bf16_lse_stage2_fused_scores(
        pm_ptr,
        ps_ptr,
        vals_ptr,
        scores_ptr,
        NUM_SPLITS: tl.constexpr,
        PAD_SPLITS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, PAD_SPLITS)
        mask = offs < NUM_SPLITS
        pm = tl.load(pm_ptr + m * NUM_SPLITS + offs, mask=mask, other=-float("inf"))
        ps = tl.load(ps_ptr + m * NUM_SPLITS + offs, mask=mask, other=0.0)
        gm = tl.max(pm, axis=0)
        terms = tl.where(mask & (pm != -float("inf")), ps * tl.exp(pm - gm), 0.0)
        gs = tl.sum(terms, axis=0)
        lse = gm + tl.log(gs)
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        vals = tl.load(vals_ptr + m * K + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        tl.store(scores_ptr + m * K + k_offs, vals - lse, mask=k_mask)


def _choose_splits_block(m: int, v: int) -> tuple[int, int]:
    if m == 1:
        splits = 48 if v >= 49152 else 16
        block = 2048
    elif m <= 8:
        splits = max(1, 48 // m)
        block = 4096 if v >= 65536 else 2048
    elif m <= 24:
        splits = max(1, 48 // m)
        block = 2048
    else:
        splits = 1
        block = 2048
    # The fused key has 16 offset bits. Use the same split boundaries
    # for the standalone LSE so A/B runs keep the FP32 reduction order.
    return max(splits, (v + 65535) // 65536), block


def _get_lse_workspace(device: torch.device, m: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
    stream_id = int(torch.npu.current_stream(device).npu_stream)
    key = (device.index, stream_id, m, splits)
    ws = _LSE_WORKSPACES.get(key)
    if ws is None:
        pm = torch.empty((m, splits), dtype=torch.float32, device=device)
        ps = torch.empty((m, splits), dtype=torch.float32, device=device)
        ws = (pm, ps)
        _LSE_WORKSPACES[key] = ws
    return ws


def _split_geometry(m, v, k):
    # Above 32 rows the stock A5 TopK wins even with its separate LSE pass.
    if not (0 < m <= 32 and 1 <= k <= 8 and v >= 4096):
        return None
    splits, block = _choose_splits_block(m, v)
    chunk = (v + splits - 1) // splits
    if chunk > 65536 or v - chunk * (splits - 1) < k:
        return None
    return splits, block


def reserve_candidates(device, m, k, splits):
    """Called on the recording stream before entering a FULL draft graph."""
    key = (device.index, int(torch.npu.current_stream(device).npu_stream), m, splits, k)
    ws = _LSE_WORKSPACES.get(key)
    if ws is None:
        if torch.npu.is_current_stream_capturing():
            # A cold capture on another stream must not borrow live scratch.
            return None
        ws = (
            *_get_lse_workspace(device, m, splits),
            torch.empty((m, splits, k), device=device, dtype=torch.bfloat16),
            torch.empty((m, splits, k), device=device, dtype=torch.int32),
            torch.empty((m, k), device=device, dtype=torch.float32),
            torch.empty((m, k), device=device, dtype=torch.int64),
            torch.empty(m, device=device, dtype=torch.float32),
            torch.empty(m, device=device, dtype=torch.int64),
        )
        _LSE_WORKSPACES[key] = ws
    return ws


def _fused_candidates(logits, k, keep):
    """Capture uses stream-local outputs consumed immediately by the tree builder."""
    v = logits.shape[-1]
    m = logits.numel() // v
    geometry = _split_geometry(m, v, k)
    if geometry is None or logits.dtype != torch.bfloat16 or not logits.is_contiguous():
        return None
    splits, block = geometry
    device = logits.device
    ws = reserve_candidates(device, m, k, splits)
    if ws is None:
        return None
    capturing = torch.npu.is_current_stream_capturing()
    pm, ps, pv, pi, scores, ids, lse, origin = ws
    if not capturing:
        # Eager callers may retain outputs across subsequent invocations.
        scores, ids, lse = torch.empty_like(scores), torch.empty_like(ids), torch.empty_like(lse)
        if keep:
            origin = torch.empty_like(origin)
    _split_topk_lse[(m * splits,)](logits, pm, ps, pv, pi, v, v, splits, block, k)
    _merge_topk_lse[(m,)](
        pm,
        ps,
        pv,
        pi,
        scores,
        ids,
        lse,
        origin,
        v,
        splits,
        triton.next_power_of_2(splits),
        k,
        max(16, triton.next_power_of_2(splits * k)),
        keep,
    )
    shape = logits.shape[:-1]
    return scores.view(*shape, k), ids.view(*shape, k), origin.view(shape) if keep else None, lse.view(*shape, 1)


def fast_logsumexp_triton(logits: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 logsumexp along dim=-1 directly from BF16/FP16/FP32 logits."""
    orig_shape = logits.shape
    v = orig_shape[-1]
    x2d = logits.reshape(-1, v)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m = x2d.shape[0]
    splits, block = _choose_splits_block(m, v)
    pad_s = triton.next_power_of_2(splits)
    pm, ps = _get_lse_workspace(x2d.device, m, splits)
    out = torch.empty((m,), dtype=torch.float32, device=x2d.device)
    _bf16_lse_stage1[(m * splits,)](x2d, pm, ps, v, x2d.stride(0), NUM_SPLITS=splits, BLOCK=block)
    _bf16_lse_stage2[(m,)](pm, ps, out, NUM_SPLITS=splits, PAD_SPLITS=pad_s)
    return out.view(*orig_shape[:-1], 1)


def fast_logsumexp_fused_scores_triton(logits: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 (vals - logsumexp(logits)) without materializing Cast+Sub."""
    orig_shape = logits.shape
    v = orig_shape[-1]
    k = vals.shape[-1]
    x2d = logits.reshape(-1, v)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    v2d = vals.reshape(-1, k)
    if not v2d.is_contiguous():
        v2d = v2d.contiguous()
    m = x2d.shape[0]
    splits, block = _choose_splits_block(m, v)
    pad_s = triton.next_power_of_2(splits)
    block_k = max(16, triton.next_power_of_2(k))
    pm, ps = _get_lse_workspace(x2d.device, m, splits)
    scores = torch.empty((m, k), dtype=torch.float32, device=x2d.device)
    _bf16_lse_stage1[(m * splits,)](x2d, pm, ps, v, x2d.stride(0), NUM_SPLITS=splits, BLOCK=block)
    _bf16_lse_stage2_fused_scores[(m,)](pm, ps, v2d, scores, NUM_SPLITS=splits, PAD_SPLITS=pad_s, K=k, BLOCK_K=block_k)
    return scores.view(*orig_shape[:-1], k)


def select_candidates_topk_lse_v2(
    logits: torch.Tensor,
    width: int,
    *,
    keep_origin_chain: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Select children and optionally preserve the greedy child."""
    if triton is None or logits.device.type != "npu" or logits.shape[-1] < 4096 or width <= 0:
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        scores, ids = log_probs.topk(width, dim=-1)
        if keep_origin_chain:
            origin = logits.argmax(-1)
            present = (ids == origin.unsqueeze(-1)).any(-1)
            ids[..., -1] = torch.where(present, ids[..., -1], origin)
            scores[..., -1] = log_probs.gather(-1, ids[..., -1:])[..., 0]
            origin_child = (ids == origin.unsqueeze(-1)).long().argmax(-1)
        else:
            origin_child = None
        return scores, ids, origin_child

    if envs.VLLM_ASCEND_TREE_FUSED_TOPK_LSE:
        fused = _fused_candidates(logits, width, keep_origin_chain)
        if fused is not None:
            return fused[:3]

    vals, ids = logits.topk(width, dim=-1, largest=True, sorted=True)
    if 1 <= width <= 16 and vals.dtype == torch.bfloat16:
        scores = fast_logsumexp_fused_scores_triton(logits, vals)
    else:
        lse = fast_logsumexp_triton(logits)
        scores = vals.float() - lse

    if keep_origin_chain:
        origin = logits.argmax(-1)
        present = (ids == origin.unsqueeze(-1)).any(-1)
        ids[..., -1] = torch.where(present, ids[..., -1], origin)
        # origin is argmax(logits), so its logit value equals vals[..., 0] identically!
        scores[..., -1] = torch.where(present, scores[..., -1], scores[..., 0])
        origin_child = (ids == origin.unsqueeze(-1)).long().argmax(-1)
    else:
        origin_child = None

    return scores, ids, origin_child
