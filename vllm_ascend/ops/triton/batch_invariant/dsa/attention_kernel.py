# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant paged sparse attention for packed BF16 prefill and decode."""

import math
import threading

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton import triton_utils as ext
from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

from . import _TOPK, _attention_inputs_ok
from .metadata import prepare_query_metadata

# Split the reduction identically for singleton and packed calls. Only the
# independent query axis may be retiled to fit the local Cube count.
_KV_SPLITS = 4
_KV_TILE = 32
_QUERY_TILE = 256
_HEAD_TILE = 16

# Stage at most 54 MiB of shared BF16 KV (24 * 2048 * (512 + 64)).
# Packed prefill uses the same per-core tile and bounded staging as decode.
_DECODE_CHUNK = 20
_WIDE_DECODE_CHUNK = 24
_PIPELINE_HEADS = (1, 2, 4, 8, 16)


def _core_aligned_tile(tokens, limit, ceiling, splits, cores):
    # Align the token dimension independently of the head grid.
    # Align full tiles, not the KV reduction: a 24-core chip with four
    # splits fills a wave every six rows. Only the last tile can be partial.
    quantum = cores // math.gcd(cores, splits)
    aligned = ceiling - ceiling % quantum
    if aligned <= limit:
        return limit
    full, tail = divmod(tokens, limit)
    waves = full * triton.cdiv(limit * splits, cores) + triton.cdiv(tail * splits, cores)
    # On ties preserve the old layout-specific gather and scratch footprint.
    if waves > triton.cdiv(tokens * splits, cores) or triton.cdiv(tokens, aligned) < triton.cdiv(tokens, limit):
        return aligned
    return limit


def _adjacent_kv(key, key_rope):
    # Fuse only [512 | 64] views of the same storage. Separate caches and
    # padded pages keep independent masked reads.
    width = key.shape[-1] + key_rope.shape[-1]
    return (
        key.stride()[:2] == key_rope.stride()[:2] == (key.shape[1] * width, width)
        and key.untyped_storage().data_ptr() == key_rope.untyped_storage().data_ptr()
        and key_rope.storage_offset() == key.storage_offset() + key.shape[-1]
    )


@triton.jit
def _gather_selected(
    K,
    R,
    indices_ptr,
    BT,
    L,
    KV,
    MASK,
    OWNERS,
    MAPPED_BT: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SR0: tl.constexpr,
    SR1: tl.constexpr,
    SI: tl.constexpr,
    SB: tl.constexpr,
    PS: tl.constexpr,
    TOPK: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    BN: tl.constexpr,
    WIDE: tl.constexpr,
    GROUP: tl.constexpr,
    PACKED_KV: tl.constexpr,
):
    if MAPPED_BT:
        token = tl.program_id(0) // (TOPK // BN)
        start = (tl.program_id(0) % (TOPK // BN)) * BN
    else:
        token = tl.program_id(0)
        start = tl.program_id(1) * BN
    length = tl.load(L + token)
    # The final grouped QK read must see zeros and a false mask for padding.
    if start < tl.cdiv(length, BN * GROUP) * (BN * GROUP):
        offsets = start + tl.arange(0, BN)
        d = tl.arange(0, D)
        rd = tl.arange(0, RD)
        index = tl.load(indices_ptr + token * SI + offsets)
        valid = (offsets < length) & (index >= 0) & (index < length)
        # Redirect masked offsets to a present table column before loading page IDs.
        if MAPPED_BT:
            logical = tl.maximum(0, tl.minimum(index, length - 1))
        else:
            logical = tl.where(valid, index, 0)
        # The packed query offset is tile-local; its owner is a global
        # request id. Do not replicate the whole block table per query.
        table_row = token
        if MAPPED_BT:
            table_row = tl.load(OWNERS + token)
        page = tl.load(BT + table_row * SB + logical // PS)
        if WIDE:
            page = page.to(tl.int64)
        valid = valid & (page >= 0)
        page = tl.maximum(page, 0)
        row = logical % PS
        if PACKED_KV:
            # Read one physical cache row, then keep the same two output planes.
            dr = tl.arange(0, D + RD)
            tiles = tl.load(
                K + page[:, None] * SK0 + row[:, None] * SK1 + dr[None, :],
                mask=valid[:, None],
                other=0,
            )
            keys = ext.extract_slice(tiles, (0, 0), (BN, D), (1, 1))
            ropes = ext.extract_slice(tiles, (0, D), (BN, RD), (1, 1))
        else:
            keys = tl.load(
                K + page[:, None] * SK0 + row[:, None] * SK1 + d[None, :],
                mask=valid[:, None],
                other=0,
            )
            ropes = tl.load(
                R + page[:, None] * SR0 + row[:, None] * SR1 + rd[None, :],
                mask=valid[:, None],
                other=0,
            )
        # Separate K and RoPE planes let the compute loop read contiguous tiles.
        base = token * TOPK * (D + RD)
        tl.store(KV + base + offsets[:, None] * D + d[None, :], keys)
        tl.store(KV + base + TOPK * D + offsets[:, None] * RD + rd[None, :], ropes)
        tl.store(MASK + token * TOPK + offsets, valid.to(tl.int32))


@triton.jit
def _combine_pv(parts, BH: tl.constexpr, D: tl.constexpr):
    hi = ext.extract_slice(parts, (0, 0), (BH, D), (1, 1))
    lo = ext.extract_slice(parts, (BH, 0), (BH, D), (1, 1))
    return hi + lo


@triton.jit
def _paged_decode(
    Q,
    QR,
    K,
    R,
    V,
    indices_ptr,
    BT,
    L,
    out_ptr,
    M,
    Z,
    OWNERS,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SR0: tl.constexpr,
    SR1: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SKR0: tl.constexpr,
    SKR1: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SI: tl.constexpr,
    SB: tl.constexpr,
    SO0: tl.constexpr,
    SO1: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    PS: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    SHARED_KV: tl.constexpr,
    SPLITS: tl.constexpr,
    T: tl.constexpr,
    EXP2: tl.constexpr,
    COMPENSATE_P: tl.constexpr,
    MAPPED_BT: tl.constexpr,
    STAGED: tl.constexpr,
    GROUP: tl.constexpr,
    PIPE_PV: tl.constexpr,
):
    token = tl.program_id(0)
    table_row = token
    if MAPPED_BT:
        table_row = tl.load(OWNERS + token)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    rd = tl.arange(0, RD)
    n = tl.arange(0, BN)
    q = tl.load(
        Q + token * SQ0 + head[:, None] * SQ1 + d[None, :],
        mask=head[:, None] < H,
        other=0,
    )
    qr = tl.load(
        QR + token * SR0 + head[:, None] * SR1 + rd[None, :],
        mask=head[:, None] < H,
        other=0,
    )
    length = tl.load(L + token)
    valid_count = tl.minimum(length, TOPK)
    acc = tl.zeros((BH, D), tl.float32)
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    total = tl.zeros((BH,), tl.float32)
    segment = tl.program_id(2)
    segment_tiles = tl.cdiv(TOPK, BN * SPLITS)
    stop = tl.minimum((segment + 1) * segment_tiles, tl.cdiv(valid_count, BN))
    for start in range(segment * segment_tiles, stop, GROUP):
        offsets = start * BN + tl.arange(0, BN * GROUP)
        if STAGED:
            valid = tl.load(indices_ptr + token * TOPK + offsets) != 0
            base = token * TOPK * (D + RD)
            keys = tl.load(K + base + offsets[:, None] * D + d[None, :])
            ropes = tl.load(K + base + TOPK * D + offsets[:, None] * RD + rd[None, :])
        else:
            index = tl.load(indices_ptr + token * SI + offsets, mask=offsets < valid_count, other=-1)
            valid = (offsets < valid_count) & (index >= 0) & (index < length)
            logical = tl.maximum(index, 0)
            # Page 32768 at 128 x 512 elements already exceeds signed int32 offsets.
            page = tl.load(BT + table_row * SB + logical // PS, mask=valid, other=0).to(tl.int64)
            valid = valid & (page >= 0)
            page = tl.maximum(page, 0)
            row = logical % PS
            keys = tl.load(
                K + page[:, None] * SK0 + row[:, None] * SK1 + d[None, :],
                mask=valid[:, None],
                other=0,
            )
            ropes = tl.load(
                R + page[:, None] * SKR0 + row[:, None] * SKR1 + rd[None, :],
                mask=valid[:, None],
                other=0,
            )
        logits = (tl.dot(q, tl.trans(keys)) + tl.dot(qr, tl.trans(ropes))) * SCALE
        if EXP2:
            logits = logits * 1.4426950408889634
        scores = tl.where(valid[None, :], logits, -float("inf"))
        # Widen QK only. Keep the original 32-key online softmax and PV order.
        if PIPE_PV:
            # The unrolled first iteration replaces both before the first use.
            previous_pair = tl.zeros((2 * BH, BN), q.dtype)
            previous_alpha = tl.zeros((BH,), tl.float32)
        for sub in tl.static_range(GROUP):
            if GROUP > 1:
                logits = ext.extract_slice(scores, (0, sub * BN), (BH, BN), (1, 1))
                if PIPE_PV:
                    # Queue PV(i-1) before the vector work for block i. The
                    # accumulator still consumes each block in increasing order.
                    if sub > 0:
                        rows = (start + sub - 1) * BN + n
                        values = tl.load(K + base + rows[:, None] * D + d[None, :])
                        parts = tl.dot(previous_pair, values).to(tl.float32)
                else:
                    rows = (start + sub) * BN + n
                    values = tl.load(K + base + rows[:, None] * D + d[None, :])
            else:
                logits = scores
            new_max = tl.maximum(maximum, tl.max(logits, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            if EXP2:
                alpha = tl.exp2(maximum - safe_max)
                probabilities = tl.exp2(logits - safe_max[:, None])
            else:
                # Below log(FLT_MIN), the fused rescale may poison the denominator.
                delta = maximum - safe_max
                if PIPE_PV:
                    # Use the same underflow guard for every pipelined tile.
                    alpha = tl.exp(tl.where(delta < -87.33654, -float("inf"), delta))
                else:
                    alpha = tl.where(delta < -87.33654, 0.0, tl.exp(tl.maximum(delta, -87.33654)))
                probabilities = tl.exp(logits - safe_max[:, None])
            if GROUP == 1:
                if SHARED_KV:
                    values = keys
                else:
                    values = tl.load(
                        V + page[:, None] * SV0 + row[:, None] * SV1 + d[None, :],
                        mask=valid[:, None],
                        other=0,
                    )
            p_hi = probabilities.to(q.dtype)
            if COMPENSATE_P:
                p_lo = (probabilities - p_hi.to(tl.float32)).to(q.dtype)
                if not STAGED or BH == 32:
                    # Keep the two [32, 512] products separate. Packing them into
                    # one [64, 512] result exceeds the A2 unified buffer.
                    hi = tl.dot(p_hi, values).to(tl.float32)
                    if H == 1 or H == 2 or H == 4 or H == 8 or H == 16:
                        # TODO(#25534): Replace the subtraction with hi + lo when the compiler
                        # no longer folds the low dot into dot(p_lo, values, acc=hi).
                        # Round both products independently, as in staged decode.
                        neg_lo = tl.dot(-p_lo, values).to(tl.float32)
                        contribution = hi - neg_lo
                    else:
                        lo = tl.dot(p_lo, values).to(tl.float32)
                        contribution = hi + lo
                else:
                    pair = tl.zeros((2 * BH, BN), q.dtype)
                    pair = ext.insert_slice(pair, p_hi, (0, 0), (BH, BN), (1, 1))
                    pair = ext.insert_slice(pair, p_lo, (BH, 0), (BH, BN), (1, 1))
                    if PIPE_PV:
                        if sub > 0:
                            acc = acc * previous_alpha[:, None] + _combine_pv(parts, BH, D)
                        previous_pair = pair
                        previous_alpha = alpha
                    else:
                        parts = tl.dot(pair, values).to(tl.float32)
                        contribution = _combine_pv(parts, BH, D)
            else:
                contribution = tl.dot(p_hi, values).to(tl.float32)
            if not PIPE_PV:
                acc = acc * alpha[:, None] + contribution
            total = total * alpha + tl.sum(probabilities, 1)
            maximum = new_max
        if PIPE_PV:
            # Drain the last PV before processing the next QK group.
            rows = (start + GROUP - 1) * BN + n
            values = tl.load(K + base + rows[:, None] * D + d[None, :])
            parts = tl.dot(previous_pair, values).to(tl.float32)
            acc = acc * previous_alpha[:, None] + _combine_pv(parts, BH, D)
    if SPLITS == 1:
        result = acc / tl.where(total > 0, total, 1.0)[:, None]
        tl.store(
            out_ptr + token * SO0 + head[:, None] * SO1 + d[None, :],
            result,
            mask=head[:, None] < H,
        )
    else:
        tl.store(
            out_ptr + segment * T * H * D + token * SO0 + head[:, None] * SO1 + d[None, :],
            acc,
            mask=head[:, None] < H,
        )
        tl.store(M + segment * T * H + token * H + head, maximum, mask=head < H)
        tl.store(Z + segment * T * H + token * H + head, total, mask=head < H)


@triton.jit
def _merge_partials(
    P,
    M,
    Z,
    output_ptr,
    MAX_OUT,
    SUM_OUT,
    L,
    TOPK: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BH: tl.constexpr,
    EXP2: tl.constexpr,
    WRITE_STATS: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    splits = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    maxima = tl.load(
        M + splits[:, None] * T * H + token * H + heads[None, :],
        mask=heads[None, :] < H,
        other=-float("inf"),
    )
    global_max = tl.max(maxima, 0)
    safe_max = tl.where(global_max == -float("inf"), 0.0, global_max)
    result = tl.zeros((BH, D), tl.float32)
    denominator = tl.zeros((BH,), tl.float32)
    for split in range(SPLITS):
        m = tl.load(M + split * T * H + token * H + heads, mask=heads < H, other=-float("inf"))
        z = tl.load(Z + split * T * H + token * H + heads, mask=heads < H, other=0)
        if EXP2:
            weight = tl.exp2(m - safe_max)
        else:
            weight = tl.exp(m - safe_max)
        partial = tl.load(
            P + split * T * H * D + token * H * D + heads[:, None] * D + d[None, :],
            mask=heads[:, None] < H,
            other=0,
        )
        result += partial * weight[:, None]
        denominator += z * weight
    result = result / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        output_ptr + token * H * D + heads[:, None] * D + d[None, :],
        result,
        mask=heads[:, None] < H,
    )
    if WRITE_STATS:
        maximum = global_max
        if EXP2:
            maximum = maximum * 0.6931471805599453
        # Native TND, single KV head: [1, tokens, query_heads].
        offsets = token * H + heads
        # Native finite mask sentinel: all masked slots have equal scores.
        # A zero-length row has no slots and returns zero statistics.
        slots = tl.maximum(0, tl.minimum(tl.load(L + token), TOPK))
        empty_max = tl.where(slots > 0, -2.0e38, 0.0)
        tl.store(
            MAX_OUT + offsets,
            tl.where(denominator > 0, maximum, empty_max),
            mask=heads < H,
        )
        tl.store(
            SUM_OUT + offsets,
            tl.where(denominator > 0, denominator, slots),
            mask=heads < H,
        )


def _attention_tile(
    query,
    query_rope,
    key,
    key_rope,
    sparse_indices,
    block_table,
    owners,
    lengths,
    scale,
    staged,
    workspace,
    output,
    stats_out,
):
    """Launch gather (if staged), paged attention and the fixed-order merge."""
    t, h, d = query.shape
    rope_dim = key_rope.shape[-1]
    topk = sparse_indices.shape[-1]
    mapped = owners is not None
    partials, maxima, totals = workspace
    # A same-stream workspace can be larger than this slice.
    capacity = partials.shape[1]
    kv, indices = key, sparse_indices
    head_block, group = _HEAD_TILE, 1
    pipeline = h in _PIPELINE_HEADS
    if staged:
        # Keep the live pair of PV products bounded for the pipelined path.
        # Larger decode groups share one gather across two 16-head blocks.
        head_block, group = (8, 4) if pipeline else (32, 2)
        # Keep scratch local to this stream or graph, never a cross-graph cache.
        kv = torch.empty((t, topk, d + rope_dim), device=query.device, dtype=query.dtype)
        indices = torch.empty((t, topk), device=query.device, dtype=torch.int32)
        packed_kv = pipeline and t > 2 and _adjacent_kv(key, key_rope)
        # A view may have padded strides. Bound the last element offset, not numel().
        wide = any(
            (x.shape[0] - 1) * x.stride(0)
            + (x.shape[1] - 1) * x.stride(1)
            + (d + rope_dim if packed_kv else x.shape[-1])
            > 2**31
            for x in (key, key_rope)
        )
        grid = (t * (topk // _KV_TILE),) if mapped else (t, topk // _KV_TILE)
        _gather_selected[grid](
            key,
            key_rope,
            sparse_indices,
            block_table,
            lengths,
            kv,
            indices,
            owners if mapped else lengths,
            mapped,
            *key.stride()[:2],
            *key_rope.stride()[:2],
            sparse_indices.stride(0),
            block_table.stride(0),
            key.shape[1],
            topk,
            d,
            rope_dim,
            _KV_TILE,
            WIDE=wide,
            GROUP=group,
            PACKED_KV=packed_kv,
        )
    _paged_decode[(t, triton.cdiv(h, head_block), _KV_SPLITS)](
        query,
        query_rope,
        kv,
        key_rope,
        key,
        indices,
        block_table,
        lengths,
        partials,
        maxima,
        totals,
        owners if mapped and not staged else lengths,
        *query.stride()[:2],
        *query_rope.stride()[:2],
        *key.stride()[:2],
        *key_rope.stride()[:2],
        *key.stride()[:2],
        sparse_indices.stride(0),
        block_table.stride(0),
        *partials.stride()[1:3],
        H=h,
        D=d,
        RD=rope_dim,
        PS=key.shape[1],
        TOPK=topk,
        SCALE=float(scale),
        BN=_KV_TILE,
        BH=head_block,
        SHARED_KV=True,
        STAGED=staged,
        GROUP=group,
        PIPE_PV=staged and pipeline,
        SPLITS=_KV_SPLITS,
        T=capacity,
        EXP2=False,
        COMPENSATE_P=True,
        MAPPED_BT=mapped and not staged,
        enable_mixed_cv=True,
        enable_auto_bind_sub_block=True,
    )
    max_out, sum_out = (output, output) if stats_out is None else stats_out
    _merge_partials[(t, triton.cdiv(h, _HEAD_TILE))](
        partials,
        maxima,
        totals,
        output,
        max_out,
        sum_out,
        lengths,
        TOPK=topk,
        T=capacity,
        H=h,
        D=d,
        SPLITS=_KV_SPLITS,
        BH=_HEAD_TILE,
        EXP2=False,
        WRITE_STATS=stats_out is not None,
        enable_mixed_cv=True,
        enable_auto_bind_sub_block=True,
    )


_scratch_local = threading.local()


def _split_workspace(query, capacity):
    shape = (_KV_SPLITS, capacity, query.shape[1])

    def make():
        return (
            torch.empty((*shape, query.shape[2]), device=query.device, dtype=torch.float32),
            torch.empty(shape, device=query.device, dtype=torch.float32),
            torch.empty(shape, device=query.device, dtype=torch.float32),
        )

    # Graph replay may run on another stream. Capture owns its allocations.
    if torch.npu.is_current_stream_capturing():
        return make()
    stream = torch.npu.current_stream(query.device)
    key = (query.device, stream.npu_stream, query.shape[1], query.shape[2])
    entry = getattr(_scratch_local, "last", None)
    if entry is None or entry[0] != key or entry[1] < capacity:
        entry = (key, capacity, make())
        _scratch_local.last = entry
    return entry[2]


def _query_tile(tokens, heads, mapped, key, key_rope, staged):
    if not staged:
        return _QUERY_TILE
    if mapped:
        return _WIDE_DECODE_CHUNK
    if heads not in _PIPELINE_HEADS:
        return _DECODE_CHUNK
    # Use the wider staging buffer only when it removes a gather pass or a Cube wave.
    if triton.cdiv(tokens, _WIDE_DECODE_CHUNK) < triton.cdiv(tokens, _DECODE_CHUNK) and (
        tokens <= _WIDE_DECODE_CHUNK or _adjacent_kv(key, key_rope)
    ):
        return _WIDE_DECODE_CHUNK
    if tokens <= _WIDE_DECODE_CHUNK:
        return _DECODE_CHUNK
    init_device_properties_triton()
    return _core_aligned_tile(tokens, _DECODE_CHUNK, _WIDE_DECODE_CHUNK, _KV_SPLITS, get_aicore_num())


def unified_attention(
    *,
    query,
    query_rope,
    key,
    key_rope,
    sparse_indices,
    block_table,
    cumulative,
    sequence,
    scale,
    return_softmax_lse=False,
):
    # Direct calls from the operator tests must satisfy the same contract as native dispatch.
    if not _attention_inputs_ok(
        query, key, query_rope, key_rope, sparse_indices, block_table, cumulative, sequence, scale
    ):
        raise ValueError("Expected BF16 TND queries, shared PA_BSND KV, RoPE and compatible packed metadata")
    tokens, heads, _ = query.shape
    if tokens == sequence.numel():
        owners, lengths = None, sequence
    else:
        owners, lengths, _ = prepare_query_metadata(cumulative, sequence, tokens, need_cumulative=True)

    # Make a single staging decision for every slice, including the tail.
    staged = (
        (heads in _PIPELINE_HEADS or (owners is None and heads in (32, 64)))
        and sparse_indices.shape[-1] == _TOPK
        and block_table.shape[1] * key.shape[1] >= _TOPK
    )
    tile = _query_tile(tokens, heads, owners is not None, key, key_rope, staged)
    workspace = _split_workspace(query, min(tokens, tile))
    stats = None
    if return_softmax_lse:
        stats = tuple(torch.empty((1, tokens, heads), device=query.device, dtype=torch.float32) for _ in range(2))
    # Always write to a fresh contiguous TND tensor, even for transposed queries.
    output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    for start in range(0, tokens, tile):
        rows = slice(start, min(start + tile, tokens))
        _attention_tile(
            query[rows],
            query_rope[rows],
            key,
            key_rope,
            sparse_indices[rows],
            block_table[rows] if owners is None else block_table,
            None if owners is None else owners[rows],
            lengths[rows],
            scale,
            staged,
            workspace,
            output[rows],
            None if stats is None else (stats[0][:, rows], stats[1][:, rows]),
        )
    return output if stats is None else (output, *stats)
