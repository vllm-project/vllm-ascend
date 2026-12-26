# SPDX-License-Identifier: Apache-2.0
"""Verified V3 paged Triton attention arithmetic, shared by Prefill and Decode.

Initial scope: BF16 TND queries, PA_BSND shared KV, one query/request,
sparse_mode=3, attention_mode=2, sparse_block_size=1. No CPU tensor reads.
"""
import threading

import torch
import math
import triton
import triton.language as tl

from .metadata import prepare_query_metadata


@triton.jit
def _paged_decode(Q, QR, K, R, V, I, BT, L, O, M, Z, OWNERS,
                  SQ0: tl.constexpr, SQ1: tl.constexpr,
                  SR0: tl.constexpr, SR1: tl.constexpr,
                  SK0: tl.constexpr, SK1: tl.constexpr,
                  SKR0: tl.constexpr, SKR1: tl.constexpr,
                  SV0: tl.constexpr, SV1: tl.constexpr,
                  SI: tl.constexpr, SB: tl.constexpr,
                  SO0: tl.constexpr, SO1: tl.constexpr,
                  H: tl.constexpr, D: tl.constexpr, RD: tl.constexpr,
                  PS: tl.constexpr, TOPK: tl.constexpr,
                  SCALE: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr, SHARED_KV: tl.constexpr,
                  SPLITS: tl.constexpr, T: tl.constexpr, EXP2: tl.constexpr,
                  COMPENSATE_P: tl.constexpr, MAPPED_BT: tl.constexpr):
    token = tl.program_id(0)
    table_row = token
    if MAPPED_BT:
        table_row = tl.load(OWNERS + token)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    rd = tl.arange(0, RD)
    n = tl.arange(0, BN)
    q = tl.load(Q + token * SQ0 + head[:, None] * SQ1 + d[None, :], mask=head[:, None] < H, other=0)
    qr = tl.load(QR + token * SR0 + head[:, None] * SR1 + rd[None, :], mask=head[:, None] < H, other=0)
    length = tl.load(L + token)
    valid_count = tl.minimum(length, TOPK)
    acc = tl.zeros((BH, D), tl.float32)
    maximum = tl.full((BH,), -float('inf'), tl.float32)
    total = tl.zeros((BH,), tl.float32)
    segment = tl.program_id(2)
    segment_tiles = tl.cdiv(TOPK, BN * SPLITS)
    for start in range(segment * segment_tiles, tl.minimum((segment + 1) * segment_tiles, tl.cdiv(valid_count, BN))):
        offsets = start * BN + n
        index = tl.load(I + token * SI + offsets, mask=offsets < valid_count, other=-1)
        valid = (offsets < valid_count) & (index >= 0) & (index < length)
        logical = tl.maximum(index, 0)
        # Page 32768 at 128 x 512 elements already exceeds signed int32 offsets.
        page = tl.load(BT + table_row * SB + logical // PS, mask=valid, other=0).to(tl.int64)
        valid = valid & (page >= 0)
        page = tl.maximum(page, 0)
        row = logical % PS
        keys = tl.load(K + page[:, None] * SK0 + row[:, None] * SK1 + d[None, :],
                       mask=valid[:, None], other=0)
        ropes = tl.load(R + page[:, None] * SKR0 + row[:, None] * SKR1 + rd[None, :],
                        mask=valid[:, None], other=0)
        logits = (tl.dot(q, tl.trans(keys)) +
                  tl.dot(qr, tl.trans(ropes))) * SCALE
        if EXP2:
            logits = logits * 1.4426950408889634
        logits = tl.where(valid[None, :], logits, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        if EXP2:
            alpha = tl.exp2(maximum - safe_max)
            probabilities = tl.exp2(logits - safe_max[:, None])
        else:
            alpha = tl.exp(maximum - safe_max)
            probabilities = tl.exp(logits - safe_max[:, None])
        if SHARED_KV:
            values = keys
        else:
            values = tl.load(V + page[:, None] * SV0 + row[:, None] * SV1 + d[None, :],
                             mask=valid[:, None], other=0)
        p_hi = probabilities.to(q.dtype)
        contribution = tl.dot(p_hi, values).to(tl.float32)
        if COMPENSATE_P:
            p_lo = (probabilities - p_hi.to(tl.float32)).to(q.dtype)
            contribution += tl.dot(p_lo, values).to(tl.float32)
        acc = acc * alpha[:, None] + contribution
        total = total * alpha + tl.sum(probabilities, 1)
        maximum = new_max
    if SPLITS == 1:
        result = acc / tl.where(total > 0, total, 1.)[:, None]
        tl.store(O + token * SO0 + head[:, None] * SO1 + d[None, :], result, mask=head[:, None] < H)
    else:
        tl.store(O + segment * T * H * D + token * SO0 + head[:, None] * SO1 + d[None, :], acc, mask=head[:, None] < H)
        tl.store(M + segment * T * H + token * H + head, maximum, mask=head < H)
        tl.store(Z + segment * T * H + token * H + head, total, mask=head < H)


@triton.jit
def _merge_partials(P, M, Z, O, MAX_OUT, SUM_OUT, L, TOPK: tl.constexpr,
                    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                    SPLITS: tl.constexpr, BH: tl.constexpr, EXP2: tl.constexpr, WRITE_STATS: tl.constexpr):
    token = tl.program_id(0)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    splits = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    maxima = tl.load(M + splits[:, None] * T * H + token * H + heads[None, :], mask=heads[None, :] < H, other=-float('inf'))
    global_max = tl.max(maxima, 0)
    safe_max = tl.where(global_max == -float('inf'), 0., global_max)
    result = tl.zeros((BH, D), tl.float32)
    denominator = tl.zeros((BH,), tl.float32)
    for split in range(SPLITS):
        m = tl.load(M + split * T * H + token * H + heads, mask=heads < H, other=-float('inf'))
        z = tl.load(Z + split * T * H + token * H + heads, mask=heads < H, other=0)
        if EXP2:
            weight = tl.exp2(m - safe_max)
        else:
            weight = tl.exp(m - safe_max)
        partial = tl.load(P + split * T * H * D + token * H * D + heads[:, None] * D + d[None, :], mask=heads[:, None] < H, other=0)
        result += partial * weight[:, None]
        denominator += z * weight
    result = result / tl.where(denominator > 0, denominator, 1.)[:, None]
    tl.store(O + token * H * D + heads[:, None] * D + d[None, :], result, mask=heads[:, None] < H)
    if WRITE_STATS:
        maximum = global_max
        if EXP2:
            maximum = maximum * 0.6931471805599453
        # Native TND, single KV head: [1, tokens, query_heads].
        offsets = token * H + heads
        # Native finite mask sentinel: all masked slots have equal scores.
        # A zero-length row has no slots and returns zero statistics.
        slots = tl.maximum(0, tl.minimum(tl.load(L + token), TOPK))
        empty_max = tl.where(slots > 0, -2.0e38, 0.)
        tl.store(MAX_OUT + offsets, tl.where(denominator > 0, maximum, empty_max), mask=heads < H)
        tl.store(SUM_OUT + offsets, tl.where(denominator > 0, denominator, slots), mask=heads < H)


def sparse_flash_attention_v3(*, query, key, value, sparse_indices, scale_value,
                              sparse_block_size, block_table,
                              actual_seq_lengths_query, actual_seq_lengths_kv,
                              query_rope, key_rope, layout_query='TND',
                              layout_kv='PA_BSND', sparse_mode=3, attention_mode=2,
                              block_n=32, split_k=1, head_block=16, auto_bind=True, use_exp2=False,
                              compensate_probabilities=False, out=None,
                              block_table_owners=None, workspace=None, stats_out=None):
    """Return output and optional max/sum for the split-K merge.

    Caller must supply one query/request, cumulative query lengths=1..T,
    valid block mappings and all tensors on the same NPU. Unsupported
    speculative/prefill metadata is not silently converted or copied to CPU.
    """
    if (layout_query, layout_kv, sparse_mode, attention_mode, sparse_block_size) != ('TND', 'PA_BSND', 3, 2, 1):
        raise ValueError('V3 prototype supports paged single-query Decode only')
    if query.ndim != 3 or key.ndim != 4 or key.shape[2] != 1:
        raise ValueError('Expected TND query and shared-head PA_BSND cache')
    t, h, d = query.shape
    if t < 1 or h < 1 or not math.isfinite(float(scale_value)) or float(scale_value) <= 0:
        raise ValueError('Positive dimensions and finite positive scale required')
    if d != 512 or query_rope.shape != (t, h, 64) or value.shape != key.shape:
        raise ValueError('Prototype requires latent512/rope64 and matching KV')
    mapped = block_table_owners is not None
    if sparse_indices.shape[:2] != (t, 1) or (not mapped and block_table.shape[0] != t) or actual_seq_lengths_kv.numel() != t or actual_seq_lengths_query.numel() != t:
        raise ValueError('One query per request required')
    if key_rope.shape != (*key.shape[:3], 64) or key.shape[-1] != d:
        raise ValueError('Paged KV/RoPE shapes differ')
    if sparse_indices.ndim != 3 or sparse_indices.shape[-1] < 1 or block_table.ndim != 2:
        raise ValueError('Expected nonempty T1K indices and 2D block table')
    if any(x.stride(-1) != 1 for x in (query, query_rope, key, value, key_rope, sparse_indices, block_table)):
        raise ValueError('All last dimensions must have unit stride')
    if any(x.dtype not in (torch.int32, torch.int64) for x in (sparse_indices, block_table, actual_seq_lengths_query, actual_seq_lengths_kv)):
        raise ValueError('Integer indices/metadata required')
    if any(x.ndim != 1 or x.stride(0) != 1 for x in (actual_seq_lengths_query, actual_seq_lengths_kv)):
        raise ValueError('Contiguous 1D sequence metadata required')
    tensors = (query, key, value, sparse_indices, block_table, actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope)
    if mapped:
        if (block_table_owners.shape != (t,) or block_table_owners.stride(0) != 1
                or block_table_owners.dtype not in (torch.int32, torch.int64)
                or block_table.shape[0] < 1):
            raise ValueError('Contiguous integer query-to-request owners required')
        tensors = (*tensors, block_table_owners)
    if any(x.device != query.device for x in tensors) or query.device.type != 'npu':
        raise ValueError('All tensors must reside on the same NPU')
    if any(x.dtype != torch.bfloat16 for x in (query, key, value, query_rope, key_rope)):
        raise ValueError('Prototype BF16 only')
    if block_n not in (16, 32):
        raise ValueError('Only tile16/32 experiments enabled; tile64 exceeds 910B3 UB capacity')
    if head_block not in (8, 16):
        raise ValueError('Head block must be8 or16, fixed independently of batch')
    if split_k not in (1, 4, 8):
        raise ValueError('Experimental split count must be 1,4,8; independent of batch size')
    if stats_out is not None and split_k == 1:
        raise ValueError('Statistics require the split-K merge')
    # Native Q can be a noncontiguous T/H transpose. Merge writes contiguous
    # TND, so never inherit that input storage layout via empty_like.
    if out is not None:
        if (out.shape != (t, h, d) or out.dtype != query.dtype
                or out.device != query.device or not out.is_contiguous()):
            raise ValueError('out must be contiguous TND with query dtype/device')
        # Inputs must remain immutable until both attention kernels complete.
        if any(out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
               for x in tensors):
            raise ValueError('out must not alias attention inputs')
    output = out if out is not None else torch.empty((t, h, d), dtype=query.dtype, device=query.device)
    capacity = t
    if workspace is not None:
        if split_k == 1 or len(workspace) != 3:
            raise ValueError('Three split-K buffers required')
        partials, maxima, totals = workspace
        if partials.ndim != 4:
            raise ValueError('Malformed partial workspace')
        capacity = partials.shape[1]
        if (capacity < t or partials.shape != (split_k, capacity, h, d)
                or maxima.shape != (split_k, capacity, h) or totals.shape != maxima.shape
                or any(x.dtype != torch.float32 or x.device != query.device or not x.is_contiguous()
                       for x in workspace)):
            raise ValueError('Workspace shape/dtype/device differs')
        occupied = {x.untyped_storage().data_ptr() for x in (*tensors, output)}
        for buffer in workspace:
            pointer = buffer.untyped_storage().data_ptr()
            if pointer in occupied:
                raise ValueError('Workspace must not alias inputs/output/other buffers')
            occupied.add(pointer)
    else:
        partials = output if split_k == 1 else torch.empty((split_k, t, h, d), device=query.device, dtype=torch.float32)
        maxima = output if split_k == 1 else torch.empty((split_k, t, h), device=query.device, dtype=torch.float32)
        totals = output if split_k == 1 else torch.empty_like(maxima)
    partial_view = output if split_k == 1 else partials[0]
    _paged_decode[(t, triton.cdiv(h, head_block), split_k)](
        query, query_rope, key, key_rope, value, sparse_indices, block_table, actual_seq_lengths_kv, partials, maxima, totals,
        block_table_owners if mapped else actual_seq_lengths_kv,
        *query.stride()[:2], *query_rope.stride()[:2], *key.stride()[:2],
        *key_rope.stride()[:2], *value.stride()[:2], sparse_indices.stride(0), block_table.stride(0),
        *partial_view.stride()[:2], H=h, D=d, RD=64, PS=key.shape[1], TOPK=sparse_indices.shape[-1],
        SCALE=float(scale_value), BN=block_n, BH=head_block,
        SHARED_KV=(key.data_ptr() == value.data_ptr() and key.stride() == value.stride()),
        SPLITS=split_k, T=capacity, EXP2=use_exp2, COMPENSATE_P=compensate_probabilities, MAPPED_BT=mapped,
        enable_mixed_cv=True, enable_auto_bind_sub_block=auto_bind)
    if split_k > 1:
        max_out, sum_out = (output, output) if stats_out is None else stats_out
        _merge_partials[(t, triton.cdiv(h, 16))](partials, maxima, totals, output, max_out, sum_out,
            actual_seq_lengths_kv, TOPK=sparse_indices.shape[-1],
            T=capacity, H=h, D=d, SPLITS=split_k, BH=16, EXP2=use_exp2,
            WRITE_STATS=stats_out is not None,
            enable_mixed_cv=True, enable_auto_bind_sub_block=True)
    return (output, None, None) if stats_out is None else (output, *stats_out)



_scratch_local = threading.local()


def _split_workspace(query, splits, capacity):
    shape = (splits, capacity, query.shape[1])
    make = lambda: (torch.empty((*shape, query.shape[2]), device=query.device, dtype=torch.float32),
                    torch.empty(shape, device=query.device, dtype=torch.float32),
                    torch.empty(shape, device=query.device, dtype=torch.float32))
    # Graph replay may run on another stream. Capture owns its allocations.
    if torch.npu.is_current_stream_capturing():
        return make()
    stream = torch.npu.current_stream(query.device)
    key = (query.device, stream.npu_stream, splits, query.shape[1], query.shape[2])
    entry = getattr(_scratch_local, "last", None)
    if entry is None or entry[0] != key or entry[1] < capacity:
        entry = (key, capacity, make())
        _scratch_local.last = entry
    return entry[2]


def unified_attention(*, query, query_rope, key, key_rope, sparse_indices, block_table,
              cumulative, sequence, scale, splits, decode, prefill, concatenate, record,
              query_tile=256, return_softmax_lse=False):
    tokens, requests = query.shape[0], sequence.numel()
    if requests < 1 or tokens < requests or cumulative.numel() != requests:
        raise ValueError('Malformed packed-query metadata')
    if tokens == requests:
        owners, lengths = None, sequence
        cum = torch.arange(1, tokens+1, device=query.device, dtype=cumulative.dtype)
    else:
        owners, lengths, cum = prepare_query_metadata(cumulative, sequence, tokens, need_cumulative=True)
    table = block_table
    if query_tile < 1:
        raise ValueError('Positive query tile required')
    workspace = _split_workspace(query, splits, min(tokens, query_tile)) if splits > 1 else None
    stats = None
    if return_softmax_lse:
        stats = tuple(torch.empty((1, tokens, query.shape[1]), device=query.device, dtype=torch.float32)
                      for _ in range(2))
    def run(start, end, out=None):
        return decode(query=query[start:end], query_rope=query_rope[start:end], key=key, value=key,
            key_rope=key_rope, sparse_indices=sparse_indices[start:end],
            block_table=table[start:end] if owners is None else table,
            actual_seq_lengths_query=cum[:end-start], actual_seq_lengths_kv=lengths[start:end],
            scale_value=scale, sparse_block_size=1, layout_query='TND',
            layout_kv='PA_BSND', sparse_mode=3, attention_mode=2, split_k=splits,
            compensate_probabilities=True, out=out,
            block_table_owners=None if owners is None else owners[start:end], workspace=workspace,
            stats_out=None if stats is None else (stats[0][:, start:end], stats[1][:, start:end]))[0]
    if tokens <= query_tile:
        output = run(0, tokens)
    else:
        output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        for start in range(0, tokens, query_tile):
            end = min(tokens, start + query_tile)
            run(start, end, out=output[start:end])
    record(dict(kernel='triton_unified_candidate', tokens=tokens,
                output_dtype=str(output.dtype), model_softmax_scale=scale))
    return output if stats is None else (output, *stats)
