# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify a paged GDN window and emit replay records on Ascend."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_aicore_num,
    init_device_properties_triton,
    insert_slice,
)

try:
    from triton.language.extra.cann.extension import (
        PIPE,
        scope,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    # Older Triton-Ascend releases can still use the separate projection and verify kernels.
    scope = None

# The projection kernels pad MTP1–3 to four tokens. Each packed tile holds K then Q.
_HEAD_DIM = tl.constexpr(128)
_MIX_SCALE = tl.constexpr(_HEAD_DIM.value**-0.5)
_MAX_WINDOW = tl.constexpr(4)
_QK_ROWS = 2 * _MAX_WINDOW
_GATE_ROWS = 2 * _MAX_WINDOW  # beta then decay
_REPLAY_VECTOR_WIDTH = 2 * _HEAD_DIM  # correction and key precede scalar decay
_QK_NORM_EPS = tl.constexpr(1e-6)
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)

# Ping-pong projection and Gram buffers. Pair each cross-core set with its wait.
_SLOTS = 2
_PROJECTION_READY = tl.constexpr(6)
_SLOT_RELEASED = tl.constexpr(5)
# A3 graph replay needs more rows to amortize MIX synchronization with fewer local key heads.
_MIN_MIX_ROWS = {16: 9, 8: 16}
_MAX_GQA = 4  # Largest value-head group supported by the split projection path.

# Keep enough A5 programs in flight when doubling the value tile to reduce repeated K loads.
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96


@triton.jit
def _softplus(x, beta, threshold):
    scaled = beta * x
    return tl.where(scaled <= threshold, tl.log(1.0 + tl.exp(scaled)) / beta, x)


@triton.jit
def _pack_qk_and_gates(
    q_ptr,
    k_ptr,
    packed_ptr,
    replay_ptr,
    pages_ptr,
    REPLAY_STRIDES: tl.constexpr,
    SI: tl.constexpr,
    WINDOW: tl.constexpr,
    offsets_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    gates_ptr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    STRIDE_A_LOG: tl.constexpr,
    STRIDE_DT_BIAS: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SL: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(offsets_ptr + row * SL)
    count = tl.load(offsets_ptr + (row + 1) * SL) - start
    if count <= 0:
        return
    t = tl.arange(0, _MAX_WINDOW)
    k = tl.arange(0, HK * _HEAD_DIM)
    tok = start + tl.minimum(t, count - 1)
    keys = tl.load(k_ptr + tok[:, None] * SK + k[None, :])
    queries = tl.load(q_ptr + tok[:, None] * SQ + k[None, :])
    group = row * HK + k[None, :] // _HEAD_DIM
    dst = packed_ptr + group * (_QK_ROWS * _HEAD_DIM) + t[:, None] * _HEAD_DIM + k[None, :] % _HEAD_DIM
    tl.store(dst, keys)
    tl.store(dst + _MAX_WINDOW * _HEAD_DIM, queries)
    heads = tl.arange(0, BLOCK_HV)[None, :]
    mask = heads < HV if HV != BLOCK_HV else None
    other = 0.0 if mask is not None else None
    xv = tl.load(a_ptr + tok[:, None] * SA + heads, mask, other).to(tl.float32) + tl.load(
        dt_bias_ptr + heads * STRIDE_DT_BIAS, mask, other
    ).to(tl.float32)
    bv = tl.sigmoid(tl.load(b_ptr + tok[:, None] * SB + heads, mask, other).to(tl.float32))
    neg_a = -tl.exp(tl.load(a_log_ptr + heads * STRIDE_A_LOG, mask, other).to(tl.float32))
    decay = tl.exp(neg_a * _softplus(xv, SOFTPLUS_BETA, SOFTPLUS_THRESHOLD))
    at = gates_ptr + row * (_GATE_ROWS * BLOCK_HV) + t[:, None] * BLOCK_HV + heads
    # Write all valid decay scalars together instead of one store per head and token.
    page = tl.load(pages_ptr + row * SI).to(tl.int64)
    if page > 0:
        record = page * REPLAY_STRIDES[0] + heads * REPLAY_STRIDES[1] + t[:, None] * REPLAY_STRIDES[2]
        valid = (heads < HV) & (t[:, None] < tl.minimum(count, WINDOW))
        tl.store(replay_ptr + record + _REPLAY_VECTOR_WIDTH * REPLAY_STRIDES[3], decay, valid)
    tl.store(at, bv)
    tl.store(at + _MAX_WINDOW * BLOCK_HV, decay)


@triton.jit
def _project_and_gram(
    packed_ptr,
    state_ptr,
    projection_ptr,
    gram_ptr,
    pages_ptr,
    offsets_ptr,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    STATE_STRIDES: tl.constexpr,
    SI: tl.constexpr,
    SL: tl.constexpr,
):
    i = tl.program_id(0)
    h = i % HK
    row = i // HK
    page = tl.load(pages_ptr + row * SI).to(tl.int64)
    if page <= 0:
        return
    start = tl.load(offsets_ptr + row * SL)
    count = tl.load(offsets_ptr + (row + 1) * SL) - start
    if count <= 0:
        return
    m = tl.arange(0, _QK_ROWS)
    # Read two value heads together only when their rows are adjacent.
    DENSE_HEADS: tl.constexpr = STATE_STRIDES[1] == _HEAD_DIM * STATE_STRIDES[2]
    WIDTH: tl.constexpr = GQA * _HEAD_DIM if GQA == 2 and DENSE_HEADS else _HEAD_DIM
    n = tl.arange(0, WIDTH)
    k = tl.arange(0, _HEAD_DIM)
    x = tl.load(packed_ptr + i * (_QK_ROWS * _HEAD_DIM) + m[:, None] * _HEAD_DIM + k[None, :])
    for part in tl.static_range(GQA * _HEAD_DIM // WIDTH):
        if DENSE_HEADS:
            rows = (h * GQA * _HEAD_DIM + part * WIDTH + n[:, None]) * STATE_STRIDES[2]
        else:
            rows = (h * GQA + part) * STATE_STRIDES[1] + n[:, None] * STATE_STRIDES[2]
        state = tl.load(state_ptr + page * STATE_STRIDES[0] + rows + k[None, :] * STATE_STRIDES[3])
        proj = tl.dot(x, tl.trans(state), out_dtype=tl.float32)
        tl.store(
            projection_ptr + (i * _QK_ROWS + m[:, None]) * (GQA * _HEAD_DIM) + part * WIDTH + n[None, :],
            proj,
        )
    gram = tl.dot(x, tl.trans(x), out_dtype=tl.float32)
    tl.store(gram_ptr + i * (_QK_ROWS * _QK_ROWS) + m[:, None] * _QK_ROWS + m[None, :], gram)


@triton.jit
def _gated_rmsnorm(x, weight, gate, eps):
    x = x.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / _HEAD_DIM + eps)
    return x * rstd[:, None] * weight * gate


@triton.jit
def _history_decay(history, decay, U: tl.constexpr, T: tl.constexpr):
    weight = 1.0
    for step in tl.static_range(U + 1, T):
        weight *= history[step][2]
    return weight * decay


@triton.jit
def _matrix_entry(x, ROW: tl.constexpr, COL: tl.constexpr):
    return extract_slice(x, (ROW, COL), (1, 1), (1, 1))


@triton.jit
def _head_row(x, T: tl.constexpr):
    return extract_slice(x, (T, 0), (1, _HEAD_DIM), (1, 1))


@triton.jit
def _gram_entry(gram, K: tl.constexpr, T: tl.constexpr, QUERY: tl.constexpr, MIX_BANDS: tl.constexpr):
    # MIX keeps interleaved Q/K rows in a local tensor. The split path packs K then Q in GM.
    if MIX_BANDS:
        return _matrix_entry(gram, MIX_BANDS * K + 1, MIX_BANDS * T + (0 if QUERY else 1))
    else:
        return tl.load(gram + K * _QK_ROWS + T + (_MAX_WINDOW if QUERY else 0))


@triton.jit
def _recurrent_step(
    k_proj, q_proj, gram, val, beta, decay, kn, qn, prefix, history, T: tl.constexpr, MIX_BANDS: tl.constexpr
):
    prefix *= decay
    pred = k_proj * (prefix * kn)
    weights = ()
    for u in tl.static_range(T):
        weight = _history_decay(history, decay, u, T)
        weights += (weight,)
        pred += history[u][0] * (weight * _gram_entry(gram, u, T, False, MIX_BANDS) * history[u][1] * kn)
    correction = (val - pred) * beta
    # Defer the split path Q load until the prediction has consumed K.
    if not MIX_BANDS:
        q_proj = tl.load(q_proj)
    result = q_proj * (prefix * qn)
    for u in tl.static_range(T):
        result += history[u][0] * (weights[u] * _gram_entry(gram, u, T, True, MIX_BANDS) * history[u][1] * qn)
    result += correction * (_gram_entry(gram, T, T, True, MIX_BANDS) * kn * qn)
    return result, correction, prefix, history + ((correction, kn, decay),)


@triton.jit
def _qk_norm(gram, ROW: tl.constexpr):
    # A vector square root changes rounding on A3.
    return tl.sqrt(_matrix_entry(gram, ROW, ROW) + _QK_NORM_EPS)


@triton.jit
def _mix_inverse_norms(gram, BANDS: tl.constexpr, ROWS: tl.constexpr):
    # Batch only the reciprocals, one Q/K pair per row.
    roots = tl.full((ROWS, 2), 0.0, tl.float32)
    for t in tl.static_range(ROWS):
        for band in tl.static_range(2):
            norm = _qk_norm(gram, t * BANDS + band)
            roots = insert_slice(roots, norm, (t, band), (1, 1), (1, 1))
    return tl.abs(1.0 / roots)


@triton.jit
def _mix_step(inputs, inv_norms, state, T: tl.constexpr, MIX_BANDS: tl.constexpr):
    proj, qp, gram, keys, vals, bs, ds = inputs
    rec, prefix, history, results = state
    beta = extract_slice(bs, (T,), (1,), (1,))[:, None]
    decay = extract_slice(ds, (T,), (1,), (1,))[:, None]
    if inv_norms is None or inv_norms.shape[0] <= T:
        # abs prevents the compiler from folding the division into the projection.
        kn = tl.abs(1.0 / _qk_norm(gram, MIX_BANDS * T + 1))
        qn = tl.abs(1.0 / _qk_norm(gram, MIX_BANDS * T))
    else:
        kn = _matrix_entry(inv_norms, T, 1)
        qn = _matrix_entry(inv_norms, T, 0)
    val = _head_row(vals, T)
    k_proj = _head_row(proj, T)
    q_proj = _head_row(qp, T)
    result, correction, prefix, history = _recurrent_step(
        k_proj, q_proj, gram, val, beta, decay, kn, qn, prefix, history, T, MIX_BANDS
    )
    key = _head_row(keys, T)
    rec = insert_slice(rec, correction, (T, 0), (1, _HEAD_DIM), (1, 1))
    rec = insert_slice(rec, key * kn, (T, _HEAD_DIM), (1, _HEAD_DIM), (1, 1))
    results = insert_slice(results, (result * _MIX_SCALE).to(tl.bfloat16), (T, 0), (1, _HEAD_DIM), (1, 1))
    return rec, prefix, history, results


@triton.jit
def _load_mix_tile(
    projection_ptr, gram_ptr, slot, part, GQA: tl.constexpr, ROWS: tl.constexpr, STORED_ROWS: tl.constexpr
):
    BANDS: tl.constexpr = GQA + 2
    WIDTH: tl.constexpr = GQA * _HEAD_DIM
    HEADS_PER_AIV: tl.constexpr = (GQA + 1) // 2
    tt = tl.arange(0, _MAX_WINDOW)[:, None]
    sync_block_wait("cube", "vector", _PROJECTION_READY)
    m = tl.arange(0, ROWS)
    gram_rows = extract_slice(m, (0,), (STORED_ROWS,), (1,))
    gram = tl.load(gram_ptr + (slot * STORED_ROWS + gram_rows[:, None]) * ROWS + m[None, :])
    col = tl.arange(0, _HEAD_DIM * HEADS_PER_AIV)[None, :]
    pp = projection_ptr + (slot * STORED_ROWS + tt * BANDS) * WIDTH + part * _HEAD_DIM + col
    qs = tl.load(pp)
    ps = tl.load(pp + WIDTH)
    sync_block_set("vector", "cube", _SLOT_RELEASED, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    return qs, ps, gram


@triton.jit
def _mix_kv(k_ptr, v_ptr, tokens, count, head, col, TOKEN_STRIDE: tl.constexpr):
    mask = tl.arange(0, _MAX_WINDOW)[:, None] < count
    k_col = head * _HEAD_DIM + tl.arange(0, _HEAD_DIM)[None, :]
    keys = tl.load(k_ptr + tokens * TOKEN_STRIDE + k_col, mask, other=0.0)
    values = tl.load(v_ptr + tokens * TOKEN_STRIDE + col, mask, other=0.0)
    return keys.to(tl.float32), values.to(tl.float32)


@triton.jit
def _mix_gates(a_ptr, b_ptr, table_a, table_b, start, h, count, SA: tl.constexpr, SB: tl.constexpr):
    t = tl.arange(0, _MAX_WINDOW)
    toks = start + t
    hd = h + tl.arange(0, 1)
    neg = extract_slice(table_a, (h,), (1,), (1,))
    bias = extract_slice(table_b, (h,), (1,), (1,))
    beta = tl.sigmoid(tl.load(b_ptr + toks * SB + hd, t < count, other=0.0).to(tl.float32))
    x_gate = tl.load(a_ptr + toks * SA + hd, t < count, other=0.0).to(tl.float32) + bias
    decay = tl.exp(neg * _softplus(x_gate, 1.0, _SOFTPLUS_THRESHOLD))
    return beta, decay


@triton.jit
def _mix_recurrence(
    inputs,
    inv_norms,
    dest,
    state,
    steps,
    SO: tl.constexpr,
    BANDS: tl.constexpr,
    ROWS: tl.constexpr,
):
    # History grows at each step. Only fixed-size tiles cross the last branch.
    rp, weight, gate, out, eps, count = dest
    for t in tl.static_range(1, ROWS - 1):
        state = _mix_step(inputs, inv_norms, state, t, BANDS)
    records, x = state[0], state[3]
    if steps == ROWS:
        last = _mix_step(inputs, inv_norms, state, ROWS - 1, BANDS)
        records, x = last[0], last[3]
    row = tl.arange(0, ROWS)[:, None]
    records = extract_slice(records, (0, 0), (ROWS, _REPLAY_VECTOR_WIDTH), (1, 1))
    x = extract_slice(x, (0, 0), (ROWS, _HEAD_DIM), (1, 1))
    tl.store(rp + row * (_REPLAY_VECTOR_WIDTH + 1) + tl.arange(0, _REPLAY_VECTOR_WIDTH)[None, :], records, row < count)
    z = extract_slice(gate, (0, 0), (ROWS, _HEAD_DIM), (1, 1))
    tl.store(out + row * SO, _gated_rmsnorm(x, weight, z, eps), row < count)


@triton.jit
def _mix_project(
    q_ptr,
    state_ptr,
    buffers,
    count,
    slot,
    used,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    STORED_ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    TILE: tl.constexpr,
):
    projection_ptr, gram_ptr = buffers
    BANDS: tl.constexpr = GQA + 2
    WIDTH: tl.constexpr = GQA * _HEAD_DIM
    PITCH: tl.constexpr = triton.next_power_of_2(STORED_ROWS)
    # Keep the slot pitch fixed. Short windows never consume rows past the third K.
    STORE_ROWS: tl.constexpr = STORED_ROWS - BANDS if TILE < PITCH else STORED_ROWS
    n = tl.arange(0, _HEAD_DIM)[None, :]
    m = tl.arange(0, TILE)[:, None]
    ids = tl.arange(0, triton.next_power_of_2(WIDTH))
    if GQA == 3:
        ids = extract_slice(ids, (0,), (WIDTH,), (1,))
    x = tl.load(q_ptr + m * (HK * _HEAD_DIM) + n, m < count * BANDS - GQA, other=0.0)
    state = tl.load(state_ptr + ids[:, None] * _HEAD_DIM + n)
    gram = tl.dot(x, tl.trans(x), out_dtype=tl.float32)
    proj = tl.dot(x, tl.trans(state), out_dtype=tl.float32)
    if used >= SLOTS:
        sync_block_wait("vector", "cube", _SLOT_RELEASED, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    row = slot * STORED_ROWS + m
    tl.store(projection_ptr + row * WIDTH + ids[None, :], proj, m < STORE_ROWS)
    tl.store(gram_ptr + row * PITCH + tl.arange(0, TILE)[None, :], gram, m < STORE_ROWS)


@triton.jit
def _mix_job(offsets_ptr, pages_ptr, row, head, batch, SI: tl.constexpr):
    # Cube and Vector walk all rows of a head in the same order, including empty rows.
    start = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - start
    page = tl.load(pages_ptr + row * SI).to(tl.int64)
    wrap = row + 1 == batch
    return start, count, page, tl.where(wrap, 0, row + 1), head + wrap.to(tl.int32)


@triton.jit(do_not_specialize=["total"])
def _gdn_verify_mix_kernel(
    total,
    projection_ptr,
    gram_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    bias_ptr,
    state_ptr,
    replay_ptr,
    out_ptr,
    pages_ptr,
    offsets_ptr,
    norm_weight_ptr,
    z_ptr,
    eps,
    SS: tl.constexpr,
    REPLAY_STRIDES: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SO: tl.constexpr,
    SI: tl.constexpr,
    SZ: tl.constexpr,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    SLOTS: tl.constexpr,
    STORED_ROWS: tl.constexpr,
    DENSE_WINDOW: tl.constexpr,
):
    # Constant row stride lets Cube use a single strided copy. Skipping the
    # fifth band in GQA3 would require a gather inside the Cube scope.
    BANDS: tl.constexpr = GQA + 2
    HEADS_PER_AIV: tl.constexpr = (GQA + 1) // 2
    # Share the first two Q/K norm pairs across the extra GQA3 head in short windows.
    NORM_ROWS: tl.constexpr = _MAX_WINDOW if DENSE_WINDOW else (2 if GQA == 3 else 0)
    TOKEN_STRIDE: tl.constexpr = BANDS * HK * _HEAD_DIM
    ROWS: tl.constexpr = triton.next_power_of_2(STORED_ROWS)
    SHORT_ROWS: tl.constexpr = triton.next_power_of_2(STORED_ROWS - BANDS)
    WIDTH: tl.constexpr = GQA * _HEAD_DIM
    pid = tl.program_id(0)
    # Only valid pages with tokens consume a slot. Release it once both AIVs have loaded the matrices.
    batch = total // HK
    cores = tl.num_programs(0)
    base = total // cores
    extra = total % cores
    waves = base + (pid < extra).to(tl.int32)
    begin = pid * base + tl.minimum(pid, extra)
    with scope(core_mode="cube"):
        row, head = begin % batch, begin // batch
        used = 0
        for _ in range(waves):
            start, count, page, row, next_head = _mix_job(offsets_ptr, pages_ptr, row, head, batch, SI)
            if (count > 0) & (page > 0):
                slot = pid * SLOTS + used % SLOTS
                buffers = (projection_ptr, gram_ptr)
                src = q_ptr + start * TOKEN_STRIDE + head * _HEAD_DIM
                state = state_ptr + page * SS + head * WIDTH * _HEAD_DIM
                # GQA3 needs 17 rows for four tokens, but only 12 for three.
                if GQA == 3 and not DENSE_WINDOW and count < _MAX_WINDOW:
                    _mix_project(src, state, buffers, count, slot, used, HK, GQA, STORED_ROWS, SLOTS, SHORT_ROWS)
                else:
                    _mix_project(src, state, buffers, count, slot, used, HK, GQA, STORED_ROWS, SLOTS, ROWS)
                used += 1
                sync_block_set("cube", "vector", _PROJECTION_READY)
            head = next_head
        for _ in range(tl.minimum(used, SLOTS)):
            sync_block_wait("vector", "cube", _SLOT_RELEASED, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with scope(core_mode="vector"):
        row, head = begin % batch, begin // batch
        queued = 0
        sid = sub_vec_id()
        ids_h = tl.arange(0, triton.next_power_of_2(HK * GQA))
        table_a = -tl.exp(tl.load(a_log_ptr + ids_h, ids_h < HK * GQA, other=0.0).to(tl.float32))
        table_b = tl.load(bias_ptr + ids_h, ids_h < HK * GQA, other=0.0).to(tl.float32)
        wt = tl.load(norm_weight_ptr + tl.arange(0, _HEAD_DIM)[None, :]).to(tl.float32)
        for _ in range(waves):
            start, count, page, row, next_head = _mix_job(offsets_ptr, pages_ptr, row, head, batch, SI)
            # GQA3 reads heads [0, 1] or [1, 2] for V, Z and the projections.
            # The first partition consumes and writes only head 0.
            part = sid if GQA == 2 else sid ^ (queued & 1)
            owned = 1 if GQA == 2 else 1 + part
            first_head = head * GQA + part
            tt = tl.arange(0, _MAX_WINDOW)[:, None]
            tok4 = start + tt
            channels = tl.arange(0, HEADS_PER_AIV * _HEAD_DIM)[None, :]
            col = first_head * _HEAD_DIM + channels
            if page <= 0:
                tl.store(out_ptr + tok4 * SO + col, 0.0, (tt < count) & (channels < owned * _HEAD_DIM))
            elif count > 0:
                slot = pid * SLOTS + queued % SLOTS
                queued += 1
                n = tl.arange(0, _HEAD_DIM)[None, :]
                # Dense windows hide K/V loads behind Cube. Short windows release the slot first.
                if DENSE_WINDOW:
                    keys, values = _mix_kv(k_ptr, v_ptr, tok4, count, head, col, TOKEN_STRIDE)
                first_beta, first_decay = _mix_gates(a_ptr, b_ptr, table_a, table_b, start, first_head, count, SA, SB)
                gates = tl.sigmoid(tl.load(z_ptr + tok4 * SZ + col, tt < count, other=0.0).to(tl.float32))
                qs, ps, gram = _load_mix_tile(projection_ptr, gram_ptr, slot, part, GQA, ROWS, STORED_ROWS)
                inv_norms = _mix_inverse_norms(gram, BANDS, NORM_ROWS) if NORM_ROWS else None
                if not DENSE_WINDOW:
                    keys, values = _mix_kv(k_ptr, v_ptr, tok4, count, head, col, TOKEN_STRIDE)
                for lane in range(owned):
                    h = first_head + lane
                    out = out_ptr + start * SO + h * _HEAD_DIM + n
                    offset = lane * _HEAD_DIM
                    vals = extract_slice(values, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    zv = extract_slice(gates, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    qp = extract_slice(qs, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    proj = extract_slice(ps, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    if lane == 0:
                        bs, ds = first_beta, first_decay
                    else:
                        bs, ds = _mix_gates(a_ptr, b_ptr, table_a, table_b, start, h, count, SA, SB)
                    rp = replay_ptr + page * REPLAY_STRIDES[0] + h * REPLAY_STRIDES[1]
                    # A column store reduces waits in the GQA3 head loop. GQA2 has a single lane.
                    t = tt if GQA == 3 else tl.arange(0, _MAX_WINDOW)
                    tl.store(rp + t * REPLAY_STRIDES[2] + _REPLAY_VECTOR_WIDTH, tl.reshape(ds, t.shape), t < count)
                    inputs = (proj, qp, gram, keys, vals, bs, ds)
                    dest = (rp, wt, zv, out, eps, count)
                    steps = _MAX_WINDOW if DENSE_WINDOW and GQA == 3 else count
                    # Share the first step so its Q/K normalization stays outside the length branches.
                    initial = (
                        tl.full((_MAX_WINDOW, _REPLAY_VECTOR_WIDTH), 0.0, tl.float32),
                        1.0,
                        (),
                        tl.full((_MAX_WINDOW, _HEAD_DIM), 0, tl.bfloat16),
                    )
                    first = _mix_step(inputs, inv_norms, initial, 0, BANDS)
                    if steps > 2:
                        _mix_recurrence(inputs, inv_norms, dest, first, steps, SO, BANDS, _MAX_WINDOW)
                    else:
                        _mix_recurrence(inputs, inv_norms, dest, first, steps, SO, BANDS, 2)
            head = next_head


def _has_mix_layout(q, k, v, state, replay, starts, a_log, bias):
    # Each token has adjacent Q, K and GQA value bands of HK * head_dim elements.
    # The Cube reads the full row from Q, so separate Q/K/V allocations do not qualify.
    hk, hv = q.shape[2], v.shape[2]
    head_dim = q.shape[-1]
    record_width = 2 * head_dim + 1
    band_bytes = hk * head_dim * q.element_size()
    return (
        scope is not None
        # Unflatten may normalize singleton strides. Only multi-token views step between rows.
        and (q.shape[1] == 1 or q.stride(1) == k.stride(1) == v.stride(1) == (2 * hk + hv) * head_dim)
        and k.data_ptr() == q.data_ptr() + band_bytes
        and v.data_ptr() == q.data_ptr() + 2 * band_bytes
        and state.stride()[1:] == (head_dim * head_dim, head_dim, 1)
        and replay.stride()[1:] == (replay.shape[2] * record_width, record_width, 1)
        and starts.stride(0) == a_log.stride(0) == bias.stride(0) == 1
    )


def _verify_mix(qkv, gate_inputs, state, replay, starts, indices, out, sigmoid_norm):
    q, _, v = qkv
    a, b, _, _ = gate_inputs
    z, weight, eps = sigmoid_norm
    hk = q.shape[2]
    gqa = v.shape[2] // hk
    # The last token contributes only Q and K. Cube pads its inputs,
    # but neither the trailing value bands nor the padding need a GM slot.
    stored_rows = replay.shape[2] * (gqa + 2) - gqa
    gram_width = triton.next_power_of_2(stored_rows)
    width = gqa * v.shape[-1]
    init_device_properties_triton()
    batch = indices.numel()
    jobs = batch * hk
    # Batch Q/K reciprocals for near-full windows. Only GQA3 unrolls all steps.
    dense_window = q.shape[1] > batch * (replay.shape[2] - 1)
    # Use the smallest grid that preserves the maximum number of jobs per Cube.
    # Read its size through tl.num_programs so different grids share the same JIT variant.
    waves = triton.cdiv(jobs, get_aicore_num())
    cores = triton.cdiv(jobs, waves)
    slots = cores * _SLOTS
    buf = q.new_empty((slots * stored_rows * (width + gram_width),), dtype=torch.float32)
    _gdn_verify_mix_kernel[(cores,)](
        jobs,
        buf,
        buf[slots * stored_rows * width :],
        *qkv,
        *gate_inputs,
        state,
        replay,
        out,
        indices,
        starts,
        weight,
        z,
        eps,
        state.stride(0),
        replay.stride(),
        a.stride(0),
        b.stride(0),
        out.stride(1),
        indices.stride(0),
        z.stride(0),
        hk,
        gqa,
        _SLOTS,
        stored_rows,
        dense_window,
        multibuffer=False,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )
    return out


@triton.jit
def _store_gated_norm(
    results,
    weight_ptr,
    z_ptr,
    out_ptr,
    start,
    h,
    eps,
    SO: tl.constexpr,
    SZ: tl.constexpr,
    HEADS: tl.constexpr,
    COUNT: tl.constexpr,
):
    # Keep token and head axes separate for addressing, including three heads per key.
    TOKENS: tl.constexpr = triton.next_power_of_2(COUNT)
    ROWS: tl.constexpr = TOKENS * HEADS
    token = tl.arange(0, TOKENS)[:, None, None]
    if COUNT == 1:
        x = results[0]
    else:
        first = tl.where(token == 0, results[0][None, :, :], results[1][None, :, :])
        if COUNT == 2:
            x = tl.reshape(first, (ROWS, _HEAD_DIM))
        else:
            if COUNT == 3:
                last = results[2][None, :, :]
            else:
                last = tl.where(token == 2, results[2][None, :, :], results[3][None, :, :])
            x = tl.reshape(tl.where(token < 2, first, last), (ROWS, _HEAD_DIM))
    n = tl.arange(0, _HEAD_DIM)[None, :]
    channel = h * _HEAD_DIM + n
    z = tl.load(z_ptr + (start + token) * SZ + channel[None, :, :], token < COUNT, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + n).to(tl.float32)
    y = _gated_rmsnorm(x, weight, tl.sigmoid(tl.reshape(z, (ROWS, _HEAD_DIM))), eps)
    tl.store(
        out_ptr + (start + token) * SO + channel[None, :, :], tl.reshape(y, (TOKENS, HEADS, _HEAD_DIM)), token < COUNT
    )


@triton.jit
def _verify_value_group(
    gates_ptr,
    packed_ptr,
    v_ptr,
    projection_ptr,
    gram_ptr,
    out_ptr,
    replay_ptr,
    pages_ptr,
    offsets_ptr,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    SCALE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    WINDOW: tl.constexpr,
    REPLAY_STRIDES: tl.constexpr,
    SV: tl.constexpr,
    SO: tl.constexpr,
    SI: tl.constexpr,
    SL: tl.constexpr,
    norm_weight_ptr,
    z_ptr,
    eps,
    SZ: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // HK
    if GQA == 3:
        # Keep one program per key head without a non-power-of-two arange.
        lane = extract_slice(tl.arange(0, triton.next_power_of_2(GQA)), (0,), (GQA,), (1,))[:, None]
    else:
        lane = tl.arange(0, GQA)[:, None]
    h = (pid % HK) * GQA + lane
    page = tl.load(pages_ptr + row * SI).to(tl.int64)
    start = tl.load(offsets_ptr + row * SL)
    count = tl.load(offsets_ptr + (row + 1) * SL) - start
    if count <= 0:
        return
    n = tl.arange(0, _HEAD_DIM)[None, :]
    out = out_ptr + start * SO + h * _HEAD_DIM + n
    if page <= 0:
        for t in range(count):
            tl.store(out + t * SO, 0.0)
        return
    WIDTH: tl.constexpr = GQA * _HEAD_DIM
    pr = projection_ptr + pid * (_QK_ROWS * WIDTH) + lane * _HEAD_DIM + n
    gr = gram_ptr + pid * (_QK_ROWS * _QK_ROWS)
    rp = replay_ptr + page * REPLAY_STRIDES[0] + h * REPLAY_STRIDES[1]
    prefix = 1.0
    # Retain correction, inverse key norm and decay for each earlier token.
    results = ()
    history = ()
    for t in tl.static_range(WINDOW):
        if t > 0 and count <= t:
            if z_ptr is not None:
                _store_gated_norm(results, norm_weight_ptr, z_ptr, out_ptr, start, h, eps, SO, SZ, GQA, t)
            return
        tok = start + t
        gate = gates_ptr + row * (_GATE_ROWS * BLOCK_HV) + t * BLOCK_HV + h
        beta = tl.load(gate)
        decay = tl.load(gate + _MAX_WINDOW * BLOCK_HV)
        if USE_QK_L2NORM:
            kn = tl.rsqrt(tl.load(gr + t * (_QK_ROWS + 1)) + _QK_NORM_EPS)
            qn = tl.rsqrt(tl.load(gr + (_MAX_WINDOW + t) * (_QK_ROWS + 1)) + _QK_NORM_EPS)
        else:
            kn = 1.0
            qn = 1.0
        val = tl.load(v_ptr + tok * SV + h * _HEAD_DIM + n).to(tl.float32)
        k_proj = tl.load(pr + t * WIDTH)
        q_proj = pr + (_MAX_WINDOW + t) * WIDTH
        result, correction, prefix, history = _recurrent_step(
            k_proj, q_proj, gr, val, beta, decay, kn, qn, prefix, history, t, 0
        )
        key = tl.load(packed_ptr + (pid * _QK_ROWS + t) * _HEAD_DIM + n).to(tl.float32)
        if z_ptr is None:
            tl.store(out + t * SO, result * SCALE)
        else:
            # Preserve the BF16 rounding of the standalone Verify output.
            results += ((result * SCALE).to(tl.bfloat16),)
        record = rp + t * REPLAY_STRIDES[2] + n * REPLAY_STRIDES[3]
        tl.store(record, correction)
        tl.store(record + _HEAD_DIM * REPLAY_STRIDES[3], key * kn)

    if z_ptr is not None:
        _store_gated_norm(results, norm_weight_ptr, z_ptr, out_ptr, start, h, eps, SO, SZ, GQA, WINDOW)


def _verify_projected(
    qkv,
    gate_inputs,
    state,
    replay,
    starts,
    indices,
    out,
    sigmoid_norm,
    scale,
    softplus_beta,
    softplus_threshold,
    use_qk_l2norm_in_kernel,
):
    """Prepare gate views once and choose the A3 projection schedule at capture."""
    q, k, v = qkv
    a, b, a_log, bias = gate_inputs
    rows, window = indices.numel(), replay.shape[2]
    hk, dk = q.shape[2:]
    hv, dv = v.shape[2:]
    gqa = hv // hk
    # Both projection schedules use dense gate heads. The general recurrence
    # accepts strided gates and never needs this conversion.
    if a.stride(1) != 1:
        a = a.clone(memory_format=torch.contiguous_format)
    if b.stride(1) != 1:
        b = b.clone(memory_format=torch.contiguous_format)
    gate_inputs = a, b, a_log, bias
    # Only graph dimensions are available at capture. Never read live pages
    # or lengths here: they can change between replays of the same graph.
    tokens = q.shape[1]
    min_rows = _MIN_MIX_ROWS[hk]
    if (
        sigmoid_norm is not None
        and rows >= min_rows
        and (tokens > min_rows or rows > 2 * min_rows)
        and use_qk_l2norm_in_kernel
        and scale == dk**-0.5
        and softplus_beta == 1.0
        and softplus_threshold == _SOFTPLUS_THRESHOLD.value
        and _has_mix_layout(q, k, v, state, replay, starts, a_log, bias)
    ):
        return _verify_mix(qkv, gate_inputs, state, replay, starts, indices, out, sigmoid_norm)

    z, norm_weight, eps = sigmoid_norm if sigmoid_norm is not None else (None, None, 0.0)
    sq, sk, sv = q.stride(1), k.stride(1), v.stride(1)
    sz = z.stride(0) if z is not None else 0
    if z is not None and q.shape[1] == 1:
        # Singleton views never step between tokens. Reuse the packed QKV and QKVZ specializations.
        sq = sk = sv = 2 * hk * dk + hv * dv
        sz = sv + hv * dv
    block_hv = triton.next_power_of_2(hv)
    groups = rows * hk
    qk_rows = _QK_ROWS.value
    projection = q.new_empty((groups, qk_rows, gqa * dv), dtype=torch.float32)
    gram = q.new_empty((groups, qk_rows, qk_rows), dtype=torch.float32)
    packed_qk = q.new_empty((groups, qk_rows, dk))
    gates = q.new_empty((rows, _GATE_ROWS.value * block_hv), dtype=torch.float32)
    _pack_qk_and_gates[(rows,)](
        q,
        k,
        packed_qk,
        replay,
        indices,
        replay.stride(),
        indices.stride(0),
        window,
        starts,
        *gate_inputs,
        gates,
        hk,
        hv,
        block_hv,
        softplus_beta,
        softplus_threshold,
        a_log.stride(0),
        bias.stride(0),
        a.stride(0),
        b.stride(0),
        sq,
        sk,
        starts.stride(0),
    )
    _project_and_gram[(groups,)](
        packed_qk,
        state,
        projection,
        gram,
        indices,
        starts,
        hk,
        gqa,
        state.stride(),
        indices.stride(0),
        starts.stride(0),
    )
    _verify_value_group[(groups,)](
        gates,
        packed_qk,
        v,
        projection,
        gram,
        out,
        replay,
        indices,
        starts,
        hk,
        gqa,
        block_hv,
        scale,
        use_qk_l2norm_in_kernel,
        window,
        replay.stride(),
        sv,
        out.stride(1),
        indices.stride(0),
        starts.stride(0),
        norm_weight,
        z,
        eps,
        sz,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _gdn_recoverssm_verify_kernel(
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    state_ptr,
    replay_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    out_ptr,
    null_block_id,
    scale,
    softplus_beta,
    softplus_threshold,
    stride_a_log: tl.constexpr,
    stride_dt_bias: tl.constexpr,
    stride_a_token: tl.constexpr,
    stride_a_head: tl.constexpr,
    stride_b_token: tl.constexpr,
    stride_b_head: tl.constexpr,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_head: tl.constexpr,
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    state_strides: tl.constexpr,
    replay_strides: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_query_start_loc: tl.constexpr,
    stride_state_indices: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    # Preserve physical page layouts, including padding between blocks or heads.
    # State: [block, head, value, key]; records: [block, head, pos, dim].
    stride_state_block: tl.constexpr = state_strides[0]
    stride_state_head: tl.constexpr = state_strides[1]
    stride_state_v: tl.constexpr = state_strides[2]
    stride_state_k: tl.constexpr = state_strides[3]
    stride_replay_block: tl.constexpr = replay_strides[0]
    stride_replay_head: tl.constexpr = replay_strides[1]
    stride_replay_position: tl.constexpr = replay_strides[2]
    stride_replay_dim: tl.constexpr = replay_strides[3]
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    if bos == eos:
        return
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    # Provably-full tiles (K a power of two, BV dividing V) drop their
    # predication masks entirely; ragged shapes keep the original masks.
    if K == BK:
        mask_k = None
    else:
        mask_k = offs_k < K
    if V % BV == 0:
        mask_v = None
    else:
        mask_v = offs_v < V
    if (K == BK) and (V % BV == 0):
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]

    if state_idx <= null_block_id:
        for token_offset in range(query_len):
            tl.store(out_ptr + (bos + token_offset) * stride_out_token + pid_h * stride_out_head + offs_v, 0.0, mask_v)
        return

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)

    key_head = pid_h // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    neg_A = -tl.exp(tl.load(A_log_ptr + pid_h * stride_a_log).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_h * stride_dt_bias).to(tl.float32)
    q_start = q_ptr + bos * stride_q_token + key_head * stride_q_head + offs_k
    k_start = k_ptr + bos * stride_k_token + key_head * stride_k_head + offs_k
    qk_other = 0.0 if mask_k is not None else None
    next_q = tl.load(q_start, mask_k, qk_other)
    next_k = tl.load(k_start, mask_k, qk_other)
    for token_offset in range(query_len):
        token = bos + token_offset
        q = next_q.to(tl.float32)
        k = next_k.to(tl.float32)
        # Load the next Q/K before the current state update so the backend
        # can overlap them. Keep the prefetched values in the input dtype.
        next_offset = token_offset + 1
        if next_offset < query_len:
            next_q = tl.load(q_start + next_offset * stride_q_token, mask_k, qk_other)
            next_k = tl.load(k_start + next_offset * stride_k_token, mask_k, qk_other)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * stride_v_head + offs_v,
            mask_v,
            0.0 if mask_v is not None else None,
        ).to(tl.float32)
        beta = tl.sigmoid(tl.load(b_ptr + token * stride_b_token + pid_h * stride_b_head).to(tl.float32))
        x = tl.load(a_ptr + token * stride_a_token + pid_h * stride_a_head).to(tl.float32) + dt_bias
        gdn_gate = neg_A * _softplus(x, softplus_beta, softplus_threshold)
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + _QK_NORM_EPS)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + _QK_NORM_EPS)
        q = q * scale

        # Store the same FP32 decay that is multiplied into the state.
        decay = tl.exp(gdn_gate)
        normalized_k = k

        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * normalized_k[None, :], axis=1)) * beta
        # GDN output consumes the updated state, including for the last token.
        state = decayed_state + correction[:, None] * normalized_k[None, :]
        out = tl.sum(state * q[None, :], axis=1)
        tl.store(out_ptr + token * stride_out_token + pid_h * stride_out_head + offs_v, out, mask_v)

        record_ptr = (
            replay_ptr
            + state_idx * stride_replay_block
            + pid_h * stride_replay_head
            + token_offset * stride_replay_position
        )
        tl.store(record_ptr + offs_v * stride_replay_dim, correction, mask_v)
        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, normalized_k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)


def validate_gdn_state_replay(checkpoint, replay, hv, dv, dk, spec_query_len):
    if checkpoint.ndim != 4 or checkpoint.shape[1:] != (hv, dv, dk):
        raise ValueError("GDN RecoverSSM checkpoint has incompatible shape")
    if checkpoint.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("GDN RecoverSSM checkpoint must be BF16 or FP32")
    if replay.shape != (checkpoint.shape[0], hv, spec_query_len, dv + dk + 1):
        raise ValueError("GDN RecoverSSM replay has incompatible shape")
    if replay.dtype != torch.float32:
        raise ValueError("GDN RecoverSSM replay must be FP32")
    if replay.device != checkpoint.device:
        raise ValueError("GDN RecoverSSM replay and checkpoint must share a device")


def supports_verify_norm_layout(qkv, state, out, z, weight, tokens, hk, window):
    hv, dv, dk = state.shape[1:]
    return (
        hk in _MIN_MIX_ROWS
        and hv in (2 * hk, 3 * hk)
        and dk == dv == _HEAD_DIM.value
        and window == _MAX_WINDOW.value
        and qkv.dtype == state.dtype == out.dtype == torch.bfloat16
        and z.shape == (tokens, hv, dv)
        and z.stride()[1:] == (dv, 1)
        and weight.shape == (dv,)
        and weight.is_contiguous()
        and z.device == weight.device == out.device == qkv.device
    )


def gdn_recoverssm_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = _SOFTPLUS_THRESHOLD.value,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
    sigmoid_norm: tuple[torch.Tensor, torch.Tensor, float] | None = None,
) -> torch.Tensor:
    """Return GDN outputs and compact records, leaving the checkpoint intact.

    Q/K use shape ``[1, T, HK, K]``; V uses ``[1, T, HV, V]``;
    A/B use ``[T, HV]`` or ``[1, T, HV]``.
    """
    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape:
        raise ValueError("GDN RecoverSSM Q/K must have matching [1,T,HK,K] shapes")
    _, tokens, hk, dk = q.shape
    if v.ndim != 4 or v.shape[:2] != (1, tokens):
        raise ValueError("GDN RecoverSSM V must have shape [1,T,HV,V]")
    hv, dv = v.shape[2:]
    if hk < 1 or hv % hk or spec_query_len < 1:
        raise ValueError("GDN RecoverSSM requires integral GQA and a positive window")
    if a.numel() != tokens * hv or b.numel() != tokens * hv:
        raise ValueError("GDN RecoverSSM gate inputs have incompatible shapes")
    a = a.reshape(tokens, hv)
    b = b.reshape(tokens, hv)
    profile = get_current_hardware_profile()
    short_window = profile.supports(HardwareCapability.GDN_RECOVERSSM_SHORT_WINDOW)
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("GDN RecoverSSM A_log or dt_bias has incompatible shape")
    if softplus_beta <= 0:
        raise ValueError("GDN RecoverSSM softplus_beta must be positive")
    validate_gdn_state_replay(checkpoint_state, replay_cache, hv, dv, dk, spec_query_len)
    tensors = (A_log, a, b, dt_bias, k, v, checkpoint_state, query_start_loc, state_indices)
    if any(t.device != q.device for t in tensors):
        raise ValueError("GDN RecoverSSM inputs must share a device")
    if any(t.stride(-1) != 1 or t.stride(-2) != dk for t in (q, k)):
        raise ValueError("GDN RecoverSSM Q/K heads must be contiguous")
    if v.stride(-1) != 1 or v.stride(-2) != dv:
        raise ValueError("GDN RecoverSSM V heads must be contiguous")
    rows = state_indices.numel()
    if state_indices.ndim != 1 or query_start_loc.shape != (rows + 1,):
        raise ValueError("GDN RecoverSSM request indices and offsets do not match")
    if tokens > rows * spec_query_len:
        raise ValueError("GDN RecoverSSM input exceeds its record capacity")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (state_indices, query_start_loc)):
        raise ValueError("GDN RecoverSSM request metadata must use integer tensors")
    if scale is None:
        scale = dk**-0.5
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    elif out.device != q.device:
        raise ValueError("GDN RecoverSSM output must share the input device")
    elif out.shape != v.shape or out.stride()[2:] != (dv, 1):
        raise ValueError("GDN RecoverSSM output shape or layout is incompatible")
    if sigmoid_norm is not None:
        z, weight, _ = sigmoid_norm
        if (
            not short_window
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or not supports_verify_norm_layout(q, checkpoint_state, out, z, weight, tokens, hk, spec_query_len)
        ):
            raise ValueError("Fused sigmoid RMSNorm requires the A3 MTP3 layout")
    if rows and tokens:
        if sigmoid_norm is not None or (
            short_window
            and 2 <= spec_query_len <= _MAX_WINDOW.value
            and dk == dv == _HEAD_DIM.value
            and hk in _MIN_MIX_ROWS
            and 1 <= hv // hk <= _MAX_GQA
            and q.dtype == k.dtype == checkpoint_state.dtype == torch.bfloat16
        ):
            return _verify_projected(
                (q, k, v),
                (a, b, A_log, dt_bias),
                checkpoint_state,
                replay_cache,
                query_start_loc,
                state_indices,
                out,
                sigmoid_norm,
                scale,
                softplus_beta,
                softplus_threshold,
                use_qk_l2norm_in_kernel,
            )

        block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
        # Larger A5 tiles reduce repeated K-side loads when the remaining grid
        # still has enough programs to keep the device occupied.
        if (
            profile.supports(HardwareCapability.GDN_RECOVERSSM_WIDE_TILES)
            and block_v < RECOVERSSM_VALUE_TILE_LARGE
            and rows * hv >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS
        ):
            block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE_LARGE)
        grid = (triton.cdiv(dv, block_v), hv, rows)
        _gdn_recoverssm_verify_kernel[grid](
            # Inputs, persistent checkpoint, and per-token records.
            A_log_ptr=A_log,
            a_ptr=a,
            b_ptr=b,
            dt_bias_ptr=dt_bias,
            q_ptr=q,
            k_ptr=k,
            v_ptr=v,
            state_ptr=checkpoint_state,
            replay_ptr=replay_cache,
            query_start_loc_ptr=query_start_loc,
            state_indices_ptr=state_indices,
            out_ptr=out,
            null_block_id=0,
            scale=scale,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            # Activation and checkpoint layouts.
            stride_a_log=A_log.stride(0),
            stride_dt_bias=dt_bias.stride(0),
            stride_a_token=a.stride(0),
            stride_a_head=a.stride(1),
            stride_b_token=b.stride(0),
            stride_b_head=b.stride(1),
            stride_q_token=q.stride(1),
            stride_q_head=q.stride(2),
            stride_k_token=k.stride(1),
            stride_k_head=k.stride(2),
            stride_v_token=v.stride(1),
            stride_v_head=v.stride(2),
            state_strides=checkpoint_state.stride(),
            replay_strides=replay_cache.stride(),
            stride_out_token=out.stride(1),
            stride_out_head=out.stride(2),
            stride_query_start_loc=query_start_loc.stride(0),
            stride_state_indices=state_indices.stride(0),
            # Compile-time shape and input-format specialization.
            NUM_KEY_HEADS=hk,
            NUM_VALUE_HEADS=hv,
            K=dk,
            V=dv,
            BK=triton.next_power_of_2(dk),
            BV=block_v,
            USE_QK_L2NORM=use_qk_l2norm_in_kernel,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
