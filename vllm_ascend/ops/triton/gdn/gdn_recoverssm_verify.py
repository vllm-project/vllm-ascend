# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify a paged GDN window and emit replay records on Ascend."""

from typing import NamedTuple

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
    from triton.language.extra.cann.extension import (  # type: ignore[import-untyped]
        PIPE,
        scope,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    # Older Triton-Ascend releases fall back to the general recurrence kernel.
    scope = None

RECOVERSSM_HEAD_DIM = 128
RECOVERSSM_MAX_WINDOW = 4
# Bound quadratic static expansion in the FP32 projected recurrence.
RECOVERSSM_MAX_PROJECTED_WINDOW = 16
RECOVERSSM_SOFTPLUS_THRESHOLD = 20.0
_HEAD_DIM = tl.constexpr(RECOVERSSM_HEAD_DIM)
_MIX_SCALE = tl.constexpr(RECOVERSSM_HEAD_DIM**-0.5)
_MAX_WINDOW = tl.constexpr(RECOVERSSM_MAX_WINDOW)
_REPLAY_VECTOR_WIDTH = 2 * _HEAD_DIM  # correction and key precede scalar decay
_REPLAY_RECORD_WIDTH = _REPLAY_VECTOR_WIDTH + 1
_REPLAY_HEAD_STRIDE = _MAX_WINDOW * _REPLAY_RECORD_WIDTH
_QK_NORM_EPS = tl.constexpr(1e-6)
_SOFTPLUS_THRESHOLD = tl.constexpr(RECOVERSSM_SOFTPLUS_THRESHOLD)

# Ping-pong projection and Gram buffers. Pair each cross-core set with its wait.
_SLOTS = 2
_PROJECTION_READY = tl.constexpr(6)
_SLOT_RELEASED = tl.constexpr(5)
_MIX_KEY_HEADS = (8, 16)

# Keep enough A5 programs in flight when doubling the value tile to reduce repeated K loads.
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96


@triton.jit
def _softplus(x, beta, threshold):
    scaled = beta * x
    return tl.where(scaled <= threshold, tl.log(1.0 + tl.exp(scaled)) / beta, x)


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
def _gram_entry(gram, K: tl.constexpr, T: tl.constexpr, QUERY: tl.constexpr, BANDS: tl.constexpr):
    return _matrix_entry(gram, BANDS * K + 1, BANDS * T + (0 if QUERY else 1))


@triton.jit
def _recurrent_step(
    k_proj, q_proj, gram, val, beta, decay, kn, qn, prefix, history, T: tl.constexpr, BANDS: tl.constexpr
):
    prefix *= decay
    pred = k_proj * (prefix * kn)
    weights = ()  # type: tuple
    for u in tl.static_range(T):
        weight = _history_decay(history, decay, u, T)
        weights += (weight,)
        pred += history[u][0] * (weight * _gram_entry(gram, u, T, False, BANDS) * history[u][1] * kn)
    correction = (val - pred) * beta
    result = q_proj * (prefix * qn)
    for u in tl.static_range(T):
        result += history[u][0] * (weights[u] * _gram_entry(gram, u, T, True, BANDS) * history[u][1] * qn)
    result += correction * (_gram_entry(gram, T, T, True, BANDS) * kn * qn)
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
def _mix_gates(a_ptr, b_ptr, table_a, table_b, start, h, count, A_STRIDE: tl.constexpr, B_STRIDE: tl.constexpr):
    t = tl.arange(0, _MAX_WINDOW)
    toks = start + t
    hd = h + tl.arange(0, 1)
    neg = extract_slice(table_a, (h,), (1,), (1,))
    bias = extract_slice(table_b, (h,), (1,), (1,))
    beta = tl.sigmoid(tl.load(b_ptr + toks * B_STRIDE + hd, t < count, other=0.0).to(tl.float32))
    x_gate = tl.load(a_ptr + toks * A_STRIDE + hd, t < count, other=0.0).to(tl.float32) + bias
    decay = tl.exp(neg * _softplus(x_gate, 1.0, _SOFTPLUS_THRESHOLD))
    return beta, decay


@triton.jit
def _mix_recurrence(
    inputs,
    inv_norms,
    dest,
    state,
    steps,
    OUT_STRIDE: tl.constexpr,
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
    tl.store(rp + row * _REPLAY_RECORD_WIDTH + tl.arange(0, _REPLAY_VECTOR_WIDTH)[None, :], records, row < count)
    z = extract_slice(gate, (0, 0), (ROWS, _HEAD_DIM), (1, 1))
    tl.store(out + row * OUT_STRIDE, _gated_rmsnorm(x, weight, z, eps), row < count)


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
def _mix_job(offsets_ptr, pages_ptr, row, head, batch, INDEX_STRIDE: tl.constexpr):
    # Cube and Vector walk all rows of a head in the same order, including empty rows.
    start = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - start
    page = tl.load(pages_ptr + row * INDEX_STRIDE).to(tl.int64)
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
    STATE_PAGE_STRIDE: tl.constexpr,
    REPLAY_PAGE_STRIDE: tl.constexpr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    Z_STRIDE: tl.constexpr,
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
            start, count, page, row, next_head = _mix_job(offsets_ptr, pages_ptr, row, head, batch, INDEX_STRIDE)
            if (count > 0) & (page > 0):
                slot = pid * SLOTS + used % SLOTS
                buffers = (projection_ptr, gram_ptr)
                src = q_ptr + start * TOKEN_STRIDE + head * _HEAD_DIM
                state = state_ptr + page * STATE_PAGE_STRIDE + head * WIDTH * _HEAD_DIM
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
            start, count, page, row, next_head = _mix_job(offsets_ptr, pages_ptr, row, head, batch, INDEX_STRIDE)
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
                tl.store(out_ptr + tok4 * OUT_STRIDE + col, 0.0, (tt < count) & (channels < owned * _HEAD_DIM))
            elif count > 0:
                slot = pid * SLOTS + queued % SLOTS
                queued += 1
                n = tl.arange(0, _HEAD_DIM)[None, :]
                # Dense windows hide K/V loads behind Cube. Short windows release the slot first.
                if DENSE_WINDOW:
                    keys, values = _mix_kv(k_ptr, v_ptr, tok4, count, head, col, TOKEN_STRIDE)
                first_beta, first_decay = _mix_gates(
                    a_ptr, b_ptr, table_a, table_b, start, first_head, count, A_STRIDE, B_STRIDE
                )
                gates = tl.sigmoid(tl.load(z_ptr + tok4 * Z_STRIDE + col, tt < count, other=0.0).to(tl.float32))
                qs, ps, gram = _load_mix_tile(projection_ptr, gram_ptr, slot, part, GQA, ROWS, STORED_ROWS)
                inv_norms = _mix_inverse_norms(gram, BANDS, NORM_ROWS) if NORM_ROWS else None
                if not DENSE_WINDOW:
                    keys, values = _mix_kv(k_ptr, v_ptr, tok4, count, head, col, TOKEN_STRIDE)
                for lane in range(owned):
                    h = first_head + lane
                    out = out_ptr + start * OUT_STRIDE + h * _HEAD_DIM + n
                    offset = lane * _HEAD_DIM
                    vals = extract_slice(values, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    zv = extract_slice(gates, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    qp = extract_slice(qs, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    proj = extract_slice(ps, (0, offset), (_MAX_WINDOW, _HEAD_DIM), (1, 1))
                    if lane == 0:
                        bs, ds = first_beta, first_decay
                    else:
                        bs, ds = _mix_gates(a_ptr, b_ptr, table_a, table_b, start, h, count, A_STRIDE, B_STRIDE)
                    rp = replay_ptr + page * REPLAY_PAGE_STRIDE + h * _REPLAY_HEAD_STRIDE
                    # A column store reduces waits in the GQA3 head loop. GQA2 has a single lane.
                    t = tt if GQA == 3 else tl.arange(0, _MAX_WINDOW)
                    tl.store(rp + t * _REPLAY_RECORD_WIDTH + _REPLAY_VECTOR_WIDTH, tl.reshape(ds, t.shape), t < count)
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
                        _mix_recurrence(inputs, inv_norms, dest, first, steps, OUT_STRIDE, BANDS, _MAX_WINDOW)
                    else:
                        _mix_recurrence(inputs, inv_norms, dest, first, steps, OUT_STRIDE, BANDS, 2)
            head = next_head


def _has_packed_qkv(q, k, v):
    # Each token has adjacent Q, K and GQA value bands of HK * head_dim elements.
    # The Cube reads the full row from Q, so separate Q/K/V allocations do not qualify.
    if not q.shape[1]:
        return True
    hk, hv = q.shape[2], v.shape[2]
    head_dim = q.shape[-1]
    band_bytes = hk * head_dim * q.element_size()
    return (
        # Unflatten may normalize singleton strides. Only multi-token views step between rows.
        (q.shape[1] == 1 or q.stride(1) == k.stride(1) == v.stride(1) == (2 * hk + hv) * head_dim)
        and k.data_ptr() == q.data_ptr() + band_bytes
        and v.data_ptr() == q.data_ptr() + 2 * band_bytes
    )


def _verify_mix(qkv, gate_inputs, state, replay, starts, indices, out, sigmoid_norm):
    q, _, v = qkv
    a, b, a_log, bias = gate_inputs
    # MIX reads dense gate heads; the general recurrence accepts strided gates directly.
    if a.stride(1) != 1:
        a = a.clone(memory_format=torch.contiguous_format)
    if b.stride(1) != 1:
        b = b.clone(memory_format=torch.contiguous_format)
    gate_inputs = (a, b, a_log, bias)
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
        STATE_PAGE_STRIDE=state.stride(0),
        REPLAY_PAGE_STRIDE=replay.stride(0),
        A_STRIDE=a.stride(0),
        B_STRIDE=b.stride(0),
        OUT_STRIDE=out.stride(1),
        INDEX_STRIDE=indices.stride(0),
        Z_STRIDE=z.stride(0),
        HK=hk,
        GQA=gqa,
        SLOTS=_SLOTS,
        STORED_ROWS=stored_rows,
        DENSE_WINDOW=dense_window,
        multibuffer=False,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )
    return out


@triton.jit
def _pack_window_gates(
    logs,
    a,
    b,
    bias,
    gates,
    softplus_beta,
    softplus_threshold,
    SA: tl.constexpr,
    SB: tl.constexpr,
    H: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.arange(0, H)
    neg_A = -tl.exp(tl.load(logs + head).to(tl.float32))
    x = tl.load(a + token * SA + head).to(tl.float32) + tl.load(bias + head).to(tl.float32)
    softplus_x = _softplus(x, softplus_beta, softplus_threshold)
    decay = tl.exp(neg_A * softplus_x)
    beta = tl.sigmoid(tl.load(b + token * SB + head).to(tl.float32))
    tl.store(gates + token * H * 2 + head, decay)
    tl.store(gates + token * H * 2 + H + head, beta)


@triton.jit
def _pack_window(
    q,
    k,
    starts,
    qk,
    scale,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SS: tl.constexpr,
    HK: tl.constexpr,
    QK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // HK
    head = pid % HK
    bos = tl.load(starts + row * SS)
    eos = tl.load(starts + (row + 1) * SS)
    t = tl.arange(0, QK_ROWS // 2)
    col = tl.arange(0, 128)
    mask = (bos + t)[:, None] < eos
    query = tl.load(q + (bos + t)[:, None] * SQ + head * 128 + col[None, :], mask, 0).to(tl.float32)
    key = tl.load(k + (bos + t)[:, None] * SK + head * 128 + col[None, :], mask, 0).to(tl.float32)
    query = query * tl.rsqrt(tl.sum(query * query, axis=1) + _QK_NORM_EPS)[:, None]
    key = key * tl.rsqrt(tl.sum(key * key, axis=1) + _QK_NORM_EPS)[:, None]
    tgt = qk + pid * (QK_ROWS * 128) + t[:, None] * 128 + col[None, :]
    tl.store(tgt, key)
    tl.store(tgt + (QK_ROWS // 2) * 128, query * scale)


@triton.jit
def _project(
    qk,
    state,
    pages,
    starts,
    projected,
    gram,
    SS: tl.constexpr,
    SH: tl.constexpr,
    SP: tl.constexpr,
    SI: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    QK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // HV
    head = pid % HV
    group = pid // (HV // HK)
    # Graph padding may leave arbitrary page indices on empty rows.
    if tl.load(starts + row * SS) == tl.load(starts + (row + 1) * SS):
        return
    block = tl.load(pages + row * SI).to(tl.int64)
    if block <= 0:
        return
    col = tl.arange(0, 128)
    t = tl.arange(0, QK_ROWS)
    qk_tile = tl.load(qk + group * (QK_ROWS * 128) + t[:, None] * 128 + col[None, :])
    tile = tl.load(state + block * SP + head * SH + col[:, None] * 128 + col[None, :])
    p = tl.dot(qk_tile, tl.trans(tile), input_precision="ieee")
    tl.store(projected + pid * (QK_ROWS * 128) + t[:, None] * 128 + col[None, :], p)
    if head % (HV // HK) == 0:
        prod = tl.dot(qk_tile, tl.trans(qk_tile), input_precision="ieee")
        tl.store(gram + group * (QK_ROWS * QK_ROWS) + t[:, None] * QK_ROWS + t[None, :], prod)


@triton.jit
def _solve(
    qk,
    projected,
    gram,
    gates,
    v,
    out,
    replay,
    starts,
    pages,
    SV: tl.constexpr,
    SO: tl.constexpr,
    RP: tl.constexpr,
    RH: tl.constexpr,
    RT: tl.constexpr,
    SS: tl.constexpr,
    SI: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    QK_ROWS: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // HV
    head = pid % HV
    group = pid // (HV // HK)
    page = tl.load(pages + row * SI).to(tl.int64)
    bos = tl.load(starts + row * SS)
    eos = tl.load(starts + (row + 1) * SS)
    length = eos - bos
    if length <= 0:
        return
    col = tl.arange(0, 128)
    if page <= 0:
        for i in range(length):
            tl.store(out + (bos + i) * SO + head * 128 + col, 0.0)
        return
    g = gram + group * (QK_ROWS * QK_ROWS)
    p = projected + pid * (QK_ROWS * 128)
    rec = replay + page * RP + head * RH
    # Project S0 once onto all keys and queries. Replay the earlier
    # token corrections in order on each projected vector. Reassociation
    # changes FP32 rounding with respect to the full-state recurrence.
    corrections = ()
    decays = ()
    for i in tl.static_range(SPEC_QUERY_LEN):
        token = bos + tl.minimum(i, length - 1)
        gate = gates + token * HV * 2 + head
        d = tl.load(gate)
        beta = tl.load(gate + HV)
        value = tl.load(v + token * SV + head * 128 + col).to(tl.float32)
        key = tl.load(qk + group * (QK_ROWS * 128) + i * 128 + col)
        u = tl.load(p + i * 128 + col)
        y = tl.load(p + (i + QK_ROWS // 2) * 128 + col)
        for j in tl.static_range(i):
            u = u * decays[j] + corrections[j] * tl.load(g + i * QK_ROWS + j)
            y = y * decays[j] + corrections[j] * tl.load(g + (i + QK_ROWS // 2) * QK_ROWS + j)
        corr = (value - u * d) * beta
        y = y * d + corr * tl.load(g + (i + QK_ROWS // 2) * QK_ROWS + i)
        corrections += (corr,)
        decays += (d,)
        if i < length:
            tl.store(out + token * SO + head * 128 + col, y)
            tl.store(rec + i * RT + col, corr)
            tl.store(rec + i * RT + 128 + col, key)
            tl.store(rec + i * RT + 256, d)


def _verify_projected(
    qkv, gate_inputs, state, replay, starts, indices, out, window, scale, softplus_beta, softplus_threshold
):
    """Project each FP32 checkpoint once and solve its short recurrence in vector space."""
    q, k, v = qkv
    a, b, A_log, dt_bias = gate_inputs
    _, tokens, hk, dk = q.shape
    hv, dv = v.shape[2:]
    rows = indices.numel()
    # Stack K and Q in equal halves. Both dot products need at least 16 rows.
    qk_rows = max(16, triton.next_power_of_2(2 * window))
    # Stream-local scratch is captured with the graph. Never retain
    # model tensors or reuse storage across independent streams.
    gates = torch.empty((tokens, 2, hv), device=q.device, dtype=torch.float32)
    qk = torch.empty((rows * hk, qk_rows, dk), device=q.device, dtype=torch.float32)
    gram = torch.empty((rows * hk, qk_rows, qk_rows), device=q.device, dtype=torch.float32)
    projected = torch.empty((rows * hv, qk_rows, dv), device=q.device, dtype=torch.float32)
    _pack_window_gates[(tokens,)](
        A_log,
        a,
        b,
        dt_bias,
        gates,
        softplus_beta,
        softplus_threshold,
        a.stride(0),
        b.stride(0),
        hv,
        enable_fp_fusion=False,
    )
    _pack_window[(rows * hk,)](
        q,
        k,
        starts,
        qk,
        scale,
        q.stride(1),
        k.stride(1),
        starts.stride(0),
        hk,
        qk_rows,
        enable_fp_fusion=False,
    )
    _project[(rows * hv,)](
        qk,
        state,
        indices,
        starts,
        projected,
        gram,
        starts.stride(0),
        state.stride(1),
        state.stride(0),
        indices.stride(0),
        hk,
        hv,
        qk_rows,
        enable_fp_fusion=False,
    )
    _solve[(rows * hv,)](
        qk,
        projected,
        gram,
        gates,
        v,
        out,
        replay,
        starts,
        indices,
        v.stride(1),
        out.stride(1),
        *replay.stride()[:3],
        starts.stride(0),
        indices.stride(0),
        hk,
        hv,
        qk_rows,
        window,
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


class _CheckedNorm(NamedTuple):
    gate: torch.Tensor
    weight: torch.Tensor
    eps: float


def prepare_verify_norm(qkv, state, replay, out, norm, starts, a_log, bias, tokens, hk, window):
    """Check MIX metadata once, before attention splits QKV or on a direct Verify call."""
    z, weight, eps = norm
    hv, dv, dk = state.shape[1:]
    record_width = 2 * dk + 1
    # Direct callers supply split views and already passed the common output checks.
    if qkv.ndim == 2:
        if out.device != qkv.device or out.stride()[-2:] != (dv, 1):
            return None
        if tokens and (qkv.stride(-1) != 1 or (tokens > 1 and qkv.stride(0) != (2 * hk + hv) * dk)):
            return None
    if (
        scope is not None
        and hk in _MIX_KEY_HEADS
        and hv in (2 * hk, 3 * hk)
        and dk == dv == RECOVERSSM_HEAD_DIM
        and window == RECOVERSSM_MAX_WINDOW
        and qkv.dtype == state.dtype == out.dtype == torch.bfloat16
        and state.stride()[1:] == (dk * dk, dk, 1)
        and replay.stride()[1:] == (window * record_width, record_width, 1)
        and starts.stride(0) == a_log.stride(0) == bias.stride(0) == 1
        and z.shape == (tokens, hv, dv)
        and z.stride()[1:] == (dv, 1)
        and weight.shape == (dv,)
        and weight.is_contiguous()
        and z.device == weight.device == qkv.device
    ):
        return _CheckedNorm(z, weight, eps)
    return None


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
    softplus_threshold: float = RECOVERSSM_SOFTPLUS_THRESHOLD,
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
    norm_checked = isinstance(sigmoid_norm, _CheckedNorm)
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    elif not norm_checked and out.device != q.device:
        raise ValueError("GDN RecoverSSM output must share the input device")
    elif out.shape != v.shape or (not norm_checked and out.stride()[2:] != (dv, 1)):
        raise ValueError("GDN RecoverSSM output shape or layout is incompatible")
    if sigmoid_norm is not None:
        if not norm_checked:
            sigmoid_norm = prepare_verify_norm(
                q,
                checkpoint_state,
                replay_cache,
                out,
                sigmoid_norm,
                query_start_loc,
                A_log,
                dt_bias,
                tokens,
                hk,
                spec_query_len,
            )
        if (
            sigmoid_norm is None
            or not short_window
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or not use_qk_l2norm_in_kernel
            or scale != dk**-0.5
            or softplus_beta != 1.0
            or softplus_threshold != RECOVERSSM_SOFTPLUS_THRESHOLD
            or not _has_packed_qkv(q, k, v)
        ):
            raise ValueError("Fused sigmoid RMSNorm requires the A3 MTP3 MIX layout")
        if rows and tokens:
            return _verify_mix(
                (q, k, v),
                (a, b, A_log, dt_bias),
                checkpoint_state,
                replay_cache,
                query_start_loc,
                state_indices,
                out,
                sigmoid_norm,
            )
        return out
    if rows and tokens:
        if (
            short_window
            and spec_query_len <= RECOVERSSM_MAX_PROJECTED_WINDOW
            and dk == dv == RECOVERSSM_HEAD_DIM
            and hk == 16
            and hv == 32
            and use_qk_l2norm_in_kernel
            and checkpoint_state.dtype == torch.float32
            and checkpoint_state.stride()[-2:] == (dk, 1)
            and replay_cache.stride(-1) == 1
            and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
            and a.dtype == b.dtype == torch.bfloat16
            and a.stride(1) == b.stride(1) == 1
            and A_log.is_contiguous()
            and dt_bias.is_contiguous()
            and state_indices.dtype == query_start_loc.dtype == torch.int32
            and rows * hv * (2 * RECOVERSSM_MAX_PROJECTED_WINDOW) * dk <= 2**31 - 1
            and tokens * max(q.stride(1), k.stride(1), v.stride(1), out.stride(1), a.stride(0), b.stride(0))
            <= 2**31 - 1
        ):
            return _verify_projected(
                (q, k, v),
                (a, b, A_log, dt_bias),
                checkpoint_state,
                replay_cache,
                query_start_loc,
                state_indices,
                out,
                spec_query_len,
                scale,
                softplus_beta,
                softplus_threshold,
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
