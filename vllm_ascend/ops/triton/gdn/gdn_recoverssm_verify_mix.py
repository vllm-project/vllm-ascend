# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 mixed Cube/vector Verify for packed BF16 QKV and sigmoid-gated RMSNorm."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

try:
    from triton.language.extra.cann.extension import (
        PIPE,
        extract_slice,
        insert_slice,
        scope,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    # Older Triton-Ascend releases can still use the separate projection and verify kernels.
    scope = None

_SLOTS = 2
_MIN_MIX_ROWS = 9  # Below this point the mixed launch costs more than the saved memory traffic.


def supports_mix(q, k, v, state, replay, starts, a_log, bias, rows):
    # Each BF16 token contains four 2048-element bands: Q, K and two bands of V.
    # The Cube reads the full row from Q, so separate Q/K/V allocations do not qualify.
    band_bytes = 16 * 128 * q.element_size()
    return (
        scope is not None
        and rows >= _MIN_MIX_ROWS
        and q.stride(1) == k.stride(1) == v.stride(1) == 4 * 16 * 128
        and k.data_ptr() == q.data_ptr() + band_bytes
        and v.data_ptr() == q.data_ptr() + 2 * band_bytes
        and state.stride()[1:] == (128 * 128, 128, 1)
        and replay.stride()[1:] == (4 * 257, 257, 1)
        and starts.stride(0) == a_log.stride(0) == bias.stride(0) == 1
    )


@triton.jit
def _gated_rmsnorm(x, weight, gate, eps):
    x = x.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    return x * rstd[:, None] * weight * gate


@triton.jit
def _history_decay(history, decay, U: tl.constexpr, T: tl.constexpr):
    weight = 1.0
    for step in tl.static_range(U + 1, T):
        weight *= history[step][2]
    return weight * decay


@triton.jit
def _store_gated_norm(results, weight, gate, out, eps, SO: tl.constexpr, ROWS: tl.constexpr, length):
    x = tl.full((ROWS, 128), 0, tl.bfloat16)
    for j in tl.static_range(len(results)):
        x = insert_slice(x, results[j], (j, 0), (1, 128), (1, 1))
    row = tl.arange(0, ROWS)[:, None]
    z = extract_slice(gate, (0, 0), (ROWS, 128), (1, 1))
    tl.store(out + row * SO, _gated_rmsnorm(x, weight, z, eps), row < length)


@triton.jit
def _step(proj, qp, gram, keys, vals, bs, ds, rec, prefix, history, results, T: tl.constexpr, SCALE: tl.constexpr):
    beta = extract_slice(bs, (T,), (1,), (1,))[:, None]
    decay = extract_slice(ds, (T,), (1,), (1,))[:, None]
    # Unlike the split path, read the 16x16 Gram tile via extract_slice.
    # Keep the positive reciprocal rounded before multiplication. abs prevents
    # the compiler from reassociating the projection with the division.
    kn = tl.abs(1.0 / tl.sqrt(extract_slice(gram, (4 * T + 1, 4 * T + 1), (1, 1), (1, 1)) + 1e-6))
    qn = tl.abs(1.0 / tl.sqrt(extract_slice(gram, (4 * T, 4 * T), (1, 1), (1, 1)) + 1e-6))
    val = extract_slice(vals, (T, 0), (1, 128), (1, 1))
    prefix = prefix * decay
    pred = extract_slice(proj, (T, 0), (1, 128), (1, 1)) * (prefix * kn)
    weights = ()
    for u in tl.static_range(T):
        weight = _history_decay(history, decay, u, T)
        weights += (weight,)
        pred += history[u][0] * (
            weight * extract_slice(gram, (4 * u + 1, 4 * T + 1), (1, 1), (1, 1)) * history[u][1] * kn
        )
    correction = (val - pred) * beta
    result = extract_slice(qp, (T, 0), (1, 128), (1, 1)) * (prefix * qn)
    for u in tl.static_range(T):
        weight = weights[u]
        result += history[u][0] * (
            weight * extract_slice(gram, (4 * u + 1, 4 * T), (1, 1), (1, 1)) * history[u][1] * qn
        )
    result += correction * (extract_slice(gram, (4 * T + 1, 4 * T), (1, 1), (1, 1)) * kn * qn)
    key = extract_slice(keys, (T, 0), (1, 128), (1, 1))
    rec = insert_slice(rec, correction, (T, 0), (1, 128), (1, 1))
    rec = insert_slice(rec, key * kn, (T, 128), (1, 128), (1, 1))
    return rec, prefix, history + ((correction, kn, decay),), results + ((result * SCALE).to(tl.bfloat16),)


@triton.jit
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
    SK: tl.constexpr,
    SV: tl.constexpr,
    SO: tl.constexpr,
    SI: tl.constexpr,
    SZ: tl.constexpr,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    SCALE: tl.constexpr,
    CORES: tl.constexpr,
    SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    # Traverse all rows for a head before advancing to the next head. Both cores must skip the same empty
    # rows and count only nonempty jobs when advancing the two scratch slots.
    # Flag 6 publishes both matrices. Flag 5 releases a slot once both AIVs
    # have loaded it, before the recurrence and gated RMSNorm.

    waves = (total + CORES - 1 - pid) // CORES
    begin = pid * (total // CORES) + tl.minimum(pid, total % CORES)
    with scope(core_mode="cube"):
        c_rows = total // HK
        c_row = begin % c_rows
        c_head = begin // c_rows
        used = 0
        for wave in range(waves):
            row_c, head = c_row, c_head
            wrap = c_row + 1 == c_rows
            c_head += wrap.to(tl.int32)
            c_row = tl.where(wrap, 0, c_row + 1)
            slot = pid * SLOTS + used % SLOTS
            cs = tl.load(offsets_ptr + row_c)
            cnt = tl.load(offsets_ptr + row_c + 1) - cs
            page = tl.load(pages_ptr + row_c * SI).to(tl.int64)
            if (cnt > 0) & (page > 0):
                n = tl.arange(0, 128)[None, :]
                m = tl.arange(0, 16)[:, None]
                ids = tl.arange(0, 256)[:, None]
                state = tl.load(state_ptr + page * SS + (head * 256 + ids) * 128 + n)
                # Four tokens x four bands form a 16-row Cube tile without a pack kernel.
                x = tl.load(q_ptr + cs * SK + m * 2048 + head * 128 + n, m < cnt * 4, other=0.0)
                proj = tl.dot(x, tl.trans(state), out_dtype=tl.float32)
                gram = tl.dot(x, tl.trans(x), out_dtype=tl.float32)
                if used >= SLOTS:
                    sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                used += 1
                tl.store(projection_ptr + slot * 4096 + m * 256 + tl.arange(0, 256)[None, :], proj)
                tl.store(gram_ptr + slot * 256 + m * 16 + tl.arange(0, 16)[None, :], gram)
                sync_block_set("cube", "vector", 6)
        for tail in range(tl.minimum(used, SLOTS)):
            sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    with scope(core_mode="vector"):
        v_rows = total // HK
        v_row = begin % v_rows
        v_head = begin // v_rows
        queued = 0
        sid = sub_vec_id()
        ids_h = tl.arange(0, 32)
        table_a = -tl.exp(tl.load(a_log_ptr + ids_h).to(tl.float32))
        table_b = tl.load(bias_ptr + ids_h).to(tl.float32)
        wt = tl.load(norm_weight_ptr + tl.arange(0, 128)[None, :]).to(tl.float32)
        for it in range(waves):
            r = v_row
            head = v_head
            v_wrap = v_row + 1 == v_rows
            v_head += v_wrap.to(tl.int32)
            v_row = tl.where(v_wrap, 0, v_row + 1)
            start = tl.load(offsets_ptr + r)
            count = tl.load(offsets_ptr + r + 1) - start
            if count > 0:
                page = tl.load(pages_ptr + r * SI).to(tl.int64)
                h = head * GQA + sid
                n = tl.arange(0, 128)[None, :]
                out = out_ptr + start * SO + h * 128 + n
                if page <= 0:
                    for t in range(count):
                        tl.store(out + t * SO, 0.0)
                else:
                    slot = pid * SLOTS + queued % SLOTS
                    queued += 1
                    tt = tl.arange(0, 4)[:, None]
                    tok4 = start + tt
                    vals = tl.load(v_ptr + tok4 * SV + h * 128 + n, tt < count, other=0.0).to(tl.float32)
                    keys = tl.load(k_ptr + tok4 * SK + head * 128 + n, tt < count, other=0.0).to(tl.float32)
                    toks = start + tl.arange(0, 4)
                    hd = h + tl.arange(0, 1)
                    at = toks * SA + hd
                    neg = extract_slice(table_a, (h,), (1,), (1,))
                    bias = extract_slice(table_b, (h,), (1,), (1,))
                    bs = tl.sigmoid(tl.load(b_ptr + toks * SB + hd, tl.arange(0, 4) < count, other=0.0).to(tl.float32))
                    x_gate = tl.load(a_ptr + at, tl.arange(0, 4) < count, other=0.0).to(tl.float32) + bias
                    ds = tl.exp(neg * tl.where(x_gate <= 20.0, tl.log(1.0 + tl.exp(x_gate)), x_gate))
                    zv = tl.sigmoid(tl.load(z_ptr + tok4 * SZ + h * 128 + n, tt < count, other=0.0).to(tl.float32))
                    sync_block_wait("cube", "vector", 6)
                    m = tl.arange(0, 16)
                    pp = projection_ptr + slot * 4096 + tt * 1024 + sid * 128 + n
                    qp = tl.load(pp)
                    proj = tl.load(pp + 256)
                    gram = tl.load(gram_ptr + slot * 256 + m[:, None] * 16 + m[None, :])
                    sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

                    tl.store(
                        replay_ptr + page * REPLAY_STRIDES[0] + hd * REPLAY_STRIDES[1] + tl.arange(0, 4) * 257 + 256,
                        ds,
                        tl.arange(0, 4) < count,
                    )
                    rp = replay_ptr + page * REPLAY_STRIDES[0] + h * REPLAY_STRIDES[1]
                    rec0 = tl.full((4, 256), 0.0, tl.float32)
                    prefix0 = 1.0
                    history0 = ()
                    results0 = ()
                    rec1, prefix1, history1, results1 = _step(
                        proj, qp, gram, keys, vals, bs, ds, rec0, prefix0, history0, results0, 0, SCALE
                    )
                    if count > 1:
                        rec2, prefix2, history2, results2 = _step(
                            proj, qp, gram, keys, vals, bs, ds, rec1, prefix1, history1, results1, 1, SCALE
                        )
                        if count > 2:
                            rec3, prefix3, history3, results3 = _step(
                                proj, qp, gram, keys, vals, bs, ds, rec2, prefix2, history2, results2, 2, SCALE
                            )
                            if count > 3:
                                rec4, _, _, results4 = _step(
                                    proj,
                                    qp,
                                    gram,
                                    keys,
                                    vals,
                                    bs,
                                    ds,
                                    rec3,
                                    prefix3,
                                    history3,
                                    results3,
                                    3,
                                    SCALE,
                                )
                                tl.store(rp + tt * 257 + tl.arange(0, 256)[None, :], rec4)
                                _store_gated_norm(results4, wt, zv, out, eps, SO, 4, count)
                            else:
                                tl.store(rp + tt * 257 + tl.arange(0, 256)[None, :], rec3, tt < count)
                                _store_gated_norm(results3, wt, zv, out, eps, SO, 4, count)
                        else:
                            rows2 = tl.arange(0, 2)[:, None]
                            tl.store(
                                rp + rows2 * 257 + tl.arange(0, 256)[None, :],
                                extract_slice(rec2, (0, 0), (2, 256), (1, 1)),
                            )
                            _store_gated_norm(results2, wt, zv, out, eps, SO, 2, count)
                    else:
                        tl.store(rp + tl.arange(0, 256)[None, :], extract_slice(rec1, (0, 0), (1, 256), (1, 1)))
                        _store_gated_norm(results1, wt, zv, out, eps, SO, 2, count)


def verify_mix(a_log, a, b, bias, q, k, v, state, replay, starts, indices, out, z, weight, eps):
    # One 16x256 projection and one 16x16 Gram matrix per outstanding job.
    init_device_properties_triton()
    cores = get_aicore_num()
    slots = cores * _SLOTS
    buf = q.new_empty((slots * 16 * (256 + 16),), dtype=torch.float32)
    _gdn_verify_mix_kernel[(cores,)](
        indices.numel() * 16,
        buf,
        buf[slots * 16 * 256 :],
        q,
        k,
        v,
        a,
        b,
        a_log,
        bias,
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
        q.stride(1),
        v.stride(1),
        out.stride(1),
        indices.stride(0),
        z.stride(0),
        16,
        2,
        128**-0.5,
        cores,
        _SLOTS,
        multibuffer=False,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )
    return out
