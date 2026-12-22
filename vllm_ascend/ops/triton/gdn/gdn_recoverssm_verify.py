# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify a paged GDN window and emit replay records on Ascend."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify_mix import (
    _gated_rmsnorm,
    _history_decay,
    supports_mix,
    verify_mix,
)

try:
    from triton.language.extra.cann.extension import extract_slice
except ImportError:
    extract_slice = None

RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96


@triton.jit
def _softplus(x, beta, threshold):
    scaled = beta * x
    return tl.where(scaled <= threshold, tl.log(1.0 + tl.exp(scaled)) / beta, x)


@triton.jit
def _pack_qk_and_gates(
    Q,
    K,
    PACKED,
    REPLAY,
    PAGES,
    replay_strides: tl.constexpr,
    SI: tl.constexpr,
    WINDOW: tl.constexpr,
    OFFSETS,
    A,
    B,
    A_LOG,
    DT_BIAS,
    GATES,
    HK: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    softplus_beta: tl.constexpr,
    softplus_threshold: tl.constexpr,
    stride_a_log: tl.constexpr,
    stride_dt_bias: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SL: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(OFFSETS + row * SL)
    count = tl.load(OFFSETS + (row + 1) * SL) - start
    if count <= 0:
        return
    # Each key head packs four K rows followed by four Q rows.
    t = tl.arange(0, 4)
    k = tl.arange(0, HK * 128)
    tok = start + tl.minimum(t, count - 1)
    keys = tl.load(K + tok[:, None] * SK + k[None, :])
    queries = tl.load(Q + tok[:, None] * SQ + k[None, :])
    dst = PACKED + (row * HK + k[None, :] // 128) * (8 * 128) + t[:, None] * 128 + k[None, :] % 128
    tl.store(dst, keys)
    tl.store(dst + 512, queries)
    heads = tl.arange(0, BLOCK_HV)[None, :]
    mask = heads < HV if HV != BLOCK_HV else None
    other = 0.0 if mask is not None else None
    xv = tl.load(A + tok[:, None] * SA + heads, mask, other).to(tl.float32) + tl.load(
        DT_BIAS + heads * stride_dt_bias, mask, other
    ).to(tl.float32)
    bv = tl.sigmoid(tl.load(B + tok[:, None] * SB + heads, mask, other).to(tl.float32))
    neg_a = -tl.exp(tl.load(A_LOG + heads * stride_a_log, mask, other).to(tl.float32))
    decay = tl.exp(neg_a * _softplus(xv, softplus_beta, softplus_threshold))
    at = GATES + row * (8 * BLOCK_HV) + t[:, None] * BLOCK_HV + heads
    # Write all valid decay scalars together instead of one store per head and token.
    page = tl.load(PAGES + row * SI).to(tl.int64)
    if page > 0:
        # Each record ends with decay after the 128-element correction and key.
        record = page * replay_strides[0] + heads * replay_strides[1] + t[:, None] * replay_strides[2]
        valid = (heads < HV) & (t[:, None] < tl.minimum(count, WINDOW))
        tl.store(REPLAY + record + 256 * replay_strides[3], decay, valid)
    tl.store(at, bv)
    tl.store(at + 4 * BLOCK_HV, decay)


@triton.jit
def _project_and_gram(
    PACKED,
    S,
    PROJECTION,
    GRAM,
    PAGES,
    OFFSETS,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    state_strides: tl.constexpr,
    SI: tl.constexpr,
    SL: tl.constexpr,
):
    i = tl.program_id(0)
    h = i % HK
    row = i // HK
    page = tl.load(PAGES + row * SI).to(tl.int64)
    if page <= 0:
        return
    start = tl.load(OFFSETS + row * SL)
    count = tl.load(OFFSETS + (row + 1) * SL) - start
    if count <= 0:
        return
    m = tl.arange(0, 8)
    # Read two value heads together only when their rows are adjacent.
    dense_heads: tl.constexpr = state_strides[1] == 128 * state_strides[2]
    width: tl.constexpr = 256 if GQA == 2 and dense_heads else 128
    n = tl.arange(0, width)
    k = tl.arange(0, 128)
    x = tl.load(PACKED + i * (8 * 128) + m[:, None] * 128 + k[None, :])
    for part in tl.static_range(GQA * 128 // width):
        if dense_heads:
            rows = (h * GQA * 128 + part * width + n[:, None]) * state_strides[2]
        else:
            rows = (h * GQA + part) * state_strides[1] + n[:, None] * state_strides[2]
        state = tl.load(S + page * state_strides[0] + rows + k[None, :] * state_strides[3])
        proj = tl.dot(x, tl.trans(state), out_dtype=tl.float32)
        tl.store(
            PROJECTION + (i * 8 + m[:, None]) * (GQA * 128) + part * width + n[None, :],
            proj,
        )
    gram = tl.dot(x, tl.trans(x), out_dtype=tl.float32)
    tl.store(GRAM + i * (8 * 8) + m[:, None] * 8 + m[None, :], gram)


@triton.jit
def _store_gated_norm(
    results,
    weight_ptr,
    z_ptr,
    out_ptr,
    start,
    group,
    eps,
    SO: tl.constexpr,
    SZ: tl.constexpr,
    HK: tl.constexpr,
    COUNT: tl.constexpr,
):
    # Group the two value heads of each token. Avoid a transpose of the reduction dimension.
    ROWS: tl.constexpr = 2 if COUNT == 1 else 4 if COUNT == 2 else 8
    if COUNT == 1:
        x = results[0]
    else:
        token = tl.arange(0, ROWS // 2)[:, None, None]
        first = tl.where(token == 0, results[0][None, :, :], results[1][None, :, :])
        if COUNT == 2:
            x = tl.reshape(first, (ROWS, 128))
        else:
            if COUNT == 3:
                last = results[2][None, :, :]
            else:
                last = tl.where(token == 2, results[2][None, :, :], results[3][None, :, :])
            x = tl.reshape(tl.where(token < 2, first, last), (ROWS, 128))
    row = tl.arange(0, ROWS)[:, None]
    col = tl.arange(0, 128)[None, :]
    offset = (start + row // 2) * SO + ((group % HK) * 2 + row % 2) * 128 + col
    valid = row // 2 < COUNT
    z = tl.load(z_ptr + (start + row // 2) * SZ + ((group % HK) * 2 + row % 2) * 128 + col, valid, other=0.0).to(
        tl.float32
    )
    weight = tl.load(weight_ptr + col).to(tl.float32)
    tl.store(out_ptr + offset, _gated_rmsnorm(x, weight, tl.sigmoid(z), eps), valid)


@triton.jit
def _verify_value_group(
    GATES,
    PACKED,
    V,
    PROJECTION,
    GRAM,
    OUT,
    REPLAY,
    PAGES,
    OFFSETS,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    scale: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    WINDOW: tl.constexpr,
    replay_strides: tl.constexpr,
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
    i = pid // (GQA // HEADS)
    row = i // HK
    if HEADS == 3:
        # Keep one program per key head without a non-power-of-two arange.
        lane = extract_slice(tl.arange(0, 4), (0,), (3,), (1,))[:, None]
    else:
        lane = (pid % (GQA // HEADS)) * HEADS + tl.arange(0, HEADS)[:, None]
    h = (i % HK) * GQA + lane
    page = tl.load(PAGES + row * SI).to(tl.int64)
    start = tl.load(OFFSETS + row * SL)
    count = tl.load(OFFSETS + (row + 1) * SL) - start
    if count <= 0:
        return
    n = tl.arange(0, 128)[None, :]
    out = OUT + start * SO + h * 128 + n
    if page <= 0:
        for t in range(count):
            tl.store(out + t * SO, 0.0)
        return
    pr = PROJECTION + i * (8 * GQA * 128) + lane * 128 + n
    gr = GRAM + i * (8 * 8)
    rp = REPLAY + page * replay_strides[0] + h * replay_strides[1]
    prefix = 1.0
    # Retain correction, inverse key norm and decay for each earlier token.
    results = ()
    history = ()
    for t in tl.static_range(WINDOW):
        if count <= t:
            if z_ptr is not None and t > 0:
                _store_gated_norm(results, norm_weight_ptr, z_ptr, OUT, start, i, eps, SO, SZ, HK, t)
            return
        tok = start + t
        beta = tl.load(GATES + row * (8 * BLOCK_HV) + t * BLOCK_HV + h)
        decay = tl.load(GATES + row * (8 * BLOCK_HV) + 4 * BLOCK_HV + t * BLOCK_HV + h)
        if USE_QK_L2NORM:
            kn = tl.rsqrt(tl.load(gr + t * (8 + 1)) + 1e-6)
            qn = tl.rsqrt(tl.load(gr + (4 + t) * (8 + 1)) + 1e-6)
        else:
            kn = 1.0
            qn = 1.0
        val = tl.load(V + tok * SV + h * 128 + n).to(tl.float32)
        prefix = prefix * decay
        pred = tl.load(pr + t * (GQA * 128)) * (prefix * kn)
        weights = ()
        for u in tl.static_range(t):
            weight = _history_decay(history, decay, u, t)
            weights += (weight,)
            pred += history[u][0] * (weight * tl.load(gr + u * 8 + t) * history[u][1] * kn)
        correction = (val - pred) * beta
        result = tl.load(pr + (4 + t) * (GQA * 128)) * (prefix * qn)
        for u in tl.static_range(t):
            weight = weights[u]
            result += history[u][0] * (weight * tl.load(gr + u * 8 + 4 + t) * history[u][1] * qn)
        result += correction * (tl.load(gr + t * 8 + 4 + t) * kn * qn)
        key = tl.load(PACKED + (i * 8 + t) * 128 + n).to(tl.float32)
        if z_ptr is None:
            tl.store(out + t * SO, result * scale)
        else:
            # Preserve the BF16 rounding of the standalone Verify output.
            results += ((result * scale).to(tl.bfloat16),)
        record = rp + t * replay_strides[2] + n * replay_strides[3]
        tl.store(record, correction)
        tl.store(record + 128 * replay_strides[3], key * kn)

        history = history + ((correction, kn, decay),)
    if z_ptr is not None:
        _store_gated_norm(results, norm_weight_ptr, z_ptr, OUT, start, i, eps, SO, SZ, HK, WINDOW)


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
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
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


def supports_verify_norm(qkv, state, out, z, weight, tokens, hk, hv, dk, dv, window):
    return (
        get_ascend_device_type() == AscendDeviceType.A3
        and (hk, hv, dk, dv, window) == (16, 32, 128, 128, 4)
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
    softplus_threshold: float = 20.0,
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
    if a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError("GDN RecoverSSM gate input heads must be contiguous")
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
    z, norm_weight, eps = sigmoid_norm if sigmoid_norm is not None else (None, None, 0.0)
    if sigmoid_norm is not None and not (
        k.dtype == v.dtype == torch.bfloat16
        and supports_verify_norm(q, checkpoint_state, out, z, norm_weight, tokens, hk, hv, dk, dv, spec_query_len)
    ):
        raise ValueError("Fused sigmoid RMSNorm requires the A3 Qwen4 MTP3 layout")
    if rows and tokens:
        device = get_ascend_device_type()
        gqa = hv // hk
        if (
            device == AscendDeviceType.A3
            and 2 <= spec_query_len <= 4
            and dk == dv == 128
            and hk in (8, 16)
            and 1 <= gqa <= 4
            and q.dtype == k.dtype == checkpoint_state.dtype == torch.bfloat16
        ):
            if (
                z is not None
                and use_qk_l2norm_in_kernel
                and scale == dk**-0.5
                and softplus_beta == 1.0
                and softplus_threshold == 20.0
                and supports_mix(q, k, v, checkpoint_state, replay_cache, query_start_loc, A_log, dt_bias, rows)
            ):
                return verify_mix(
                    A_log,
                    a,
                    b,
                    dt_bias,
                    q,
                    k,
                    v,
                    checkpoint_state,
                    replay_cache,
                    query_start_loc,
                    state_indices,
                    out,
                    z,
                    norm_weight,
                    eps,
                )
            block_hv = triton.next_power_of_2(hv)
            groups = rows * hk
            projection = q.new_empty((groups, 8, gqa * dv), dtype=torch.float32)
            gram = q.new_empty((groups, 8, 8), dtype=torch.float32)
            packed_qk = q.new_empty((groups, 8, dk))
            gates = q.new_empty((rows, 8 * block_hv), dtype=torch.float32)
            _pack_qk_and_gates[(rows,)](
                q,
                k,
                packed_qk,
                replay_cache,
                state_indices,
                replay_cache.stride(),
                state_indices.stride(0),
                spec_query_len,
                query_start_loc,
                a,
                b,
                A_log,
                dt_bias,
                gates,
                hk,
                hv,
                block_hv,
                softplus_beta,
                softplus_threshold,
                A_log.stride(0),
                dt_bias.stride(0),
                a.stride(0),
                b.stride(0),
                q.stride(1),
                k.stride(1),
                query_start_loc.stride(0),
            )
            _project_and_gram[(groups,)](
                packed_qk,
                checkpoint_state,
                projection,
                gram,
                state_indices,
                query_start_loc,
                hk,
                gqa,
                checkpoint_state.stride(),
                state_indices.stride(0),
                query_start_loc.stride(0),
            )
            heads = 1 if gqa == 3 and extract_slice is None else gqa
            programs = groups * (gqa // heads)
            _verify_value_group[(programs,)](
                gates,
                packed_qk,
                v,
                projection,
                gram,
                out,
                replay_cache,
                state_indices,
                query_start_loc,
                hk,
                gqa,
                heads,
                block_hv,
                scale,
                use_qk_l2norm_in_kernel,
                spec_query_len,
                replay_cache.stride(),
                v.stride(1),
                out.stride(1),
                state_indices.stride(0),
                query_start_loc.stride(0),
                norm_weight,
                z,
                eps,
                z.stride(0) if z is not None else 0,
                enable_fp_fusion=False,
            )
            return out
        block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
        # Larger A5 tiles reduce repeated K-side loads when the remaining grid
        # still has enough programs to keep the device occupied.
        if (
            device == AscendDeviceType.A5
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
