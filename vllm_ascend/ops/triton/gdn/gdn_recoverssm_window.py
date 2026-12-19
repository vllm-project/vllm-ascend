# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project a paged GDN checkpoint once for a whole speculative window.

For X = [K; Q] the products X S0^T and X X^T let us advance the projections
through earlier corrections without materializing intermediate states. Pad
each half to eight rows for a 16-row FP32 dot product.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# Bound launch overhead for short batches and the temporary storage held by
# a captured verify graph. Counts include graph padding and are local to a rank.
_MIN_HEAD_ROWS = 128
_MAX_SCRATCH_BYTES = 32 * 1024 * 1024


def supports_window(rows: int, hv: int, window: int) -> bool:
    return (
        2 <= window <= 8
        and 0 < hv <= 128
        and rows * hv >= _MIN_HEAD_ROWS
        and get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_PROJECTION)
    )


def supports_ascendc_cache(state, replay):
    """The A3 kernels index dense heads within a possibly padded page."""
    return (
        get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_ASCENDC)
        and state.dtype == replay.dtype == torch.float32
        and 0 < state.size(0) < 2**31
        and state.shape[1:] == (32, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 32 * 16384
        and replay.shape == (state.size(0), 32, 6, 257)
        and replay.stride()[1:] == (1542, 257, 1)
        and replay.stride(0) >= 32 * 1542
    )


def _scratch_sizes(rows, tokens, hk, hv):
    # Packed K/Q, projections, Gram matrices and paired decay/beta gates.
    return rows * hk * 2048, rows * hv * 2048, rows * hk * 256, tokens * hv * 2


def fits_workspace(rows, tokens, hk, hv):
    return 4 * sum(_scratch_sizes(rows, tokens, hk, hv)) <= _MAX_SCRATCH_BYTES


@triton.jit
def _gdn_pack(
    q_ptr,
    k_ptr,
    a_log_ptr,
    a_ptr,
    b_ptr,
    bias_ptr,
    starts_ptr,
    packed_ptr,
    gates_ptr,
    scale,
    ROWS: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
):
    # One grid for both Q/K normalization and the pointwise gate operations.
    i = tl.program_id(0)
    if i < ROWS * HK:
        b = i // HK
        h = i % HK
        first = tl.load(starts_ptr + b).to(tl.int64)
        n = tl.load(starts_ptr + b + 1) - first
        t = tl.arange(0, 8)
        k = tl.arange(0, 128)
        # An empty trailing row can start one past the last physical token.
        pos = tl.where(t < n, first + t, 0)
        q = tl.load(q_ptr + pos[:, None] * SQ + h * 128 + k[None, :], t[:, None] < n, other=0.0).to(tl.float32)
        key = tl.load(k_ptr + pos[:, None] * SK + h * 128 + k[None, :], t[:, None] < n, other=0.0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None]
        key = key * tl.rsqrt(tl.sum(key * key, axis=1) + 1e-6)[:, None]
        tile = packed_ptr + i * 2048 + t[:, None] * 128 + k[None, :]
        tl.store(tile, key)
        tl.store(tile + 1024, q * scale)
    else:
        j = i - ROWS * HK
        heads = tl.arange(0, BLOCK_H)
        valid = heads < HV
        heads = tl.where(valid, heads, 0)
        x = tl.load(a_ptr + j * SA + heads, valid, other=0.0).to(tl.float32)
        x += tl.load(bias_ptr + heads, valid, other=0.0).to(tl.float32)
        neg_a = -tl.exp(tl.load(a_log_ptr + heads, valid, other=0.0).to(tl.float32))
        beta = tl.sigmoid(tl.load(b_ptr + j * SB + heads, valid, other=0.0).to(tl.float32))
        sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        tl.store(gates_ptr + j * (2 * HV) + heads, tl.exp(neg_a * sp), valid)
        tl.store(gates_ptr + j * (2 * HV) + HV + heads, beta, valid)


@triton.jit
def _gdn_project(
    packed_ptr,
    state_ptr,
    pages_ptr,
    starts_ptr,
    projection_ptr,
    gram_ptr,
    ROWS: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    SI: tl.constexpr,
):
    # Value heads in a group share each Gram matrix. Respect the physical page stride.
    i = tl.program_id(0)
    t = tl.arange(0, 16)
    r = tl.arange(0, 128)
    if i < ROWS * HV:
        b = i // HV
        first = tl.load(starts_ptr + b)
        last = tl.load(starts_ptr + b + 1)
        page = tl.load(pages_ptr + b * SI)
        if (first < last) & (page > 0):
            h = i % HV
            x = tl.load(packed_ptr + (i // (HV // HK)) * 2048 + t[:, None] * 128 + r[None, :])
            s = tl.load(state_ptr + page.to(tl.int64) * SS + h * SH + r[:, None] * 128 + r[None, :]).to(tl.float32)
            p = tl.dot(x, tl.trans(s), input_precision="ieee")
            tl.store(projection_ptr + i * 2048 + t[:, None] * 128 + r[None, :], p)
    else:
        j = i - ROWS * HV
        z = tl.load(packed_ptr + j * 2048 + t[:, None] * 128 + r[None, :])
        u = tl.dot(z, tl.trans(z), input_precision="ieee")
        tl.store(gram_ptr + j * 256 + t[:, None] * 16 + t[None, :], u)


@triton.jit
def _gdn_solve(
    packed_ptr,
    projection_ptr,
    gram_ptr,
    gates_ptr,
    v_ptr,
    starts_ptr,
    pages_ptr,
    out_ptr,
    replay_ptr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    WINDOW: tl.constexpr,
    SV: tl.constexpr,
    SO: tl.constexpr,
    SI: tl.constexpr,
    SR: tl.constexpr,
    SH: tl.constexpr,
    ST: tl.constexpr,
):
    # The window recurrence retains only the preceding 128-vector corrections.
    i = tl.program_id(0)
    h = i % HV
    b = i // HV
    bos = tl.load(starts_ptr + b).to(tl.int64)
    n = tl.load(starts_ptr + b + 1) - bos
    v = tl.arange(0, 128)
    if n == 0:
        return
    page = tl.load(pages_ptr + b * SI).to(tl.int64)
    if page <= 0:
        for tok in tl.static_range(WINDOW):
            if tok < n:
                tl.store(out_ptr + (bos + tok) * SO + h * 128 + v, 0.0)
        return
    g = gates_ptr + bos * (2 * HV) + h
    p = projection_ptr + i * 2048
    gram = gram_ptr + (i // (HV // HK)) * 256
    x = packed_ptr + (i // (HV // HK)) * 2048
    src = v_ptr + bos * SV + h * 128
    dst = out_ptr + bos * SO + h * 128
    rec = replay_ptr + page * SR + h * SH
    ds = ()  # type: tuple[tl.tensor, ...]
    cs = ()  # type: tuple[tl.tensor, ...]
    for t in tl.static_range(WINDOW):
        if t < n:
            decay = tl.load(g + t * (2 * HV))
            beta = tl.load(g + t * (2 * HV) + HV)
            value = tl.load(src + t * SV + v).to(tl.float32)
            # u = S0 k_t, y = S0 q_t. Advance both through tokens strictly before t.
            u = tl.load(p + t * 128 + v)
            y = tl.load(p + (t + 8) * 128 + v)
            for j in tl.static_range(t):
                u = u * ds[j] + cs[j] * tl.load(gram + 16 * t + j)
                y = y * ds[j] + cs[j] * tl.load(gram + 16 * (8 + t) + j)
            c = (value - u * decay) * beta
            y = y * decay + c * tl.load(gram + 16 * (8 + t) + t)
            tl.store(dst + t * SO + v, y)
            tl.store(rec + t * ST + v, c)
            tl.store(rec + t * ST + 128 + v, tl.load(x + t * 128 + v))
            tl.store(rec + t * ST + 256, decay)
        else:
            c = tl.full([128], 0.0, tl.float32)
            decay = tl.full((), 0.0, tl.float32)
        ds += (decay,)
        cs += (c,)


def verify_window(A_log, a, b, dt_bias, q, k, v, checkpoint, replay, starts, pages, scale, out):
    """Called after gdn_recoverssm_verify validates tensor layouts and workspace."""
    rows = pages.numel()
    tokens, hk = q.shape[1:3]
    hv = v.shape[2]
    # The caller has checked normalization, gate parameters, head strides
    # and output dtype. A wheel built without the A3 extension keeps Triton.
    if (
        rows <= 64
        and hk == 8
        and supports_ascendc_cache(checkpoint, replay)
        and scale == 128**-0.5
        and q.stride(1) == k.stride(1) == v.stride(1) == 6144
        and starts.dtype == pages.dtype == torch.int32
        and pages.stride(0) < 2**25
        and a.dtype == b.dtype == torch.bfloat16
        and all(x.dtype in (torch.float32, torch.bfloat16) for x in (A_log, dt_bias))
        and all(32 <= x.stride(0) <= 65536 and x.stride(0) % 16 == 0 for x in (a, b))
        and 4096 <= out.stride(1) <= 65536
        and out.stride(1) % 16 == 0
        and hasattr(torch.ops._C_ascend, "gdn_recoverssm_verify6")
    ):
        torch.ops._C_ascend.gdn_recoverssm_verify6(
            q, k, v, a, b, A_log, dt_bias, checkpoint, pages, starts, out, replay
        )
        return out

    sizes = _scratch_sizes(rows, tokens, hk, hv)
    # This buffer is stream-local and graph capture reuses its address on replay.
    # A global cache could alias concurrent requests on different streams.
    scratch = torch.empty(sum(sizes), device=q.device, dtype=torch.float32)
    packed, projections, gram, gates = scratch.split(sizes)
    _gdn_pack[(rows * hk + tokens,)](
        q,
        k,
        A_log,
        a,
        b,
        dt_bias,
        starts,
        packed,
        gates,
        scale,
        rows,
        hk,
        hv,
        triton.next_power_of_2(hv),
        q.stride(1),
        k.stride(1),
        a.stride(0),
        b.stride(0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    _gdn_project[(rows * (hv + hk),)](
        packed,
        checkpoint,
        pages,
        starts,
        projections,
        gram,
        rows,
        hk,
        hv,
        checkpoint.stride(0),
        checkpoint.stride(1),
        pages.stride(0),
        num_warps=4,
    )
    _gdn_solve[(rows * hv,)](
        packed,
        projections,
        gram,
        gates,
        v,
        starts,
        pages,
        out,
        replay,
        hk,
        hv,
        replay.shape[2],
        v.stride(1),
        out.stride(1),
        pages.stride(0),
        replay.stride(0),
        replay.stride(1),
        replay.stride(2),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
