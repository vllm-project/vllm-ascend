# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pure Vector Triton-Ascend kernels and CV-MIX vector sub-stages for Qwen4Exp HyperConnections.

Keeping Vector-only ``@triton.jit`` helpers in a dedicated module physically
separates Vector ASTs from Cube ``tl.dot`` kernels for BiShengIR ``SplitMixKernel``
and static precision-risk verification.
"""

from __future__ import annotations

from vllm.triton_utils import tl, triton

try:
    import triton.language.extra.cann.extension as ce
    from triton.language.extra.cann.extension import (
        PIPE,
        extract_slice,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )

    CANN_EXT_AVAILABLE = True
except ImportError:
    ce = None
    PIPE = None
    extract_slice = None
    sub_vec_id = None
    sync_block_set = None
    sync_block_wait = None
    CANN_EXT_AVAILABLE = False


@triton.jit(
    do_not_specialize=["N", "N_PAD", "LO", "M_MERGE"],
    do_not_specialize_on_alignment=["N", "N_PAD", "LO", "M_MERGE"],
)
def _burst4_cyclic_norm_kernel(
    X,
    D,
    INJ,
    S,
    Y,
    N,
    N_PAD,
    LO,
    M_MERGE,
    MERGE: tl.constexpr,
    PARTIAL_MERGE: tl.constexpr,
):
    pid = tl.program_id(0)
    slab = tl.arange(0, 8192)
    scale = tl.reshape(tl.load(S + slab), (4, 2048))
    j = tl.arange(0, 2048)
    c_idx = tl.arange(0, 4)
    zeros = tl.full((8192,), 0.0, tl.bfloat16)
    for r in range(pid, N_PAD, 48):
        if r < N:
            row = LO.to(tl.int64) + r
            raw = tl.load(X + row * 8192 + slab)
            data = tl.reshape(raw, (4, 2048)).to(tl.float32)
            if MERGE:
                if PARTIAL_MERGE:
                    if row < M_MERGE:
                        blk = tl.load(D + row * 2048 + j).to(tl.float32)
                        coeff = tl.load(INJ + row * 4 + c_idx).to(tl.float32)
                        merged = (data + blk[None, :] * coeff[:, None]).to(tl.bfloat16)
                        tl.store(X + row * 8192 + slab, tl.reshape(merged, (8192,)))
                        v = merged.to(tl.float32)
                    else:
                        v = data
                else:
                    blk = tl.load(D + row * 2048 + j).to(tl.float32)
                    coeff = tl.load(INJ + row * 4 + c_idx).to(tl.float32)
                    merged = (data + blk[None, :] * coeff[:, None]).to(tl.bfloat16)
                    tl.store(X + row * 8192 + slab, tl.reshape(merged, (8192,)))
                    v = merged.to(tl.float32)
            else:
                v = data
            inv = tl.rsqrt(tl.sum(v * v, 1) * (1.0 / 2048.0) + 1.0e-6)
            y = ((v * inv[:, None]) * scale).to(tl.bfloat16)
            tl.store(Y + r.to(tl.int64) * 8192 + slab, tl.reshape(y, (8192,)))
        else:
            tl.store(Y + r.to(tl.int64) * 8192 + slab, zeros)


@triton.jit(
    do_not_specialize=["N", "LO", "M_MERGE"],
    do_not_specialize_on_alignment=["N", "LO", "M_MERGE"],
)
def _norm_2d_persist_kernel(
    X,
    D,
    INJ,
    S,
    Y,
    N,
    LO,
    M_MERGE,
    WIDTH: tl.constexpr,
    MERGE: tl.constexpr,
    PARTIAL_MERGE: tl.constexpr,
):
    pid = tl.program_id(0)
    per_row: tl.constexpr = 4 // WIDTH
    c = (pid % per_row) * WIDTH + tl.arange(0, WIDTH)[:, None]
    j = tl.arange(0, 2048)[None, :]
    col = c * 2048 + j
    s = tl.load(S + col)
    for idx in range(pid // per_row, N, 48 // per_row):
        row = LO.to(tl.int64) + idx
        x = tl.load(X + row * 8192 + col).to(tl.float32)
        if MERGE:
            if PARTIAL_MERGE:
                if row < M_MERGE:
                    b = tl.load(D + row * 2048 + j).to(tl.float32)
                    inj = tl.load(INJ + row * 4 + c).to(tl.float32)
                    residual = (x + b * inj).to(tl.bfloat16)
                    tl.store(X + row * 8192 + col, residual)
                    x = residual.to(tl.float32)
            else:
                b = tl.load(D + row * 2048 + j).to(tl.float32)
                inj = tl.load(INJ + row * 4 + c).to(tl.float32)
                residual = (x + b * inj).to(tl.bfloat16)
                tl.store(X + row * 8192 + col, residual)
                x = residual.to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 2048.0) + 1.0e-6)
        tl.store(Y + idx * 8192 + col, (x * inv[:, None]) * s)


@triton.jit(
    do_not_specialize=["LO", "M_MERGE"],
    do_not_specialize_on_alignment=["LO", "M_MERGE"],
)
def _norm_small_kernel(
    X,
    D,
    INJ,
    S,
    Y,
    LO,
    M_MERGE,
    WIDTH: tl.constexpr,
    MERGE: tl.constexpr,
    PARTIAL_MERGE: tl.constexpr,
):
    pid = tl.program_id(0)
    per_row: tl.constexpr = 4 // WIDTH
    idx = pid // per_row
    row = LO.to(tl.int64) + idx
    c = (pid % per_row) * WIDTH + tl.arange(0, WIDTH)[:, None]
    j = tl.arange(0, 2048)[None, :]
    col = c * 2048 + j
    x = tl.load(X + row * 8192 + col).to(tl.float32)
    if MERGE:
        if PARTIAL_MERGE:
            if row < M_MERGE:
                b = tl.load(D + row * 2048 + j).to(tl.float32)
                inj = tl.load(INJ + row * 4 + c).to(tl.float32)
                residual = (x + b * inj).to(tl.bfloat16)
                tl.store(X + row * 8192 + col, residual)
                x = residual.to(tl.float32)
        else:
            b = tl.load(D + row * 2048 + j).to(tl.float32)
            inj = tl.load(INJ + row * 4 + c).to(tl.float32)
            residual = (x + b * inj).to(tl.bfloat16)
            tl.store(X + row * 8192 + col, residual)
            x = residual.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 2048.0) + 1.0e-6)
    tl.store(Y + idx * 8192 + col, (x * inv[:, None]) * tl.load(S + col))


def norm_cv(x, b, i, scale, y, lo: int = 0, n: int | None = None, n_pad: int | None = None, m_merge: int | None = None):
    total_rows = x.shape[0]
    n = total_rows - lo if n is None else n
    n_pad = n if n_pad is None else n_pad
    merge = b is not None
    m_merge = (b.shape[0] if merge else 0) if m_merge is None else m_merge
    partial = merge and (m_merge < lo + n)
    args = (x, b if merge else x, i if merge else x, scale, y)
    if n >= 128 or n_pad > n:
        _burst4_cyclic_norm_kernel[(48,)](*args, n, n_pad, lo, m_merge, merge, partial)
    elif n <= 24:
        _norm_small_kernel[(2 * n,)](*args, lo, m_merge, 2, merge, partial)
    elif n <= 48:
        _norm_small_kernel[(n,)](*args, lo, m_merge, 4, merge, partial)
    else:
        _norm_2d_persist_kernel[(48,)](*args, n, lo, m_merge, 2, merge, partial)


@triton.jit(do_not_specialize=["N", "LO"], do_not_specialize_on_alignment=["N", "LO"])
def _act_fast48_kernel(Z, A, INJ, N, LO, B: tl.constexpr, WRITE: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, 256)[None, :]
    j = tl.arange(0, 4)[None, :]
    full_tiles = N // B
    num_tiles = (N + B - 1) // B

    for t in range(pid, full_tiles, 48):
        r = (t * B + tl.arange(0, B)[:, None]).to(tl.int64)
        x_raw = tl.load(Z + r * 288 + c).to(tl.bfloat16).to(tl.float32) * 0.25
        x = tl.where(r < N, x_raw, 0.0)
        tl.store(A + r * 256 + c, x / (1.0 + tl.exp(-x)))
        if WRITE:
            g_raw = tl.load(Z + r * 288 + 256 + j).to(tl.bfloat16).to(tl.float32) * 0.25
            g = tl.where(r < N, g_raw, 0.0)
            tl.store(INJ + (LO.to(tl.int64) + r) * 4 + j, 2.0 / (1.0 + tl.exp(-g)))

    if num_tiles > full_tiles:
        rem_owner = full_tiles % 48
        if pid == rem_owner:
            r = (full_tiles * B + tl.arange(0, B)[:, None]).to(tl.int64)
            valid = r < N
            src = tl.where(valid, r, 0)
            x_raw = tl.load(Z + src * 288 + c).to(tl.bfloat16).to(tl.float32) * 0.25
            x = tl.where(valid, x_raw, 0.0)
            tl.store(A + r * 256 + c, x / (1.0 + tl.exp(-x)), mask=valid)
            if WRITE:
                g_raw = tl.load(Z + src * 288 + 256 + j).to(tl.bfloat16).to(tl.float32) * 0.25
                g = tl.where(valid, g_raw, 0.0)
                tl.store(INJ + (LO.to(tl.int64) + r) * 4 + j, 2.0 / (1.0 + tl.exp(-g)), mask=valid)


def act_fast48(z, a, inj, lo: int = 0, write_inj: bool = True, n: int | None = None):
    n = len(a) if n is None else n
    _act_fast48_kernel[(48,)](z, a, inj if write_inj else a, n, lo, 16, write_inj)


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _reduce8_act_2d_kernel(P, A, INJ, M, B: tl.constexpr, G: tl.constexpr, WRITE_INJ: tl.constexpr, TAIL: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // G) * B + tl.arange(0, B)[:, None]
    col = (pid % G) * (256 // G) + tl.arange(0, 256 // G)[None, :]
    if TAIL:
        valid = row < M
        src_row = tl.where(valid, row, 0)
        v = tl.full((B, 256 // G), 0.0, tl.float32)
        for k in tl.static_range(8):
            v = v + tl.load(P + (k * 256 + src_row) * 288 + col)
        x = tl.where(valid, v.to(tl.bfloat16).to(tl.float32) * 0.25, 0.0)
        tl.store(A + row * 256 + col, x / (1.0 + tl.exp(-x)), valid)
        if WRITE_INJ and (pid % G == 0):
            j = tl.arange(0, 4)[None, :]
            g = tl.full((B, 4), 0.0, tl.float32)
            for k in tl.static_range(8):
                g = g + tl.load(P + (k * 256 + src_row) * 288 + 256 + j)
            g = tl.where(valid, g.to(tl.bfloat16).to(tl.float32) * 0.25, 0.0)
            tl.store(INJ + row * 4 + j, 2.0 * tl.sigmoid(g), valid)
    else:
        v = tl.full((B, 256 // G), 0.0, tl.float32)
        for k in tl.static_range(8):
            v = v + tl.load(P + (k * 256 + row) * 288 + col)
        x = tl.where(row < M, v.to(tl.bfloat16).to(tl.float32) * 0.25, 0.0)
        tl.store(A + row * 256 + col, x / (1.0 + tl.exp(-x)))
        if WRITE_INJ and (pid % G == 0):
            j = tl.arange(0, 4)[None, :]
            g = tl.full((B, 4), 0.0, tl.float32)
            for k in tl.static_range(8):
                g = g + tl.load(P + (k * 256 + row) * 288 + 256 + j)
            g = g.to(tl.bfloat16).to(tl.float32) * 0.25
            tl.store(INJ + row * 4 + j, 2.0 * tl.sigmoid(g))


def reduce8_act_2d(partial, a, inj, m: int, write_inj: bool = True):
    if m <= 12:
        b, g = 1, 4
    elif m <= 24:
        b, g = 1, 2
    elif m <= 48:
        b, g = 2, 2
    elif m <= 192:
        b, g = 4, 1
    else:
        b, g = 8, 1
    _reduce8_act_2d_kernel[(triton.cdiv(m, b) * g,)](
        partial, a, inj if write_inj else a, m, b, g, write_inj, m % b != 0
    )


@triton.jit(do_not_specialize=["N", "LO"], do_not_specialize_on_alignment=["N", "LO"])
def _gatefast_kernel(Y, W, OUT, ONE, N, LO):
    one = tl.load(ONE)
    pid = tl.program_id(0)
    for r in range(pid, N, 48):
        offsets = r * 8192 + tl.arange(0, 8192)
        v = tl.load(Y + offsets).to(tl.float32)
        h_raw = tl.load(W + offsets).to(tl.float32)
        h = tl.where(r < N, h_raw, 0.0)
        t = v * (one / (1.0 + tl.exp(-h)))
        acc = ce.extract_slice(t, [0], [2048], [1])
        for c in tl.static_range(1, 4):
            acc = acc + ce.extract_slice(t, [c * 2048], [2048], [1])
        tl.store(OUT + (LO.to(tl.int64) + r) * 2048 + tl.arange(0, 2048), (acc + (one - 1.0)) * 0.25)


@triton.jit(do_not_specialize=["N", "LO"], do_not_specialize_on_alignment=["N", "LO"])
def _gate_small_kernel(Y, W, OUT, ONE, N, LO, B: tl.constexpr, PERSIST: tl.constexpr):
    one = tl.load(ONE)
    pid = tl.program_id(0)
    per_row: tl.constexpr = 2048 // B
    if PERSIST:
        for p in range(pid, N * per_row, 48):
            row = p // per_row
            col = (p % per_row) * B + tl.arange(0, B)
            acc = tl.full((B,), 0.0, tl.float32)
            for c in tl.static_range(4):
                off = row * 8192 + c * 2048 + col
                v = tl.load(Y + off).to(tl.float32)
                h = tl.where(row < N, tl.load(W + off).to(tl.float32), 0.0)
                acc = acc + v * (one / (1.0 + tl.exp(-h)))
            tl.store(OUT + (LO.to(tl.int64) + row) * 2048 + col, (acc + (one - 1.0)) * 0.25)
    else:
        row = pid // per_row
        col = (pid % per_row) * B + tl.arange(0, B)
        acc = tl.full((B,), 0.0, tl.float32)
        for c in tl.static_range(4):
            off = row * 8192 + c * 2048 + col
            v = tl.load(Y + off).to(tl.float32)
            h = tl.where(row < N, tl.load(W + off).to(tl.float32), 0.0)
            acc = acc + v * (one / (1.0 + tl.exp(-h)))
        tl.store(OUT + (LO.to(tl.int64) + row) * 2048 + col, (acc + (one - 1.0)) * 0.25)


def gate_vec(y, w, out, one, lo: int = 0, n: int | None = None):
    n = len(y) if n is None else n
    if n >= 72:
        _gatefast_kernel[(48,)](y, w, out, one, n, lo)
    elif n <= 12:
        _gate_small_kernel[(n * 4,)](y, w, out, one, n, lo, 512, False)
    elif n <= 24:
        _gate_small_kernel[(n * 2,)](y, w, out, one, n, lo, 1024, False)
    else:
        _gate_small_kernel[(48,)](y, w, out, one, n, lo, 1024, True)


@triton.jit
def _vec_up_gate_mb_stage(
    Y,
    W_RING,
    ONE,
    OUT,
    M,
    LO,
    pid,
    waves,
    begin,
    BM: tl.constexpr,
    BN_C: tl.constexpr,
):
    sid = sub_vec_id()
    half: tl.constexpr = BM // 2
    num_cb: tl.constexpr = 2048 // BN_C
    w_stride: tl.constexpr = 4 * BN_C
    one = tl.load(ONE)
    r_local = sid * half + tl.arange(0, half)[:, None]
    col_local = tl.arange(0, BN_C)[None, :]
    w_cols = tl.arange(0, w_stride)[None, :]
    for w in range(waves):
        task = begin + w
        mb = task // num_cb
        cb = task % num_cb
        r = mb * BM + r_local
        rmask = r < M
        r64 = r.to(tl.int64)
        base_col = cb * BN_C + col_local
        y0 = tl.load(Y + r64 * 8192 + base_col, mask=rmask, other=0.0)
        y1 = tl.load(Y + r64 * 8192 + 2048 + base_col, mask=rmask, other=0.0)
        slot = pid * 2 + (w & 1)
        w_row = (slot * BM + r_local).to(tl.int64) * w_stride
        sync_block_wait("cube", "vector", 6)
        w_all = tl.load(W_RING + w_row + w_cols)
        sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

        w0_s = tl.where(rmask, extract_slice(w_all, [0, 0], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
        acc = y0.to(tl.float32) * (one / (1.0 + tl.exp(-w0_s)))

        w1_s = tl.where(rmask, extract_slice(w_all, [0, BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
        acc = acc + y1.to(tl.float32) * (one / (1.0 + tl.exp(-w1_s)))

        y2 = tl.load(Y + r64 * 8192 + 4096 + base_col, mask=rmask, other=0.0)
        w2_s = tl.where(rmask, extract_slice(w_all, [0, 2 * BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
        acc = acc + y2.to(tl.float32) * (one / (1.0 + tl.exp(-w2_s)))

        y3 = tl.load(Y + r64 * 8192 + 6144 + base_col, mask=rmask, other=0.0)
        w3_s = tl.where(rmask, extract_slice(w_all, [0, 3 * BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
        acc = acc + y3.to(tl.float32) * (one / (1.0 + tl.exp(-w3_s)))

        tl.store(
            OUT + (LO.to(tl.int64) + r) * 2048 + base_col,
            ((acc + (one - 1.0)) * 0.25).to(tl.bfloat16),
            mask=rmask,
        )


@triton.jit
def _vec_stat21_2ch_stage(
    Y,
    W_RING,
    ONE,
    OUT,
    M,
    LO,
    pid,
    num_mb,
    full_mb,
    BM: tl.constexpr,
    BN_C: tl.constexpr,
    STRIPS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    sid = sub_vec_id()
    half: tl.constexpr = BM // 2
    num_cb: tl.constexpr = 2048 // BN_C
    total_strips: tl.constexpr = STRIPS * num_cb
    w_stride: tl.constexpr = 4 * BN_C

    one = tl.load(ONE)
    r_local = sid * half + tl.arange(0, half)[:, None]
    col_local = tl.arange(0, BN_C)[None, :]
    w_cols = tl.arange(0, w_stride)[None, :]
    consumed = 0

    for strip_task in range(pid, total_strips, 24):
        s_id = strip_task // num_cb
        cb = strip_task % num_cb
        mb_beg = (s_id * num_mb) // STRIPS
        mb_end = ((s_id + 1) * num_mb) // STRIPS
        mb_fast_end = tl.minimum(mb_end, full_mb)
        base_col = cb * BN_C + col_local

        # Unmasked 2D DMA + <=96 KiB 2-channel staged preload (mb < full_mb guarantees all r64 < M).
        for mb in range(mb_beg, mb_fast_end):
            r64 = (mb * BM + r_local).to(tl.int64)
            y0 = tl.load(Y + r64 * 8192 + base_col)
            y1 = tl.load(Y + r64 * 8192 + 2048 + base_col)

            slot = pid * SLOTS + (consumed % SLOTS)
            consumed += 1
            w_row = (slot * BM + r_local).to(tl.int64) * w_stride
            sync_block_wait("cube", "vector", 6)
            w_all = tl.load(W_RING + w_row + w_cols)
            sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

            w0 = extract_slice(w_all, [0, 0], [half, BN_C], [1, 1]).to(tl.float32)
            acc = y0.to(tl.float32) * (one / (1.0 + tl.exp(-w0)))
            w1 = extract_slice(w_all, [0, BN_C], [half, BN_C], [1, 1]).to(tl.float32)
            acc = acc + y1.to(tl.float32) * (one / (1.0 + tl.exp(-w1)))

            y2 = tl.load(Y + r64 * 8192 + 4096 + base_col)
            w2 = extract_slice(w_all, [0, 2 * BN_C], [half, BN_C], [1, 1]).to(tl.float32)
            acc = acc + y2.to(tl.float32) * (one / (1.0 + tl.exp(-w2)))

            y3 = tl.load(Y + r64 * 8192 + 6144 + base_col)
            w3 = extract_slice(w_all, [0, 3 * BN_C], [half, BN_C], [1, 1]).to(tl.float32)
            acc = acc + y3.to(tl.float32) * (one / (1.0 + tl.exp(-w3)))

            tl.store(
                OUT + (LO.to(tl.int64) + r64) * 2048 + base_col,
                ((acc + (one - 1.0)) * 0.25).to(tl.bfloat16),
            )

        # Masked tail path (NaN-safe for any M % BM != 0).
        for mb in range(tl.maximum(mb_beg, full_mb), mb_end):
            r = mb * BM + r_local
            rmask = r < M
            r64 = r.to(tl.int64)
            y0 = tl.load(Y + r64 * 8192 + base_col, mask=rmask, other=0.0)
            y1 = tl.load(Y + r64 * 8192 + 2048 + base_col, mask=rmask, other=0.0)

            slot = pid * SLOTS + (consumed % SLOTS)
            consumed += 1
            w_row = (slot * BM + r_local).to(tl.int64) * w_stride
            sync_block_wait("cube", "vector", 6)
            w_all = tl.load(W_RING + w_row + w_cols)
            sync_block_set("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

            w0 = tl.where(rmask, extract_slice(w_all, [0, 0], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
            acc = y0.to(tl.float32) * (one / (1.0 + tl.exp(-w0)))
            w1 = tl.where(rmask, extract_slice(w_all, [0, BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
            acc = acc + y1.to(tl.float32) * (one / (1.0 + tl.exp(-w1)))

            y2 = tl.load(Y + r64 * 8192 + 4096 + base_col, mask=rmask, other=0.0)
            w2 = tl.where(rmask, extract_slice(w_all, [0, 2 * BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
            acc = acc + y2.to(tl.float32) * (one / (1.0 + tl.exp(-w2)))

            y3 = tl.load(Y + r64 * 8192 + 6144 + base_col, mask=rmask, other=0.0)
            w3 = tl.where(rmask, extract_slice(w_all, [0, 3 * BN_C], [half, BN_C], [1, 1]).to(tl.float32), 0.0)
            acc = acc + y3.to(tl.float32) * (one / (1.0 + tl.exp(-w3)))

            tl.store(
                OUT + (LO.to(tl.int64) + r64) * 2048 + base_col,
                ((acc + (one - 1.0)) * 0.25).to(tl.bfloat16),
                mask=rmask,
            )
