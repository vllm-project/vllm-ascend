# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Deep Cube-Vector (CV) fusion and multi-stream pipeline for Qwen4Exp HyperConnections on Ascend A3.

Key optimizations (100% bitwise-identical to SplitK=8 TextGatedResidual reference):
1. Prefill (N > 256):
   - L1-weight-stationary wide-burst CV-MIX ``Up + Gate`` kernel (``BM=64, BN_C=128, STRIPS=3, SLOTS=2``)
     with unmasked 2D hardware DMA and ``<= 96 KiB`` 2-channel staged UB lifetime, eliminating the
     268 MB ``W[M, 8192]`` HBM roundtrip while hiding >91% of the ``Up`` GEMM behind AIV ``Gate``.
   - Tapered multi-stream ``Norm || Down`` + ``Act(prefix) || Down(last)`` overlap schedule for
     ``4096 < N <= 8192`` and zero-copy ``8192``-row macro-windowing for ``N > 8192`` (16K / 128K).
2. Decode / MTP (1 <= N <= 256, ACLGraph-capturable):
   - 24-AIC balanced ``8 x 3`` (``96 + 96 + 80`` contiguous columns) ``SplitK=8`` ``Down + Inject``
     kernel with ``BK=512`` wide HBM streaming and ``<= 96 KiB`` L0C Dual-M weight reuse.
   - ``FRACTAL_NZ`` ``Up`` projection for ``N <= 96`` and flat 24-core CV-MIX ``Up + Gate`` for ``N > 128``.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch
from vllm.triton_utils import tl, triton

from .hc import (
    _fallback_grouped_gemma_rmsnorm,
    _fallback_hc_combine,
    _fallback_hc_gate_mix,
    combine_final,
)
from .hc_cv_vec import (
    CANN_EXT_AVAILABLE,
    _vec_stat21_2ch_stage,
    _vec_up_gate_mb_stage,
    act_fast48,
    gate_vec,
    norm_cv,
    reduce8_act_2d,
)

if CANN_EXT_AVAILABLE:
    from triton.language.extra.cann.extension import (
        PIPE,
        scope,
        sync_block_set,
        sync_block_wait,
    )
else:
    PIPE = None
    scope = None
    sync_block_set = None
    sync_block_wait = None


def interleave_up_weight(w_up: torch.Tensor, bn_c: int) -> torch.Tensor:
    """Offline channel-interleave ``W_up [8192, 256]`` -> ``[2048 // bn_c, 4, bn_c, 256]`` -> ``[8192, 256]``."""
    if w_up.shape != (8192, 256) or 2048 % bn_c != 0:
        raise ValueError(f"Expected W_up shape (8192, 256) and 2048 % bn_c == 0, got {tuple(w_up.shape)}, bn_c={bn_c}")
    return w_up.view(4, 2048 // bn_c, bn_c, 256).permute(1, 0, 2, 3).contiguous().view(8192, 256)


@triton.jit
def _cube_tile_single_m(Y, D, P, k, col, M_PAD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    cols = col + tl.arange(0, BN)
    steps: tl.constexpr = 1024 // BK
    for start in range(0, M_PAD, BM):
        rows = start + tl.arange(0, BM)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for j in range(steps):
            r = k * 1024 + j * BK + tl.arange(0, BK)
            y = tl.load(Y + rows[:, None] * 8192 + r[None, :])
            d = tl.load(D + cols[:, None] * 8192 + r[None, :])
            acc = tl.dot(y, tl.trans(d), acc)
        tl.store(P + (k * 256 + rows[:, None]) * 288 + cols[None, :], acc)


@triton.jit
def _cube_tile_dual_m(Y, D, P, k, col, BM0: tl.constexpr, BM1: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    cols = col + tl.arange(0, BN)
    rows0 = tl.arange(0, BM0)
    rows1 = BM0 + tl.arange(0, BM1)
    acc0 = tl.full((BM0, BN), 0.0, tl.float32)
    acc1 = tl.full((BM1, BN), 0.0, tl.float32)
    steps: tl.constexpr = 1024 // BK
    for j in range(steps):
        r = k * 1024 + j * BK + tl.arange(0, BK)
        dt = tl.trans(tl.load(D + cols[:, None] * 8192 + r[None, :]))
        y0 = tl.load(Y + rows0[:, None] * 8192 + r[None, :])
        acc0 = tl.dot(y0, dt, acc0)
        y1 = tl.load(Y + rows1[:, None] * 8192 + r[None, :])
        acc1 = tl.dot(y1, dt, acc1)
    tl.store(P + (k * 256 + rows0[:, None]) * 288 + cols[None, :], acc0)
    tl.store(P + (k * 256 + rows1[:, None]) * 288 + cols[None, :], acc1)


@triton.jit
def _down_splitk8_24core_kernel(
    Y,
    D,
    P,
    M_PAD: tl.constexpr,
    BM0: tl.constexpr,
    BM1: tl.constexpr,
    BK: tl.constexpr,
    WRITE_INJ: tl.constexpr,
):
    pid = tl.program_id(0)
    k = pid // 3
    sub = pid % 3
    if sub == 0:
        if BM1 > 0:
            _cube_tile_dual_m(Y, D, P, k, 0, BM0, BM1, 96, BK)
        else:
            _cube_tile_single_m(Y, D, P, k, 0, M_PAD, BM0, 96, BK)
    elif sub == 1:
        if BM1 > 0:
            _cube_tile_dual_m(Y, D, P, k, 96, BM0, BM1, 96, BK)
        else:
            _cube_tile_single_m(Y, D, P, k, 96, M_PAD, BM0, 96, BK)
    else:
        bn_last: tl.constexpr = 80 if WRITE_INJ else 64
        if BM1 > 0:
            _cube_tile_dual_m(Y, D, P, k, 192, BM0, BM1, bn_last, BK)
        else:
            _cube_tile_single_m(Y, D, P, k, 192, M_PAD, BM0, bn_last, BK)


def down_splitk8_24core(y: torch.Tensor, down: torch.Tensor, partial: torch.Tensor, m: int, write_inj: bool = True):
    if m <= 16:
        m_pad, bm0, bm1, bk = 16, 16, 0, 512
    elif m <= 32:
        m_pad, bm0, bm1, bk = 32, 32, 0, 512
    elif m <= 48:
        m_pad, bm0, bm1, bk = 48, 32, 16, 256
    elif m <= 64:
        m_pad, bm0, bm1, bk = 64, 64, 0, 512
    elif m <= 96:
        m_pad, bm0, bm1, bk = 96, 64, 32, 256
    elif m <= 128:
        m_pad, bm0, bm1, bk = 128, 128, 0, 512
    elif m <= 192:
        m_pad, bm0, bm1, bk = 192, 128, 64, 256
    else:
        m_pad, bm0, bm1, bk = 256, 128, 128, 256
    _down_splitk8_24core_kernel[(24,)](y, down, partial, m_pad, bm0, bm1, bk, write_inj)


@triton.jit(do_not_specialize=["M", "LO"], do_not_specialize_on_alignment=["M", "LO"])
def _up_gate_mix_mb_kernel(
    A,
    U_INT,
    Y,
    W_RING,
    ONE,
    OUT,
    M,
    LO,
    BM: tl.constexpr,
    BN_C: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_mb = (M + BM - 1) // BM
    num_cb: tl.constexpr = 2048 // BN_C
    total = num_mb * num_cb
    base = total // CORES
    extra = total % CORES
    waves = base + (pid < extra).to(tl.int32)
    begin = pid * base + tl.minimum(pid, extra)
    w_stride: tl.constexpr = 4 * BN_C

    with scope(core_mode="cube"):
        k_idx = tl.arange(0, 256)[None, :]
        n_local = tl.arange(0, w_stride)
        rm_local = tl.arange(0, BM)[:, None]
        for w in range(waves):
            task = begin + w
            mb = task // num_cb
            cb = task % num_cb
            r = mb * BM + rm_local
            rmask = r < M
            a_tile = tl.load(A + r.to(tl.int64) * 256 + k_idx, mask=rmask, other=0.0)
            u_tile = tl.load(U_INT + (cb * w_stride + n_local[:, None]).to(tl.int64) * 256 + k_idx)
            h = tl.dot(a_tile, tl.trans(u_tile), out_dtype=tl.float32)
            if w >= 2:
                sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
            slot = pid * 2 + (w & 1)
            tl.store(
                W_RING + (slot * BM + rm_local).to(tl.int64) * w_stride + n_local[None, :],
                h.to(tl.bfloat16),
            )
            sync_block_set("cube", "vector", 6)
        for _ in range(tl.minimum(waves, 2)):
            sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

    with scope(core_mode="vector"):
        _vec_up_gate_mb_stage(Y, W_RING, ONE, OUT, M, LO, pid, waves, begin, BM, BN_C)


@triton.jit(do_not_specialize=["M", "LO"], do_not_specialize_on_alignment=["M", "LO"])
def _up_gate_mix_stat21_kernel(
    A,
    U_INT,
    Y,
    W_RING,
    ONE,
    OUT,
    M,
    LO,
    BM: tl.constexpr,
    BN_C: tl.constexpr,
    STRIPS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    full_mb = M // BM
    num_mb = (M + BM - 1) // BM
    num_cb: tl.constexpr = 2048 // BN_C
    total_strips: tl.constexpr = STRIPS * num_cb
    w_stride: tl.constexpr = 4 * BN_C

    with scope(core_mode="cube"):
        k_idx = tl.arange(0, 256)[None, :]
        n_local = tl.arange(0, w_stride)
        rm_local = tl.arange(0, BM)[:, None]
        used = 0
        for strip_task in range(pid, total_strips, 24):
            s_id = strip_task // num_cb
            cb = strip_task % num_cb
            mb_beg = (s_id * num_mb) // STRIPS
            mb_end = ((s_id + 1) * num_mb) // STRIPS
            mb_fast_end = tl.minimum(mb_end, full_mb)
            if mb_end > mb_beg:
                u_t = tl.trans(tl.load(U_INT + (cb * w_stride + n_local[:, None]).to(tl.int64) * 256 + k_idx))
                for mb in range(mb_beg, mb_fast_end):
                    r64 = (mb * BM + rm_local).to(tl.int64)
                    a_tile = tl.load(A + r64 * 256 + k_idx)
                    h = tl.dot(a_tile, u_t, out_dtype=tl.float32)
                    if used >= SLOTS:
                        sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                    slot = pid * SLOTS + (used % SLOTS)
                    used += 1
                    tl.store(
                        W_RING + (slot * BM + rm_local).to(tl.int64) * w_stride + n_local[None, :],
                        h.to(tl.bfloat16),
                    )
                    sync_block_set("cube", "vector", 6)
                for mb in range(tl.maximum(mb_beg, full_mb), mb_end):
                    r = mb * BM + rm_local
                    a_tile = tl.load(A + r.to(tl.int64) * 256 + k_idx, mask=(r < M), other=0.0)
                    h = tl.dot(a_tile, u_t, out_dtype=tl.float32)
                    if used >= SLOTS:
                        sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
                    slot = pid * SLOTS + (used % SLOTS)
                    used += 1
                    tl.store(
                        W_RING + (slot * BM + rm_local).to(tl.int64) * w_stride + n_local[None, :],
                        h.to(tl.bfloat16),
                    )
                    sync_block_set("cube", "vector", 6)
        for _ in range(tl.minimum(used, SLOTS)):
            sync_block_wait("vector", "cube", 5, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)

    with scope(core_mode="vector"):
        _vec_stat21_2ch_stage(Y, W_RING, ONE, OUT, M, LO, pid, num_mb, full_mb, BM, BN_C, STRIPS, SLOTS)


def make_up_gate_ring_mb(x: torch.Tensor, bm: int = 128, bn_c: int = 64) -> torch.Tensor:
    return x.new_empty((48 * bm, 4 * bn_c))


def make_up_gate_ring_stat(x: torch.Tensor, bm: int = 64, bn_c: int = 128, slots: int = 2) -> torch.Tensor:
    return x.new_empty((24 * slots * bm, 4 * bn_c))


def up_gate_mix_mb(
    a: torch.Tensor,
    u_int32: torch.Tensor,
    y: torch.Tensor,
    w_ring: torch.Tensor,
    one: torch.Tensor,
    out: torch.Tensor,
    lo: int = 0,
    m: int | None = None,
    bm: int = 128,
    bn_c: int = 64,
) -> torch.Tensor:
    m = len(a) if m is None else m
    cores = min(24, ((m + bm - 1) // bm) * (2048 // bn_c))
    _up_gate_mix_mb_kernel[(cores,)](
        a,
        u_int32,
        y,
        w_ring,
        one,
        out,
        m,
        lo,
        bm,
        bn_c,
        cores,
        multibuffer=False,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )
    return out


def up_gate_mix_stat128(
    a: torch.Tensor,
    u_int128: torch.Tensor,
    y: torch.Tensor,
    w_ring128: torch.Tensor,
    one: torch.Tensor,
    out: torch.Tensor,
    lo: int = 0,
    m: int | None = None,
) -> torch.Tensor:
    m = len(a) if m is None else m
    _up_gate_mix_stat21_kernel[(24,)](
        a,
        u_int128,
        y,
        w_ring128,
        one,
        out,
        m,
        lo,
        64,
        128,
        3,
        2,
        multibuffer=False,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )
    return out


def _acquire_side_stream(device: torch.device, main_stream) -> torch.npu.Stream:
    utils = sys.modules.get("vllm_ascend.utils")
    get_shared = getattr(utils, "shared_experts_calculation_stream", None)
    shared = get_shared().npu_stream if get_shared else None
    for _ in range(32):
        side = torch.npu.Stream(device=device)
        if side.npu_stream not in (main_stream.npu_stream, shared):
            return side
    raise RuntimeError("HC CV-fusion could not acquire a distinct NPU stream")


def _make_prefill_arena(x: torch.Tensor) -> SimpleNamespace:
    main = torch.npu.current_stream(x.device)
    side = _acquire_side_stream(x.device, main)
    max_n = 8192
    y = torch.zeros((max_n, 8192), dtype=torch.bfloat16, device=x.device)
    z = torch.empty((max_n, 288), dtype=torch.float32, device=x.device)
    a = torch.empty((max_n, 256), dtype=torch.bfloat16, device=x.device)
    w_ring128 = make_up_gate_ring_stat(y, bm=64, bn_c=128, slots=2)
    one = torch.ones((8,), dtype=torch.float32, device=x.device)
    for t in (y, z, a, w_ring128, one):
        t.record_stream(side)
    views0 = tuple((y[:m], z[:m], a[:m]) for m in range(256, 2048 + 1, 256))
    return SimpleNamespace(
        side=side,
        y=y,
        z=z,
        a=a,
        views0=views0,
        w_ring128=w_ring128,
        one=one,
        ev_n=tuple(torch.npu.Event() for _ in range(6)),
        ev_d=tuple(torch.npu.Event() for _ in range(4)),
    )


class _DecodeArena:
    def __init__(self, x: torch.Tensor):
        self.y = torch.zeros((256, 8192), dtype=torch.bfloat16, device=x.device)
        self.partial = torch.empty((8, 256, 288), dtype=torch.float32, device=x.device)
        self.a = torch.empty((256, 256), dtype=torch.bfloat16, device=x.device)
        self.w = torch.empty((256, 8192), dtype=torch.bfloat16, device=x.device)
        self.w_ring = make_up_gate_ring_mb(self.y, bm=128, bn_c=64)
        self.one = torch.ones((8,), dtype=torch.float32, device=x.device)


_PREFILL_ARENAS: dict[torch.device, SimpleNamespace] = {}
_DECODE_ARENAS: dict[torch.device, _DecodeArena] = {}


def _get_prefill_arena(x: torch.Tensor) -> SimpleNamespace:
    ar = _PREFILL_ARENAS.get(x.device)
    if ar is None:
        ar = _make_prefill_arena(x)
        torch.npu.current_stream(x.device).synchronize()
        _PREFILL_ARENAS[x.device] = ar
    return ar


def _get_decode_arena(x: torch.Tensor) -> _DecodeArena:
    ar = _DECODE_ARENAS.get(x.device)
    if ar is None:
        ar = _DecodeArena(x)
        is_cap = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if not (callable(is_cap) and is_cap()):
            torch.npu.current_stream(x.device).synchronize()
        _DECODE_ARENAS[x.device] = ar
    return ar


def prewarm_hc_cv_arenas(ref_tensor: torch.Tensor) -> None:
    """Eagerly allocate and synchronize arenas at weight-loading time outside stream capture."""
    if ref_tensor.device.type != "npu":
        return
    if ref_tensor.device not in _DECODE_ARENAS:
        _DECODE_ARENAS[ref_tensor.device] = _DecodeArena(ref_tensor)
    if ref_tensor.device not in _PREFILL_ARENAS:
        _PREFILL_ARENAS[ref_tensor.device] = _make_prefill_arena(ref_tensor)
    torch.npu.current_stream(ref_tensor.device).synchronize()


def _prefill_window_run(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    scale: torch.Tensor,
    dt_nz: torch.Tensor,
    u_int128: torch.Tensor,
    ar: SimpleNamespace,
    write_inj: bool = True,
    out: torch.Tensor | None = None,
    inj_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n = x.shape[0]
    m_merge = b.shape[0] if b is not None else 0
    if out is None:
        out = x.new_empty((n, 2048))

    if n <= 2048:
        mp = ((n + 255) // 256) * 256
        y0, z0, a0 = ar.views0[mp // 256 - 1]
        inj = inj_out if (inj_out is not None and len(inj_out) >= mp) else (x.new_empty((mp, 4)) if write_inj else None)
        norm_cv(x, b, i, scale, y0, lo=0, n=n, n_pad=mp, m_merge=m_merge)
        torch.mm(y0, dt_nz, out=z0, out_dtype=torch.float32)
        act_fast48(z0, a0, inj, lo=0, write_inj=write_inj, n=n)
        up_gate_mix_stat128(a0[:n], u_int128, y0[:n], ar.w_ring128, ar.one, out, lo=0, m=n)
        if write_inj and inj_out is not None and inj is not inj_out:
            inj_out[:n].copy_(inj[:n])
            return x, out, inj_out[:n]
        return x, out, (inj[:n] if write_inj else None)

    main = torch.npu.current_stream(x.device)
    side = ar.side
    dt_nz.record_stream(side)

    if n <= 4096:
        c0 = 2048
        k1 = n - c0
        m1 = ((k1 + 255) // 256) * 256
        inj = (
            inj_out
            if (inj_out is not None and len(inj_out) >= c0 + m1)
            else (x.new_empty((c0 + m1, 4)) if write_inj else None)
        )
        norm_cv(x, b, i, scale, ar.y[:c0], lo=0, n=c0, n_pad=c0, m_merge=m_merge)
        try:
            ar.ev_n[0].record(main)
            side.wait_event(ar.ev_n[0])
            torch.npu.set_stream(side)
            torch.mm(ar.y[:c0], dt_nz, out=ar.z[:c0], out_dtype=torch.float32)
            ar.ev_d[0].record(side)
            torch.npu.set_stream(main)

            norm_cv(x, b, i, scale, ar.y[c0 : c0 + m1], lo=c0, n=k1, n_pad=m1, m_merge=m_merge)
            ar.ev_n[1].record(main)
            side.wait_event(ar.ev_n[1])
            torch.npu.set_stream(side)
            torch.mm(ar.y[c0 : c0 + m1], dt_nz, out=ar.z[c0 : c0 + m1], out_dtype=torch.float32)
            ar.ev_d[1].record(side)
            torch.npu.set_stream(main)

            main.wait_event(ar.ev_d[0])
            act_fast48(ar.z[:c0], ar.a[:c0], inj, lo=0, write_inj=write_inj, n=c0)
            up_gate_mix_stat128(ar.a[:c0], u_int128, ar.y[:c0], ar.w_ring128, ar.one, out, lo=0, m=c0)

            main.wait_event(ar.ev_d[1])
            act_fast48(ar.z[c0 : c0 + m1], ar.a[c0 : c0 + m1], inj, lo=c0, write_inj=write_inj, n=k1)
            up_gate_mix_stat128(
                ar.a[c0 : c0 + k1], u_int128, ar.y[c0 : c0 + k1], ar.w_ring128, ar.one, out, lo=c0, m=k1
            )
        except BaseException:
            torch.npu.set_stream(main)
            main.wait_stream(side)
            raise
        if write_inj and inj_out is not None and inj is not inj_out:
            inj_out[:n].copy_(inj[:n])
            return x, out, inj_out[:n]
        return x, out, (inj[:n] if write_inj else None)

    chunks = (2560, 2048, 2048) if n <= 6656 else (2304, 2304, 2048, 1536)
    slices: list[tuple[int, int]] = []
    lo = 0
    for c in chunks:
        if lo >= n:
            break
        k = min(c, n - lo)
        slices.append((lo, k))
        lo += k
    if lo < n:
        slices.append((lo, n - lo))

    last_lo, last_k = slices[-1]
    last_mp = ((last_k + 255) // 256) * 256
    n_pad_total = last_lo + last_mp
    inj = (
        inj_out
        if (inj_out is not None and len(inj_out) >= n_pad_total)
        else (x.new_empty((n_pad_total, 4)) if write_inj else None)
    )

    try:
        for idx, (s_lo, s_k) in enumerate(slices):
            s_mp = ((s_k + 255) // 256) * 256
            norm_cv(x, b, i, scale, ar.y[s_lo : s_lo + s_mp], lo=s_lo, n=s_k, n_pad=s_mp, m_merge=m_merge)
            ev_n = ar.ev_n[idx]
            ev_n.record(main)
            side.wait_event(ev_n)
            torch.npu.set_stream(side)
            torch.mm(ar.y[s_lo : s_lo + s_mp], dt_nz, out=ar.z[s_lo : s_lo + s_mp], out_dtype=torch.float32)
            if idx == len(slices) - 2:
                ar.ev_d[1].record(side)
            if idx == len(slices) - 1:
                ar.ev_d[0].record(side)
            torch.npu.set_stream(main)

        main.wait_event(ar.ev_d[1])
        act_fast48(ar.z[:last_lo], ar.a[:last_lo], inj, lo=0, write_inj=write_inj, n=last_lo)
        main.wait_event(ar.ev_d[0])
        act_fast48(ar.z[last_lo:n_pad_total], ar.a[last_lo:n_pad_total], inj, lo=last_lo, write_inj=write_inj, n=last_k)
        up_gate_mix_stat128(ar.a[:n], u_int128, ar.y[:n], ar.w_ring128, ar.one, out, lo=0, m=n)
    except BaseException:
        torch.npu.set_stream(main)
        main.wait_stream(side)
        raise
    if write_inj and inj_out is not None and inj is not inj_out:
        inj_out[:n].copy_(inj[:n])
        return x, out, inj_out[:n]
    return x, out, (inj[:n] if write_inj else None)


def prefill_cv_any_length(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    scale: torch.Tensor,
    dt_nz: torch.Tensor,
    u_int128: torch.Tensor,
    ar: SimpleNamespace,
    write_inj: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Zero-copy 8192-row macro-window execution for arbitrary token lengths (incl. 16K / 128K)."""
    n = x.shape[0]
    if n <= 8192:
        return _prefill_window_run(x, b, i, scale, dt_nz, u_int128, ar, write_inj=write_inj)
    out_all = x.new_empty((n, 2048))
    inj_all = x.new_empty((n, 4)) if write_inj else None
    m_live_total = b.shape[0] if b is not None else 0
    for off in range(0, n, 8192):
        end = min(n, off + 8192)
        b_w = b[off : min(end, m_live_total)] if (b is not None and off < m_live_total) else None
        i_w = i[off : min(end, m_live_total)] if b_w is not None else None
        _prefill_window_run(
            x[off:end],
            b_w,
            i_w,
            scale,
            dt_nz,
            u_int128,
            ar,
            write_inj=write_inj,
            out=out_all[off:end],
            inj_out=(inj_all[off:end] if write_inj else None),
        )
    return x, out_all, inj_all


def decode_cv_run(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    scale: torch.Tensor,
    down_nd: torch.Tensor,
    ut_nd: torch.Tensor,
    ut_nz: torch.Tensor | None,
    u_int32: torch.Tensor,
    ar: _DecodeArena,
    out: torch.Tensor,
    inj: torch.Tensor,
    write_inj: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m = x.shape[0]
    m_merge = b.shape[0] if b is not None else 0
    norm_cv(x, b, i, scale, ar.y[:m], m_merge=m_merge)
    down_splitk8_24core(ar.y, down_nd, ar.partial, m, write_inj=write_inj)
    reduce8_act_2d(ar.partial, ar.a[:m], inj, m, write_inj=write_inj)
    if m > 128:
        up_gate_mix_mb(ar.a[:m], u_int32, ar.y[:m], ar.w_ring, ar.one, out, lo=0, m=m, bm=128, bn_c=64)
    else:
        ut_use = ut_nz if (ut_nz is not None and m <= 96) else ut_nd
        torch.mm(ar.a[:m], ut_use, out=ar.w[:m])
        gate_vec(ar.y[:m], ar.w[:m], out, ar.one, lo=0, n=m)
    return x, out, (inj if write_inj else None)


def bind_up_derived_data_ptr_safe(module, refill_derived_fn, up_nd: torch.Tensor, ut_nz: torch.Tensor) -> None:
    """Preserve ``_hc_cv_ut_nd`` and ``_hc_cv_ut_nz`` ``data_ptr`` across weight reloads for ACLGraph."""
    refill_derived_fn(module, "_hc_cv_up_nd", up_nd)
    if (
        getattr(module, "_hc_cv_ut_nd", None) is None
        or module._hc_cv_ut_nd.data_ptr() != module._hc_cv_up_nd.data_ptr()
    ):
        module._hc_cv_ut_nd = module._hc_cv_up_nd.t()
    refill_derived_fn(module, "_hc_cv_ut_nz", ut_nz)


def _hc_cv_outputs(x: torch.Tensor, write_inj: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.shape[0], 2048)), x.new_empty((x.shape[0] if write_inj else 0, 4))


def _hc_cv_fallback(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    down_nd: torch.Tensor,
    ut_nd: torch.Tensor,
    write_inj: bool,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fallback supporting both CANN TextGatedResidual and pure PyTorch/Triton native BF16 execution."""
    if b is not None:
        m_live = b.shape[0]
        if x.device.type == "npu":
            r = combine_final(x[:m_live], b, i, 4)
            if r.data_ptr() != x[:m_live].data_ptr():
                x[:m_live].copy_(r)
        else:
            # Note: In GatedResidual, prev_injection is already scaled 2*sigmoid(logits/4),
            # matching combine_final's direct broadcast product residual + block * injection.
            grouped = x[:m_live].unflatten(-1, (4, 2048)).float()
            merged = (grouped + b.float().unsqueeze(-2) * i.float().unsqueeze(-1)).flatten(-2).to(x.dtype)
            x[:m_live].copy_(merged)

    text_gr_op = getattr(getattr(torch.ops, "cann_ops_transformer", None), "text_gated_residual", None)
    if x.device.type == "npu" and callable(text_gr_op):
        outputs = text_gr_op(
            x.unsqueeze(0),
            down_nd[:256],
            ut_nd.t(),
            w_gate=down_nd[256:260] if write_inj else None,
            channels=4,
            gamma=gamma,
            eps=1e-6,
            need_backward=False,
        )
        return outputs[0].squeeze(0), (outputs[1].squeeze(0) if write_inj else x.new_empty((0, 4)))

    normalized = _fallback_grouped_gemma_rmsnorm(x, gamma, 1e-6, 4)
    down_out = torch.nn.functional.linear(normalized, down_nd[:260] if write_inj else down_nd[:256])
    activated = torch.nn.functional.silu(down_out[:, :256].float() * 0.25).to(x.dtype)
    gate = torch.nn.functional.linear(activated, ut_nd.t())
    mixed = _fallback_hc_gate_mix(normalized, gate, 4)
    if write_inj:
        inj = (2.0 * torch.sigmoid(down_out[:, 256:260].float() * 0.25)).to(x.dtype)
    else:
        inj = x.new_empty((0, 4))
    return mixed, inj


def _hc_cv_impl(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    scale: torch.Tensor,
    down_nd: torch.Tensor,
    dt_nz: torch.Tensor,
    ut_nd: torch.Tensor,
    ut_nz: torch.Tensor,
    u_int32: torch.Tensor,
    u_int128: torch.Tensor,
    write_inj: bool,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    if n == 0:
        return _hc_cv_outputs(x, write_inj)
    valid_merge = b is None or (
        b.ndim == 2
        and b.shape[0] <= n
        and b.shape[1] == 2048
        and i is not None
        and i.shape == (b.shape[0], 4)
        and b.is_contiguous()
        and i.is_contiguous()
    )
    if x.device.type != "npu" or not CANN_EXT_AVAILABLE or not (x.is_contiguous() and valid_merge):
        return _hc_cv_fallback(x, b, i, down_nd, ut_nd, write_inj, gamma)

    if n <= 256:
        ar = _get_decode_arena(x)
        out, inj = _hc_cv_outputs(x, write_inj)
        decode_cv_run(x, b, i, scale, down_nd, ut_nd, ut_nz, u_int32, ar, out, inj, write_inj=write_inj)
        return out, inj

    is_cap = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if callable(is_cap) and is_cap():
        return _hc_cv_fallback(x, b, i, down_nd, ut_nd, write_inj, gamma)

    ar = _get_prefill_arena(x)
    _, out, inj = prefill_cv_any_length(x, b, i, scale, dt_nz, u_int128, ar, write_inj=write_inj)
    return out, (inj if write_inj else x.new_empty((0, 4)))


@torch.library.custom_op("vllm_ascend::hc_cv_combine_and_mix", mutates_args=("hidden_states",))
def _hc_cv_combine_op(
    hidden_states: torch.Tensor,
    block: torch.Tensor,
    prev_inj: torch.Tensor,
    scale: torch.Tensor,
    down_nd: torch.Tensor,
    dt_nz: torch.Tensor,
    ut_nd: torch.Tensor,
    ut_nz: torch.Tensor,
    u_int32: torch.Tensor,
    u_int128: torch.Tensor,
    write_inj: bool,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _hc_cv_impl(
        hidden_states,
        block,
        prev_inj,
        scale,
        down_nd,
        dt_nz,
        ut_nd,
        ut_nz,
        u_int32,
        u_int128,
        write_inj,
        gamma,
    )


@_hc_cv_combine_op.register_fake
def _fake_hc_cv_combine(
    hidden_states, block, prev_inj, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, write_inj, gamma
):
    del block, prev_inj, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, gamma
    return _hc_cv_outputs(hidden_states, write_inj)


@torch.library.custom_op("vllm_ascend::hc_cv_mix", mutates_args=())
def _hc_cv_mix_op(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    down_nd: torch.Tensor,
    dt_nz: torch.Tensor,
    ut_nd: torch.Tensor,
    ut_nz: torch.Tensor,
    u_int32: torch.Tensor,
    u_int128: torch.Tensor,
    write_inj: bool,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _hc_cv_impl(
        hidden_states,
        None,
        None,
        scale,
        down_nd,
        dt_nz,
        ut_nd,
        ut_nz,
        u_int32,
        u_int128,
        write_inj,
        gamma,
    )


@_hc_cv_mix_op.register_fake
def _fake_hc_cv_mix(hidden_states, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, write_inj, gamma):
    del scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, gamma
    return _hc_cv_outputs(hidden_states, write_inj)


def hc_cv_op(
    x: torch.Tensor,
    b: torch.Tensor | None,
    i: torch.Tensor | None,
    scale: torch.Tensor,
    down_nd: torch.Tensor,
    dt_nz: torch.Tensor,
    ut_nd: torch.Tensor,
    ut_nz: torch.Tensor,
    u_int32: torch.Tensor,
    u_int128: torch.Tensor,
    write_inj: bool,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Dynamo/ACLGraph-safe entrypoint for Qwen4Exp HyperConnection CV-fusion."""
    if b is None:
        out, inj = _hc_cv_mix_op(x, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, write_inj, gamma)
    else:
        out, inj = _hc_cv_combine_op(x, b, i, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, write_inj, gamma)
    return x, out, (inj if write_inj else None)


__all__ = [
    "CANN_EXT_AVAILABLE",
    "_fallback_hc_combine",
    "bind_up_derived_data_ptr_safe",
    "hc_cv_op",
    "interleave_up_weight",
    "prewarm_hc_cv_arenas",
]
