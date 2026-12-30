# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Merged 2049-4096-row HC Prefill window; Decode retains the stock path."""

from types import SimpleNamespace

import torch
from vllm.triton_utils import tl, triton

from .hc_prefill_window_vec import (
    CANN_EXT_AVAILABLE,
    _vec_stat21_2ch_stage,
    act_fast48,
    norm_cv,
)

if CANN_EXT_AVAILABLE:
    from triton.language.extra.cann.extension import PIPE, scope, sync_block_set, sync_block_wait
else:
    PIPE = scope = sync_block_set = sync_block_wait = None


def interleave_up_weight(w_up: torch.Tensor, bn_c: int) -> torch.Tensor:
    """Offline channel-interleave ``W_up [8192, 256]`` -> ``[2048 // bn_c, 4, bn_c, 256]`` -> ``[8192, 256]``."""
    if w_up.shape != (8192, 256) or 2048 % bn_c != 0:
        raise ValueError(f"Expected W_up shape (8192, 256) and 2048 % bn_c == 0, got {tuple(w_up.shape)}, bn_c={bn_c}")
    return w_up.view(4, 2048 // bn_c, bn_c, 256).permute(1, 0, 2, 3).contiguous().view(8192, 256)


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


def make_up_gate_ring_stat(x: torch.Tensor, bm: int = 64, bn_c: int = 128, slots: int = 2) -> torch.Tensor:
    return x.new_empty((24 * slots * bm, 4 * bn_c))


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


def pure_prefill_metadata(metadata):
    """Use scheduler truth; a small tensor or capture flag is not a phase."""
    todo = [metadata]
    seen = False
    while todo:
        item = todo.pop()
        if isinstance(item, dict):
            todo.extend(item.values())
        elif isinstance(item, (tuple, list)):
            todo.extend(item)
        elif item is not None:
            prefills = getattr(item, "num_prefills", None)
            decodes = getattr(item, "num_decode_tokens", None)
            if type(prefills) is not int or type(decodes) is not int or prefills <= 0 or decodes != 0:
                return False
            seen = True
    return seen


def eligible_prefill_window(shape, dtype, contiguous, metadata, capturing):
    return (
        len(shape) == 2
        and 2048 < shape[0] <= 4096
        and shape[1] == 8192
        and dtype == torch.bfloat16
        and contiguous
        and not capturing
        and pure_prefill_metadata(metadata)
    )


_ARENAS = {}


def get_prefill_arena(reference):
    # Same-stream calls are ordered. Different streams never share mutable scratch.
    stream = torch.npu.current_stream(reference.device)
    key = (reference.device, stream.npu_stream)
    if key not in _ARENAS:
        y = torch.zeros((4096, 8192), dtype=torch.bfloat16, device=reference.device)
        z = torch.empty((4096, 288), dtype=torch.float32, device=reference.device)
        a = torch.empty((4096, 256), dtype=torch.bfloat16, device=reference.device)
        _ARENAS[key] = SimpleNamespace(
            y=y,
            z=z,
            a=a,
            w_ring128=make_up_gate_ring_stat(y, bm=64, bn_c=128, slots=2),
            one=torch.ones((8,), dtype=torch.float32, device=reference.device),
        )
    return _ARENAS[key]


def run_prefill_window(x, block, previous, scale, down_transposed_nz, up_interleaved, write_injection):
    """Preserve original input ownership; historical CV norm combines in place."""
    if block is not None:
        x = x.clone()
    arena = get_prefill_arena(x)
    n = x.shape[0]
    padded = ((n + 255) // 256) * 256
    y, z, activation = arena.y[:padded], arena.z[:padded], arena.a[:padded]
    output = x.new_empty((n, 2048))
    injection = x.new_empty((padded, 4)) if write_injection else None
    merged = block.shape[0] if block is not None else 0
    norm_cv(x, block, previous, scale, y, lo=0, n=n, n_pad=padded, m_merge=merged)
    torch.mm(y, down_transposed_nz, out=z, out_dtype=torch.float32)
    act_fast48(z, activation, injection, lo=0, write_inj=write_injection, n=n)
    up_gate_mix_stat128(activation[:n], up_interleaved, y[:n], arena.w_ring128, arena.one, output, lo=0, m=n)
    return x, output, injection[:n] if write_injection else None
