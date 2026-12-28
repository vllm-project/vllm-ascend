# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend NPU kernels and CPU fallbacks for the Inkling2 DSpark draft."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_aicore_num,
    get_vectorcore_num,
    init_device_properties_triton,
)

_LOG2E = 1.4426950408889634
_MAX_TRITON_GRID_DIM = 65535


def _use_npu_triton(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


def _num_vector_cores() -> int:
    init_device_properties_triton()
    return max(1, min(int(get_vectorcore_num()), _MAX_TRITON_GRID_DIM))


def _num_ai_cores() -> int:
    init_device_properties_triton()
    return max(1, min(int(get_aicore_num()), _MAX_TRITON_GRID_DIM))


@triton.jit
def _tanh_exact(x):
    # Overflow-free algebraic tanh using standard Triton ops only.
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["rows", "row_stride", "tap_stride", "hidden_stride"])
def _mix_rmsnorm_kernel(
    X,
    ALPHA,
    WEIGHT,
    OUT,
    rows,
    row_stride,
    tap_stride,
    hidden_stride,
    TAPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT_HIDDEN_STRIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_rows = rows // num_progs
    extra = rows % num_progs
    row_start = pid * base_rows + tl.minimum(pid, extra)
    row_count = base_rows + tl.where(pid < extra, 1, 0)

    row_stride_64 = row_stride.to(tl.int64)
    tap_stride_64 = tap_stride.to(tl.int64)
    hidden_stride_64 = hidden_stride.to(tl.int64)
    offs = tl.arange(0, BLOCK)
    for idx in range(row_count):
        row = (row_start + idx).to(tl.int64)
        row_ptr = X + row * row_stride_64
        sq_sum = 0.0
        for c0 in range(0, HIDDEN, BLOCK):
            h = c0 + offs
            mask = h < HIDDEN
            col_off = h if UNIT_HIDDEN_STRIDE else h.to(tl.int64) * hidden_stride_64
            mixed = tl.zeros((BLOCK,), dtype=tl.float32)
            for tap in tl.static_range(TAPS):
                tap_ptr = row_ptr + tap * tap_stride_64
                x = tl.load(tap_ptr + col_off, mask=mask, other=0.0).to(tl.float32)
                alpha = tl.load(ALPHA + tap).to(tl.float32)
                mixed += x * alpha
            sq_sum += tl.sum(mixed * mixed, axis=0)
        inv_rms = tl.rsqrt(sq_sum / HIDDEN + EPS)
        out_row_ptr = OUT + row * HIDDEN
        for c0 in range(0, HIDDEN, BLOCK):
            h = c0 + offs
            mask = h < HIDDEN
            col_off = h if UNIT_HIDDEN_STRIDE else h.to(tl.int64) * hidden_stride_64
            mixed = tl.zeros((BLOCK,), dtype=tl.float32)
            for tap in tl.static_range(TAPS):
                tap_ptr = row_ptr + tap * tap_stride_64
                x = tl.load(tap_ptr + col_off, mask=mask, other=0.0).to(tl.float32)
                alpha = tl.load(ALPHA + tap).to(tl.float32)
                mixed += x * alpha
            weight = tl.load(WEIGHT + h, mask=mask, other=0.0).to(tl.float32)
            out = (mixed * inv_rms * weight).to(OUT.dtype.element_ty)
            tl.store(out_row_ptr + h, out, mask=mask)


def mix_rmsnorm(
    targets: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """RMSNorm of the `alpha`-weighted sum of `targets[:, i]` in FP32.

    `targets` has shape `(rows, taps, hidden)` and may be strided; the output
    has shape `(rows, hidden)` and dtype `targets.dtype`.
    """
    rows, taps, hidden = targets.shape
    if alpha.shape != (taps,) or not alpha.is_contiguous():
        raise ValueError(f"alpha must be contiguous with shape ({taps},), got {tuple(alpha.shape)}")
    if weight.shape != (hidden,) or not weight.is_contiguous():
        raise ValueError(f"weight must be contiguous with shape ({hidden},), got {tuple(weight.shape)}")
    out = targets.new_empty((rows, hidden))
    if rows == 0 or hidden == 0:
        return out
    if taps == 0:
        out.zero_()
        return out
    if _use_npu_triton(targets) and targets.dtype in (torch.bfloat16, torch.float16, torch.float32):
        grid = (min(rows, _num_vector_cores()),)
        _mix_rmsnorm_kernel[grid](
            targets,
            alpha,
            weight,
            out,
            rows,
            targets.stride(0),
            targets.stride(1),
            targets.stride(2),
            TAPS=taps,
            HIDDEN=hidden,
            EPS=eps,
            BLOCK=512,
            UNIT_HIDDEN_STRIDE=(targets.stride(2) == 1),
            multibuffer=False,
        )
        return out
    mixed = (targets.float() * alpha.float()[None, :, None]).sum(dim=1)
    inv_rms = torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + eps)
    return (mixed * inv_rms * weight.float()).to(targets.dtype)


@triton.jit(do_not_specialize=["num_tokens", "row_stride", "q_size"])
def _qk_norm_rope_kernel(
    X,
    Q_WEIGHT,
    K_WEIGHT,
    COS_SIN,
    POS,
    num_tokens,
    row_stride,
    q_size,
    NHQ: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = num_tokens * TOTAL_HEADS
    base = total_work // num_progs
    extra = total_work % num_progs
    start = pid * base + tl.minimum(pid, extra)
    count = base + tl.where(pid < extra, 1, 0)

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    row_stride_64 = row_stride.to(tl.int64)

    for idx in range(count):
        item = start + idx
        t = (item // TOTAL_HEADS).to(tl.int64)
        h = item % TOTAL_HEADS
        pos = tl.load(POS + t).to(tl.int64)
        cos_sin_base = COS_SIN + pos * D
        cos = tl.load(cos_sin_base + half_ar).to(tl.float32)
        sin = tl.load(cos_sin_base + HALF + half_ar).to(tl.float32)

        is_q = h < NHQ
        col0 = tl.where(is_q, h * D, q_size + (h - NHQ) * D).to(tl.int64)
        row = X + t * row_stride_64 + col0
        if NORM:
            x = tl.load(row + d_ar).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
            if is_q:
                w1 = tl.load(Q_WEIGHT + half_ar).to(tl.float32)
                w2 = tl.load(Q_WEIGHT + HALF + half_ar).to(tl.float32)
            else:
                w1 = tl.load(K_WEIGHT + half_ar).to(tl.float32)
                w2 = tl.load(K_WEIGHT + HALF + half_ar).to(tl.float32)
            x1 = _round_bf16(tl.load(row + half_ar).to(tl.float32) * inv * w1)
            x2 = _round_bf16(tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2)
        else:
            x1 = tl.load(row + half_ar).to(tl.float32)
            x2 = tl.load(row + HALF + half_ar).to(tl.float32)

        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        tl.store(row + half_ar, o1.to(X.dtype.element_ty))
        tl.store(row + HALF + half_ar, o2.to(X.dtype.element_ty))


def _apply_neox_rope_torch(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    half = x.shape[-1] // 2
    cs = cos_sin_cache[positions.long()].float()
    cos = cs[:, None, :half]
    sin = cs[:, None, half:]
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat((o1, o2), dim=-1).to(x.dtype)


def qk_norm_rope_(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    eps: float,
) -> None:
    """In-place per-head Q/K RMSNorm (rounded to BF16) + NeoX RoPE on fused `qkv`."""
    num_tokens = qkv.shape[0]
    total_heads = num_q_heads + num_k_heads
    if num_tokens == 0 or total_heads == 0:
        return
    head_dim = cos_sin_cache.shape[-1]
    q_size = num_q_heads * head_dim
    if (
        _use_npu_triton(qkv)
        and qkv.dtype == torch.bfloat16
        and qkv.stride(1) == 1
        and positions.is_contiguous()
        and cos_sin_cache.is_contiguous()
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
    ):
        grid = (min(num_tokens * total_heads, _num_vector_cores()),)
        _qk_norm_rope_kernel[grid](
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            num_tokens,
            qkv.stride(0),
            q_size,
            NHQ=num_q_heads,
            TOTAL_HEADS=total_heads,
            D=head_dim,
            EPS=eps,
            NORM=True,
            multibuffer=False,
        )
        return
    k_size = num_k_heads * head_dim
    q = qkv[:, :q_size].view(num_tokens, num_q_heads, head_dim)
    k = qkv[:, q_size : q_size + k_size].view(num_tokens, num_k_heads, head_dim)
    qf = q.float()
    qn = (qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps) * q_weight.float()).to(q.dtype)
    kf = k.float()
    kn = (kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + eps) * k_weight.float()).to(k.dtype)
    q.copy_(_apply_neox_rope_torch(qn, positions, cos_sin_cache))
    k.copy_(_apply_neox_rope_torch(kn, positions, cos_sin_cache))


def rope_(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> None:
    """In-place NeoX RoPE on `x` of shape `(T, H, D)` in FP32 math."""
    num_tokens, num_heads, head_dim = x.shape
    if x.stride(1) != head_dim or x.stride(2) != 1:
        raise ValueError(f"rope_ expects contiguous head layout, got strides {x.stride()}")
    if num_tokens == 0 or num_heads == 0:
        return
    if (
        _use_npu_triton(x)
        and positions.is_contiguous()
        and cos_sin_cache.is_contiguous()
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
    ):
        grid = (min(num_tokens * num_heads, _num_vector_cores()),)
        _qk_norm_rope_kernel[grid](
            x,
            x,
            x,
            cos_sin_cache,
            positions,
            num_tokens,
            x.stride(0),
            0,
            NHQ=0,
            TOTAL_HEADS=num_heads,
            D=head_dim,
            EPS=0.0,
            NORM=False,
            multibuffer=False,
        )
        return
    x.copy_(_apply_neox_rope_torch(x, positions, cos_sin_cache))


@triton.jit(do_not_specialize=["rows", "stride_x"])
def _silu_and_mul_kernel(X, Y, rows, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = rows // num_progs
    extra = rows % num_progs
    row_start = pid * base + tl.minimum(pid, extra)
    row_count = base + tl.where(pid < extra, 1, 0)
    offs = tl.arange(0, BLOCK)
    stride_x_64 = stride_x.to(tl.int64)
    for idx in range(row_count):
        row = (row_start + idx).to(tl.int64)
        x_base = X + row * stride_x_64
        y_base = Y + row * N
        for c0 in range(0, N, BLOCK):
            cols = c0 + offs
            mask = cols < N
            gate = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(x_base + N + cols, mask=mask, other=0.0).to(tl.float32)
            silu = gate / (1.0 + tl.exp(-gate))
            tl.store(y_base + cols, (silu * up).to(Y.dtype.element_ty), mask=mask)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """`silu(gate) * up` in FP32, rounded once to `x.dtype`."""
    num_tokens, width = x.shape
    if width % 2 != 0:
        raise ValueError(f"silu_and_mul expects even last dim, got {width}")
    n = width // 2
    out = x.new_empty((num_tokens, n))
    if num_tokens == 0 or n == 0:
        return out
    if _use_npu_triton(x) and x.stride(1) == 1:
        grid = (min(num_tokens, _num_vector_cores()),)
        _silu_and_mul_kernel[grid](x, out, num_tokens, x.stride(0), N=n, BLOCK=512, multibuffer=False)
        return out
    gate, up = x.float().chunk(2, dim=-1)
    return (F.silu(gate) * up).to(x.dtype)


@triton.jit(do_not_specialize=["rows", "n", "stride_a", "stride_b"])
def _add_softcap_kernel(A, B, OUT, rows, n, stride_a, stride_b, softcap, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles_per_row = tl.cdiv(n, BLOCK)
    total_tiles = rows * tiles_per_row
    base = total_tiles // num_progs
    extra = total_tiles % num_progs
    start = pid * base + tl.minimum(pid, extra)
    count = base + tl.where(pid < extra, 1, 0)
    offs = tl.arange(0, BLOCK)
    inv_softcap = 1.0 / softcap
    stride_a_64 = stride_a.to(tl.int64)
    stride_b_64 = stride_b.to(tl.int64)
    n_64 = n.to(tl.int64)
    for idx in range(count):
        tile = start + idx
        row = (tile // tiles_per_row).to(tl.int64)
        col0 = (tile % tiles_per_row) * BLOCK
        cols = col0 + offs
        mask = cols < n
        a = tl.load(A + row * stride_a_64 + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + row * stride_b_64 + cols, mask=mask, other=0.0).to(tl.float32)
        summed = _round_bf16(a + b)
        y = _tanh_exact(summed * inv_softcap) * softcap
        tl.store(OUT + row * n_64 + cols, y.to(OUT.dtype.element_ty), mask=mask)


def add_softcap(a: torch.Tensor, b: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """BF16 `softcap * tanh(bf16(a + b) / softcap)` (or plain `a + b` when `softcap` is None/0)."""
    if a.shape != b.shape:
        raise ValueError(f"add_softcap shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if softcap is None or softcap <= 0.0:
        return a + b
    rows, n = a.shape
    if a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError("add_softcap requires unit last-dim stride")
    out = a.new_empty((rows, n))
    if rows == 0 or n == 0:
        return out
    if _use_npu_triton(a) and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        tiles = rows * triton.cdiv(n, 512)
        grid = (min(tiles, _num_vector_cores()),)
        _add_softcap_kernel[grid](
            a, b, out, rows, n, a.stride(0), b.stride(0), float(softcap), BLOCK=512, multibuffer=False
        )
        return out
    summed = (a + b).to(a.dtype)
    return (torch.tanh(summed.float() / float(softcap)) * float(softcap)).to(a.dtype)


@triton.jit(do_not_specialize=["rows"])
def _markov_gate_kernel(RAW, STATE, OUT, LATENT, rows, RANK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = rows // num_progs
    extra = rows % num_progs
    row_start = pid * base + tl.minimum(pid, extra)
    row_count = base + tl.where(pid < extra, 1, 0)
    c = tl.arange(0, RANK)
    for idx in range(row_count):
        row = (row_start + idx).to(tl.int64)
        raw_ptr = RAW + row * (3 * RANK) + c
        gate_raw = _round_bf16(tl.load(raw_ptr).to(tl.float32))
        cand_raw = _round_bf16(tl.load(raw_ptr + RANK).to(tl.float32))
        out_raw = _round_bf16(tl.load(raw_ptr + 2 * RANK).to(tl.float32))
        state = tl.load(STATE + row * RANK + c).to(tl.float32)

        gate = _round_bf16(1.0 / (1.0 + tl.exp(-gate_raw)))
        cand = _round_bf16(_tanh_exact(cand_raw))
        keep = _round_bf16(gate * state)
        update = _round_bf16(_round_bf16(1.0 - gate) * cand)
        tl.store(OUT + row * RANK + c, (keep + update).to(OUT.dtype.element_ty))
        tl.store(LATENT + row * RANK + c, _tanh_exact(out_raw).to(LATENT.dtype.element_ty))


def markov_gate(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent Markov head gating matching BF16 torch ops.

    Returns `(gate * state + (1 - gate) * tanh(cand), tanh(out))`.
    """
    rows, rank = state.shape
    if raw.shape != (rows, 3 * rank) or not raw.is_contiguous():
        raise ValueError(f"raw must be contiguous with shape ({rows}, {3 * rank}), got {tuple(raw.shape)}")
    if not state.is_contiguous():
        raise ValueError("state must be contiguous")
    out = torch.empty_like(state)
    latent = torch.empty_like(state)
    if rows == 0 or rank == 0:
        return out, latent
    if _use_npu_triton(state) and state.dtype == torch.bfloat16 and rank > 0 and (rank & (rank - 1)) == 0:
        grid = (min(rows, _num_vector_cores()),)
        _markov_gate_kernel[grid](raw, state, out, latent, rows, RANK=rank, multibuffer=False)
        return out, latent
    gate_raw, cand_raw, out_raw = raw.to(state.dtype).chunk(3, dim=-1)
    gate = torch.sigmoid(gate_raw)
    new_state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
    return new_state, torch.tanh(out_raw)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "stride_qt",
        "stride_qh",
        "stride_kb",
        "stride_kp",
        "stride_kh",
        "stride_vb",
        "stride_vp",
        "stride_vh",
        "stride_ot",
        "stride_oh",
        "stride_table",
    ]
)
def _block_decode_attention_kernel(
    Q,
    K,
    V,
    Out,
    BlockTable,
    SeqLens,
    scale_log2,
    num_reqs,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_table,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = num_reqs * NUM_KV_HEADS
    base = total_work // num_progs
    extra = total_work % num_progs
    work_start = pid * base + tl.minimum(pid, extra)
    work_count = base + tl.where(pid < extra, 1, 0)

    total_m: tl.constexpr = BLOCK_Q * GROUP
    d = tl.arange(0, D)
    m_offs = tl.arange(0, BLOCK_M)
    off_n = tl.arange(0, BLOCK_N)
    stride_qt_64 = stride_qt.to(tl.int64)
    stride_qh_64 = stride_qh.to(tl.int64)
    stride_kb_64 = stride_kb.to(tl.int64)
    stride_kp_64 = stride_kp.to(tl.int64)
    stride_kh_64 = stride_kh.to(tl.int64)
    stride_vb_64 = stride_vb.to(tl.int64)
    stride_vp_64 = stride_vp.to(tl.int64)
    stride_vh_64 = stride_vh.to(tl.int64)
    stride_ot_64 = stride_ot.to(tl.int64)
    stride_oh_64 = stride_oh.to(tl.int64)
    stride_table_64 = stride_table.to(tl.int64)

    for work_idx in range(work_count):
        item = work_start + work_idx
        req = item // NUM_KV_HEADS
        kv_head = item % NUM_KV_HEADS

        seq_len = tl.load(SeqLens + req)
        table = BlockTable + req.to(tl.int64) * stride_table_64
        kv_h_k = kv_head.to(tl.int64) * stride_kh_64
        kv_h_v = kv_head.to(tl.int64) * stride_vh_64

        for m0 in range(0, total_m, BLOCK_M):
            rows = m0 + m_offs
            row_valid = rows < total_m
            q_idx = tl.minimum(rows // GROUP, BLOCK_Q - 1)
            g_idx = rows % GROUP
            head = (kv_head * GROUP + g_idx).to(tl.int64)
            token = (req * BLOCK_Q + q_idx).to(tl.int64)

            if seq_len <= 0:
                zeros = tl.zeros((BLOCK_M, D), dtype=Out.dtype.element_ty)
                tl.store(
                    Out + token[:, None] * stride_ot_64 + head[:, None] * stride_oh_64 + d[None, :],
                    zeros,
                    mask=row_valid[:, None],
                )
            else:
                q = tl.load(
                    Q + token[:, None] * stride_qt_64 + head[:, None] * stride_qh_64 + d[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                )
                lo = tl.maximum(seq_len - WINDOW, 0) if WINDOW > 0 else 0
                m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
                l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
                acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

                blk_first = lo // PAGE
                blk_end = tl.cdiv(seq_len, PAGE)
                for blk_idx in range(blk_first, blk_end):
                    page = tl.load(table + blk_idx).to(tl.int64)
                    k_page_base = K + page * stride_kb_64 + kv_h_k
                    v_page_base = V + page * stride_vb_64 + kv_h_v
                    page_pos0 = blk_idx * PAGE
                    for tile_start in range(0, PAGE, BLOCK_N):
                        keys = page_pos0 + tile_start + off_n
                        key_valid = (keys >= lo) & (keys < seq_len)
                        slot_n = (tile_start + off_n).to(tl.int64)
                        k_t = tl.load(
                            k_page_base + slot_n[None, :] * stride_kp_64 + d[:, None],
                            mask=key_valid[None, :],
                            other=0.0,
                        )
                        s = tl.dot(q, k_t) * scale_log2
                        valid = row_valid[:, None] & key_valid[None, :]
                        s = tl.where(valid, s, float("-inf"))

                        m_new = tl.maximum(m_i, tl.max(s, axis=1))
                        active = m_new > float("-inf")
                        m_ref = tl.where(active, m_new, 0.0)
                        alpha = tl.where(active, tl.exp2(m_i - m_ref), 0.0)
                        p = tl.where(valid & active[:, None], tl.exp2(s - m_ref[:, None]), 0.0)

                        v = tl.load(
                            v_page_base + slot_n[:, None] * stride_vp_64 + d[None, :],
                            mask=key_valid[:, None],
                            other=0.0,
                        )
                        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        m_i = m_new

                safe_l = tl.where(l_i > 0.0, l_i, 1.0)
                y = (acc / safe_l[:, None]).to(Out.dtype.element_ty)
                tl.store(
                    Out + token[:, None] * stride_ot_64 + head[:, None] * stride_oh_64 + d[None, :],
                    y,
                    mask=row_valid[:, None],
                )


def block_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    block: int,
    window: int,
) -> None:
    """Bidirectional anchored-window paged block attention for Inkling2 DSpark.

    Every query in a request's `block`-token span attends to the exact same key
    range `[max(0, seq_len - window), seq_len)` (or `[0, seq_len)` when
    `window == 0`). Requests with `seq_len <= 0` produce zeros.
    """
    num_tokens, num_heads, head_dim = q.shape
    if block <= 0:
        raise ValueError(f"block must be positive, got {block}")
    page_size = key_cache.shape[1]
    num_kv_heads = key_cache.shape[2]
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by positive num_kv_heads ({num_kv_heads})")
    group = num_heads // num_kv_heads
    num_reqs = min(num_tokens // block, cache_seqlens.shape[0], block_table.shape[0])
    if num_reqs == 0:
        return
    out_3d = out.view(num_tokens, num_heads, head_dim)
    scale = head_dim**-0.5

    if (
        _use_npu_triton(q)
        and q.stride(2) == 1
        and key_cache.stride(3) == 1
        and value_cache.stride(3) == 1
        and out_3d.stride(2) == 1
        and block_table.stride(1) == 1
        and cache_seqlens.is_contiguous()
        and head_dim >= 16
        and (head_dim & (head_dim - 1)) == 0
        and q.dtype == key_cache.dtype == value_cache.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and page_size >= 16
        and page_size % 16 == 0
    ):
        block_n = 32 if (page_size % 32 == 0) else 16
        grid = (min(num_reqs * num_kv_heads, _num_ai_cores()),)
        _block_decode_attention_kernel[grid](
            q,
            key_cache,
            value_cache,
            out_3d,
            block_table,
            cache_seqlens,
            scale * _LOG2E,
            num_reqs,
            q.stride(0),
            q.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            out_3d.stride(0),
            out_3d.stride(1),
            block_table.stride(0),
            NUM_KV_HEADS=num_kv_heads,
            BLOCK_Q=block,
            GROUP=group,
            D=head_dim,
            PAGE=page_size,
            WINDOW=window,
            BLOCK_M=16,
            BLOCK_N=block_n,
            multibuffer=False,
        )
        return

    # Exact PyTorch reference fallback (CPU tests / non-power-of-two head_dim / small page_size).
    seqlens = cache_seqlens[:num_reqs].tolist()
    for req, seq_len in enumerate(seqlens):
        rows = slice(req * block, (req + 1) * block)
        if seq_len <= 0:
            out_3d[rows].zero_()
            continue
        lo = max(0, seq_len - window) if window > 0 else 0
        pos = torch.arange(lo, seq_len, device=q.device, dtype=torch.long)
        pages = block_table[req, pos // page_size].long()
        slots = pos % page_size
        k_req = key_cache[pages, slots].float().repeat_interleave(group, dim=1)
        v_req = value_cache[pages, slots].float().repeat_interleave(group, dim=1)
        q_req = q[rows].float()
        scores = torch.einsum("qhd,khd->hqk", q_req, k_req) * scale
        probs = scores.softmax(dim=-1)
        out_3d[rows] = torch.einsum("hqk,khd->qhd", probs, v_req).to(out_3d.dtype)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_kt",
        "stride_kh",
        "stride_vt",
        "stride_vh",
        "stride_kcb",
        "stride_kcp",
        "stride_kch",
        "stride_vcb",
        "stride_vcp",
        "stride_vch",
        "block_size",
        "num_slots",
    ]
)
def _scatter_kv_cache_kernel(
    K,
    V,
    K_CACHE,
    V_CACHE,
    SLOT_MAPPING,
    num_tokens,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_kcb,
    stride_kcp,
    stride_kch,
    stride_vcb,
    stride_vcp,
    stride_vch,
    block_size,
    num_slots,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = num_tokens * NUM_KV_HEADS
    base = total_work // num_progs
    extra = total_work % num_progs
    start = pid * base + tl.minimum(pid, extra)
    count = base + tl.where(pid < extra, 1, 0)

    offs_d = tl.arange(0, BLOCK_D)
    stride_kt_64 = stride_kt.to(tl.int64)
    stride_kh_64 = stride_kh.to(tl.int64)
    stride_vt_64 = stride_vt.to(tl.int64)
    stride_vh_64 = stride_vh.to(tl.int64)
    stride_kcb_64 = stride_kcb.to(tl.int64)
    stride_kcp_64 = stride_kcp.to(tl.int64)
    stride_kch_64 = stride_kch.to(tl.int64)
    stride_vcb_64 = stride_vcb.to(tl.int64)
    stride_vcp_64 = stride_vcp.to(tl.int64)
    stride_vch_64 = stride_vch.to(tl.int64)
    block_size_64 = block_size.to(tl.int64)
    num_slots_64 = num_slots.to(tl.int64)

    for idx in range(count):
        item = start + idx
        tok = (item // NUM_KV_HEADS).to(tl.int64)
        head = (item % NUM_KV_HEADS).to(tl.int64)
        slot = tl.load(SLOT_MAPPING + tok).to(tl.int64)
        if (slot >= 0) & (slot < num_slots_64):
            blk = slot // block_size_64
            pos = slot % block_size_64
            k_src = K + tok * stride_kt_64 + head * stride_kh_64
            v_src = V + tok * stride_vt_64 + head * stride_vh_64
            k_dst = K_CACHE + blk * stride_kcb_64 + pos * stride_kcp_64 + head * stride_kch_64
            v_dst = V_CACHE + blk * stride_vcb_64 + pos * stride_vcp_64 + head * stride_vch_64
            for d0 in range(0, HEAD_DIM, BLOCK_D):
                cols = d0 + offs_d
                mask = cols < HEAD_DIM
                k_val = tl.load(k_src + cols, mask=mask, other=0.0)
                v_val = tl.load(v_src + cols, mask=mask, other=0.0)
                if K.dtype.element_ty != K_CACHE.dtype.element_ty:
                    k_val = k_val.to(tl.float32).to(K_CACHE.dtype.element_ty)
                if V.dtype.element_ty != V_CACHE.dtype.element_ty:
                    v_val = v_val.to(tl.float32).to(V_CACHE.dtype.element_ty)
                tl.store(k_dst + cols, k_val, mask=mask)
                tl.store(v_dst + cols, v_val, mask=mask)


@torch.no_grad()
def scatter_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Stride-aware K/V scatter into paged (possibly non-contiguous unified) caches.

    `key_cache` and `value_cache` use token-major logical shape
    `(num_blocks, block_size, num_kv_heads, head_dim)` and may have arbitrary
    non-contiguous outer strides (such as unified KV pool component views where
    `aclnnScatterPaKvCache` rejects non-contiguous `keyCacheRef`/`valueCacheRef`).
    Tokens with `slot_mapping[i] < 0` or `slot_mapping[i] >= num_blocks * block_size`
    are skipped.
    """
    if k.ndim != 3 or v.shape != k.shape:
        raise ValueError(f"k and v must be 3D tensors with matching shape, got {tuple(k.shape)} and {tuple(v.shape)}")
    if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        raise ValueError(
            "key_cache and value_cache must be 4D tensors with matching shape, "
            f"got {tuple(key_cache.shape)} and {tuple(value_cache.shape)}"
        )
    num_tokens, num_kv_heads, head_dim = k.shape
    num_blocks, block_size = key_cache.shape[0], key_cache.shape[1]
    if key_cache.shape[2] != num_kv_heads or key_cache.shape[3] != head_dim:
        raise ValueError(
            f"KV cache head shape {tuple(key_cache.shape[2:])} does not match k/v {(num_kv_heads, head_dim)}"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != num_tokens:
        raise ValueError(f"slot_mapping must have shape ({num_tokens},), got {tuple(slot_mapping.shape)}")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slot_mapping must be int32 or int64, got {slot_mapping.dtype}")
    if not (k.device == v.device == key_cache.device == value_cache.device == slot_mapping.device):
        raise ValueError(
            "scatter_kv_cache tensors must reside on the same device, got "
            f"k={k.device}, v={v.device}, key_cache={key_cache.device}, "
            f"value_cache={value_cache.device}, slot_mapping={slot_mapping.device}"
        )
    if num_tokens == 0 or num_blocks == 0 or num_kv_heads == 0 or head_dim == 0 or block_size == 0:
        return
    num_slots = num_blocks * block_size

    _triton_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        _use_npu_triton(k)
        and key_cache.stride(3) == 1
        and value_cache.stride(3) == 1
        and k.dtype in _triton_dtypes
        and v.dtype == k.dtype
        and key_cache.dtype in _triton_dtypes
        and value_cache.dtype == key_cache.dtype
    ):
        k_in = k if k.stride(2) == 1 else k.contiguous()
        v_in = v if v.stride(2) == 1 else v.contiguous()
        slots_in = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        block_d = max(16, min(triton.next_power_of_2(head_dim), 256))
        grid = (min(num_tokens * num_kv_heads, _num_vector_cores()),)
        _scatter_kv_cache_kernel[grid](
            k_in,
            v_in,
            key_cache,
            value_cache,
            slots_in,
            num_tokens,
            k_in.stride(0),
            k_in.stride(1),
            v_in.stride(0),
            v_in.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            block_size,
            num_slots,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            multibuffer=False,
        )
        return

    valid = (slot_mapping >= 0) & (slot_mapping < num_slots)
    slots = slot_mapping[valid].long()
    if slots.numel() == 0:
        return
    blocks = slots // block_size
    offsets = slots % block_size
    key_cache[blocks, offsets] = k[valid].to(key_cache.dtype)
    value_cache[blocks, offsets] = v[valid].to(value_cache.dtype)
