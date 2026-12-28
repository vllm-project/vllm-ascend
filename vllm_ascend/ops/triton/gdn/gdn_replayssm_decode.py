# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Periodic-checkpoint ReplaySSM Gated DeltaNet (GDN) standard decode operators on Ascend.

Represents each sequence's recurrent GDN state as a periodic checkpoint ``S_0``
plus a bounded input/correction buffer of length ``L`` (default ``L=16``):

  - Small batches (``B * HV <= 64``, ACLGraph / Pure-AIV mode) use a single-launch
    unified NF + FL kernel (``_gdn_replayssm_unified_small_kernel``) with adaptive
    ``BV=32/64`` row splitting and ``i_v == 0`` record-write ownership.
  - Medium batches (``B * HV <= 256``) use a single-launch fused Non-Flush kernel
    (``_gdn_replayssm_fused_nf_kernel``) with vectorized ``triu`` decay, eliminating
    the separate precompute launch and 8 intermediate HBM scratch buffers.
  - Large batches (``B * HV > 256``) keep ``S_0`` read-only on ``L - 1`` non-flush
    steps via 3D chunk-vectorized precompute (``_gdn_replayssm_precompute_vec_kernel``)
    + persistent Pure-AIV ``BV=128`` full-tile streaming (``_gdn_replayssm_nf_kernel``),
    halving steady-state checkpoint HBM traffic.
  - On every ``L``-th flush step, the rank-``L`` history update
    ``delta_S = D_scaled^T @ K_hist`` is offloaded to Ascend Cube ``torch.bmm``
    (prepared via 3D ``tl.permute`` contiguous MTE3 bursts in
    ``_gdn_fl_prep_dk_vec_kernel`` and merged by ``_gdn_fl_finish_aiv_kernel``),
    switching automatically to fixed-launch zero-sync Pure-AIV flush
    (``_gdn_replayssm_fl_aiv_gqa_kernel`` / ``_gdn_replayssm_fl_aiv_kernel`` with
    alpha-fused unroll-by-2 backward decay, compile-time BF16/FP16 ``h0`` preload,
    and vectorized ``any_flush == 0`` fast-skip) during ``FULL_DECODE_ONLY``
    ACLGraph capture.
  - Supports padded hybrid-KV-pool strides and compact active-slot buffer
    indirection (``buf_state_indices``) so ring memory scales as
    ``O(max_num_seqs)`` instead of ``O(num_kv_blocks)``.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

# Static per-(device, B, H, HV, K, L) NF scratch buffers (ACLGraph-safe).
_GDN_REPLAY_SCRATCH: dict[tuple, tuple[torch.Tensor, ...]] = {}
# Static per-(device, B, HV, V, K, L, dtype) FL Cube-BMM scratch buffers.
_GDN_REPLAY_FL_SCRATCH: dict[tuple, tuple[torch.Tensor, ...]] = {}

_NORM_EPS = tl.constexpr(1e-6)


def _is_npu_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    fn = getattr(npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _get_num_vectorcores() -> int:
    try:
        init_device_properties_triton()
        return int(get_vectorcore_num())
    except Exception:
        return 48


def _get_gdn_replay_scratch(
    device: torch.device,
    batch: int,
    hk: int,
    hv: int,
    dk: int,
    max_cache_len: int,
) -> tuple[torch.Tensor, ...]:
    key = (device, batch, hk, hv, dk, max_cache_len)
    bufs = _GDN_REPLAY_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((batch, hk, dk), device=device, dtype=torch.float32),  # q_norm
            torch.empty((batch, hk, dk), device=device, dtype=torch.float32),  # k_norm
            torch.empty((batch, hv, max_cache_len), device=device, dtype=torch.float32),  # w_q
            torch.empty((batch, hv, max_cache_len), device=device, dtype=torch.float32),  # w_k
            torch.empty((batch, hv), device=device, dtype=torch.float32),  # total_decay
            torch.empty((batch, hv), device=device, dtype=torch.float32),  # alpha
            torch.empty((batch, hv), device=device, dtype=torch.float32),  # beta
            torch.empty((batch, hk), device=device, dtype=torch.float32),  # cur_kq
        )
        _GDN_REPLAY_SCRATCH[key] = bufs
    return bufs


def _get_gdn_replay_fl_scratch(
    device: torch.device,
    batch: int,
    hk: int,
    hv: int,
    dv: int,
    dk: int,
    bc: int,
    bmm_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, batch, hk, hv, dv, dk, bc, bmm_dtype)
    bufs = _GDN_REPLAY_FL_SCRATCH.get(key)
    if bufs is None:
        ratio = hv // hk
        d_scaled = torch.empty((batch * hk, bc, ratio * dv), device=device, dtype=bmm_dtype)
        k_hist = torch.empty((batch * hk, bc, dk), device=device, dtype=bmm_dtype)
        delta_s = torch.empty((batch * hv, dv, dk), device=device, dtype=bmm_dtype)
        # Pre-cache transposed/grouped views to avoid per-step host dispatch overhead.
        d_scaled_t = d_scaled.transpose(1, 2)
        delta_s_grp = delta_s.view(batch * hk, ratio * dv, dk)
        bufs = (d_scaled, d_scaled_t, k_hist, delta_s, delta_s_grp)
        _GDN_REPLAY_FL_SCRATCH[key] = bufs
    return bufs


@triton.jit
def _gdn_replayssm_precompute_vec_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    k_cache,
    g_cache,
    q_norm_out,
    k_norm_out,
    wq_out,
    wk_out,
    td_out,
    alpha_out,
    beta_out,
    cur_kq_out,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    H_STEP: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Chunk-vectorized [H_STEP, BC, BK] precompute with triu decay, unmasked k_cache burst, and all-flush skip."""
    all_fl = 1
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        fl_v = tl.load(is_flush + o_b, mask=o_b < B_batch, other=1)
        all_fl = tl.minimum(all_fl, tl.min(fl_v, axis=0))
    if all_fl != 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    NUM_CHUNKS: tl.constexpr = H // H_STEP
    HV_STEP: tl.constexpr = H_STEP * RATIO
    total_tasks = B_batch * NUM_CHUNKS

    o_hs = tl.arange(0, H_STEP)
    o_hvs = tl.arange(0, HV_STEP)
    o_k = tl.arange(0, BK)
    o_c = tl.arange(0, BC)
    USE_TRIU: tl.constexpr = BC <= 16
    if USE_TRIU:
        triu_mask = o_c[None, None, :] > o_c[None, :, None]
    if K == BK:
        mask_k = None
        qk_other = None
    else:
        mask_k = o_k < K
        qk_other = 0.0

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // NUM_CHUNKS
        if tl.load(is_flush + i_n) == 0:
            buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
            if buf_idx > NULL_BLOCK_ID:
                i_ch = task_id % NUM_CHUNKS
                h_base = i_ch * H_STEP
                hv_base = i_ch * HV_STEP
                b_wp = tl.load(write_pos + i_n).to(tl.int64)

                o_h = h_base + o_hs
                o_hv = hv_base + o_hvs

                # 1. Vectorized [HV_STEP] gating.
                A_log_v = tl.load(A_log + o_hv).to(tl.float32)
                dt_bias_v = tl.load(dt_bias + o_hv).to(tl.float32)
                a_v = tl.load(a + i_n * stride_a_tok + o_hv).to(tl.float32)
                b_v = tl.load(b + i_n * stride_b_tok + o_hv).to(tl.float32)
                x = a_v + dt_bias_v
                scaled_x = SOFTPLUS_BETA * x
                softplus_x = tl.where(
                    scaled_x <= SOFTPLUS_THRESHOLD,
                    tl.log(1.0 + tl.exp(scaled_x)) / SOFTPLUS_BETA,
                    x,
                )
                g_v = -tl.exp(A_log_v) * softplus_x
                tl.store(alpha_out + i_n * HV + o_hv, tl.exp(g_v))
                tl.store(beta_out + i_n * HV + o_hv, tl.sigmoid(b_v))

                # 2. Vectorized [H_STEP, BK] Q/K load + L2-norm + outputs.
                p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
                mask_hk = None if mask_k is None else mask_k[None, :]
                q_c = tl.load(p_mix + o_h[:, None] * K + o_k[None, :], mask=mask_hk, other=qk_other).to(tl.float32)
                k_c = tl.load(
                    p_mix + H * K + o_h[:, None] * K + o_k[None, :], mask=mask_hk, other=qk_other
                ).to(tl.float32)
                if USE_QK_L2NORM_IN_KERNEL:
                    q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c, axis=1, keep_dims=True) + _NORM_EPS)
                    k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c, axis=1, keep_dims=True) + _NORM_EPS)
                q_c = q_c * scale

                hk_off = (i_n * H + o_h[:, None]) * K + o_k[None, :]
                tl.store(q_norm_out + hk_off, q_c, mask=mask_hk)
                tl.store(k_norm_out + hk_off, k_c, mask=mask_hk)
                tl.store(cur_kq_out + i_n * H + o_h, tl.sum(k_c * q_c, axis=1))

                # 3. History decay & [H_STEP, BC, BK] k_cache dot products (skip when b_wp == 0).
                if b_wp > 0:
                    cache_valid = o_c < b_wp
                    p_g = g_cache + buf_idx * stride_g_slot + o_hv[:, None] * MAX_CACHE_LEN + o_c[None, :]
                    b_g_all = tl.load(p_g, mask=cache_valid[None, :], other=0.0).to(tl.float32)
                    b_g_tot = tl.sum(b_g_all, axis=1)
                    if USE_TRIU:
                        b_g_rem = tl.sum(tl.where(triu_mask, b_g_all[:, None, :], 0.0), axis=2)
                        b_rep_dec = tl.where(cache_valid[None, :], tl.exp(b_g_rem), 0.0)
                    else:
                        b_g_pref = tl.cumsum(b_g_all, axis=1)
                        b_rep_dec = tl.where(cache_valid[None, :], tl.exp(b_g_tot[:, None] - b_g_pref), 0.0)
                    tl.store(td_out + i_n * HV + o_hv, tl.exp(b_g_tot))

                    # Load [H_STEP, BC, BK] k_cache in one unmasked contiguous 3D burst when aligned.
                    k_3d_ptr = (
                        k_cache
                        + buf_idx * stride_k_slot
                        + (o_h[:, None, None] * MAX_CACHE_LEN + o_c[None, :, None]) * K
                        + o_k[None, None, :]
                    )
                    if (MAX_CACHE_LEN == BC) and (mask_k is None):
                        b_k_hist = tl.load(k_3d_ptr).to(tl.float32)
                        kq_c = tl.where(cache_valid[None, :], tl.sum(b_k_hist * q_c[:, None, :], axis=2), 0.0)
                        kk_c = tl.where(cache_valid[None, :], tl.sum(b_k_hist * k_c[:, None, :], axis=2), 0.0)
                    else:
                        mask_3d = (
                            cache_valid[None, :, None]
                            if mask_k is None
                            else (cache_valid[None, :, None] & mask_k[None, None, :])
                        )
                        b_k_hist = tl.load(k_3d_ptr, mask=mask_3d, other=0.0).to(tl.float32)
                        kq_c = tl.sum(b_k_hist * q_c[:, None, :], axis=2)  # [H_STEP, BC]
                        kk_c = tl.sum(b_k_hist * k_c[:, None, :], axis=2)  # [H_STEP, BC]

                    # Broadcast [H_STEP, 1, BC] * [H_STEP, RATIO, BC] -> [HV_STEP, BC] in 1 burst store!
                    dec_3d = tl.reshape(b_rep_dec, (H_STEP, RATIO, BC))
                    wq_2d = tl.reshape(dec_3d * kq_c[:, None, :], (HV_STEP, BC))
                    wk_2d = tl.reshape(dec_3d * kk_c[:, None, :], (HV_STEP, BC))

                    mask_out = None if MAX_CACHE_LEN == BC else (o_c[None, :] < MAX_CACHE_LEN)
                    out_ptr = (i_n * HV + o_hv[:, None]) * MAX_CACHE_LEN + o_c[None, :]
                    tl.store(wq_out + out_ptr, wq_2d, mask=mask_out)
                    tl.store(wk_out + out_ptr, wk_2d, mask=mask_out)
                else:
                    tl.store(td_out + i_n * HV + o_hv, tl.full([HV_STEP], 1.0, dtype=tl.float32))

                # 4. Append current k_c and g_v to ring buffers.
                if b_wp < MAX_CACHE_LEN:
                    p_cur_k = (
                        k_cache
                        + buf_idx * stride_k_slot
                        + (o_h[:, None] * MAX_CACHE_LEN + b_wp) * K
                        + o_k[None, :]
                    )
                    tl.store(p_cur_k, k_c.to(p_cur_k.dtype.element_ty), mask=mask_hk)
                    tl.store(g_cache + buf_idx * stride_g_slot + o_hv * MAX_CACHE_LEN + b_wp, g_v)


@triton.jit
def _gdn_replayssm_precompute_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    k_cache,
    g_cache,
    q_norm_out,
    k_norm_out,
    wq_out,
    wk_out,
    td_out,
    alpha_out,
    beta_out,
    cur_kq_out,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BH: tl.constexpr,
    BHV: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Row-vectorized per-batch precompute fallback for general/non-pow2 head ratios."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    RATIO: tl.constexpr = HV // H

    o_hv = tl.arange(0, BHV)
    mask_hv = o_hv < HV
    o_h = tl.arange(0, BH)
    mask_h = o_h < H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_c = tl.arange(0, BC)

    A_log_v = tl.load(A_log + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
    neg_exp_A = -tl.exp(A_log_v)
    dt_bias_v = tl.load(dt_bias + o_hv, mask=mask_hv, other=0.0).to(tl.float32)

    for i_n in range(pid, B_batch, num_progs):
        if tl.load(is_flush + i_n) == 0:
            buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
            if buf_idx > NULL_BLOCK_ID:
                b_wp = tl.load(write_pos + i_n).to(tl.int64)
                cache_valid = o_c < b_wp

                a_v = tl.load(a + i_n * stride_a_tok + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
                b_v = tl.load(b + i_n * stride_b_tok + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
                x = a_v + dt_bias_v
                scaled_x = SOFTPLUS_BETA * x
                softplus_x = tl.where(
                    scaled_x <= SOFTPLUS_THRESHOLD,
                    tl.log(1.0 + tl.exp(scaled_x)) / SOFTPLUS_BETA,
                    x,
                )
                g_v = neg_exp_A * softplus_x
                alpha_v = tl.exp(g_v)
                beta_v = tl.sigmoid(b_v)

                tl.store(alpha_out + i_n * HV + o_hv, alpha_v, mask=mask_hv)
                tl.store(beta_out + i_n * HV + o_hv, beta_v, mask=mask_hv)

                p_g = g_cache + buf_idx * stride_g_slot + o_hv[:, None] * MAX_CACHE_LEN + o_c[None, :]
                b_g_all = tl.load(p_g, mask=mask_hv[:, None] & cache_valid[None, :], other=0.0).to(tl.float32)
                b_g_pref = tl.cumsum(b_g_all, axis=1)
                b_g_tot = tl.sum(b_g_all, axis=1)
                b_rep_dec = tl.where(
                    mask_hv[:, None] & cache_valid[None, :],
                    tl.exp(b_g_tot[:, None] - b_g_pref),
                    0.0,
                )
                tl.store(td_out + i_n * HV + o_hv, tl.exp(b_g_tot), mask=mask_hv)
                tl.store(
                    g_cache + buf_idx * stride_g_slot + o_hv * MAX_CACHE_LEN + b_wp,
                    g_v,
                    mask=mask_hv & (b_wp < MAX_CACHE_LEN),
                )

                p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
                q_all = tl.load(
                    p_mix + o_h[:, None] * K + o_k[None, :],
                    mask=mask_h[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                k_all = tl.load(
                    p_mix + H * K + o_h[:, None] * K + o_k[None, :],
                    mask=mask_h[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                if USE_QK_L2NORM_IN_KERNEL:
                    q_all = q_all * tl.rsqrt(tl.sum(q_all * q_all, axis=1, keep_dims=True) + _NORM_EPS)
                    k_all = k_all * tl.rsqrt(tl.sum(k_all * k_all, axis=1, keep_dims=True) + _NORM_EPS)
                q_all = q_all * scale

                tl.store(
                    q_norm_out + i_n * H * K + o_h[:, None] * K + o_k[None, :],
                    q_all,
                    mask=mask_h[:, None] & mask_k[None, :],
                )
                tl.store(
                    k_norm_out + i_n * H * K + o_h[:, None] * K + o_k[None, :],
                    k_all,
                    mask=mask_h[:, None] & mask_k[None, :],
                )
                tl.store(cur_kq_out + i_n * H + o_h, tl.sum(k_all * q_all, axis=1), mask=mask_h)

                p_cur_k = (
                    k_cache
                    + buf_idx * stride_k_slot
                    + (o_h[:, None] * MAX_CACHE_LEN + b_wp) * K
                    + o_k[None, :]
                )
                tl.store(
                    p_cur_k,
                    k_all.to(p_cur_k.dtype.element_ty),
                    mask=mask_h[:, None] & mask_k[None, :] & (b_wp < MAX_CACHE_LEN),
                )

                k_slot_base = k_cache + buf_idx * stride_k_slot
                for i_h in range(H):
                    q_h = tl.load(q_norm_out + (i_n * H + i_h) * K + o_k, mask=mask_k, other=0.0)
                    k_h = tl.load(k_norm_out + (i_n * H + i_h) * K + o_k, mask=mask_k, other=0.0)
                    b_k_hist = tl.load(
                        k_slot_base + (i_h * MAX_CACHE_LEN + o_c[:, None]) * K + o_k[None, :],
                        mask=cache_valid[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    kq_h = tl.sum(b_k_hist * q_h[None, :], axis=1)
                    kk_h = tl.sum(b_k_hist * k_h[None, :], axis=1)
                    for r in tl.static_range(RATIO):
                        i_hv = i_h * RATIO + r
                        dec_hv = tl.sum(tl.where(o_hv[:, None] == i_hv, b_rep_dec, 0.0), axis=0)
                        hv_base = (i_n * HV + i_hv) * MAX_CACHE_LEN + o_c
                        tl.store(wq_out + hv_base, dec_hv * kq_h, mask=o_c < MAX_CACHE_LEN)
                        tl.store(wk_out + hv_base, dec_hv * kk_h, mask=o_c < MAX_CACHE_LEN)


@triton.jit
def _gdn_replayssm_nf_kernel(
    mixed_qkv,
    o,
    h0,
    d_cache,
    q_norm,
    k_norm,
    wq_in,
    wk_in,
    td_in,
    alpha_in,
    beta_in,
    cur_kq_in,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    is_flush,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Persistent Pure-AIV BV=128 read-only checkpoint non-flush with unmasked d_cache burst and all-flush skip."""
    all_fl = 1
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        fl_v = tl.load(is_flush + o_b, mask=o_b < B_batch, other=1)
        all_fl = tl.minimum(all_fl, tl.min(fl_v, axis=0))
    if all_fl != 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    RATIO: tl.constexpr = HV // H
    o_c = tl.arange(0, BC)
    o_v0 = tl.arange(0, BV)
    o_k0 = tl.arange(0, BKT)
    FULL_V: tl.constexpr = (V % BV) == 0
    FULL_K: tl.constexpr = (K % BKT) == 0

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        i_h = i_hv // RATIO

        o_v = o_v0 if (V == BV) else (i_v * BV + o_v0)
        mask_v = None if FULL_V else (o_v < V)
        v_other = None if FULL_V else 0.0
        p_o = o + (i_n * HV + i_hv) * V + o_v

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if state_idx <= NULL_BLOCK_ID:
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush + i_n) == 0:
            b_write_pos = tl.load(write_pos + i_n).to(tl.int64)
            hk_base = (i_n * H + i_h) * K
            h0_base = h0 + state_idx * stride_state_slot + i_hv * stride_state_head

            if NK == 1:
                mask_k = None if FULL_K else (o_k0 < K)
                k_other = None if FULL_K else 0.0
                q_cs = tl.load(q_norm + hk_base + o_k0, mask=mask_k, other=k_other)
                k_c = tl.load(k_norm + hk_base + o_k0, mask=mask_k, other=k_other)
                if FULL_V and FULL_K:
                    mask_st = None
                    st_other = None
                elif FULL_V:
                    mask_st = tl.broadcast_to((o_k0 < K)[None, :], (BV, BKT))
                    st_other = 0.0
                elif FULL_K:
                    mask_st = tl.broadcast_to((o_v < V)[:, None], (BV, BKT))
                    st_other = 0.0
                else:
                    mask_st = (o_v < V)[:, None] & (o_k0 < K)[None, :]
                    st_other = 0.0
                b_h0_c = tl.load(
                    h0_base + o_v[:, None] * stride_state_v + o_k0[None, :] * stride_state_k,
                    mask=mask_st,
                    other=st_other,
                ).to(tl.float32)
                c_q = tl.sum(b_h0_c * q_cs[None, :], axis=1)
                c_k = tl.sum(b_h0_c * k_c[None, :], axis=1)
            else:
                c_q = tl.zeros([BV], dtype=tl.float32)
                c_k = tl.zeros([BV], dtype=tl.float32)
                for kk in tl.static_range(NK):
                    o_kt = kk * BKT + o_k0
                    mask_kt = None if FULL_K else (o_kt < K)
                    k_other = None if FULL_K else 0.0
                    q_cs = tl.load(q_norm + hk_base + o_kt, mask=mask_kt, other=k_other)
                    k_c = tl.load(k_norm + hk_base + o_kt, mask=mask_kt, other=k_other)
                    mask_st = None if (FULL_V and FULL_K) else ((o_v < V)[:, None] & (o_kt < K)[None, :])
                    st_other = None if (FULL_V and FULL_K) else 0.0
                    b_h0_c = tl.load(
                        h0_base + o_v[:, None] * stride_state_v + o_kt[None, :] * stride_state_k,
                        mask=mask_st,
                        other=st_other,
                    ).to(tl.float32)
                    c_q += tl.sum(b_h0_c * q_cs[None, :], axis=1)
                    c_k += tl.sum(b_h0_c * k_c[None, :], axis=1)

            alpha_val = tl.load(alpha_in + i_n * HV + i_hv)
            beta_val = tl.load(beta_in + i_n * HV + i_hv)
            cur_kq = tl.load(cur_kq_in + i_n * H + i_h)
            b_v = tl.load(
                mixed_qkv + i_n * stride_mixed_qkv_tok + (2 * H * K) + i_hv * V + o_v,
                mask=mask_v,
                other=v_other,
            ).to(tl.float32)

            if b_write_pos > 0:
                b_total_decay = tl.load(td_in + i_n * HV + i_hv)
                cache_valid = o_c < b_write_pos
                p_d_main = (
                    d_cache + buf_idx * stride_d_slot + ((i_hv * MAX_CACHE_LEN + o_c[:, None]) * V + o_v[None, :])
                )
                hv_c_base = (i_n * HV + i_hv) * MAX_CACHE_LEN + o_c
                if (MAX_CACHE_LEN == BC) and FULL_V:
                    b_d_all = tl.where(cache_valid[:, None], tl.load(p_d_main).to(tl.float32), 0.0)
                    wq = tl.load(wq_in + hv_c_base)
                    wk = tl.load(wk_in + hv_c_base)
                else:
                    mask_dv = cache_valid[:, None] if FULL_V else (cache_valid[:, None] & (o_v < V)[None, :])
                    b_d_all = tl.load(p_d_main, mask=mask_dv, other=0.0).to(tl.float32)
                    wq = tl.load(wq_in + hv_c_base, mask=cache_valid, other=0.0)
                    wk = tl.load(wk_in + hv_c_base, mask=cache_valid, other=0.0)
                b_state_q = (b_total_decay * c_q + tl.sum(b_d_all * wq[:, None], axis=0)) * alpha_val
                b_state_k = (b_total_decay * c_k + tl.sum(b_d_all * wk[:, None], axis=0)) * alpha_val
            else:
                b_state_q = c_q * alpha_val
                b_state_k = c_k * alpha_val

            b_d_cur = beta_val * (b_v - b_state_k)
            b_o = b_state_q + b_d_cur * cur_kq
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

            if b_write_pos < MAX_CACHE_LEN:
                p_cur_d = d_cache + buf_idx * stride_d_slot + ((i_hv * MAX_CACHE_LEN + b_write_pos) * V + o_v)
                tl.store(p_cur_d, b_d_cur.to(p_cur_d.dtype.element_ty), mask=mask_v)


@triton.jit
def _gdn_fl_prep_dk_vec_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    d_cache,
    k_cache,
    g_cache,
    d_scaled_out,
    k_hist_out,
    td_out,
    alpha_out,
    beta_out,
    q_norm_out,
    k_norm_out,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    H_STEP: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Chunk-vectorized prep_dk writing 100%-contiguous [H_STEP*BC, RATIO*V] MTE3 bursts."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    NUM_CHUNKS: tl.constexpr = H // H_STEP
    HV_STEP: tl.constexpr = H_STEP * RATIO
    total_tasks = B_batch * NUM_CHUNKS

    o_hs = tl.arange(0, H_STEP)
    o_hvs = tl.arange(0, HV_STEP)
    o_c = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    o_hbc = tl.arange(0, H_STEP * BC)
    o_rv = tl.arange(0, RATIO * BV)
    USE_TRIU: tl.constexpr = BC <= 16
    if USE_TRIU:
        triu_mask = o_c[None, None, :] > o_c[None, :, None]

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // NUM_CHUNKS
        if tl.load(is_flush + i_n) != 0:
            buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
            if buf_idx > NULL_BLOCK_ID:
                i_ch = task_id % NUM_CHUNKS
                h_base = i_ch * H_STEP
                hv_base = i_ch * HV_STEP
                b_wp = tl.load(write_pos + i_n).to(tl.int64)
                cache_valid = o_c < b_wp

                o_h = h_base + o_hs
                o_hv = hv_base + o_hvs

                # 1. Vectorized [HV_STEP] gating.
                a_v = tl.load(a + i_n * stride_a_tok + o_hv).to(tl.float32)
                b_v = tl.load(b + i_n * stride_b_tok + o_hv).to(tl.float32)
                A_log_v = tl.load(A_log + o_hv).to(tl.float32)
                dt_bias_v = tl.load(dt_bias + o_hv).to(tl.float32)
                x = a_v + dt_bias_v
                scaled_x = SOFTPLUS_BETA * x
                softplus_x = tl.where(
                    scaled_x <= SOFTPLUS_THRESHOLD,
                    tl.log(1.0 + tl.exp(scaled_x)) / SOFTPLUS_BETA,
                    x,
                )
                g_v = -tl.exp(A_log_v) * softplus_x
                tl.store(alpha_out + i_n * HV + o_hv, tl.exp(g_v))
                tl.store(beta_out + i_n * HV + o_hv, tl.sigmoid(b_v))

                # 2. Vectorized [H_STEP, BK] Q/K L2-norm.
                p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
                q_c = tl.load(p_mix + o_h[:, None] * K + o_k[None, :]).to(tl.float32)
                k_c = tl.load(p_mix + H * K + o_h[:, None] * K + o_k[None, :]).to(tl.float32)
                if USE_QK_L2NORM_IN_KERNEL:
                    q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c, axis=1, keep_dims=True) + _NORM_EPS)
                    k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c, axis=1, keep_dims=True) + _NORM_EPS)
                hk_off = (i_n * H + o_h[:, None]) * K + o_k[None, :]
                tl.store(q_norm_out + hk_off, q_c * scale)
                tl.store(k_norm_out + hk_off, k_c)

                # 3. Vectorized [HV_STEP, BC] g_cache decay weights (triu sum eliminates cumsum scalar loop).
                p_g = g_cache + buf_idx * stride_g_slot + o_hv[:, None] * MAX_CACHE_LEN + o_c[None, :]
                b_g_all = tl.load(p_g, mask=cache_valid[None, :], other=0.0).to(tl.float32)
                b_g_tot = tl.sum(b_g_all, axis=1)
                if USE_TRIU:
                    b_g_rem = tl.sum(tl.where(triu_mask, b_g_all[:, None, :], 0.0), axis=2)
                    b_rep_dec = tl.where(cache_valid[None, :], tl.exp(b_g_rem), 0.0)
                else:
                    b_g_pref = tl.cumsum(b_g_all, axis=1)
                    b_rep_dec = tl.where(cache_valid[None, :], tl.exp(b_g_tot[:, None] - b_g_pref), 0.0)
                tl.store(td_out + i_n * HV + o_hv, tl.exp(b_g_tot))

                # 4. Contiguous GQA-grouped [H_STEP, BC, K] k_hist copy.
                p_k = (
                    k_cache
                    + buf_idx * stride_k_slot
                    + (o_h[:, None, None] * MAX_CACHE_LEN + o_c[None, :, None]) * K
                    + o_k[None, None, :]
                )
                b_k = tl.load(p_k, mask=cache_valid[None, :, None], other=0.0)
                p_ko = (
                    k_hist_out
                    + ((i_n * H + o_h[:, None, None]) * BC + o_c[None, :, None]) * K
                    + o_k[None, None, :]
                )
                tl.store(p_ko, b_k.to(p_ko.dtype.element_ty))

                # 5. Scale d_cache and permute [H_STEP, RATIO, BC, V] -> [H_STEP*BC, RATIO*V] contiguous burst!
                p_d = (
                    d_cache
                    + buf_idx * stride_d_slot
                    + (o_hv[:, None, None] * MAX_CACHE_LEN + o_c[None, :, None]) * V
                    + o_v[None, None, :]
                )
                b_d = tl.load(p_d, mask=cache_valid[None, :, None], other=0.0).to(tl.float32)
                b_ds = (b_d * b_rep_dec[:, :, None]).to(d_scaled_out.dtype.element_ty)
                b_ds_4d = tl.reshape(b_ds, (H_STEP, RATIO, BC, BV))
                b_ds_out = tl.reshape(tl.permute(b_ds_4d, (0, 2, 1, 3)), (H_STEP * BC, RATIO * BV))
                p_do = d_scaled_out + ((i_n * H + h_base) * BC + o_hbc[:, None]) * (RATIO * V) + o_rv[None, :]
                tl.store(p_do, b_ds_out)


@triton.jit
def _gdn_fl_prep_dk_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    d_cache,
    k_cache,
    g_cache,
    d_scaled_out,
    k_hist_out,
    td_out,
    alpha_out,
    beta_out,
    q_norm_out,
    k_norm_out,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Prepare zero-transpose GQA-grouped slabs for 32B-aligned Cube BMM flush.

    Writes ``d_scaled_out`` as ``[B*H, BC, RATIO*V]`` (contiguous along V, zero AIV transpose,
    eliminating L=8 non-32B-aligned MTE3 write amplification) and ``k_hist_out`` once per key head
    as ``[B*H, BC, K]`` (halving key-history HBM write and BMM read traffic under GQA).
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    RATIO: tl.constexpr = HV // H
    o_c = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    FULL_K: tl.constexpr = K == BK
    FULL_V: tl.constexpr = V == BV
    mask_k = None if FULL_K else (o_k < K)
    k_other = None if FULL_K else 0.0
    total_tasks = B_batch * HV

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // HV
        i_hv = task_id % HV
        i_h = i_hv // RATIO
        r = i_hv % RATIO
        if tl.load(is_flush + i_n) != 0:
            buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
            if buf_idx > NULL_BLOCK_ID:
                b_wp = tl.load(write_pos + i_n).to(tl.int64)
                cache_valid = o_c < b_wp

                a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
                b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
                A_log_val = tl.load(A_log + i_hv).to(tl.float32)
                dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
                x = a_val + dt_bias_val
                scaled_x = SOFTPLUS_BETA * x
                softplus_x = tl.where(
                    scaled_x <= SOFTPLUS_THRESHOLD,
                    tl.log(1.0 + tl.exp(scaled_x)) / SOFTPLUS_BETA,
                    x,
                )
                g_val = -tl.exp(A_log_val) * softplus_x
                tl.store(alpha_out + i_n * HV + i_hv, tl.exp(g_val))
                tl.store(beta_out + i_n * HV + i_hv, tl.sigmoid(b_val))

                p_g = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + o_c
                b_g_all = tl.load(p_g, mask=cache_valid, other=0.0).to(tl.float32)
                b_g_pref = tl.cumsum(b_g_all, axis=0)
                b_g_tot = tl.sum(b_g_all, axis=0)
                b_rep_dec = tl.where(cache_valid, tl.exp(b_g_tot - b_g_pref), 0.0)
                tl.store(td_out + i_n * HV + i_hv, tl.exp(b_g_tot))

                mask_dv = cache_valid[:, None] if FULL_V else (cache_valid[:, None] & (o_v < V)[None, :])
                p_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + o_c[:, None]) * V + o_v[None, :]
                b_d = tl.load(p_d, mask=mask_dv, other=0.0).to(tl.float32)
                b_ds = b_d * b_rep_dec[:, None]
                p_do = (
                    d_scaled_out
                    + ((i_n * H + i_h) * BC + o_c[:, None]) * (RATIO * V)
                    + (r * V + o_v[None, :])
                )
                mask_do = None if FULL_V else (o_v[None, :] < V)
                tl.store(p_do, b_ds.to(p_do.dtype.element_ty), mask=mask_do)

                if r == 0:
                    mask_ck = cache_valid[:, None] if FULL_K else (cache_valid[:, None] & (o_k < K)[None, :])
                    p_k = k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + o_c[:, None]) * K + o_k[None, :]
                    b_k = tl.load(p_k, mask=mask_ck, other=0.0)
                    p_ko = k_hist_out + ((i_n * H + i_h) * BC + o_c[:, None]) * K + o_k[None, :]
                    mask_ko = None if FULL_K else (o_k[None, :] < K)
                    tl.store(p_ko, b_k.to(p_ko.dtype.element_ty), mask=mask_ko)

                    p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
                    q_c = tl.load(p_mix + i_h * K + o_k, mask=mask_k, other=k_other).to(tl.float32)
                    k_c = tl.load(p_mix + H * K + i_h * K + o_k, mask=mask_k, other=k_other).to(tl.float32)
                    if USE_QK_L2NORM_IN_KERNEL:
                        q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c) + _NORM_EPS)
                        k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c) + _NORM_EPS)
                    hk_off = (i_n * H + i_h) * K + o_k
                    tl.store(q_norm_out + hk_off, q_c * scale, mask=mask_k)
                    tl.store(k_norm_out + hk_off, k_c, mask=mask_k)


@triton.jit
def _gdn_fl_finish_aiv_kernel(
    mixed_qkv,
    o,
    h0,
    ht,
    delta_s,
    q_norm,
    k_norm,
    td_in,
    alpha_in,
    beta_in,
    ssm_state_indices,
    is_flush,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Merge Cube-BMM delta_s into checkpoint, apply current token update, and emit output."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    RATIO: tl.constexpr = HV // H
    o_k = tl.arange(0, BK)
    o_v0 = tl.arange(0, BV)
    FULL_K: tl.constexpr = K == BK
    FULL_V: tl.constexpr = (V % BV) == 0
    mask_k = None if FULL_K else (o_k < K)
    k_other = None if FULL_K else 0.0

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        o_v = i_v * BV + o_v0
        mask_v = None if FULL_V else (o_v < V)
        v_other = None if FULL_V else 0.0
        p_o = o + (i_n * HV + i_hv) * V + o_v

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if state_idx <= NULL_BLOCK_ID:
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush + i_n) != 0:
            i_h = i_hv // RATIO
            mask_vk = None if (FULL_V and FULL_K) else ((o_v < V)[:, None] & (o_k < K)[None, :])
            vk_other = None if (FULL_V and FULL_K) else 0.0

            td = tl.load(td_in + i_n * HV + i_hv)
            alpha = tl.load(alpha_in + i_n * HV + i_hv)
            beta = tl.load(beta_in + i_n * HV + i_hv)
            hk_base = (i_n * H + i_h) * K
            q_cs = tl.load(q_norm + hk_base + o_k, mask=mask_k, other=k_other)
            k_c = tl.load(k_norm + hk_base + o_k, mask=mask_k, other=k_other)
            b_v = tl.load(
                mixed_qkv + i_n * stride_mixed_qkv_tok + 2 * H * K + i_hv * V + o_v,
                mask=mask_v,
                other=v_other,
            ).to(tl.float32)

            state_off = (
                state_idx * stride_state_slot
                + i_hv * stride_state_head
                + o_v[:, None] * stride_state_v
                + o_k[None, :] * stride_state_k
            )
            p_ds = delta_s + (i_n * HV + i_hv) * V * K + o_v[:, None] * K + o_k[None, :]
            b_h = tl.load(h0 + state_off, mask=mask_vk, other=vk_other).to(tl.float32) * td
            b_h = b_h + tl.load(p_ds, mask=mask_vk, other=vk_other).to(tl.float32)
            b_h = b_h * alpha
            b_d_cur = beta * (b_v - tl.sum(b_h * k_c[None, :], axis=1))
            b_h = tl.fma(b_d_cur[:, None], k_c[None, :], b_h)
            b_o = tl.sum(b_h * q_cs[None, :], axis=1)

            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            tl.store(ht + state_off, b_h.to(ht.dtype.element_ty), mask=mask_vk)


@triton.jit
def _gdn_replayssm_fl_aiv_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    d_cache,
    k_cache,
    g_cache,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    PRELOAD_H0: tl.constexpr,
):
    """Fixed-launch Pure-AIV flush with vectorized ``any_flush == 0`` fast-skip (ACLGraph-safe).

    Uses alpha-fused backward decay accumulation with unroll-by-2 MTE2 loads, compile-time
    BF16/FP16 ``h0`` preload overlap, and ``tl.fma`` outer-product updates.
    """
    any_fl = 0
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        fl_v = tl.load(is_flush + o_b, mask=o_b < B_batch, other=0)
        any_fl = tl.maximum(any_fl, tl.max(fl_v, axis=0))
    if any_fl == 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    RATIO: tl.constexpr = HV // H

    o_k = tl.arange(0, BK)
    o_v0 = tl.arange(0, BV)
    FULL_K: tl.constexpr = K == BK
    FULL_V: tl.constexpr = (V % BV) == 0
    mask_k = None if FULL_K else (o_k < K)
    k_other = None if FULL_K else 0.0

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        o_v = i_v * BV + o_v0
        mask_v = None if FULL_V else (o_v < V)
        v_other = None if FULL_V else 0.0
        p_o = o + (i_n * HV + i_hv) * V + o_v

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if (state_idx <= NULL_BLOCK_ID) or (buf_idx <= NULL_BLOCK_ID):
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush + i_n) != 0:
            i_h = i_hv // RATIO
            b_wp = tl.load(write_pos + i_n).to(tl.int32)

            a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
            b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
            A_log_val = tl.load(A_log + i_hv).to(tl.float32)
            dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
            x = a_val + dt_bias_val
            scaled_x = SOFTPLUS_BETA * x
            softplus_x = tl.where(
                scaled_x <= SOFTPLUS_THRESHOLD,
                tl.log(1.0 + tl.exp(scaled_x)) / SOFTPLUS_BETA,
                x,
            )
            g_val = -tl.exp(A_log_val) * softplus_x
            alpha_val = tl.exp(g_val)
            beta_val = tl.sigmoid(b_val)

            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            q_c = tl.load(p_mix + i_h * K + o_k, mask=mask_k, other=k_other).to(tl.float32)
            k_c = tl.load(p_mix + H * K + i_h * K + o_k, mask=mask_k, other=k_other).to(tl.float32)
            b_v = tl.load(p_mix + (2 * H * K) + i_hv * V + o_v, mask=mask_v, other=v_other).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c) + _NORM_EPS)
                k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c) + _NORM_EPS)
            q_cs = q_c * scale

            state_off = (
                state_idx * stride_state_slot
                + i_hv * stride_state_head
                + o_v[:, None] * stride_state_v
                + o_k[None, :] * stride_state_k
            )
            mask_vk = None if (FULL_V and FULL_K) else ((o_v < V)[:, None] & (o_k < K)[None, :])
            vk_other = None if (FULL_V and FULL_K) else 0.0

            if PRELOAD_H0:
                b_h0_raw = tl.load(h0 + state_off, mask=mask_vk, other=vk_other)

            running_decay = alpha_val
            delta_acc = tl.zeros([BV, BK], dtype=tl.float32)
            if b_wp > 0:
                d_base = d_cache + buf_idx * stride_d_slot + i_hv * MAX_CACHE_LEN * V
                k_base = k_cache + buf_idx * stride_k_slot + i_h * MAX_CACHE_LEN * K
                g_base = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN

                # Unroll-by-2 backward decay loop: batches 2 MTE2 loads + 2 tl.fma per step.
                j = b_wp - 1
                while j >= 1:
                    d0 = tl.load(d_base + j * V + o_v, mask=mask_v, other=v_other)
                    k0 = tl.load(k_base + j * K + o_k, mask=mask_k, other=k_other)
                    g0 = tl.load(g_base + j).to(tl.float32)
                    d1 = tl.load(d_base + (j - 1) * V + o_v, mask=mask_v, other=v_other)
                    k1 = tl.load(k_base + (j - 1) * K + o_k, mask=mask_k, other=k_other)
                    g1 = tl.load(g_base + (j - 1)).to(tl.float32)

                    dec0 = running_decay
                    dec1 = dec0 * tl.exp(g0)
                    running_decay = dec1 * tl.exp(g1)

                    delta_acc = tl.fma((d0.to(tl.float32) * dec0)[:, None], k0.to(tl.float32)[None, :], delta_acc)
                    delta_acc = tl.fma((d1.to(tl.float32) * dec1)[:, None], k1.to(tl.float32)[None, :], delta_acc)
                    j -= 2
                if j == 0:
                    d0 = tl.load(d_base + o_v, mask=mask_v, other=v_other).to(tl.float32) * running_decay
                    k0 = tl.load(k_base + o_k, mask=mask_k, other=k_other).to(tl.float32)
                    g0 = tl.load(g_base).to(tl.float32)
                    delta_acc = tl.fma(d0[:, None], k0[None, :], delta_acc)
                    running_decay = running_decay * tl.exp(g0)

            b_h0 = (
                b_h0_raw.to(tl.float32)
                if PRELOAD_H0
                else tl.load(h0 + state_off, mask=mask_vk, other=vk_other).to(tl.float32)
            )
            b_h = tl.fma(b_h0, running_decay, delta_acc)
            b_d_cur = beta_val * (b_v - tl.sum(b_h * k_c[None, :], axis=1))
            b_h = tl.fma(b_d_cur[:, None], k_c[None, :], b_h)
            b_o = tl.sum(b_h * q_cs[None, :], axis=1)

            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            tl.store(ht + state_off, b_h.to(ht.dtype.element_ty), mask=mask_vk)


@triton.jit
def _gdn_replayssm_fused_nf_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    d_cache,
    k_cache,
    g_cache,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Single-kernel fused Non-Flush with KDA-style adaptive row-block split (BV=32/64/128).

    Eliminates the separate precompute kernel launch and all 8 intermediate HBM scratch
    buffers for small/medium batches (B*HV <= 256), using vectorized triu decay, unmasked
    disjoint d_cache loads, all-flush fast-skip, and race-free ``i_v == 0`` record-write
    ownership for ``g_cache`` and ``k_cache`` (with masked ``< b_wp`` k_cache reads).
    """
    all_fl = 1
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        fl_v = tl.load(is_flush + o_b, mask=o_b < B_batch, other=1)
        all_fl = tl.minimum(all_fl, tl.min(fl_v, axis=0))
    if all_fl != 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    hv_stride = HV * num_v_tiles
    total_tasks = B_batch * hv_stride
    o_k = tl.arange(0, BK)
    o_v0 = tl.arange(0, BV)
    o_c = tl.arange(0, BC)
    USE_TRIU: tl.constexpr = BC <= 16
    if USE_TRIU:
        triu_mask = o_c[None, :] > o_c[:, None]

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        o_v = i_v * BV + o_v0
        p_o = o + (i_n * HV + i_hv) * V + o_v

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if (state_idx <= NULL_BLOCK_ID) or (buf_idx <= NULL_BLOCK_ID):
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty))
        elif tl.load(is_flush + i_n) == 0:
            i_h = i_hv // RATIO
            r = i_hv % RATIO
            b_wp = tl.load(write_pos + i_n).to(tl.int64)
            cache_valid = o_c < b_wp

            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            q_c = tl.load(p_mix + i_h * K + o_k).to(tl.float32)
            k_c = tl.load(p_mix + H * K + i_h * K + o_k).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c) + _NORM_EPS)
                k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c) + _NORM_EPS)
            q_cs = q_c * scale
            cur_kq = tl.sum(q_cs * k_c)

            a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
            b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
            A_log_val = tl.load(A_log + i_hv).to(tl.float32)
            dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
            x = a_val + dt_bias_val
            sx = SOFTPLUS_BETA * x
            sp = tl.where(sx <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(sx)) / SOFTPLUS_BETA, x)
            g_val = -tl.exp(A_log_val) * sp
            alpha_val = tl.exp(g_val)
            beta_val = tl.sigmoid(b_val)

            h0_base = h0 + state_idx * stride_state_slot + i_hv * stride_state_head
            b_h0 = tl.load(h0_base + o_v[:, None] * stride_state_v + o_k[None, :] * stride_state_k).to(tl.float32)
            c_q = tl.sum(b_h0 * q_cs[None, :], axis=1)
            c_k = tl.sum(b_h0 * k_c[None, :], axis=1)

            if b_wp > 0:
                p_kh = k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + o_c[:, None]) * K + o_k[None, :]
                b_kh = tl.load(p_kh, mask=cache_valid[:, None], other=0.0).to(tl.float32)
                b_kq = tl.sum(b_kh * q_cs[None, :], axis=1)
                b_kk = tl.sum(b_kh * k_c[None, :], axis=1)
                b_g = tl.load(
                    g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + o_c,
                    mask=cache_valid,
                    other=0.0,
                ).to(tl.float32)
                b_gt = tl.sum(b_g, axis=0)
                if USE_TRIU:
                    b_g_rem = tl.sum(tl.where(triu_mask, b_g[None, :], 0.0), axis=1)
                    b_rd = tl.where(cache_valid, tl.exp(b_g_rem), 0.0)
                else:
                    b_gp = tl.cumsum(b_g, axis=0)
                    b_rd = tl.where(cache_valid, tl.exp(b_gt - b_gp), 0.0)
                b_td = tl.exp(b_gt)
                wq = b_rd * b_kq
                wk = b_rd * b_kk
                p_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + o_c[:, None]) * V + o_v[None, :]
                if MAX_CACHE_LEN == BC:
                    b_d_all = tl.where(cache_valid[:, None], tl.load(p_d).to(tl.float32), 0.0)
                else:
                    b_d_all = tl.load(p_d, mask=cache_valid[:, None], other=0.0).to(tl.float32)
                b_sq = (b_td * c_q + tl.sum(b_d_all * wq[:, None], axis=0)) * alpha_val
                b_sk = (b_td * c_k + tl.sum(b_d_all * wk[:, None], axis=0)) * alpha_val
            else:
                b_sq = c_q * alpha_val
                b_sk = c_k * alpha_val

            b_v = tl.load(p_mix + 2 * H * K + i_hv * V + o_v).to(tl.float32)
            b_d_cur = beta_val * (b_v - b_sk)
            b_o = b_sq + b_d_cur * cur_kq
            tl.store(p_o, b_o.to(p_o.dtype.element_ty))
            if b_wp < MAX_CACHE_LEN:
                tl.store(
                    d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + b_wp) * V + o_v,
                    b_d_cur.to(d_cache.dtype.element_ty),
                )
                if i_v == 0:
                    tl.store(g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + b_wp, g_val)
                    if r == 0:
                        tl.store(
                            k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + b_wp) * K + o_k,
                            k_c.to(k_cache.dtype.element_ty),
                        )


@triton.jit
def _gdn_replayssm_unified_small_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    d_cache,
    k_cache,
    g_cache,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Single-launch unified NF + FL kernel for small batches (B*HV <= 64, BV=32/64).

    Eliminates both the precompute launch and the flush fast-skip launch inside
    FULL_DECODE_ONLY ACLGraph (30 total launches across 30 GDN layers, matching
    fused AscendC launch count) while saturating all 48 AIV cores via KDA row splitting.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    hv_stride = HV * num_v_tiles
    total_tasks = B_batch * hv_stride
    o_k = tl.arange(0, BK)
    o_v0 = tl.arange(0, BV)
    o_c = tl.arange(0, BC)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        o_v = i_v * BV + o_v0
        p_o = o + (i_n * HV + i_hv) * V + o_v

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if (state_idx <= NULL_BLOCK_ID) or (buf_idx <= NULL_BLOCK_ID):
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty))
        else:
            i_h = i_hv // RATIO
            r = i_hv % RATIO
            b_wp = tl.load(write_pos + i_n).to(tl.int32)
            fl = tl.load(is_flush + i_n)

            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            q_c = tl.load(p_mix + i_h * K + o_k).to(tl.float32)
            k_c = tl.load(p_mix + H * K + i_h * K + o_k).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c) + _NORM_EPS)
                k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c) + _NORM_EPS)
            q_cs = q_c * scale

            a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
            b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
            A_log_val = tl.load(A_log + i_hv).to(tl.float32)
            dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
            x = a_val + dt_bias_val
            sx = SOFTPLUS_BETA * x
            sp = tl.where(sx <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(sx)) / SOFTPLUS_BETA, x)
            g_val = -tl.exp(A_log_val) * sp
            alpha_val = tl.exp(g_val)
            beta_val = tl.sigmoid(b_val)
            b_v = tl.load(p_mix + 2 * H * K + i_hv * V + o_v).to(tl.float32)

            state_off = (
                state_idx * stride_state_slot
                + i_hv * stride_state_head
                + o_v[:, None] * stride_state_v
                + o_k[None, :] * stride_state_k
            )

            if fl == 0:
                b_wp64 = b_wp.to(tl.int64)
                cache_valid = o_c < b_wp64
                cur_kq = tl.sum(q_cs * k_c)
                b_h0 = tl.load(h0 + state_off).to(tl.float32)
                c_q = tl.sum(b_h0 * q_cs[None, :], axis=1)
                c_k = tl.sum(b_h0 * k_c[None, :], axis=1)
                if b_wp > 0:
                    p_kh = k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + o_c[:, None]) * K + o_k[None, :]
                    b_kh = tl.load(p_kh, mask=cache_valid[:, None], other=0.0).to(tl.float32)
                    b_kq = tl.sum(b_kh * q_cs[None, :], axis=1)
                    b_kk = tl.sum(b_kh * k_c[None, :], axis=1)
                    b_g = tl.load(
                        g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + o_c,
                        mask=cache_valid,
                        other=0.0,
                    ).to(tl.float32)
                    b_gp = tl.cumsum(b_g, axis=0)
                    b_gt = tl.sum(b_g, axis=0)
                    b_rd = tl.where(cache_valid, tl.exp(b_gt - b_gp), 0.0)
                    b_td = tl.exp(b_gt)
                    wq = b_rd * b_kq
                    wk = b_rd * b_kk
                    p_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + o_c[:, None]) * V + o_v[None, :]
                    b_d_all = tl.load(p_d, mask=cache_valid[:, None], other=0.0).to(tl.float32)
                    b_sq = (b_td * c_q + tl.sum(b_d_all * wq[:, None], axis=0)) * alpha_val
                    b_sk = (b_td * c_k + tl.sum(b_d_all * wk[:, None], axis=0)) * alpha_val
                else:
                    b_sq = c_q * alpha_val
                    b_sk = c_k * alpha_val
                b_d_cur = beta_val * (b_v - b_sk)
                b_o = b_sq + b_d_cur * cur_kq
                tl.store(p_o, b_o.to(p_o.dtype.element_ty))
                if b_wp < MAX_CACHE_LEN:
                    tl.store(
                        d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + b_wp64) * V + o_v,
                        b_d_cur.to(d_cache.dtype.element_ty),
                    )
                    if i_v == 0:
                        tl.store(g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + b_wp64, g_val)
                        if r == 0:
                            tl.store(
                                k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + b_wp64) * K + o_k,
                                k_c.to(k_cache.dtype.element_ty),
                            )
            else:
                running_decay = 1.0
                delta_acc = tl.zeros([BV, BK], dtype=tl.float32)
                if b_wp > 0:
                    d_base = d_cache + buf_idx * stride_d_slot + i_hv * MAX_CACHE_LEN * V
                    k_base = k_cache + buf_idx * stride_k_slot + i_h * MAX_CACHE_LEN * K
                    g_base = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN
                    j = b_wp - 1
                    while j >= 1:
                        d0 = tl.load(d_base + j * V + o_v)
                        k0 = tl.load(k_base + j * K + o_k)
                        g0 = tl.load(g_base + j).to(tl.float32)
                        d1 = tl.load(d_base + (j - 1) * V + o_v)
                        k1 = tl.load(k_base + (j - 1) * K + o_k)
                        g1 = tl.load(g_base + (j - 1)).to(tl.float32)
                        dec0 = running_decay
                        dec1 = dec0 * tl.exp(g0)
                        running_decay = dec1 * tl.exp(g1)
                        delta_acc = tl.fma((d0.to(tl.float32) * dec0)[:, None], k0.to(tl.float32)[None, :], delta_acc)
                        delta_acc = tl.fma((d1.to(tl.float32) * dec1)[:, None], k1.to(tl.float32)[None, :], delta_acc)
                        j -= 2
                    if j == 0:
                        d0 = tl.load(d_base + o_v).to(tl.float32) * running_decay
                        k0 = tl.load(k_base + o_k).to(tl.float32)
                        g0 = tl.load(g_base).to(tl.float32)
                        delta_acc = tl.fma(d0[:, None], k0[None, :], delta_acc)
                        running_decay = running_decay * tl.exp(g0)
                b_h0 = tl.load(h0 + state_off).to(tl.float32)
                b_h = (b_h0 * running_decay + delta_acc) * alpha_val
                b_d_cur = beta_val * (b_v - tl.sum(b_h * k_c[None, :], axis=1))
                b_h = tl.fma(b_d_cur[:, None], k_c[None, :], b_h)
                b_o = tl.sum(b_h * q_cs[None, :], axis=1)
                tl.store(p_o, b_o.to(p_o.dtype.element_ty))
                tl.store(ht + state_off, b_h.to(ht.dtype.element_ty))


@triton.jit
def _gdn_replayssm_fl_aiv_gqa_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    d_cache,
    k_cache,
    g_cache,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    is_flush,
    scale,
    B_batch,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    RATIO: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    PRELOAD_H0: tl.constexpr,
):
    """GQA-shared Pure-AIV Flush (1 task per (b, i_h)) with alpha-fused unroll-by-2 backward decay.

    Computes Q/K L2-norm once per key head and reuses across all RATIO value heads x
    V // BV tiles, fusing ``alpha`` into ``running_decay`` (saving one full [BV, BK] vmul)
    and overlapping 16KB BF16/FP16 ``h0`` MTE2 loads with the 15-step FMA loop.
    """
    any_fl = 0
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        fl_v = tl.load(is_flush + o_b, mask=o_b < B_batch, other=0)
        any_fl = tl.maximum(any_fl, tl.max(fl_v, axis=0))
    if any_fl == 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * H
    NUM_VT: tl.constexpr = V // BV
    o_k = tl.arange(0, BK)
    o_v0 = tl.arange(0, BV)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // H
        i_h = task_id % H
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if (state_idx <= NULL_BLOCK_ID) or (buf_idx <= NULL_BLOCK_ID):
            for r in range(RATIO):
                i_hv = i_h * RATIO + r
                for i_v in range(NUM_VT):
                    tl.store(
                        o + (i_n * HV + i_hv) * V + i_v * BV + o_v0,
                        tl.zeros([BV], dtype=tl.float32).to(o.dtype.element_ty),
                    )
        elif tl.load(is_flush + i_n) != 0:
            b_wp = tl.load(write_pos + i_n).to(tl.int32)
            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            q_c = tl.load(p_mix + i_h * K + o_k).to(tl.float32)
            k_c = tl.load(p_mix + H * K + i_h * K + o_k).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c) + _NORM_EPS)
                k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c) + _NORM_EPS)
            q_cs = q_c * scale
            k_base = k_cache + buf_idx * stride_k_slot + i_h * MAX_CACHE_LEN * K

            for r in range(RATIO):
                i_hv = i_h * RATIO + r
                a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
                b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
                A_log_val = tl.load(A_log + i_hv).to(tl.float32)
                dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
                x = a_val + dt_bias_val
                sx = SOFTPLUS_BETA * x
                sp = tl.where(sx <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(sx)) / SOFTPLUS_BETA, x)
                g_val = -tl.exp(A_log_val) * sp
                alpha_val = tl.exp(g_val)
                beta_val = tl.sigmoid(b_val)

                d_base = d_cache + buf_idx * stride_d_slot + i_hv * MAX_CACHE_LEN * V
                g_base = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN

                for i_v in range(NUM_VT):
                    o_v = i_v * BV + o_v0
                    state_off = (
                        state_idx * stride_state_slot
                        + i_hv * stride_state_head
                        + o_v[:, None] * stride_state_v
                        + o_k[None, :] * stride_state_k
                    )
                    if PRELOAD_H0:
                        b_h0_raw = tl.load(h0 + state_off)
                        b_v = tl.load(p_mix + 2 * H * K + i_hv * V + o_v).to(tl.float32)

                    running_decay = alpha_val
                    delta_acc = tl.zeros([BV, BK], dtype=tl.float32)
                    if b_wp > 0:
                        j = b_wp - 1
                        while j >= 1:
                            d0 = tl.load(d_base + j * V + o_v)
                            k0 = tl.load(k_base + j * K + o_k)
                            g0 = tl.load(g_base + j).to(tl.float32)
                            d1 = tl.load(d_base + (j - 1) * V + o_v)
                            k1 = tl.load(k_base + (j - 1) * K + o_k)
                            g1 = tl.load(g_base + (j - 1)).to(tl.float32)
                            dec0 = running_decay
                            dec1 = dec0 * tl.exp(g0)
                            running_decay = dec1 * tl.exp(g1)
                            delta_acc = tl.fma(
                                (d0.to(tl.float32) * dec0)[:, None], k0.to(tl.float32)[None, :], delta_acc
                            )
                            delta_acc = tl.fma(
                                (d1.to(tl.float32) * dec1)[:, None], k1.to(tl.float32)[None, :], delta_acc
                            )
                            j -= 2
                        if j == 0:
                            d0 = tl.load(d_base + o_v).to(tl.float32) * running_decay
                            k0 = tl.load(k_base + o_k).to(tl.float32)
                            g0 = tl.load(g_base).to(tl.float32)
                            delta_acc = tl.fma(d0[:, None], k0[None, :], delta_acc)
                            running_decay = running_decay * tl.exp(g0)

                    if PRELOAD_H0:
                        b_h0 = b_h0_raw.to(tl.float32)
                    else:
                        b_h0 = tl.load(h0 + state_off).to(tl.float32)
                        b_v = tl.load(p_mix + 2 * H * K + i_hv * V + o_v).to(tl.float32)
                    b_h = tl.fma(b_h0, running_decay, delta_acc)
                    b_d_cur = beta_val * (b_v - tl.sum(b_h * k_c[None, :], axis=1))
                    b_h = tl.fma(b_d_cur[:, None], k_c[None, :], b_h)
                    b_o = tl.sum(b_h * q_cs[None, :], axis=1)
                    tl.store(o + (i_n * HV + i_hv) * V + o_v, b_o.to(o.dtype.element_ty))
                    tl.store(ht + state_off, b_h.to(ht.dtype.element_ty))


def gdn_replayssm_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    is_flush: torch.Tensor,
    *,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    block_v: int | None = None,
    nk: int | None = None,
    has_flush: bool | None = None,
    has_non_flush: bool | None = None,
    use_cube_bmm_flush: bool = True,
    buf_state_indices: torch.Tensor | None = None,
    null_block_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one periodic-checkpoint ReplaySSM GDN standard decode step.

    Args:
        mixed_qkv: Post-conv1d packed Q/K/V tensor ``[B, 2*H*K + HV*V]``.
        a, b: Raw decay and beta projections ``[B, HV]``.
        A_log, dt_bias: Per-value-head gate parameters ``[HV]``.
        initial_state: Paged checkpoint state ``[P, HV, V, K]`` (FP32 or BF16),
            supporting non-contiguous padded block/head strides.
        d_cache, k_cache, g_cache: Bounded replay ring buffers of capacity ``L``
            with shapes ``[P_buf, HV, L, V]``, ``[P_buf, H, L, K]``, ``[P_buf, HV, L]``.
        out: Contiguous output tensor ``[B, HV, V]``.
        ssm_state_indices: Physical checkpoint slot IDs ``[B]`` (``<= null_block_id`` skipped).
        write_pos: Current slot cursor ``[B]`` in ``[0, L - 1]`` (int32).
        is_flush: Per-row flush flag ``[B]`` (int8 or bool).
        has_flush / has_non_flush: Optional host-side hints avoiding D2H sync.
        use_cube_bmm_flush: Offload rank-``L`` flush update to Ascend Cube ``torch.bmm``
            outside ACLGraph capture.
        buf_state_indices: Optional compact ring-buffer slot mapping ``[B]``.
    """
    if mixed_qkv.ndim != 2 or mixed_qkv.stride(-1) != 1:
        raise ValueError("GDN ReplaySSM `mixed_qkv` must be a 2D row-contiguous tensor")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("GDN ReplaySSM `a` and `b` must be 2D tensors")
    if A_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError("GDN ReplaySSM `A_log` and `dt_bias` must be 1D tensors")
    if initial_state.ndim != 4:
        raise ValueError("GDN ReplaySSM `initial_state` must have shape [slots, HV, V, K]")
    if not out.is_contiguous():
        raise ValueError("GDN ReplaySSM `out` must be contiguous")
    if write_pos.ndim != 1 or write_pos.dtype != torch.int32:
        raise ValueError("GDN ReplaySSM `write_pos` must be a 1D int32 tensor")
    if is_flush.ndim != 1 or is_flush.dtype not in (torch.int8, torch.bool):
        raise ValueError("GDN ReplaySSM `is_flush` must be a 1D int8 or bool tensor")
    if softplus_beta <= 0:
        raise ValueError("GDN ReplaySSM `softplus_beta` must be positive")
    if is_flush.dtype == torch.bool:
        is_flush = is_flush.to(torch.int8)

    B = mixed_qkv.shape[0]
    if B == 0:
        return out, initial_state
    _, HV, V, K = initial_state.shape
    qkv_dim = mixed_qkv.shape[1]
    q_dim = (qkv_dim - HV * V) // 2
    H = q_dim // K
    if H < 1 or HV % H != 0 or 2 * H * K + HV * V != qkv_dim:
        raise ValueError("GDN ReplaySSM `mixed_qkv` width does not match head geometry")
    max_cache_len = d_cache.shape[2]
    if scale is None:
        scale = K**-0.5

    BK = triton.next_power_of_2(K)
    if block_v is None:
        block_v = 128 if (BK <= 128 and max_cache_len <= 32) else 64
    if nk is None:
        nk = 1 if BK <= 128 else 2
    BKT = BK // nk
    if BKT < 16:
        nk = max(1, BK // 16)
        BKT = BK // nk
    BV = min(block_v, triton.next_power_of_2(V))
    BC = max(16, triton.next_power_of_2(max_cache_len))
    BH = triton.next_power_of_2(H)
    BHV = triton.next_power_of_2(HV)
    RATIO = HV // H
    use_vec_pre = (H % 4 == 0) and (RATIO & (RATIO - 1) == 0) and (BC <= 32) and (BK <= 128)
    if BC <= 16:
        h_step = 8 if (H % 8 == 0) else 4
    else:
        h_step = 4 if (H % 4 == 0) else 2

    num_v_tiles = triton.cdiv(V, BV)
    num_vcores = _get_num_vectorcores()
    pre_grid = (min(num_vcores, B * (H // h_step)),) if use_vec_pre else (min(num_vcores, B),)
    nf_grid = (min(num_vcores, B * HV * num_v_tiles),)

    capturing = _is_npu_capturing()
    can_cube_bmm = use_cube_bmm_flush and not capturing and V <= 128 and K <= 128 and max_cache_len <= BC
    buf_idx_t = ssm_state_indices if buf_state_indices is None else buf_state_indices

    if has_flush is None and has_non_flush is None:
        if capturing:
            run_nf = True
            run_fl = True
            use_bmm_now = False
        elif can_cube_bmm:
            valid = (ssm_state_indices > null_block_id) & (buf_idx_t > null_block_id)
            fl_i32 = torch.where(
                valid, is_flush.to(torch.int32), torch.zeros_like(ssm_state_indices, dtype=torch.int32)
            )
            fl_sum, valid_sum = torch.stack((fl_i32.sum(), valid.to(torch.int32).sum())).tolist()
            run_fl = fl_sum > 0
            run_nf = fl_sum < valid_sum
            use_bmm_now = True
        else:
            run_nf = True
            run_fl = True
            use_bmm_now = False
    else:
        run_fl = True if has_flush is None else bool(has_flush)
        run_nf = True if has_non_flush is None else bool(has_non_flush)
        use_bmm_now = can_cube_bmm and run_fl

    if not run_nf and not run_fl:
        out.zero_()
        return out, initial_state

    s_slot, s_head, s_v, s_k = initial_state.stride()
    exact_128 = (K == BK) and (V == 128) and (BK <= 128) and (max_cache_len <= 32)
    use_unified_small = (
        run_nf and run_fl and (not use_bmm_now) and exact_128 and (B * HV <= 64)
    )
    if use_unified_small:
        u_bv = 32 if (B * HV <= 16) else 64
        u_nvt = V // u_bv
        u_grid = (min(num_vcores, B * HV * u_nvt),)
        _gdn_replayssm_unified_small_kernel[u_grid](
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            o=out,
            h0=initial_state,
            ht=initial_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            ssm_state_indices=ssm_state_indices,
            buf_state_indices=buf_idx_t,
            write_pos=write_pos,
            is_flush=is_flush,
            scale=scale,
            B_batch=B,
            num_v_tiles=u_nvt,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b.stride(0),
            stride_state_slot=s_slot,
            stride_state_head=s_head,
            stride_state_v=s_v,
            stride_state_k=s_k,
            stride_indices_seq=ssm_state_indices.stride(0),
            stride_d_slot=d_cache.stride(0),
            stride_k_slot=k_cache.stride(0),
            stride_g_slot=g_cache.stride(0),
            H=H,
            HV=HV,
            RATIO=RATIO,
            K=K,
            V=V,
            BK=BK,
            BV=u_bv,
            BC=BC,
            MAX_CACHE_LEN=max_cache_len,
            SOFTPLUS_BETA=softplus_beta,
            SOFTPLUS_THRESHOLD=softplus_threshold,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
        )
        return out, initial_state

    use_fused_nf = run_nf and exact_128 and (B * HV <= 256)
    need_scratch = (run_nf and not use_fused_nf) or (run_fl and use_bmm_now)
    if need_scratch:
        q_norm, k_norm, wq, wk, td, alpha_b, beta_b, cur_kq = _get_gdn_replay_scratch(
            mixed_qkv.device, B, H, HV, K, max_cache_len
        )
    if run_nf:
        if use_fused_nf:
            f_bv = 32 if (B * HV <= 16) else (64 if (B * HV <= 32) else 128)
            f_nvt = V // f_bv
            f_grid = (min(num_vcores, B * HV * f_nvt),)
            _gdn_replayssm_fused_nf_kernel[f_grid](
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                o=out,
                h0=initial_state,
                d_cache=d_cache,
                k_cache=k_cache,
                g_cache=g_cache,
                ssm_state_indices=ssm_state_indices,
                buf_state_indices=buf_idx_t,
                write_pos=write_pos,
                is_flush=is_flush,
                scale=scale,
                B_batch=B,
                num_v_tiles=f_nvt,
                stride_mixed_qkv_tok=mixed_qkv.stride(0),
                stride_a_tok=a.stride(0),
                stride_b_tok=b.stride(0),
                stride_state_slot=s_slot,
                stride_state_head=s_head,
                stride_state_v=s_v,
                stride_state_k=s_k,
                stride_indices_seq=ssm_state_indices.stride(0),
                stride_d_slot=d_cache.stride(0),
                stride_k_slot=k_cache.stride(0),
                stride_g_slot=g_cache.stride(0),
                H=H,
                HV=HV,
                RATIO=RATIO,
                K=K,
                V=V,
                BK=BK,
                BV=f_bv,
                BC=BC,
                MAX_CACHE_LEN=max_cache_len,
                SOFTPLUS_BETA=softplus_beta,
                SOFTPLUS_THRESHOLD=softplus_threshold,
                USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                NULL_BLOCK_ID=null_block_id,
            )
        else:
            if use_vec_pre:
                _gdn_replayssm_precompute_vec_kernel[pre_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    q_norm_out=q_norm,
                    k_norm_out=k_norm,
                    wq_out=wq,
                    wk_out=wk,
                    td_out=td,
                    alpha_out=alpha_b,
                    beta_out=beta_b,
                    cur_kq_out=cur_kq,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_indices_seq=buf_idx_t.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    H_STEP=h_step,
                    RATIO=RATIO,
                    K=K,
                    BK=BK,
                    BC=BC,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                )
            else:
                _gdn_replayssm_precompute_kernel[pre_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    q_norm_out=q_norm,
                    k_norm_out=k_norm,
                    wq_out=wq,
                    wk_out=wk,
                    td_out=td,
                    alpha_out=alpha_b,
                    beta_out=beta_b,
                    cur_kq_out=cur_kq,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_indices_seq=buf_idx_t.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    BH=BH,
                    BHV=BHV,
                    K=K,
                    BK=BK,
                    BC=BC,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                )
            _gdn_replayssm_nf_kernel[nf_grid](
                mixed_qkv=mixed_qkv,
                o=out,
                h0=initial_state,
                d_cache=d_cache,
                q_norm=q_norm,
                k_norm=k_norm,
                wq_in=wq,
                wk_in=wk,
                td_in=td,
                alpha_in=alpha_b,
                beta_in=beta_b,
                cur_kq_in=cur_kq,
                ssm_state_indices=ssm_state_indices,
                buf_state_indices=buf_idx_t,
                write_pos=write_pos,
                is_flush=is_flush,
                B_batch=B,
                num_v_tiles=num_v_tiles,
                stride_mixed_qkv_tok=mixed_qkv.stride(0),
                stride_state_slot=s_slot,
                stride_state_head=s_head,
                stride_state_v=s_v,
                stride_state_k=s_k,
                stride_indices_seq=ssm_state_indices.stride(0),
                stride_d_slot=d_cache.stride(0),
                H=H,
                HV=HV,
                K=K,
                V=V,
                BV=BV,
                BC=BC,
                NK=nk,
                BKT=BKT,
                MAX_CACHE_LEN=max_cache_len,
                NULL_BLOCK_ID=null_block_id,
            )

    if run_fl:
        if use_bmm_now:
            bmm_dtype = d_cache.dtype if d_cache.dtype in (torch.bfloat16, torch.float16) else torch.float32
            d_scaled_buf, d_scaled_t_buf, k_hist_buf, delta_s_buf, delta_s_grp_buf = _get_gdn_replay_fl_scratch(
                mixed_qkv.device, B, H, HV, V, K, BC, bmm_dtype
            )
            BV_prep = triton.next_power_of_2(V)
            use_vec_prep = (
                (RATIO >= 2)
                and (RATIO & (RATIO - 1) == 0)
                and (K == BK)
                and (V == BV_prep)
                and (BC <= 32)
                and (BK <= 128)
            )
            if use_vec_prep:
                if BC <= 16:
                    if H % 4 == 0 and B * (H // 4) >= num_vcores * 2:
                        prep_h_step = 4
                    elif H % 2 == 0 and B * (H // 2) >= num_vcores * 2:
                        prep_h_step = 2
                    else:
                        prep_h_step = 1
                else:
                    prep_h_step = 2 if (H % 2 == 0 and B * (H // 2) >= num_vcores * 2) else 1
                prep_grid = (min(num_vcores, B * (H // prep_h_step)),)
                _gdn_fl_prep_dk_vec_kernel[prep_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    d_cache=d_cache,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    d_scaled_out=d_scaled_buf,
                    k_hist_out=k_hist_buf,
                    td_out=td,
                    alpha_out=alpha_b,
                    beta_out=beta_b,
                    q_norm_out=q_norm,
                    k_norm_out=k_norm,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_indices_seq=buf_idx_t.stride(0),
                    stride_d_slot=d_cache.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    H_STEP=prep_h_step,
                    RATIO=RATIO,
                    K=K,
                    V=V,
                    BK=BK,
                    BV=BV_prep,
                    BC=BC,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                )
            else:
                prep_grid = (min(num_vcores, B * HV),)
                _gdn_fl_prep_dk_kernel[prep_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    d_cache=d_cache,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    d_scaled_out=d_scaled_buf,
                    k_hist_out=k_hist_buf,
                    td_out=td,
                    alpha_out=alpha_b,
                    beta_out=beta_b,
                    q_norm_out=q_norm,
                    k_norm_out=k_norm,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_indices_seq=buf_idx_t.stride(0),
                    stride_d_slot=d_cache.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    K=K,
                    V=V,
                    BK=BK,
                    BV=BV_prep,
                    BC=BC,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                )
            torch.bmm(d_scaled_t_buf, k_hist_buf, out=delta_s_grp_buf)
            fl_bv = min(64, triton.next_power_of_2(V))
            fl_nvt = triton.cdiv(V, fl_bv)
            fl_fin_grid = (min(num_vcores, B * HV * fl_nvt),)
            _gdn_fl_finish_aiv_kernel[fl_fin_grid](
                mixed_qkv=mixed_qkv,
                o=out,
                h0=initial_state,
                ht=initial_state,
                delta_s=delta_s_buf,
                q_norm=q_norm,
                k_norm=k_norm,
                td_in=td,
                alpha_in=alpha_b,
                beta_in=beta_b,
                ssm_state_indices=ssm_state_indices,
                is_flush=is_flush,
                B_batch=B,
                num_v_tiles=fl_nvt,
                stride_mixed_qkv_tok=mixed_qkv.stride(0),
                stride_state_slot=s_slot,
                stride_state_head=s_head,
                stride_state_v=s_v,
                stride_state_k=s_k,
                stride_indices_seq=ssm_state_indices.stride(0),
                H=H,
                HV=HV,
                K=K,
                V=V,
                BK=BK,
                BV=fl_bv,
                NULL_BLOCK_ID=null_block_id,
            )
        else:
            fl_bv = min(64, triton.next_power_of_2(V))
            preload_h0 = initial_state.dtype in (torch.bfloat16, torch.float16)
            use_gqa_fl = (
                (RATIO >= 2)
                and (B * H >= num_vcores * 8)
                and (K == BK)
                and (V % fl_bv == 0)
                and (BK <= 128)
                and (max_cache_len <= 32)
            )
            if use_gqa_fl:
                fl_gqa_grid = (min(num_vcores, B * H),)
                _gdn_replayssm_fl_aiv_gqa_kernel[fl_gqa_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    o=out,
                    h0=initial_state,
                    ht=initial_state,
                    d_cache=d_cache,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    ssm_state_indices=ssm_state_indices,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_state_slot=s_slot,
                    stride_state_head=s_head,
                    stride_state_v=s_v,
                    stride_state_k=s_k,
                    stride_indices_seq=ssm_state_indices.stride(0),
                    stride_d_slot=d_cache.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    RATIO=RATIO,
                    K=K,
                    V=V,
                    BK=BK,
                    BV=fl_bv,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                    PRELOAD_H0=preload_h0,
                )
            else:
                fl_nvt = triton.cdiv(V, fl_bv)
                fl_grid = (min(num_vcores, B * HV * fl_nvt),)
                _gdn_replayssm_fl_aiv_kernel[fl_grid](
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    o=out,
                    h0=initial_state,
                    ht=initial_state,
                    d_cache=d_cache,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    ssm_state_indices=ssm_state_indices,
                    buf_state_indices=buf_idx_t,
                    write_pos=write_pos,
                    is_flush=is_flush,
                    scale=scale,
                    B_batch=B,
                    num_v_tiles=fl_nvt,
                    stride_mixed_qkv_tok=mixed_qkv.stride(0),
                    stride_a_tok=a.stride(0),
                    stride_b_tok=b.stride(0),
                    stride_state_slot=s_slot,
                    stride_state_head=s_head,
                    stride_state_v=s_v,
                    stride_state_k=s_k,
                    stride_indices_seq=ssm_state_indices.stride(0),
                    stride_d_slot=d_cache.stride(0),
                    stride_k_slot=k_cache.stride(0),
                    stride_g_slot=g_cache.stride(0),
                    H=H,
                    HV=HV,
                    K=K,
                    V=V,
                    BK=BK,
                    BV=fl_bv,
                    BC=BC,
                    MAX_CACHE_LEN=max_cache_len,
                    SOFTPLUS_BETA=softplus_beta,
                    SOFTPLUS_THRESHOLD=softplus_threshold,
                    USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                    NULL_BLOCK_ID=null_block_id,
                    PRELOAD_H0=preload_h0,
                )
    return out, initial_state


__all__ = [
    "gdn_replayssm_decode",
]
