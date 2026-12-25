# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#
# Lightweight Triton kernels for Ascend A5 (950DT) small-batch decode MoE
# (N = M * top_k <= 512) with MXFP8 activations:
#   1. `fast_moe_init_routing_mxfp8`: replaces `npu_moe_init_routing_v2`
#      (~17-19 us -> ~4.4-7.9 us gather+sort, 100% bit-exact).
#   2. `fast_moe_unpermute`: replaces `npu_moe_token_unpermute` for small-batch
#      decode (M <= 64, EP=0, active on pure TP8 / DP=1 decode).

from __future__ import annotations

import torch
import torch_npu
from vllm.logger import logger
from vllm.triton_utils import tl, triton

_MAX_FAST_PAIRS = 512
_NUM_PROGS = 48
# Ascend 950DT has 64 AIV cores; M <= 64 keeps the 2D unpermute grid within a
# single AIV wave (BLOCK_H=2560 for M < 32, 5120 for 32 <= M <= 64) where
# ACLGraph decode beats native npu_moe_token_unpermute. Larger M falls back.
_MAX_UNPERMUTE_TOKENS = 64
_UNPERMUTE_MIN_BLOCK_H = 1280


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


@triton.jit
def _fast_moe_gather_sort_mxfp8_kernel(
    x_fp8_ptr,  # (M, H // 4) int32  (view of (M, H) float8_e4m3fn)
    x_sf_ptr,  # (M, SF // 4) int32 (view of (M, H // 32) float8_e8m0fnu)
    topk_ids_ptr,  # (N,) int32
    out_fp8_ptr,  # (N, H // 4) int32
    out_sf_ptr,  # (N, SF // 4) int32
    exp_idx_ptr,  # (N,) int32   (expanded_row_idx[orig] = sorted_pos)
    exp_cnt_ptr,  # (E,) int64   (expert_tokens[e] = count)
    n_val,
    e_val,
    MAX_N: tl.constexpr,
    H4: tl.constexpr,
    SF4: tl.constexpr,
    K: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    E_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    j = tl.arange(0, MAX_N)
    j_mask = j < n_val
    ids = tl.load(topk_ids_ptr + j, mask=j_mask, other=2147483647)

    e_offs = pid * E_PER_PROG + tl.arange(0, E_PER_PROG)
    e_mask = e_offs < e_val
    cnt_vec = tl.sum((ids[None, :] == e_offs[:, None]).to(tl.int32), axis=1).to(tl.int64)
    tl.store(exp_cnt_ptr + e_offs, cnt_vec, mask=e_mask)

    h_offs = tl.arange(0, H4)
    sf_offs = tl.arange(0, SF4)
    orig = pid
    while orig < n_val:
        my_e = tl.load(topk_ids_ptr + orig)
        less = (ids < my_e) | ((ids == my_e) & (j < orig))
        pos = tl.sum((less & j_mask).to(tl.int32), axis=0)
        tl.store(exp_idx_ptr + orig, pos)

        tok = orig // K
        row_x = tl.load(x_fp8_ptr + tok * H4 + h_offs)
        tl.store(out_fp8_ptr + pos * H4 + h_offs, row_x)
        row_sf = tl.load(x_sf_ptr + tok * SF4 + sf_offs)
        tl.store(out_sf_ptr + pos * SF4 + sf_offs, row_sf)

        orig += NUM_PROGS


def can_use_fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None,
    active_num: int,
    expert_num: int,
    expert_tokens_num_type: int,
    expert_tokens_num_flag: bool,
    active_expert_range,
    quant_mode: int,
    act_quant_type: torch.dtype | None,
) -> bool:
    if not expert_tokens_num_flag or expert_tokens_num_type != 1:
        return False
    if active_expert_range is None or len(active_expert_range) != 2:
        return False
    if active_expert_range[0] != 0 or active_expert_range[1] != expert_num:
        return False
    if hidden_states.ndim != 2 or topk_ids.ndim != 2:
        return False
    if topk_ids.dtype != torch.int32:
        return False
    if not hidden_states.is_contiguous() or not topk_ids.is_contiguous():
        return False

    m_tokens, hidden_dim = hidden_states.shape
    if topk_ids.shape[0] != m_tokens:
        return False
    top_k = topk_ids.shape[1]
    n_pairs = m_tokens * top_k
    if n_pairs <= 0 or n_pairs > _MAX_FAST_PAIRS or active_num != n_pairs:
        return False
    if hidden_dim <= 0 or (hidden_dim % 128) != 0 or expert_num <= 0:
        return False

    if quant_mode == 3:
        return scale is None and hidden_states.dtype == torch.bfloat16 and act_quant_type in (None, torch.float8_e4m3fn)
    if quant_mode == -1 and scale is not None:
        return (
            hidden_states.dtype == torch.float8_e4m3fn
            and scale.is_contiguous()
            and scale.numel() == m_tokens * (hidden_dim // 32)
            and scale.element_size() == 1
        )
    return False


def fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    expert_num: int,
    quant_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m_tokens, hidden_dim = hidden_states.shape
    top_k = topk_ids.shape[1]
    n_pairs = m_tokens * top_k
    sf_dim = hidden_dim // 32
    h4 = hidden_dim // 4
    sf4 = sf_dim // 4

    if quant_mode == 3:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    else:
        if scale is None:
            raise ValueError("scale is required when quant_mode != 3 in fast_moe_init_routing_mxfp8")
        x_fp8, x_sf = hidden_states, scale

    out_fp8_i32 = torch.empty((n_pairs, h4), dtype=torch.int32, device=hidden_states.device)
    out_sf_i32 = torch.empty((n_pairs, sf4), dtype=torch.int32, device=hidden_states.device)
    exp_idx = torch.empty((n_pairs,), dtype=torch.int32, device=hidden_states.device)
    exp_cnt = torch.empty((expert_num,), dtype=torch.int64, device=hidden_states.device)

    max_n = 64 if n_pairs <= 64 else (128 if n_pairs <= 128 else 512)
    e_per_prog = _next_pow2((expert_num + _NUM_PROGS - 1) // _NUM_PROGS)

    _fast_moe_gather_sort_mxfp8_kernel[(_NUM_PROGS,)](
        x_fp8.view(torch.int32),
        x_sf.view(torch.uint8).reshape(m_tokens, sf_dim).view(torch.int32),
        topk_ids.reshape(-1),
        out_fp8_i32,
        out_sf_i32,
        exp_idx,
        exp_cnt,
        n_pairs,
        expert_num,
        MAX_N=max_n,
        H4=h4,
        SF4=sf4,
        K=top_k,
        NUM_PROGS=_NUM_PROGS,
        E_PER_PROG=e_per_prog,
    )

    out_fp8 = out_fp8_i32.view(torch.uint8).reshape(n_pairs, hidden_dim).view(torch.float8_e4m3fn)
    out_sf = out_sf_i32.view(torch.uint8).reshape(n_pairs, sf_dim).view(torch.float8_e8m0fnu)
    return out_fp8, exp_idx, exp_cnt, out_sf


@triton.jit
def _fast_moe_unpermute_kernel(
    x_ptr,
    row_idx_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_k = pid_m * K
    for k in tl.static_range(K):
        src_row = tl.load(row_idx_ptr + base_k + k)
        w = tl.load(wts_ptr + base_k + k).to(tl.float32)
        v = tl.load(x_ptr + src_row * H + offs_h).to(tl.float32)
        acc += v * w
    tl.store(out_ptr + pid_m * H + offs_h, acc.to(tl.bfloat16))


def can_use_fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None,
) -> bool:
    if probs is None:
        return False
    if (
        permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or permuted_tokens.dtype != torch.bfloat16
        or sorted_indices.dtype != torch.int32
        or probs.dtype != torch.bfloat16
    ):
        return False
    if not (permuted_tokens.is_contiguous() and sorted_indices.is_contiguous() and probs.is_contiguous()):
        return False
    m_tokens, top_k = probs.shape
    n_pairs, hidden_dim = permuted_tokens.shape
    # Fast-path guard only; returning False falls back to npu_moe_token_unpermute.
    if m_tokens <= 0 or m_tokens > _MAX_UNPERMUTE_TOKENS or n_pairs != m_tokens * top_k:
        return False
    if sorted_indices.numel() != n_pairs:
        return False
    # Kernel uses unmasked BLOCK_H (1280/2560/5120) tiles, so H must divide 1280.
    ok = hidden_dim > 0 and (hidden_dim % _UNPERMUTE_MIN_BLOCK_H == 0)
    if ok:
        logger.info_once("[FAST_UNPERMUTE] ENABLED K=%d H=%d", top_k, hidden_dim)
    return ok


def fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    m_tokens, top_k = probs.shape
    hidden_dim = permuted_tokens.shape[1]
    out = torch.empty((m_tokens, hidden_dim), dtype=torch.bfloat16, device=permuted_tokens.device)
    if hidden_dim % 5120 == 0 and m_tokens >= 32:
        bh = 5120
    elif hidden_dim % 2560 == 0:
        bh = 2560
    else:
        bh = 1280
    grid = (m_tokens, hidden_dim // bh)
    _fast_moe_unpermute_kernel[grid](
        permuted_tokens,
        sorted_indices,
        probs,
        out,
        H=hidden_dim,
        K=top_k,
        BLOCK_H=bh,
    )
    return out
