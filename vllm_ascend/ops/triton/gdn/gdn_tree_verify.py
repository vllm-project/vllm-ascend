# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Verify a paged GDN draft tree and emit compact replay records on Ascend.

Extends ``gdn_recoverssm_verify`` to arbitrary ragged DFS draft trees specified
by request-relative ``parent`` indices (``parent[0] == -1``,
``0 <= parent[i] < i``). On linear continuations (``parent[i] == i - 1``) the
kernel advances the register-held recurrent state with zero extra reads; on
branch jumps it rebuilds the parent's state from the persistent checkpoint along
its ancestor path using the identical operation order so every branch matches
running its root-to-node path as a chain bit-for-bit.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import (
    RECOVERSSM_LARGE_TILE_MIN_PROGRAMS,
    RECOVERSSM_VALUE_TILE,
    RECOVERSSM_VALUE_TILE_LARGE,
    validate_gdn_state_replay,
)
from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
    validate_tree,
)


@triton.jit
def _gate_decay(
    a_ptr,
    dt_bias,
    neg_A,
    token,
    pid_h,
    stride_a_token,
    stride_a_head,
    softplus_beta,
    softplus_threshold,
):
    x = tl.load(a_ptr + token * stride_a_token + pid_h * stride_a_head).to(tl.float32) + dt_bias
    softplus_x = tl.where(
        softplus_beta * x <= softplus_threshold,
        tl.log(1.0 + tl.exp(softplus_beta * x)) / softplus_beta,
        x,
    )
    return tl.exp(neg_A * softplus_x)


@triton.jit
def _gdn_tree_verify_kernel(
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
    replay_indices_ptr,
    parent_ptr,
    ancestors_ptr,
    depth_ptr,
    out_ptr,
    null_block_id,
    scale,
    softplus_beta,
    softplus_threshold,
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
    TMAX: tl.constexpr,
    DMAX: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    stride_state_block: tl.constexpr = state_strides[0]
    stride_state_head: tl.constexpr = state_strides[1]
    stride_state_v: tl.constexpr = state_strides[2]
    stride_state_k: tl.constexpr = state_strides[3]
    stride_replay_block: tl.constexpr = replay_strides[0]
    stride_replay_head: tl.constexpr = replay_strides[1]
    stride_replay_position: tl.constexpr = replay_strides[2]
    stride_replay_dim: tl.constexpr = replay_strides[3]
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    if bos == eos:
        return
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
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
            tl.store(
                out_ptr + (bos + token_offset) * stride_out_token + pid_h * stride_out_head + offs_v,
                0.0,
                mask_v,
            )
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
    neg_A = -tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    q_start = q_ptr + bos * stride_q_token + key_head * stride_q_head + offs_k
    k_start = k_ptr + bos * stride_k_token + key_head * stride_k_head + offs_k
    qk_other = 0.0 if mask_k is not None else None
    rows = tl.arange(0, TMAX)
    corr_buf = tl.zeros([TMAX, BV], dtype=tl.float32)
    for token_offset in range(query_len):
        token = bos + token_offset
        parent = tl.load(parent_ptr + token).to(tl.int64)
        if token_offset > 0:
            if parent != token_offset - 1:
                # Branch switch: rebuild parent's state from checkpoint along its root-to-parent path.
                state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(
                    tl.float32
                )
                parent_depth = tl.load(depth_ptr + bos + parent)
                for d in range(parent_depth + 1):
                    j = tl.load(ancestors_ptr + (bos + parent) * DMAX + d).to(tl.int64)
                    kj = tl.load(k_start + j * stride_k_token, mask_k, qk_other).to(tl.float32)
                    if USE_QK_L2NORM:
                        kj = kj * tl.rsqrt(tl.sum(kj * kj, axis=0) + 1e-6)
                    decay_j = _gate_decay(
                        a_ptr,
                        dt_bias,
                        neg_A,
                        bos + j,
                        pid_h,
                        stride_a_token,
                        stride_a_head,
                        softplus_beta,
                        softplus_threshold,
                    )
                    corr_j = tl.sum(tl.where(rows[:, None] == j, corr_buf, 0.0), axis=0)
                    decayed_j = state * decay_j
                    state = decayed_j + corr_j[:, None] * kj[None, :]
        q = tl.load(q_start + token_offset * stride_q_token, mask_k, qk_other).to(tl.float32)
        k = tl.load(k_start + token_offset * stride_k_token, mask_k, qk_other).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * stride_v_head + offs_v,
            mask_v,
            0.0 if mask_v is not None else None,
        ).to(tl.float32)
        decay = _gate_decay(
            a_ptr,
            dt_bias,
            neg_A,
            token,
            pid_h,
            stride_a_token,
            stride_a_head,
            softplus_beta,
            softplus_threshold,
        )
        beta = tl.sigmoid(tl.load(b_ptr + token * stride_b_token + pid_h * stride_b_head).to(tl.float32))
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * scale
        normalized_k = k

        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * normalized_k[None, :], axis=1)) * beta
        state = decayed_state + correction[:, None] * normalized_k[None, :]
        out = tl.sum(state * q[None, :], axis=1)
        tl.store(out_ptr + token * stride_out_token + pid_h * stride_out_head + offs_v, out, mask_v)
        corr_buf = tl.where(rows[:, None] == token_offset, correction[None, :], corr_buf)

        record_ptr = (
            replay_ptr
            + replay_idx * stride_replay_block
            + pid_h * stride_replay_head
            + token_offset * stride_replay_position
        )
        tl.store(record_ptr + offs_v * stride_replay_dim, correction, mask_v)
        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, normalized_k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)


def build_comb_schedule(parent_list: list[int]) -> tuple[list[int], list[int]] | None:
    """Build 2-register (s_spine, s_branch) zero-reload schedule for any comb tree or chain.

    Returns `(sched_tok, sched_mode)` of length `len(parent_list)` where:
      - mode 0: advance `s_spine` from `s_spine`
      - mode 1: start side-chain `s_branch` from `s_spine`
      - mode 2: advance `s_branch` from `s_branch`
    Returns `None` if the tree has sub-branches off a side-chain (not a comb tree).
    """
    n = len(parent_list)
    if n == 0:
        return [], []
    if n == 1:
        return [0], [0]
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        p = int(parent_list[i])
        if p < 0 or p >= i:
            return None
        children[p].append(i)
    # Main spine: follow the first child from root 0 (matches comb_tree DFS order)
    spine: list[int] = [0]
    cur = 0
    while children[cur]:
        cur = children[cur][0]
        spine.append(cur)
    spine_set = set(spine)
    sched_tok: list[int] = []
    sched_mode: list[int] = []
    for s_node in spine:
        sched_tok.append(s_node)
        sched_mode.append(0)
        # Emit any side-chains hanging off s_node before advancing s_spine
        for ch in children[s_node]:
            if ch in spine_set:
                continue
            sched_tok.append(ch)
            sched_mode.append(1)
            b_cur = ch
            while children[b_cur]:
                if len(children[b_cur]) > 1:
                    return None  # Sub-branch off a side-chain -> not a comb tree
                b_cur = children[b_cur][0]
                sched_tok.append(b_cur)
                sched_mode.append(2)
    if len(sched_tok) != n:
        return None
    return sched_tok, sched_mode


@triton.jit
def _gdn_comb_fast_kernel(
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
    replay_indices_ptr,
    sched_tok_ptr,
    sched_mode_ptr,
    out_ptr,
    null_block_id,
    scale,
    softplus_beta,
    softplus_threshold,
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
    stride_state_block: tl.constexpr = state_strides[0]
    stride_state_head: tl.constexpr = state_strides[1]
    stride_state_v: tl.constexpr = state_strides[2]
    stride_state_k: tl.constexpr = state_strides[3]
    stride_replay_block: tl.constexpr = replay_strides[0]
    stride_replay_head: tl.constexpr = replay_strides[1]
    stride_replay_position: tl.constexpr = replay_strides[2]
    stride_replay_dim: tl.constexpr = replay_strides[3]
    pid_v = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    if bos == eos:
        return
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = None if K == BK else offs_k < K
    mask_v = None if V % BV == 0 else offs_v < V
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
    s_spine = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    s_branch = s_spine

    key_head = pid_h // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    neg_A = -tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    q_start = q_ptr + bos * stride_q_token + key_head * stride_q_head + offs_k
    k_start = k_ptr + bos * stride_k_token + key_head * stride_k_head + offs_k
    qk_other = 0.0 if mask_k is not None else None

    for step in range(query_len):
        t = tl.load(sched_tok_ptr + bos + step).to(tl.int64)
        mode = tl.load(sched_mode_ptr + bos + step)
        s_in = tl.where(mode == 2, s_branch, s_spine)

        token = bos + t
        q = tl.load(q_start + t * stride_q_token, mask_k, qk_other).to(tl.float32)
        k = tl.load(k_start + t * stride_k_token, mask_k, qk_other).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * stride_v_head + offs_v,
            mask_v,
            0.0 if mask_v is not None else None,
        ).to(tl.float32)
        decay = _gate_decay(
            a_ptr, dt_bias, neg_A, token, pid_h, stride_a_token, stride_a_head, softplus_beta, softplus_threshold
        )
        beta = tl.sigmoid(tl.load(b_ptr + token * stride_b_token + pid_h * stride_b_head).to(tl.float32))
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * scale

        decayed_state = s_in * decay
        correction = (v - tl.sum(decayed_state * k[None, :], axis=1)) * beta
        s_out = decayed_state + correction[:, None] * k[None, :]
        out = tl.sum(s_out * q[None, :], axis=1)
        tl.store(out_ptr + token * stride_out_token + pid_h * stride_out_head + offs_v, out, mask_v)

        record_ptr = (
            replay_ptr + replay_idx * stride_replay_block + pid_h * stride_replay_head + t * stride_replay_position
        )
        tl.store(record_ptr + offs_v * stride_replay_dim, correction, mask_v)
        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)

        if mode == 0:
            s_spine = s_out
        else:
            s_branch = s_out


def gdn_tree_verify(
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
    parent: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
    ancestors: torch.Tensor | None = None,
    depth: torch.Tensor | None = None,
    replay_indices: torch.Tensor | None = None,
    sched_tok: torch.Tensor | None = None,
    sched_mode: torch.Tensor | None = None,
    validate: bool = True,
) -> torch.Tensor:
    """Verify ragged GDN draft trees and emit compact replay records.

    In serving, build ``ancestors`` and ``depth`` once per step via
    ``ancestor_table`` (moved to the device) and pass them with
    ``validate=False`` so no host synchronization occurs per GDN layer and the
    call remains ACL-graph capturable.
    """
    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape:
        raise ValueError("GDN tree verify Q/K must have matching [1,T,HK,K] shapes")
    _, tokens, hk, dk = q.shape
    if v.ndim != 4 or v.shape[:2] != (1, tokens):
        raise ValueError("GDN tree verify V must have shape [1,T,HV,V]")
    hv, dv = v.shape[2:]
    if hk < 1 or hv % hk or spec_query_len < 1:
        raise ValueError("GDN tree verify requires integral GQA and a positive window")
    if a.numel() != tokens * hv or b.numel() != tokens * hv:
        raise ValueError("GDN tree verify gate inputs have incompatible shapes")
    a = a.reshape(tokens, hv)
    b = b.reshape(tokens, hv)
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("GDN tree verify A_log or dt_bias has incompatible shape")
    if softplus_beta <= 0:
        raise ValueError("GDN tree verify softplus_beta must be positive")
    if replay_indices is None:
        replay_indices = state_indices
        validate_gdn_state_replay(checkpoint_state, replay_cache, hv, dv, dk, spec_query_len)
    else:
        if checkpoint_state.ndim != 4 or checkpoint_state.shape[1:] != (hv, dv, dk):
            raise ValueError("GDN tree verify checkpoint_state shape is incompatible")
        if (
            replay_cache.ndim != 4
            or replay_cache.shape[1] != hv
            or replay_cache.shape[2] < spec_query_len
            or replay_cache.shape[3] != dv + dk + 1
        ):
            raise ValueError("GDN tree verify replay_cache shape is incompatible")
        if replay_indices.shape != state_indices.shape:
            raise ValueError("GDN tree verify replay_indices must match state_indices shape")
    rows = state_indices.numel()
    if state_indices.ndim != 1 or query_start_loc.shape != (rows + 1,):
        raise ValueError("GDN tree verify request indices and offsets do not match")
    if parent.shape != (tokens,):
        raise ValueError("GDN tree verify needs one parent index per token")
    if spec_query_len > T_MAX:
        raise ValueError(f"GDN tree verify supports at most {T_MAX} tokens per request")
    if validate or ancestors is None or depth is None:
        parent_cpu, qsl_cpu = parent.cpu(), query_start_loc.cpu()
        if validate:
            validate_tree(parent_cpu, qsl_cpu, t_max=spec_query_len)
        if ancestors is None or depth is None:
            ancestors, depth = ancestor_table(parent_cpu, qsl_cpu, max_depth=D_MAX)
    if ancestors.shape != (tokens, D_MAX) or depth.shape != (tokens,):
        raise ValueError("GDN tree verify ancestors/depth must be [T, D_MAX] and [T]")
    ancestors = ancestors.to(device=q.device, dtype=torch.int32)
    depth = depth.to(device=q.device, dtype=torch.int32)
    parent = parent.to(device=q.device, dtype=torch.int32)
    if scale is None:
        scale = dk**-0.5
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if rows and tokens:
        block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
        if is_950() and block_v < RECOVERSSM_VALUE_TILE_LARGE and rows * hv >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
            block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE_LARGE)
        grid = (triton.cdiv(dv, block_v), hv, rows)
        if sched_tok is not None and sched_mode is not None:
            _gdn_comb_fast_kernel[grid](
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
                replay_indices_ptr=replay_indices,
                sched_tok_ptr=sched_tok,
                sched_mode_ptr=sched_mode,
                out_ptr=out,
                null_block_id=0,
                scale=scale,
                softplus_beta=softplus_beta,
                softplus_threshold=softplus_threshold,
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

        _gdn_tree_verify_kernel[grid](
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
            replay_indices_ptr=replay_indices,
            parent_ptr=parent,
            ancestors_ptr=ancestors,
            depth_ptr=depth,
            out_ptr=out,
            null_block_id=0,
            scale=scale,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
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
            NUM_KEY_HEADS=hk,
            NUM_VALUE_HEADS=hv,
            K=dk,
            V=dv,
            BK=triton.next_power_of_2(dk),
            BV=block_v,
            TMAX=T_MAX,
            DMAX=D_MAX,
            USE_QK_L2NORM=use_qk_l2norm_in_kernel,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
