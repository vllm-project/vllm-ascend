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
"""Single-launch multi-layer tree GDN RecoverSSM commit kernel on Ascend.

Extends ``gdn_recoverssm_commit`` to index ``accepted_pos[pid_b, step_idx]``
directly inside the multi-layer commit kernel, committing all GDN layers in a
KV-cache group along arbitrary accepted tree paths in one Triton launch with
zero host syncs, full ``align_mode`` boundary support, compact batch-indexed
``replay_indices``, and bit-for-bit equivalence to ``gdn_recoverssm_commit``
on chains.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import (
    RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES,
    RECOVERSSM_COMMIT_HEAD_TILE,
    RECOVERSSM_COMMIT_UB_HEADROOM_ROWS,
    RECOVERSSM_COMMIT_UB_MATRICES,
    RECOVERSSM_VALUE_TILE,
    _load_gdn_commit_record,
)
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes


@triton.jit
def _accumulate_gdn_tree_commit_step(
    replay_ptr,
    step_idx,
    token_record_pos,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_replay_pos,
    stride_replay_dim,
    boundary_recovery_len,
    need_boundary,
    final_decay,
    final_correction,
    boundary_decay,
    boundary_correction,
    ALIGN_MODE: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    correction, normalized_k, decay = _load_gdn_commit_record(
        record_ptr=replay_ptr + token_record_pos * stride_replay_pos,
        offs_k=offs_k,
        offs_v=offs_v,
        mask_k=mask_k,
        mask_v=mask_v,
        stride_replay_dim=stride_replay_dim,
        K=K,
        V=V,
    )
    weighted_k = normalized_k * final_decay
    final_correction = tl.fma(correction[:, None], weighted_k[None, :], final_correction)
    final_decay *= decay
    if ALIGN_MODE:
        # Compare path step_idx (not tree node index) against boundary_recovery_len.
        if need_boundary & (step_idx < boundary_recovery_len):
            boundary_k = normalized_k * boundary_decay
            boundary_correction = tl.fma(correction[:, None], boundary_k[None, :], boundary_correction)
            boundary_decay *= decay
    return final_decay, final_correction, boundary_decay, boundary_correction


@triton.jit(do_not_specialize=["num_layers"])
def _commit_gdn_tree_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    replay_indices_ptr,
    accepted_pos_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_state_indices,
    stride_acc_b,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    UNROLL_COMMIT: tl.constexpr,
):
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lh = pid // value_tiles
    layer_head_tiles = num_layers * NUM_HEADS
    pid_b = pid_lh // layer_head_tiles
    pid_lh %= layer_head_tiles
    pid_l = pid_lh // NUM_HEADS
    pid_h = pid_lh % NUM_HEADS

    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
    boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
    boundary_and_final_are_same = (boundary_state_idx == final_state_idx) & (boundary_recovery_len == commit_len)
    need_boundary = (boundary_state_idx > null_block_id) & ~boundary_and_final_are_same

    if final_state_idx <= null_block_id:
        return

    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
    state_block_stride = tl.load(state_block_strides_ptr + pid_l)
    state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
    source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head

    replay_base_addr = tl.load(replay_base_addrs_ptr + pid_l)
    replay_block_stride = tl.load(replay_block_strides_ptr + pid_l)
    replay_state_idx = tl.load(replay_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    replay_ptr = replay_base_addr.to(tl.pointer_type(replay_ref_ptr.dtype.element_ty))
    replay_ptr += replay_state_idx * replay_block_stride + pid_h * stride_replay_head

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = None if K == BK else offs_k < K
    mask_v = None if V % BV == 0 else offs_v < V
    if K == BK and V % BV == 0:
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
    state_ptrs = source_state_ptr + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k
    final_decay = tl.full([BK], 1.0, tl.float32)
    final_correction = tl.zeros([BV, BK], tl.float32)
    boundary_decay = tl.full([BK], 1.0, tl.float32)
    boundary_correction = tl.zeros([BV, BK], tl.float32)
    acc_row = accepted_pos_ptr + pid_b * stride_acc_b

    if UNROLL_COMMIT:
        for token_offset in tl.static_range(SPEC_QUERY_LEN):
            if token_offset < commit_len:
                step_idx = commit_len - token_offset - 1
                mask_step = step_idx >= 0
                token_record_pos = tl.load(acc_row + tl.where(mask_step, step_idx, 0), mask=mask_step, other=0).to(
                    tl.int64
                )
                final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_gdn_tree_commit_step(
                    replay_ptr,
                    step_idx,
                    token_record_pos,
                    offs_k,
                    offs_v,
                    mask_k,
                    mask_v,
                    stride_replay_pos,
                    stride_replay_dim,
                    boundary_recovery_len,
                    need_boundary,
                    final_decay,
                    final_correction,
                    boundary_decay,
                    boundary_correction,
                    ALIGN_MODE,
                    K,
                    V,
                )
    else:
        for token_offset in range(tl.minimum(commit_len, SPEC_QUERY_LEN)):
            if token_offset < commit_len:
                step_idx = commit_len - token_offset - 1
                mask_step = step_idx >= 0
                token_record_pos = tl.load(acc_row + tl.where(mask_step, step_idx, 0), mask=mask_step, other=0).to(
                    tl.int64
                )
                final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_gdn_tree_commit_step(
                    replay_ptr,
                    step_idx,
                    token_record_pos,
                    offs_k,
                    offs_v,
                    mask_k,
                    mask_v,
                    stride_replay_pos,
                    stride_replay_dim,
                    boundary_recovery_len,
                    need_boundary,
                    final_decay,
                    final_correction,
                    boundary_decay,
                    boundary_correction,
                    ALIGN_MODE,
                    K,
                    V,
                )
    initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    state = initial_state * final_decay[None, :] + final_correction
    if ALIGN_MODE:
        if need_boundary:
            boundary_ptrs = (
                state_ptr
                + boundary_state_idx * state_block_stride
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
            tl.store(boundary_ptrs, boundary_state, mask=mask_state)

    final_ptrs = (
        state_ptr
        + final_state_idx * state_block_stride
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    tl.store(final_ptrs, state, mask=mask_state)


@triton.jit(do_not_specialize=["num_layers"])
def _commit_gdn_tree_state_grouped_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    replay_indices_ptr,
    accepted_pos_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_head,
    stride_replay_pos,
    stride_replay_dim,
    stride_state_indices,
    stride_acc_b,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    BH: tl.constexpr = 2,
):
    tl.static_assert(K == 128)
    tl.static_assert(V == 128)
    tl.static_assert(BK == 128)
    tl.static_assert(BV <= 64)
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lh = pid // value_tiles
    layer_head_tiles = num_layers * (NUM_HEADS // BH)
    pid_b = pid_lh // layer_head_tiles
    pid_lh %= layer_head_tiles
    tl.static_assert(NUM_HEADS % BH == 0)
    pid_l = pid_lh // (NUM_HEADS // BH)
    pid_h = pid_lh % (NUM_HEADS // BH) * BH + tl.arange(0, BH)
    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    if final_state_idx <= null_block_id:
        return
    if ALIGN_MODE:
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        boundary_and_final_are_same = (boundary_state_idx == final_state_idx) & (boundary_recovery_len == commit_len)
        need_boundary = (boundary_state_idx > null_block_id) & ~boundary_and_final_are_same
    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
    state_block_stride = tl.load(state_block_strides_ptr + pid_l)
    state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
    source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head
    replay_base_addr = tl.load(replay_base_addrs_ptr + pid_l)
    replay_block_stride = tl.load(replay_block_strides_ptr + pid_l)
    replay_state_idx = tl.load(replay_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    replay_ptr = replay_base_addr.to(tl.pointer_type(replay_ref_ptr.dtype.element_ty))
    replay_ptr += replay_state_idx * replay_block_stride + pid_h * stride_replay_head

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = None if K == BK else offs_k < K
    mask_v = None if V % BV == 0 else offs_v < V
    if K == BK and V % BV == 0:
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
    if mask_state is not None:
        mask_state = tl.broadcast_to(mask_state[None, :, :], (BH, BV, BK))
    if mask_k is not None:
        mask_k = tl.broadcast_to(mask_k[None, :], (BH, BK))
    if mask_v is not None:
        mask_v = tl.broadcast_to(mask_v[None, :], (BH, BV))
    state_ptrs = (
        source_state_ptr[:, None, None]
        + offs_v[None, :, None] * stride_state_v
        + offs_k[None, None, :] * stride_state_k
    )
    final_decay = tl.full([BH, BK], 1.0, tl.float32)
    final_correction = tl.zeros([BH, BV, BK], tl.float32)
    if ALIGN_MODE:
        boundary_decay = tl.full([BH, BK], 1.0, tl.float32)
        boundary_correction = tl.zeros([BH, BV, BK], tl.float32)
    acc_row = accepted_pos_ptr + pid_b * stride_acc_b

    for token_offset in range(tl.minimum(commit_len, SPEC_QUERY_LEN)):
        step_idx = commit_len - token_offset - 1
        token_record_pos = tl.load(acc_row + step_idx).to(tl.int64)
        record_ptr = replay_ptr + token_record_pos * stride_replay_pos
        correction, normalized_k, decay = _load_gdn_commit_record(
            record_ptr=record_ptr[:, None],
            offs_k=offs_k[None, :],
            offs_v=offs_v[None, :],
            mask_k=mask_k,
            mask_v=mask_v,
            stride_replay_dim=stride_replay_dim,
            K=K,
            V=V,
        )
        weighted_k = normalized_k * final_decay
        final_correction = tl.fma(correction[:, :, None], weighted_k[:, None, :], final_correction)
        final_decay *= decay
        if ALIGN_MODE:
            if need_boundary & (step_idx < boundary_recovery_len):
                boundary_k = normalized_k * boundary_decay
                boundary_correction = tl.fma(correction[:, :, None], boundary_k[:, None, :], boundary_correction)
                boundary_decay *= decay
    initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    state = initial_state * final_decay[:, None, :] + final_correction
    if ALIGN_MODE:
        if need_boundary:
            boundary_ptrs = (
                state_ptr
                + boundary_state_idx * state_block_stride
                + pid_h[:, None, None] * stride_state_head
                + offs_v[None, :, None] * stride_state_v
                + offs_k[None, None, :] * stride_state_k
            )
            boundary_state = initial_state * boundary_decay[:, None, :] + boundary_correction
            tl.store(boundary_ptrs, boundary_state, mask=mask_state)
    final_ptrs = (
        state_ptr
        + final_state_idx * state_block_stride
        + pid_h[:, None, None] * stride_state_head
        + offs_v[None, :, None] * stride_state_v
        + offs_k[None, None, :] * stride_state_k
    )
    tl.store(final_ptrs, state, mask=mask_state)


def gdn_tree_commit(
    state: torch.Tensor,
    replay: torch.Tensor,
    state_commit_cache_address_stride_table: torch.Tensor,
    state_indices: torch.Tensor,
    accepted_pos: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    spec_query_len: int,
    align_mode: bool,
    replay_indices: torch.Tensor | None = None,
) -> None:
    """Single-launch multi-layer tree GDN commit."""
    if state.ndim != 4 or replay.ndim != 4:
        raise ValueError("GDN tree commit requires 4D state and replay tensors")
    if state_commit_cache_address_stride_table.ndim != 3 or state_commit_cache_address_stride_table.shape[:2] != (2, 2):
        raise ValueError("state_commit_cache_address_stride_table must have shape [2, 2, num_layers]")
    state_commit_cache_address_stride_table = state_commit_cache_address_stride_table.contiguous()
    if spec_query_len < 1:
        raise ValueError(f"spec_query_len must be >= 1, got {spec_query_len}")
    if replay_indices is None:
        replay_indices = state_indices
    batch = state_indices.numel()
    num_layers = state_commit_cache_address_stride_table.shape[2]
    if accepted_pos.ndim != 2 or accepted_pos.shape[0] != batch:
        raise ValueError("accepted_pos must have shape [batch, max_depth]")
    if commit_lens.shape != (batch,) or final_state_indices.shape != (batch,):
        raise ValueError("commit_lens and final_state_indices must have shape [batch]")
    if replay_indices.shape != state_indices.shape:
        raise ValueError("replay_indices must match state_indices shape")
    if batch == 0 or num_layers == 0:
        return

    _, hv, dv, dk = state.shape
    block_k = triton.next_power_of_2(dk)
    matrix_element_size = replay.element_size()
    is_a5 = is_950()
    grouped = is_a5 and dk == dv == 128 and hv >= 2 and hv % RECOVERSSM_COMMIT_HEAD_TILE == 0
    value_tile = RECOVERSSM_VALUE_TILE
    if grouped:
        head_groups = hv // RECOVERSSM_COMMIT_HEAD_TILE
        commit_kernel = _commit_gdn_tree_state_grouped_kernel
        options: dict[str, object] = {}
    else:
        if is_a5 and not align_mode:
            value_tile *= 2
        head_groups = hv
        commit_kernel = _commit_gdn_tree_state_kernel
        options = {"UNROLL_COMMIT": is_a5}

    ub_matrices = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES if align_mode else RECOVERSSM_COMMIT_UB_MATRICES
    bytes_per_row = ub_matrices * block_k * matrix_element_size
    if grouped:
        bytes_per_row *= RECOVERSSM_COMMIT_HEAD_TILE
    max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
    value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
    block_v = min(triton.next_power_of_2(dv), value_tile)
    grid = (triton.cdiv(dv, block_v) * num_layers * head_groups * batch,)
    commit_kernel[grid](
        state_ref_ptr=state,
        state_base_addrs_ptr=state_commit_cache_address_stride_table[0, 0],
        state_block_strides_ptr=state_commit_cache_address_stride_table[0, 1],
        replay_ref_ptr=replay,
        replay_base_addrs_ptr=state_commit_cache_address_stride_table[1, 0],
        replay_block_strides_ptr=state_commit_cache_address_stride_table[1, 1],
        state_indices_ptr=state_indices,
        replay_indices_ptr=replay_indices,
        accepted_pos_ptr=accepted_pos,
        commit_lens_ptr=commit_lens,
        final_state_indices_ptr=final_state_indices,
        boundary_state_indices_ptr=boundary_state_indices,
        boundary_recovery_lens_ptr=boundary_recovery_lens,
        null_block_id=0,
        stride_state_head=state.stride(1),
        stride_state_v=state.stride(2),
        stride_state_k=state.stride(3),
        stride_replay_head=replay.stride(1),
        stride_replay_pos=replay.stride(2),
        stride_replay_dim=replay.stride(3),
        stride_state_indices=state_indices.stride(0),
        stride_acc_b=accepted_pos.stride(0),
        num_layers=num_layers,
        K=dk,
        V=dv,
        BK=block_k,
        BV=block_v,
        NUM_HEADS=hv,
        ALIGN_MODE=align_mode,
        SPEC_QUERY_LEN=spec_query_len,
        num_warps=4,
        enable_fp_fusion=False,
        **options,
    )
