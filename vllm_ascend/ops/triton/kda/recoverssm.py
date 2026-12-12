# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend RecoverSSM verify and batched accepted-state recovery.

Adapted from vLLM c4df37dfcc. Preserve its paged-cache strides and public
verify/commit contracts. Nonzero Q/K vectors are normalized to unit L2 norm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
import weakref

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace, launch_kda_chunked_verify
from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state
from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num, init_device_properties_triton

# Conservative UB budgets in BV x BK FP32 matrix equivalents. Boundary recovery
# includes final/boundary accumulators and merge temporaries; these estimates
# are not compiler-reported live-buffer counts.
RECOVERSSM_COMMIT_UB_MATRICES = 2
RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES = 6
# Reserve tile rows for FP32 vectors and other temporary workspace.
RECOVERSSM_COMMIT_UB_HEADROOM_ROWS = 2
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96

# Deferred-replay batch threshold, tuned in place: at or above it the commit
# defers each row's accepted tokens into the next verify's in-kernel fold.
_DEFERRED_REPLAY_BATCH_THRESHOLD = 32

# The reverse replay map stores record slots, where 0 is valid. NULL_BLOCK_ID
# cannot be its empty marker: upstream defines it as 0 for the state caches.
_NO_REPLAY_SLOT = -1


# Live deferral contexts; the verify wrapper looks its staged plan up here.
_deferred_replay_contexts: list["KDARecoverSSMCommitContext"] = []


def _layer_ref(layer: Any) -> Any:
    """Weak ref for the layer registry, or the layer itself when it cannot be
    weakly referenced (the op unit tests build layers as ``SimpleNamespace``).
    A serving layer is an ``nn.Module``, which supports weak references, so
    production never takes the fallback and a retired layer stays collectable."""
    try:
        return weakref.ref(layer)
    except TypeError:
        return layer


def _find_replay_context(
    checkpoint_state: torch.Tensor,
) -> "KDARecoverSSMCommitContext | None":
    """The context whose layers own ``checkpoint_state``, if any."""
    for context in _deferred_replay_contexts:
        if any(checkpoint_state is checkpoint for checkpoint in context.checkpoints):
            return context
    return None


@triton.jit
def _kda_inverse_norm(norm_square):
    norm_square = tl.where(norm_square > 0.0, norm_square, 1.0)
    tl.static_assert(norm_square.dtype == tl.float32)
    return tl.rsqrt(norm_square)


@triton.jit
def _kda_l2_normalize(vector):
    return vector * _kda_inverse_norm(tl.sum(vector * vector))


@triton.jit
def _kda_gate(
    raw_g,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    gate_input = raw_g + dt_bias
    if USE_LOWER_BOUND:
        scaled_gate = A * gate_input
        tl.static_assert(scaled_gate.dtype == tl.float32)
        return lower_bound * tl.sigmoid(scaled_gate)
    tl.static_assert(gate_input.dtype == tl.float32)
    softplus_input = 1.0 + tl.exp(gate_input)
    tl.static_assert(softplus_input.dtype == tl.float32)
    log_softplus = tl.log(softplus_input)
    softplus_gate = tl.where(
        gate_input > 20.0,
        gate_input,
        log_softplus,
    )
    return -A * softplus_gate


@triton.heuristics(
    {
        "HAS_RECORD_INDICES": lambda args: args["record_indices_ptr"] is not None,
        "HAS_REPLAY": lambda args: args["replay_commit_lens_ptr"] is not None,
    },
)
@triton.jit
def _kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    record_indices_ptr,
    replay_commit_lens_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_block,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_block,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_RECORD_INDICES: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    UNROLL_REPLAY: tl.constexpr,
    decay_cache_ptr,
    normalized_key_cache_ptr,
    SPEC_QUERY_LEN: tl.constexpr = 0,
):
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    # With record_indices, records are indexed by record slot rather than by
    # batch position, so a request's records survive batch-order changes
    # between steps.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    # The record row defaults to the request's batch row (the records pool is
    # sized and indexed like the stock verify's); record_indices overrides it
    # with the request's record slot (no scratch row: padding rows are -1).
    record_row = pid_b.to(tl.int64)
    if HAS_RECORD_INDICES:
        record_row = tl.load(record_indices_ptr + pid_b).to(tl.int64)
        if record_row < 0:
            return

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
            tl.store(
                out_ptr + (bos + token_offset) * stride_out_token + pid_h * V + offs_v,
                tl.zeros([BV], dtype=tl.float32),
                mask=mask_v,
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
    a_log = tl.load(A_log_ptr + pid_h).to(tl.float32)
    tl.static_assert(a_log.dtype == tl.float32)
    A = tl.exp(a_log)

    # token_offset < query_len always holds inside range(query_len); the
    # token_valid masks and the tl.where state select are redundant and dropped.
    dt_bias = tl.load(
        dt_bias_ptr + pid_h * K + offs_k,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)

    # Fused replay: fold the previous step's accepted tokens into the
    # checkpoint before this verify advances it. The state is already in
    # registers, so the replay reuses this load instead of a separate commit
    # kernel's load + launch; the folded state is written back in place so the
    # next step (which passes no replay) reads it. The state load above stays
    # a single top-level site: splitting it per branch makes the Ascend
    # compiler allocate a separate multi-buffered UB slot per site and
    # overflow the 248 KiB A5 budget.
    if HAS_REPLAY:
        commit_len = tl.load(replay_commit_lens_ptr + pid_b)
        if commit_len > 0:
            replay_correction_ptr = (
                correction_cache_ptr
                + record_row * stride_correction_block
                + pid_h * stride_correction_head
            )
            # The fused replay consumes the same cached decay and normalized
            # keys the commit kernel reads, so it skips the per-token
            # normalization and gate recomputation.
            replay_decay_ptr = decay_cache_ptr + (
                (record_row * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN * K
            )
            replay_normalized_key_ptr = normalized_key_cache_ptr + (
                (record_row * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN * K
            )
            final_decay = tl.full([BK], 1.0, tl.float32)
            final_correction = tl.zeros([BV, BK], tl.float32)
            # The in-place replay writes no boundary snapshot, so full
            # BV x BK placeholders would hold a whole UB matrix for values
            # that are only passed through.
            pass_decay = tl.full([1], 1.0, tl.float32)
            pass_correction = tl.zeros([1, 1], tl.float32)
            # The unrolled form trades code footprint and compile-time
            # resource for a dropped dynamic loop bound; the env knob A/Bs
            # the two without a code flip.
            if UNROLL_REPLAY:
                for reverse_offset in tl.static_range(SPEC_QUERY_LEN):
                    if reverse_offset < commit_len:
                        final_decay, final_correction, _, _ = _accumulate_kda_commit_step(
                            replay_correction_ptr,
                            commit_len - reverse_offset - 1,
                            offs_k,
                            offs_v,
                            mask_k,
                            mask_v,
                            stride_correction_pos,
                            stride_correction_dim,
                            0,
                            final_decay,
                            final_correction,
                            pass_decay,
                            pass_correction,
                            K,
                            False,
                            replay_decay_ptr,
                            replay_normalized_key_ptr,
                        )
            else:
                for reverse_offset in range(0, tl.minimum(commit_len, SPEC_QUERY_LEN)):
                    final_decay, final_correction, _, _ = _accumulate_kda_commit_step(
                        replay_correction_ptr,
                        commit_len - reverse_offset - 1,
                        offs_k,
                        offs_v,
                        mask_k,
                        mask_v,
                        stride_correction_pos,
                        stride_correction_dim,
                        0,
                        final_decay,
                        final_correction,
                        pass_decay,
                        pass_correction,
                        K,
                        False,
                        replay_decay_ptr,
                        replay_normalized_key_ptr,
                    )
            state = state * final_decay[None, :] + final_correction
            final_ptrs = (
                state_ptr
                + state_idx * stride_state_block
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            tl.store(final_ptrs, state, mask=mask_state)

    for token_offset in range(tl.maximum(query_len - 1, 0)):
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        state = state * decay[None, :] + correction[:, None] * normalized_k[None, :]
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + record_row * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            record = (record_row * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
            tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
            tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + record_row * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )
    if query_len > 0:
        token_offset = query_len - 1
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + record_row * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            record = (record_row * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
            tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
            tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + record_row * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )


@triton.jit
def _accumulate_kda_commit_step(
    correction_cache_ptr,
    token_offset,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    boundary_recovery_len,
    final_decay,
    final_correction,
    boundary_decay,
    boundary_correction,
    K: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    decay_ptr,
    normalized_key_ptr,
):
    correction_ptr = correction_cache_ptr + token_offset * stride_correction_cache_pos
    normalized_k = tl.load(
        normalized_key_ptr + token_offset * K + offs_k,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)
    correction = tl.load(
        correction_ptr + offs_v * stride_correction_cache_dim,
        mask=mask_v,
        other=0.0 if mask_v is not None else None,
    ).to(tl.float32)
    decay = tl.load(
        decay_ptr + token_offset * K + offs_k,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)
    weighted_k = normalized_k * final_decay
    final_correction = tl.fma(correction[:, None], weighted_k[None, :], final_correction)
    final_decay *= decay
    if ALIGN_MODE:
        before_boundary = token_offset < boundary_recovery_len
        boundary_k = normalized_k * boundary_decay
        boundary_correction = tl.where(
            before_boundary,
            tl.fma(correction[:, None], boundary_k[None, :], boundary_correction),
            boundary_correction,
        )
        boundary_decay *= tl.where(before_boundary, decay, 1.0)
    return final_decay, final_correction, boundary_decay, boundary_correction


@triton.jit(do_not_specialize=["num_layers", "batch"])
def _commit_kda_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    correction_cache_ref_ptr,
    correction_cache_base_addrs_ptr,
    correction_cache_block_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_cache_head,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    stride_state_indices,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    decay_base_addrs_ptr,
    normalized_key_base_addrs_ptr,
    batch=None,
    record_rows_ptr=None,
    HAS_RECORD_ROWS: tl.constexpr = False,
):
    program = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    tiles_per_request = num_layers * NUM_HEADS * value_tiles
    if batch is None:
        step = 1
        count = 1
    else:
        step = tl.num_programs(0)
        count = tl.cdiv(batch * tiles_per_request - program, step)
    for offset in range(count):
        # Spread each request's layers, heads and value tiles over the vector cores.
        pid = program + offset * step
        pid_v = pid % value_tiles
        pid_lh = pid // value_tiles
        request_layer = pid_lh // NUM_HEADS
        pid_b = request_layer // num_layers
        pid_l = request_layer % num_layers
        pid_h = pid_lh % NUM_HEADS
        # Records sit at the batch row (stock) or the verify's request slot.
        record_row = pid_b
        if HAS_RECORD_ROWS:
            record_row = tl.load(record_rows_ptr + pid_b).to(tl.int64)

        commit_len = tl.load(commit_lens_ptr + pid_b)
        source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
        final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        if (commit_len > 0) & (source_state_idx > null_block_id) & (final_state_idx > null_block_id):
            state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
            state_block_stride = tl.load(state_block_strides_ptr + pid_l)
            state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
            source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head

            correction_cache_base_addr = tl.load(correction_cache_base_addrs_ptr + pid_l)
            correction_cache_block_stride = tl.load(correction_cache_block_strides_ptr + pid_l)
            correction_cache_ptr = correction_cache_base_addr.to(
                tl.pointer_type(correction_cache_ref_ptr.dtype.element_ty)
            )
            correction_cache_ptr += record_row * correction_cache_block_stride + pid_h * stride_correction_cache_head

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
            decay_base_addr = tl.load(decay_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
            decay_ptr = decay_base_addr + (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
            final_decay = tl.full([BK], 1.0, tl.float32)
            final_correction = tl.zeros([BV, BK], tl.float32)
            boundary_decay = tl.full([BK], 1.0, tl.float32)
            boundary_correction = tl.zeros([BV, BK], tl.float32)

            key_base_addr = tl.load(normalized_key_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
            normalized_key_ptr = key_base_addr + (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
            if batch is not None and not ALIGN_MODE:
                for reverse_offset in tl.static_range(SPEC_QUERY_LEN):
                    if reverse_offset < commit_len:
                        final_decay, final_correction, boundary_decay, boundary_correction = (
                            _accumulate_kda_commit_step(
                                correction_cache_ptr,
                                commit_len - reverse_offset - 1,
                                offs_k,
                                offs_v,
                                mask_k,
                                mask_v,
                                stride_correction_cache_pos,
                                stride_correction_cache_dim,
                                boundary_recovery_len,
                                final_decay,
                                final_correction,
                                boundary_decay,
                                boundary_correction,
                                K,
                                ALIGN_MODE,
                                decay_ptr,
                                normalized_key_ptr,
                            )
                        )
            else:
                for reverse_offset in range(commit_len):
                    final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_kda_commit_step(
                        correction_cache_ptr,
                        commit_len - reverse_offset - 1,
                        offs_k,
                        offs_v,
                        mask_k,
                        mask_v,
                        stride_correction_cache_pos,
                        stride_correction_cache_dim,
                        boundary_recovery_len,
                        final_decay,
                        final_correction,
                        boundary_decay,
                        boundary_correction,
                        K,
                        ALIGN_MODE,
                        decay_ptr,
                        normalized_key_ptr,
                    )
            initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(
                tl.float32
            )
            state = initial_state * final_decay[None, :] + final_correction
            if ALIGN_MODE:
                boundary_ptrs = (
                    state_ptr
                    + boundary_state_idx * state_block_stride
                    + pid_h * stride_state_head
                    + offs_v[:, None] * stride_state_v
                    + offs_k[None, :] * stride_state_k
                )
                boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
                tl.store(
                    boundary_ptrs,
                    boundary_state,
                    mask=(boundary_state_idx > null_block_id)
                    if mask_state is None
                    else mask_state & (boundary_state_idx > null_block_id),
                )

            final_ptrs = (
                state_ptr
                + final_state_idx * state_block_stride
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            tl.store(final_ptrs, state, mask=mask_state)


def allocate_kda_decay_cache(key_gate: torch.Tensor) -> torch.Tensor:
    return torch.empty((*key_gate.shape[:-1], key_gate.size(-1) // 2), device=key_gate.device, dtype=torch.bfloat16)


def allocate_kda_verify_caches(key_gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    decay = allocate_kda_decay_cache(key_gate)
    return decay, torch.empty_like(decay)


def kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    *,
    out: torch.Tensor | None = None,
    record_indices: torch.Tensor | None = None,
    replay_commit_lens: torch.Tensor | None = None,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    chunked_workspace: KDAChunkedVerifyWorkspace | None = None,
) -> torch.Tensor:
    """Verify a KDA speculative window without modifying its checkpoint.

    Request ``b`` writes its verify records to row ``b`` of the records, or to
    row ``record_indices[b]`` when given (records indexed by request slot so
    they survive batch-order changes between steps).

    With ``replay_commit_lens`` (fused path), the kernel first folds the
    previous step's accepted tokens into the checkpoint in place, so no
    separate commit kernel is needed for them.

    Without explicit plan arguments, the wrapper reads the staged buffers of
    the context bound to these caches (persistent tensors the metadata
    builder rewrites in place each step).
    """
    if record_indices is None and replay_commit_lens is None:
        context = _find_replay_context(checkpoint_state)
        if context is not None and context.replay_staged:
            record_indices = context.replay_rows
            replay_commit_lens = context.replay_lens
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("KDA RecoverSSM q must have shape [1, tokens, heads, dim]")
    _, total_tokens, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if k.shape != q.shape or v.shape != (1, total_tokens, num_heads, value_dim):
        raise ValueError("KDA RecoverSSM q, k, and v shapes are incompatible")
    if raw_g.shape != q.shape or raw_beta.shape != (1, total_tokens, num_heads):
        raise ValueError("KDA RecoverSSM gate or beta shape is incompatible")
    if any(tensor.stride()[2:] != (key_dim, 1) for tensor in (q, k, raw_g)):
        raise ValueError("KDA RecoverSSM q, k, and gate heads must be contiguous")
    if v.stride()[2:] != (value_dim, 1) or raw_beta.stride(2) != 1:
        raise ValueError("KDA RecoverSSM v and beta heads must be contiguous")
    if checkpoint_state.shape[1:] != (
        num_heads,
        value_dim,
        key_dim,
    ):
        raise ValueError("KDA RecoverSSM checkpoint shape is incompatible")
    if state_indices.ndim != 1:
        raise ValueError("KDA RecoverSSM state indices must have shape [batch]")
    batch = state_indices.shape[0]
    if query_start_loc.ndim != 1 or query_start_loc.numel() != batch + 1:
        raise ValueError("KDA RecoverSSM query offsets must have shape [batch + 1]")
    if correction_cache.ndim != 4 or correction_cache.shape[0] < batch:
        raise ValueError("KDA RecoverSSM records must cover every speculative request")
    record_capacity = correction_cache.shape[0]
    expected_correction_shape = (
        record_capacity,
        num_heads,
        spec_query_len,
        value_dim,
    )
    if correction_cache.shape != expected_correction_shape:
        raise ValueError(f"KDA RecoverSSM correction buffer needs shape {expected_correction_shape}")
    expected_kg_shape = (record_capacity, num_heads, spec_query_len, 2 * key_dim)
    if kg_cache.shape != expected_kg_shape:
        raise ValueError(f"KDA RecoverSSM key/gate buffer needs shape {expected_kg_shape}")
    if correction_cache.dtype != torch.float32:
        raise ValueError("KDA RecoverSSM correction buffer must use float32")
    if kg_cache.dtype != k.dtype:
        raise ValueError("KDA RecoverSSM key/gate buffer must match activation dtype")
    # Both kernels index the record buffers as dense [R, H, Q, K] and commit
    # reads them as BF16, so a same-shape strided view must be rejected here.
    expected_record_shape = (record_capacity, num_heads, spec_query_len, key_dim)
    for name, record_cache in (("decay", decay_cache), ("normalized key", normalized_key_cache)):
        if record_cache.shape != expected_record_shape or record_cache.dtype != torch.bfloat16:
            raise ValueError(f"KDA RecoverSSM {name} buffer needs bfloat16 shape {expected_record_shape}")
        if not record_cache.is_contiguous():
            raise ValueError(f"KDA RecoverSSM {name} buffer must be contiguous")
    if A_log.shape != (num_heads,) or dt_bias.numel() != num_heads * key_dim:
        raise ValueError("KDA RecoverSSM gate parameters are incompatible")
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        raise ValueError("KDA RecoverSSM gate parameters must be contiguous")
    if total_tokens > batch * spec_query_len:
        raise ValueError("KDA RecoverSSM speculative decode input exceeds its activation capacity")
    if out is None:
        out = torch.empty_like(v)
    if out.shape != v.shape:
        raise ValueError("KDA RecoverSSM output shape is incompatible")
    if out.stride()[2:] != (value_dim, 1):
        raise ValueError("KDA RecoverSSM output heads must be contiguous")
    device = q.device
    if any(
        tensor.device != device
        for tensor in (
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            checkpoint_state,
            correction_cache,
            kg_cache,
            decay_cache,
            normalized_key_cache,
            query_start_loc,
            state_indices,
            out,
        )
    ) or (record_indices is not None and record_indices.device != device):
        raise ValueError("KDA RecoverSSM inputs must be on the same device")
    if replay_commit_lens is not None:
        if replay_commit_lens.device != device:
            raise ValueError("KDA RecoverSSM replay inputs must be on the same device")
        if replay_commit_lens.shape[0] < batch:
            raise ValueError("KDA RecoverSSM replay plan must cover every request")
        if record_indices is None:
            raise ValueError("KDA RecoverSSM replay requires record indices")
        if record_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM record indices must cover every request")
    if total_tokens == 0:
        return out

    if (
        chunked_workspace is not None
        and lower_bound is not None
        and chunked_workspace.supports(q, k, v, checkpoint_state, batch, spec_query_len, lower_bound)
    ):
        launch_kda_chunked_verify(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            checkpoint_state,
            correction_cache,
            kg_cache,
            query_start_loc,
            state_indices,
            out,
            chunked_workspace,
            batch=batch,
            window=spec_query_len,
            decay_cache=decay_cache,
            normalized_key_cache=normalized_key_cache,
        )
        return out

    block_k = triton.next_power_of_2(key_dim)
    # Grid specialization: large tiles halve redundant K-side loads and win once
    # enough programs keep the NPU busy; below that, smaller tiles keep more
    # programs in flight. Measured crossover: 96 programs (batch*heads*V tiles).
    is_a5 = is_950()
    block_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE)
    if is_a5 and block_v < RECOVERSSM_VALUE_TILE_LARGE and batch * num_heads >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
        large_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE_LARGE)
        if batch * num_heads * triton.cdiv(value_dim, large_v) >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
            block_v = large_v
    grid = (triton.cdiv(value_dim, block_v), num_heads, batch)
    _kda_recoverssm_verify_kernel[grid](
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        record_indices,
        replay_commit_lens,
        lower_bound or 0.0,
        NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        correction_cache.stride(0),
        correction_cache.stride(1),
        correction_cache.stride(2),
        correction_cache.stride(3),
        kg_cache.stride(0),
        kg_cache.stride(1),
        kg_cache.stride(2),
        kg_cache.stride(3),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        USE_LOWER_BOUND=lower_bound is not None,
        SPEC_QUERY_LEN=spec_query_len,
        UNROLL_REPLAY=is_a5,
        decay_cache_ptr=decay_cache,
        normalized_key_cache_ptr=normalized_key_cache,
        num_warps=4,
        num_stages=2,
    )
    return out


@dataclass
class KDARecoverSSMCommitContext:
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    checkpoints: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    correction_caches: tuple[torch.Tensor, ...]
    correction_cache_base_addrs: torch.Tensor
    correction_cache_block_strides: torch.Tensor
    decay_caches: tuple[torch.Tensor, ...]
    decay_base_addrs: torch.Tensor
    normalized_key_caches: tuple[torch.Tensor, ...]
    normalized_key_base_addrs: torch.Tensor
    kg_caches: tuple[torch.Tensor, ...]
    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    spec_query_len: int
    conv_dim_stride: int | None
    cache_bindings: tuple[tuple[torch.Tensor, ...], ...]
    # Refs to the bound layers: a rebuilt context supersedes the previous one
    # for the same layer objects, and a context whose layers are gone is
    # dropped instead of pinning their retired device tensors. Each entry is a
    # weakref, or the layer itself when it cannot be weakly referenced.
    layer_refs: tuple[Any, ...]
    # Fused-replay deferral state, staged in place: ``replay_pending`` holds
    # each record slot's accepted count awaiting the next verify's fold; the
    # owner check drops counts a departed request left on a reused slot.
    replay_pending: torch.Tensor
    replay_owner: torch.Tensor
    # Reverse map keyed by checkpoint slot: the record slot that holds the
    # pending count, so a request that changes batch row still finds it.
    replay_owner_slot: torch.Tensor
    replay_rows: torch.Tensor
    replay_lens: torch.Tensor
    replay_eager: torch.Tensor
    replay_row_ids: torch.Tensor
    # True while this step's builder staged a plan.
    replay_staged: bool = False

    def is_bound_to(self, layers: Sequence[Any]) -> bool:
        """Detect cache or scratch-buffer replacement between worker bindings."""
        if len(layers) != len(self.cache_bindings):
            return False
        for index, (layer, caches) in enumerate(zip(layers, self.cache_bindings)):
            if len(layer.kv_cache) != len(caches) or any(a is not b for a, b in zip(layer.kv_cache, caches)):
                return False
            records = layer.recoverssm_records
            if (
                records.correction is not self.correction_caches[index]
                or records.key_gate is not self.kg_caches[index]
                or records.decay_cache is not self.decay_caches[index]
                or records.normalized_key_cache is not self.normalized_key_caches[index]
            ):
                return False
        return True

    def superseded_by(self, new_refs: Sequence[Any]) -> bool:
        """True when a context built for ``new_refs`` replaces this one: the
        bound layers are gone, or they are exactly the same objects.

        ``is_bound_to`` cannot answer this. It compares tensor identity, so a
        rebuilt context whose caches were replaced does not match the old one
        and the old one would stay registered, holding the retired tensors.
        """
        bound = [self._deref(ref) for ref in self.layer_refs]
        if any(layer is None for layer in bound):
            return True
        return len(bound) == len(new_refs) and all(
            old is self._deref(ref) for old, ref in zip(bound, new_refs)
        )

    @staticmethod
    def _deref(ref: Any) -> Any:
        return ref() if callable(ref) else ref

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        backend: Literal["cute", "triton"] = "triton",
    ) -> "KDARecoverSSMCommitContext":
        """Bind layer-owned page views and allocate reusable commit-plan buffers.

        ``backend`` is accepted for signature compatibility with the upstream
        factory on vLLM main, which selects between its CuTe and Triton commit
        kernels. Ascend only implements the Triton plan, so the value is
        ignored.
        """
        del backend
        if not layers:
            raise ValueError("KDA RecoverSSM commit requires at least one layer")
        if any(len(layer.kv_cache) != 2 for layer in layers):
            raise ValueError("KDA RecoverSSM requires convolution and checkpoint caches")
        init_device_properties_triton()

        conv_states = [layer.kv_cache[0] for layer in layers]
        if not is_conv_state_dim_first():
            conv_states = [state.transpose(-1, -2) for state in conv_states]
        checkpoints = [layer.kv_cache[1] for layer in layers]
        correction_caches = [layer.recoverssm_records.correction for layer in layers]
        kg_caches = [layer.recoverssm_records.key_gate for layer in layers]

        state_ref = checkpoints[0]
        if state_ref.ndim != 4:
            raise ValueError("KDA RecoverSSM checkpoint must be four-dimensional")
        num_blocks, num_heads, value_dim, key_dim = state_ref.shape
        for state in checkpoints:
            if (
                state.shape != state_ref.shape
                or state.dtype != state_ref.dtype
                or state.device != state_ref.device
                or state.stride()[1:] != state_ref.stride()[1:]
            ):
                raise ValueError("KDA RecoverSSM layers need matching checkpoint layout")
        correction_ref = correction_caches[0]
        if correction_ref.ndim != 4 or correction_ref.shape[0] < max_num_reqs:
            raise ValueError("KDA RecoverSSM record capacity is smaller than max_num_reqs")
        record_capacity = correction_ref.shape[0]
        expected_correction_shape = (
            record_capacity,
            num_heads,
            spec_query_len,
            value_dim,
        )
        for correction_cache in correction_caches:
            if (
                correction_cache.shape != expected_correction_shape
                or correction_cache.dtype != torch.float32
                or correction_cache.device != state_ref.device
                or correction_cache.stride()[1:] != correction_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM correction buffers need float32 shape {expected_correction_shape}")
        expected_kg_shape = (record_capacity, num_heads, spec_query_len, 2 * key_dim)
        kg_ref = kg_caches[0]
        for kg_cache in kg_caches:
            if (
                kg_cache.shape != expected_kg_shape
                or kg_cache.dtype != kg_ref.dtype
                or kg_cache.device != state_ref.device
                or kg_cache.stride()[1:] != kg_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM key/gate buffers need shape {expected_kg_shape}")

        conv_ref = conv_states[0]
        if conv_ref.ndim != 3:
            raise ValueError("KDA RecoverSSM conv state must be three-dimensional")
        conv_dim, conv_state_len = conv_ref.shape[1:]
        conv_history_len = conv_state_len - spec_query_len + 1
        if conv_history_len <= 0:
            raise ValueError("KDA RecoverSSM conv state is shorter than its window")
        for conv_state in conv_states:
            if (
                conv_state.shape != conv_ref.shape
                or conv_state.dtype != conv_ref.dtype
                or conv_state.device != state_ref.device
                or conv_state.shape[0] != num_blocks
            ):
                raise ValueError("KDA RecoverSSM layers need matching conv state")

        device = state_ref.device

        def _base_addrs(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        def _block_strides(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.stride(0) for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        decay_caches = tuple(layer.recoverssm_records.decay_cache for layer in layers)
        normalized_key_caches = tuple(layer.recoverssm_records.normalized_key_cache for layer in layers)
        # Commit keeps the base addresses captured here and indexes the buffers
        # as dense BF16 [R, H, Q, K], so validate them before the capture.
        expected_record_shape = (record_capacity, num_heads, spec_query_len, key_dim)
        for record_cache in (*decay_caches, *normalized_key_caches):
            if (
                record_cache.shape != expected_record_shape
                or record_cache.dtype != torch.bfloat16
                or record_cache.device != state_ref.device
                or not record_cache.is_contiguous()
            ):
                raise ValueError(
                    f"KDA RecoverSSM record buffers need contiguous bfloat16 shape {expected_record_shape}"
                )
        decay_base_addrs = _base_addrs(decay_caches)
        normalized_key_base_addrs = _base_addrs(normalized_key_caches)

        replay_buffers = dict(
            replay_pending=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
            replay_owner=torch.full((max_num_reqs,), NULL_BLOCK_ID, dtype=torch.int32, device=device),
            # Keyed by checkpoint slot, whose range is the mamba page count,
            # not the request capacity.
            replay_owner_slot=torch.full(
                (state_ref.shape[0],), _NO_REPLAY_SLOT, dtype=torch.int32, device=device
            ),
            replay_rows=torch.arange(max_num_reqs, dtype=torch.int32, device=device),
            replay_lens=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
            replay_eager=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
            replay_row_ids=torch.arange(max_num_reqs, dtype=torch.int32, device=device),
        )

        context = cls(
            decay_caches=decay_caches,
            decay_base_addrs=decay_base_addrs,
            normalized_key_caches=normalized_key_caches,
            normalized_key_base_addrs=normalized_key_base_addrs,
            conv_states=tuple(conv_states),
            conv_state_base_addrs=_base_addrs(conv_states),
            conv_state_block_strides=_block_strides(conv_states),
            conv_state_dim_strides=torch.tensor(
                [state.stride(1) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_state_token_strides=torch.tensor(
                [state.stride(2) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_history_len=conv_history_len,
            checkpoints=tuple(checkpoints),
            state_base_addrs=_base_addrs(checkpoints),
            state_block_strides=_block_strides(checkpoints),
            correction_caches=tuple(correction_caches),
            correction_cache_base_addrs=_base_addrs(correction_caches),
            correction_cache_block_strides=_block_strides(correction_caches),
            kg_caches=tuple(kg_caches),
            commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            state_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            final_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_recovery_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            spec_query_len=spec_query_len,
            conv_dim_stride=(
                conv_ref.stride(1) if all(state.stride(1) == conv_ref.stride(1) for state in conv_states) else None
            ),
            cache_bindings=tuple(tuple(layer.kv_cache) for layer in layers),
            layer_refs=tuple(_layer_ref(layer) for layer in layers),
            **replay_buffers,
        )
        # A context rebuilt for the same layer objects supersedes the previous
        # one whether or not its caches were replaced; a context whose layers
        # are gone is dropped too.
        layers_seq = list(layers)
        new_refs = tuple(_layer_ref(layer) for layer in layers_seq)
        _deferred_replay_contexts[:] = [
            context
            for context in _deferred_replay_contexts
            if not context.superseded_by(new_refs)
        ]
        _deferred_replay_contexts.append(context)
        return context

    def stage_replay(
        self,
        num_spec_decodes: int,
        request_indices: torch.Tensor | None,
        state_indices: torch.Tensor,
        eager: torch.Tensor | None,
    ) -> None:
        """Stage the record slots and replay lens the next verify reads.

        Args:
            num_spec_decodes: this step's speculative rows.
            request_indices: each spec row's request index, used as its record
                slot when it has no pending replay; None on pure speculative
                steps (batch rows are the slots).
            state_indices: each spec row's checkpoint slot; a pending count
                only replays while the same slot still owns it.
            eager: per row (1: fold now, e.g. near a mamba block boundary;
                0: may defer), or None.
        """
        if request_indices is None:
            request_indices = self.replay_row_ids
        self.replay_rows.fill_(-1)
        self.replay_lens.zero_()
        if num_spec_decodes > 0:
            states = state_indices[:num_spec_decodes].to(torch.int64)
            # The pending count lives on the record slot that wrote it. A
            # request that moved to another batch row still owns the same
            # checkpoint slot, so the reverse map finds that record slot
            # wherever the row sits now.
            slots = self.replay_owner_slot[states].to(torch.int64)
            valid = slots != _NO_REPLAY_SLOT
            safe_slots = slots.clamp(min=0)
            owner_ok = valid & (self.replay_owner[safe_slots].to(torch.int64) == states)
            # Rows without a pending replay keep writing records to their own
            # slot; -1 would address the record buffers out of bounds.
            fallback = request_indices[:num_spec_decodes].to(torch.int64)
            self.replay_rows[:num_spec_decodes] = torch.where(owner_ok, safe_slots, fallback).to(torch.int32)
            self.replay_lens[:num_spec_decodes] = torch.where(
                owner_ok, self.replay_pending[safe_slots], torch.zeros_like(self.replay_lens[:num_spec_decodes])
            )
            # Consumed by this step's verify, so no later commit folds them twice.
            self.replay_pending[safe_slots[owner_ok]] = 0
            self.replay_owner_slot[states] = _NO_REPLAY_SLOT
        self.replay_eager.zero_()
        if eager is not None:
            self.replay_eager[:num_spec_decodes].copy_(eager, non_blocking=True)
        self.replay_staged = True

    def clear_request_slots(self, state_indices: torch.Tensor) -> None:
        """Reset the deferred-replay accounting of checkpoints that prefill
        again (a newcomer, resume or recompute): the departed owner's pending
        count must never fold into the fresh state's first verify.

        Keyed by checkpoint slot, because a rebuilt state keeps its slot
        while the request that owned the pending count may be gone.
        """
        states = state_indices.to(torch.int64).clamp(min=0)
        record_slots = self.replay_owner_slot[states].to(torch.int64)
        valid = record_slots != _NO_REPLAY_SLOT
        safe_slots = record_slots.clamp(min=0)
        self.replay_pending[safe_slots[valid]] = 0
        self.replay_owner[safe_slots[valid]] = NULL_BLOCK_ID
        self.replay_owner_slot[states] = _NO_REPLAY_SLOT

    def _gate_deferred_commit(
        self,
        batch: int,
        request_indices: torch.Tensor | None,
        state_indices: torch.Tensor,
        align_mode: bool,
    ) -> None:
        """Route the step's accepted tokens to the pending replay and mask the
        deferred rows' fold (after the convolution consumed the ungated lens).

        A deferred→immediate flip needs no special case: the next verify still
        folds the pending lens, then its commit folds its own.
        """
        if request_indices is None:
            request_indices = self.replay_row_ids
        # Eager rows (near a mamba block boundary) keep the commit path: the
        # fused replay's in-place writes miss the boundary snapshots.
        deferred = self.replay_eager[:batch] == 0
        # The verify wrote this step's records to the staged rows, so the
        # pending count is keyed by that row: a request that replays an older
        # record slot keeps writing there, not to its own request slot.
        if self.replay_staged:
            slots = self.replay_rows[:batch].to(torch.int64)
        else:
            slots = request_indices[:batch].to(torch.int64)
        states = state_indices[:batch].to(torch.int64)
        self.replay_pending[slots] = torch.where(
            deferred, self.commit_lens[:batch], torch.zeros_like(self.commit_lens[:batch])
        )
        self.replay_owner[slots] = state_indices[:batch]
        self.replay_owner_slot[states] = torch.where(
            deferred,
            slots.to(torch.int32),
            torch.full_like(slots.to(torch.int32), _NO_REPLAY_SLOT),
        )
        if align_mode:
            self.state_commit_lens[:batch].masked_fill_(deferred, 0)
            self.boundary_commit_lens[:batch].masked_fill_(deferred, 0)
        else:
            self.commit_lens[:batch].masked_fill_(deferred, 0)

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        """Fold accepted KDA and convolution inputs into every layer."""
        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM commit batch exceeds its plan capacity")
        if query_start_loc.shape[0] != batch + 1:
            raise ValueError("KDA RecoverSSM commit metadata is incompatible")
        if request_indices is not None and request_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM request mapping is too short")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(arg is not None for arg in align_args) and any(arg is None for arg in align_args):
            raise ValueError("KDA RecoverSSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError("KDA RecoverSSM align block size must cover one speculative window")
        if block_table is not None and block_table.ndim != 2:
            raise ValueError("KDA RecoverSSM block table must be two-dimensional")
        device = self.checkpoints[0].device
        if (
            any(
                tensor.device != device
                for tensor in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                )
            )
            or (request_indices is not None and request_indices.device != device)
            or (block_table is not None and block_table.device != device)
            or (num_computed_tokens is not None and num_computed_tokens.device != device)
        ):
            raise ValueError("KDA RecoverSSM commit inputs must be on the same device")

        prepare_commit_plan(
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            self.commit_lens,
            self.state_commit_lens,
            self.boundary_commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            spec_query_len=self.spec_query_len,
            null_block_id=NULL_BLOCK_ID,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
        )
        align_mode = block_table is not None
        # Unstaged steps always take the stock path.
        deferred_mode = self.replay_staged and batch >= _DEFERRED_REPLAY_BATCH_THRESHOLD
        compact_conv_state(
            self.conv_states[0],
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            conv_history_len=self.conv_history_len,
            align_mode=block_table is not None,
            dim_stride=self.conv_dim_stride,
            null_block_id=NULL_BLOCK_ID,
        )
        # After the convolution consumed the ungated lens.
        if deferred_mode:
            self._gate_deferred_commit(batch, request_indices, state_indices, align_mode)

        num_layers = len(self.checkpoints)
        state_ref = self.checkpoints[0]
        correction_ref = self.correction_caches[0]
        assert correction_ref.dtype == torch.float32
        _, num_heads, value_dim, key_dim = state_ref.shape
        block_k = triton.next_power_of_2(key_dim)
        matrix_element_size = correction_ref.element_size()
        is_a5 = is_950()
        # Most aligned decode steps do not cross a cache-block boundary. Recover
        # them without boundary matrices; only crossing requests use the full path.
        # Both kernels select requests on-device, without synchronizing graph replay.
        value_tile = RECOVERSSM_VALUE_TILE * 2 if is_a5 else RECOVERSSM_VALUE_TILE
        bytes_per_row = RECOVERSSM_COMMIT_UB_MATRICES * block_k * matrix_element_size
        max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
        value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
        block_v = min(triton.next_power_of_2(value_dim), value_tile)
        grid = (triton.cdiv(value_dim, block_v) * num_layers * num_heads * batch,)
        commit_prefix_args = (
            state_ref,
            self.state_base_addrs,
            self.state_block_strides,
            correction_ref,
            self.correction_cache_base_addrs,
            self.correction_cache_block_strides,
            state_indices,
        )
        commit_suffix_args = (
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            state_ref.stride(1),
            state_ref.stride(2),
            state_ref.stride(3),
            correction_ref.stride(1),
            correction_ref.stride(2),
            correction_ref.stride(3),
            state_indices.stride(0),
            num_layers,
        )
        commit_meta = dict(
            K=key_dim,
            V=value_dim,
            BK=block_k,
            BV=block_v,
            NUM_HEADS=num_heads,
            decay_base_addrs_ptr=self.decay_base_addrs,
            normalized_key_base_addrs_ptr=self.normalized_key_base_addrs,
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=4,
            num_stages=2,
        )
        ordinary_options = {}
        ordinary_meta = commit_meta
        if is_a5:
            grid = (get_vectorcore_num(),)
            ordinary_options = {"batch": batch}
            ordinary_meta = {**commit_meta, "num_stages": 1}
        fold_lens = self.state_commit_lens if align_mode else self.commit_lens
        # The fold reads the rows the verify wrote (staged slots, or batch rows).
        record_rows = self.replay_rows if self.replay_staged else None
        _commit_kda_state_kernel[grid](
            *commit_prefix_args,
            fold_lens,
            *commit_suffix_args,
            **ordinary_meta,
            ALIGN_MODE=False,
            record_rows_ptr=record_rows,
            HAS_RECORD_ROWS=record_rows is not None,
            **ordinary_options,
        )
        if align_mode:
            # Boundary snapshots need six matrices per head.
            bytes_per_row = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES * block_k * matrix_element_size
            max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
            boundary_tile = min(RECOVERSSM_VALUE_TILE, 1 << (max_rows.bit_length() - 1))
            boundary_block_v = min(triton.next_power_of_2(value_dim), boundary_tile)
            boundary_meta = {**commit_meta, "BV": boundary_block_v}
            boundary_grid = (
                grid if is_a5 else (triton.cdiv(value_dim, boundary_block_v) * num_layers * num_heads * batch,)
            )
            _commit_kda_state_kernel[boundary_grid](
                *commit_prefix_args,
                self.boundary_commit_lens,
                *commit_suffix_args,
                **boundary_meta,
                ALIGN_MODE=True,
                record_rows_ptr=record_rows,
                HAS_RECORD_ROWS=record_rows is not None,
                **ordinary_options,
            )
        self.replay_staged = False


__all__ = [
    "KDARecoverSSMCommitContext",
    "allocate_kda_decay_cache",
    "allocate_kda_verify_caches",
    "kda_recoverssm_verify",
]
