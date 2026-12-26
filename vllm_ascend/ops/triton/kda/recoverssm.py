# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend RecoverSSM verify and batched accepted-state recovery.

Adapted from vLLM c4df37dfcc. Preserve its paged-cache strides and public
verify/commit contracts. Nonzero Q/K vectors are normalized to unit L2 norm.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.kda_recoverssm import KDARecoverSSMCommitContext
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace, launch_kda_chunked_verify
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num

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
    decay_cache_ptr,
    normalized_key_cache_ptr,
    SPEC_QUERY_LEN: tl.constexpr = 0,
):
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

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
            + pid_b * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            record = (pid_b * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
            tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
            tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + pid_b * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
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
            + pid_b * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            record = (pid_b * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
            tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
            tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + pid_b * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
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
    VERIFY_RECORD_DTYPE: tl.constexpr,
    batch=None,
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
    offset = 0
    while offset < count:
        # Spread each request's layers, heads and value tiles over the vector cores.
        pid = program + offset * step
        offset += 1
        pid_v = pid % value_tiles
        pid_lh = pid // value_tiles
        request_layer = pid_lh // NUM_HEADS
        pid_b = request_layer // num_layers
        pid_l = request_layer % num_layers
        pid_h = pid_lh % NUM_HEADS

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
            correction_cache_ptr += pid_b * correction_cache_block_stride + pid_h * stride_correction_cache_head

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
            decay_base_addr = tl.load(decay_base_addrs_ptr + pid_l).to(tl.pointer_type(VERIFY_RECORD_DTYPE))
            decay_ptr = decay_base_addr + (pid_b * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
            final_decay = tl.full([BK], 1.0, tl.float32)
            final_correction = tl.zeros([BV, BK], tl.float32)
            boundary_decay = tl.full([BK], 1.0, tl.float32)
            boundary_correction = tl.zeros([BV, BK], tl.float32)

            key_base_addr = tl.load(normalized_key_base_addrs_ptr + pid_l).to(tl.pointer_type(VERIFY_RECORD_DTYPE))
            normalized_key_ptr = key_base_addr + (pid_b * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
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
        elif batch is not None and ALIGN_MODE:
            # All tiles of this request share the plan. Resume at this core's first tile past the request.
            offset = tl.cdiv((pid_b + 1) * tiles_per_request - program, step)


def allocate_kda_decay_cache(key_gate: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty((*key_gate.shape[:-1], key_gate.size(-1) // 2), device=key_gate.device, dtype=dtype)


def allocate_kda_verify_caches(
    key_gate: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor]:
    decay = allocate_kda_decay_cache(key_gate, dtype=dtype)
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
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    chunked_workspace: KDAChunkedVerifyWorkspace | None = None,
) -> torch.Tensor:
    """Verify a KDA speculative window without modifying its checkpoint."""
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
    if decay_cache.dtype not in (torch.bfloat16, torch.float32) or normalized_key_cache.dtype != decay_cache.dtype:
        raise ValueError("KDA RecoverSSM decay and normalized key buffers must share a bfloat16 or float32 dtype")
    # Verify and commit both index the record buffers as dense [R, H, Q, K].
    expected_record_shape = (record_capacity, num_heads, spec_query_len, key_dim)
    for name, record_cache in (("decay", decay_cache), ("normalized key", normalized_key_cache)):
        if record_cache.shape != expected_record_shape:
            raise ValueError(f"KDA RecoverSSM {name} buffer needs shape {expected_record_shape}")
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
    ):
        raise ValueError("KDA RecoverSSM inputs must be on the same device")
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
        decay_cache_ptr=decay_cache,
        normalized_key_cache_ptr=normalized_key_cache,
        num_warps=4,
        num_stages=2,
    )
    return out


def commit_kda_state(
    context: KDARecoverSSMCommitContext,
    state_indices: torch.Tensor,
    lengths: torch.Tensor,
    *,
    boundary: bool,
) -> None:
    """Update the selected rows, optionally writing a snapshot at the block boundary."""
    batch = state_indices.shape[0]
    num_layers = len(context.checkpoints)
    state_ref = context.checkpoints[0]
    correction_ref = context.correction_caches[0]
    _, num_heads, value_dim, key_dim = state_ref.shape
    block_k = triton.next_power_of_2(key_dim)
    is_a5 = is_950()
    matrices = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES if boundary else RECOVERSSM_COMMIT_UB_MATRICES
    bytes_per_row = matrices * block_k * correction_ref.element_size()
    max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
    value_tile = RECOVERSSM_VALUE_TILE_LARGE if is_a5 and not boundary else RECOVERSSM_VALUE_TILE
    block_v = min(triton.next_power_of_2(value_dim), value_tile, 1 << (max_rows.bit_length() - 1))
    grid = (get_vectorcore_num(),) if is_a5 else (triton.cdiv(value_dim, block_v) * num_layers * num_heads * batch,)
    options = {"batch": batch} if is_a5 else {}
    _commit_kda_state_kernel[grid](
        state_ref,
        context.state_base_addrs,
        context.state_block_strides,
        correction_ref,
        context.correction_cache_base_addrs,
        context.correction_cache_block_strides,
        state_indices,
        lengths,
        context.final_state_indices,
        context.boundary_state_indices,
        context.boundary_recovery_lens,
        NULL_BLOCK_ID,
        state_ref.stride(1),
        state_ref.stride(2),
        state_ref.stride(3),
        correction_ref.stride(1),
        correction_ref.stride(2),
        correction_ref.stride(3),
        state_indices.stride(0),
        num_layers,
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        NUM_HEADS=num_heads,
        decay_base_addrs_ptr=context.decay_base_addrs,
        normalized_key_base_addrs_ptr=context.normalized_key_base_addrs,
        VERIFY_RECORD_DTYPE=tl.float32 if context.decay_caches[0].dtype == torch.float32 else tl.bfloat16,
        SPEC_QUERY_LEN=context.spec_query_len,
        num_warps=4,
        num_stages=1 if is_a5 and not boundary else 2,
        ALIGN_MODE=boundary,
        **options,
    )


__all__ = [
    "KDARecoverSSMCommitContext",
    "allocate_kda_decay_cache",
    "allocate_kda_verify_caches",
    "commit_kda_state",
    "kda_recoverssm_verify",
]
