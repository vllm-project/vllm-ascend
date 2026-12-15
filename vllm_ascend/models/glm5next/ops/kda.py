# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

import torch
from fla_npu.ops.ascendc import chunk_kda_fwd

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import KDA_CHUNK_SIZE, run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8
KDA_FUSED_CHUNK_SIZE = 32
_CHUNK32_HEADS = 16
_MAX_QUEUED_CHUNKS = 64
_MAX_QUEUED_HEAD_CHUNKS = 1024


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    output = run_recurrent_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        cu_seqlens,
        state_indices,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        beta_is_preprocessed=False,
        num_accepted_tokens=num_accepted_tokens,
    )
    if output_buffer is not None:
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
    *,
    tilelang_prefill=None,
    prefill_query_start_loc=None,
    output_buffer=None,
    allow_chunk32=False,
):
    """Run TileLang or CANN with the cache group's prepared prefill state."""
    cu_seqlens_host = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    has_tilelang = tilelang_prefill is not None and prefill_query_start_loc is not None
    use_chunk32 = allow_chunk32 and q.shape[2] == _CHUNK32_HEADS and metadata.chunk_indices_chunk32_host is not None
    # A raw-stream TileLang launch drains queued prepare work. Keep small
    # prefills on the CANN queue, counting padded chunks across all sequences.
    chunks = len(metadata.chunk_indices_chunk64_host or ()) // 2
    use_queued = (
        has_tilelang
        and 0 < chunks <= _MAX_QUEUED_CHUNKS
        and chunks * q.shape[2] <= _MAX_QUEUED_HEAD_CHUNKS
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and raw_beta.is_contiguous()
    )
    use_fused_beta = (
        (use_chunk32 or use_queued)
        and lower_bound is not None
        and raw_beta.dtype == raw_gate.dtype == q.dtype == torch.bfloat16
        and not torch.npu.is_current_stream_capturing()
    )
    if has_tilelang and not use_fused_beta:
        output = tilelang_prefill(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state,
            state_indices,
            has_initial_state,
            a_log,
            dt_bias,
            lower_bound,
            output_buffer,
            cu_seqlens_host=cu_seqlens_host,
            chunk_indices_host=metadata.chunk_indices_chunk64_host,
            cu_tokens=prefill_query_start_loc,
        )
        if output is not None:
            return output

    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    if use_fused_beta:
        output, final_state, *_ = chunk_kda_fwd(
            q,
            k,
            v,
            raw_gate.contiguous(),
            raw_beta,
            q.shape[-1] ** -0.5,
            KDA_FUSED_CHUNK_SIZE if use_chunk32 else KDA_CHUNK_SIZE,
            layout="BSND",
            initial_state=initial_state,
            output_final_state=True,
            state_v_first=True,
            cu_seqlens=cu_seqlens_host,
            chunk_indices=metadata.chunk_indices_chunk32_host if use_chunk32 else metadata.chunk_indices_chunk64_host,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=a_log.reshape(-1),
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
    else:
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta.float().sigmoid(),
            initial_state,
            cu_seqlens_host,
            metadata.chunk_indices_chunk64_host,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=True,
        )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
