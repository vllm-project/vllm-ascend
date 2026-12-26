# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from typing import TYPE_CHECKING

import torch

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

if TYPE_CHECKING:
    from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextKDAPrefillMetadata

KDA_MAX_RECURRENT_TOKENS = 8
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
    *,
    use_upstream_recurrent=False,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    if use_upstream_recurrent:
        # The upstream GLM package imports FLA, which can initialize an NPU
        # context before the worker selects its device during model discovery.
        from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent_kda

        output, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=raw_gate,
            beta=raw_beta,
            initial_state=state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            a_log=a_log,
            g_bias=dt_bias,
            lower_bound=lower_bound,
            compute_gate=True,
            sigmoid_beta=True,
        )
    else:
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


def _prefer_queued_kda_prefill(q, k, v, raw_gate, raw_beta, lower_bound, chunk_indices) -> bool:
    # A direct TileLang launch drains the CANN queue. Keep small batches on that queue.
    chunks = len(chunk_indices) // 2
    return (
        0 < chunks <= _MAX_QUEUED_CHUNKS
        and chunks * q.shape[2] <= _MAX_QUEUED_HEAD_CHUNKS
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and raw_beta.is_contiguous()
        and lower_bound is not None
        and raw_beta.dtype == raw_gate.dtype == q.dtype == torch.bfloat16
        and not torch.npu.is_current_stream_capturing()
    )


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    metadata: "Glm5NextKDAPrefillMetadata",
    a_log,
    dt_bias,
    lower_bound,
    *,
    tilelang_prefill=None,
    output_buffer=None,
):
    """Run TileLang or CANN with the cache group's prepared prefill state."""
    chunk = metadata.chunk
    cu_seqlens_host = chunk.cu_seqlens_host if chunk.cu_seqlens_kern is None else chunk.cu_seqlens_kern
    state_indices = metadata.state_indices
    has_initial_state = metadata.has_initial_state
    has_tilelang = tilelang_prefill is not None and metadata.query_start_loc is not None
    use_queued = has_tilelang and _prefer_queued_kda_prefill(
        q, k, v, raw_gate, raw_beta, lower_bound, chunk.chunk_indices_chunk64_host
    )
    if has_tilelang and not use_queued:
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
            cu_seqlens_host=metadata.offsets or cu_seqlens_host,
            chunk_indices_host=chunk.chunk_indices_chunk64_host,
            cu_tokens=metadata.query_start_loc,
        )
        if output is not None:
            return output

    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    output, final_state = run_chunk_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta if use_queued else raw_beta.float().sigmoid(),
        initial_state,
        cu_seqlens_host,
        chunk.chunk_indices_chunk64_host,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=use_queued,
    )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
