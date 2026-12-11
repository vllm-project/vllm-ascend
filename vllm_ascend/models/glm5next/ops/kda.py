# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

import torch

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8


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
):
    """Run direct-state TileLang when warmed, otherwise use native CANN."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    cu_seqlens_host = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    if tilelang_prefill is not None:
        cu_tokens = prefill_query_start_loc
        if metadata.cu_seqlens_kern is not None:
            # The chunk metadata is shared across layers in this batch.
            cu_tokens = getattr(metadata, "tilelang_compact_query_start_loc", None)
            if cu_tokens is None:
                cu_tokens = torch.tensor(cu_seqlens_host, dtype=torch.int32, device="cpu").to(
                    device=q.device, non_blocking=True
                )
                metadata.tilelang_compact_query_start_loc = cu_tokens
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
            cu_tokens=cu_tokens,
        )
        if output is not None:
            return output

    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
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
