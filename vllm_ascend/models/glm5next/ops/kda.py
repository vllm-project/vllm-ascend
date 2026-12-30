# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8
KDA_MAX_RECURRENT_PREFILL_TOKENS = 8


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
    query_start_loc=None,
):
    """Run prefill with CPU chunk descriptors prepared by the GDN builder."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    # Short prefills (<= 8 token rows) incur high launch and descriptor overhead
    # in AscendC chunk_kda_fwd on Atlas A3, while AscendC recurrent_kda fits in
    # a single A3 TOKEN_WINDOW = 8 pass (~2.5x faster kernel, 12-26% lower
    # end-to-end chunk_kda latency on Atlas A3) and agrees with chunk_kda within
    # BF16 tolerance on both outputs and scattered final states.
    # run_recurrent_kda routes strictly to AscendC recurrent_kda (not Triton),
    # which accepts ssm_state_indices=None with inplace_final_state=True and
    # output_final_state=False when state is a contiguous per-sequence scratch
    # tensor (initial_state.shape[0] == query_start_loc.numel() - 1), updating
    # initial_state[batch_idx] in place before scattering back to the pool.
    # Compacted batches retain the chunk path because their state rows no longer
    # match the uncompressed query_start_loc offsets. Keep the speculative
    # rollback limit separate.
    # TODO: Remove this short-prefill branch once AscendC chunk_kda_fwd matches
    # recurrent_kda latency for <= 8 token prefills.
    if (
        query_start_loc is not None
        and metadata.keep_meta is None
        and 0 < q.shape[1] <= KDA_MAX_RECURRENT_PREFILL_TOKENS
    ):
        output = run_recurrent_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            initial_state,
            query_start_loc,
            None,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            beta_is_preprocessed=False,
        )
        output[:, cu_seqlens[-1] :].zero_()
        final_state = initial_state
    else:
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta.float().sigmoid(),
            initial_state,
            cu_seqlens,
            metadata.chunk_indices_chunk64_host,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=True,
        )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
