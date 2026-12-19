# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from vllm.logger import logger

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.kda_flashinfer import FLASHINFER_KDA_MAX_TOKENS, chunk_kda_prefill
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
    use_flashinfer=False,
):
    """Run prefill with CPU chunk descriptors prepared by the GDN builder."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    if use_flashinfer and q.shape[1] <= FLASHINFER_KDA_MAX_TOKENS:
        # glm.flash_kda applies sigmoid(beta) and the bounded gate in-kernel,
        # so the raw beta logits are forwarded without the host-side sigmoid.
        output, final_state = chunk_kda_prefill(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            initial_state,
            cu_seqlens,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
        )
    else:
        if use_flashinfer:
            logger.warning_once(
                "glm.flash_kda supports at most %d prefill tokens per step; "
                "this step falls back to the FLA NPU kernel.",
                FLASHINFER_KDA_MAX_TOKENS,
            )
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
