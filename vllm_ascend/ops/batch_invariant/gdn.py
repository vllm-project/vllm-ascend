# SPDX-License-Identifier: Apache-2.0
"""Recurrent prefill for batch-invariant Gated Delta Networks on Ascend 950."""

import torch
from fla_npu.ops.ascendc import recurrent_gated_delta_rule

from vllm_ascend.attention import gdn
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_


def recurrent_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    has_state: torch.Tensor,
    state: torch.Tensor,
    **fusion_kwargs,
) -> torch.Tensor:
    """Apply the decode recurrence to a packed prefill suffix, including cache hits."""
    rows = query.shape[1]
    if not rows:
        return value
    if starts.numel() != slots.numel() + 1 or slots.numel() != has_state.numel():
        raise ValueError("Expected one state slot and initial-state flag per prefill request")

    # The arch35 recurrent operator expects a leading zero followed by individual
    # lengths, not cumulative offsets. State index zero is reserved for padding.
    lengths = torch.cat((starts[:1], starts.diff())).to(torch.int32)
    if slots.numel() == 1:
        indices = torch.ones(rows, device=starts.device, dtype=torch.int32)
    else:
        tokens = torch.arange(rows, device=starts.device, dtype=starts.dtype)
        indices = torch.bucketize(tokens, starts[1:].contiguous(), right=True, out_int32=True) + 1

    # A physical slot can be recycled after preemption. Only restore it when the
    # scheduler supplies a valid prefix, and never mutate shared prefix pages.
    initial = gather_ssm_states(state, slots, has_state)
    scratch = torch.cat((torch.zeros_like(initial[:1]), initial))
    output = recurrent_gated_delta_rule(
        query.squeeze(0).contiguous(),
        key.squeeze(0).contiguous(),
        value.squeeze(0).contiguous(),
        scratch,
        g=g.squeeze(0).contiguous(),
        beta=beta.squeeze(0).contiguous(),
        scale=key.shape[-1] ** -0.5,
        actual_seq_lengths=lengths,
        ssm_state_indices=indices,
        **fusion_kwargs,
    )
    scatter_ssm_states_(state, slots, scratch[1:])
    return output.unsqueeze(0)


def recurrent_prefill_op(
    layer,
    metadata,
    query,
    key,
    value,
    a,
    b,
    state,
    *,
    recurrent_fusion_kwargs,
    **_native_options,
):
    """Use the active decode kernel's gate/normalization contract on prefill rows only."""
    if recurrent_fusion_kwargs:
        gate, beta = a.unsqueeze(0), b.unsqueeze(0)
    else:
        gate, beta = gdn.DeviceOperator.fused_gdn_gating(layer.A_log, a.contiguous(), b.contiguous(), layer.dt_bias)
        query = gdn.l2norm_fwd(query.contiguous())
        key = gdn.l2norm_fwd(key.contiguous())
    return recurrent_prefill(
        query,
        key,
        value,
        gate,
        beta,
        metadata.prefill_query_start_loc,
        metadata.prefill_state_indices,
        metadata.prefill_has_initial_state,
        state,
        **recurrent_fusion_kwargs,
    )
