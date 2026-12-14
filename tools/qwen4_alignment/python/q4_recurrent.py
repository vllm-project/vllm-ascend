"""Run the same A5 recurrent GDN across independent prefill requests in one FLA call."""

import torch
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_


def prefill_layout(starts, rows):
    if starts.numel() == 2:
        lengths = starts.to(torch.int32).contiguous()
        indices = torch.ones(rows, dtype=torch.int32, device=starts.device)
    else:
        lengths = torch.cat((starts[:1], starts[1:] - starts[:-1])).to(torch.int32).contiguous()
        sequence = torch.arange(rows, dtype=starts.dtype, device=starts.device)
        indices = torch.bucketize(sequence, starts[1:].contiguous(), right=True).int() + 1
    return lengths, indices


def q4_recur_prefill(
    query, key, value, raw_a, raw_b, starts, slots, has_state, state, params, layer, layout=None
):
    q, k, v = (x.squeeze(0).contiguous() for x in (query, key, value))
    if q.shape[0] == 0:
        return v.unsqueeze(0)
    if params:
        g, beta = raw_a.contiguous(), raw_b.contiguous()
    else:
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.attention.gdn import l2norm_fwd

        g, beta = DeviceOperator.fused_gdn_gating(
            layer.A_log, raw_a.contiguous(), raw_b.contiguous(), layer.dt_bias
        )
        g, beta = g.squeeze(0).contiguous(), beta.squeeze(0).contiguous()
        q, k = [l2norm_fwd(x.unsqueeze(0)).squeeze(0) for x in (q, k)]
    initial = gather_ssm_states(state, slots, has_state).contiguous()
    scratch = torch.cat((torch.zeros_like(initial[:1]), initial))
    # The A5 FLA arch35 kernel reads the leading offset, then individual lengths.
    # The caller provides cumulative token boundaries and persistent state slots.
    lengths, indices = layout if layout is not None else prefill_layout(starts, len(q))
    out = recurrent_gated_delta_rule(
        q,
        k,
        v,
        scratch,
        g=g,
        beta=beta,
        scale=k.shape[-1] ** -0.5,
        actual_seq_lengths=lengths,
        ssm_state_indices=indices,
        **params,
    )
    scatter_ssm_states_(state, slots, scratch[1:])
    return out.unsqueeze(0)
