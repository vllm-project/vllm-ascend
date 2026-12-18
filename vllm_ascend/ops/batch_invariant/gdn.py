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


def _decode_prefix(layer, metadata, mixed, a, b, weights, fusion):
    """Update the decode slots in place before running the separate prefill suffix."""
    n = metadata.num_decodes
    decode = metadata.non_spec_decode_metadata
    conv = decode.causal_conv1d
    x = gdn.causal_conv1d_update(
        mixed,
        layer.kv_cache[0],
        weights,
        bias=layer.conv1d.bias,
        activation="silu" if layer.activation else None,
        conv_state_indices=gdn._normalize_causal_cache_indices(conv.cache_indices[:n]),
        query_start_loc=conv.query_start_loc[: n + 1],
        max_query_len=1,
        null_block_id=0,
        out=torch.empty_like(mixed),
    )
    q, k, v = gdn._rearrange_decode_qkv(
        x,
        layer.key_dim // layer.tp_size,
        layer.value_dim // layer.tp_size,
        layer.head_k_dim,
        layer.head_v_dim,
        allow_strided=bool(fusion),
    )
    if fusion:
        gate, beta = a, b
    else:
        gate, beta = gdn.DeviceOperator.fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
        gate, beta = gate.squeeze(0), beta.squeeze(0)
        q, k = gdn.l2norm_fwd(q.contiguous()), gdn.l2norm_fwd(k.contiguous())
    return recurrent_gated_delta_rule(
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        layer.kv_cache[1],
        g=gate,
        beta=beta,
        scale=k.shape[-1] ** -0.5,
        actual_seq_lengths=decode.actual_seq_lengths,
        ssm_state_indices=gdn._flatten_recurrent_state_indices(metadata.non_spec_state_indices_tensor, mixed.shape[0]),
        **fusion,
    )


def _prefill_suffix(layer, metadata, mixed, a, b, weights, fusion):
    conv = metadata.non_spec_prefill_metadata.causal_conv1d
    n = metadata.num_decodes
    starts = metadata.prefill_query_start_loc
    if starts.numel() != conv.query_start_loc.numel() - n:
        # Convolution can retain rows omitted by the recurrence.
        starts = conv.query_start_loc[n:] - metadata.num_decode_tokens
    head_num = 0
    if layer.head_k_dim == layer.head_v_dim and layer.head_k_dim % 16 == 0:
        head_num = (2 * layer.num_k_heads + layer.num_v_heads) // layer.tp_size
    x = gdn.causal_conv1d_fn(
        mixed,
        weights,
        layer.conv1d.bias,
        conv_states=layer.kv_cache[0],
        query_start_loc=starts,
        cache_indices=gdn._normalize_causal_cache_indices(conv.cache_indices[n:]),
        has_initial_state=conv.initial_state_mode[n:] if conv.initial_state_mode is not None else None,
        activation="silu" if layer.activation else None,
        pad_slot_id=gdn.PAD_SLOT_ID,
        null_block_id=0,
        head_num=head_num,
    )
    if head_num:
        q, k, v = gdn._split_head_first_conv_output(
            x, layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
        )
    else:
        q, k, v = layer.rearrange_mixed_qkv(x)
    return recurrent_prefill_op(
        layer, metadata, q, k, v, a, b, layer.kv_cache[1], recurrent_fusion_kwargs=fusion
    ).squeeze(0)


def prefill_core(
    self,
    mixed_qkv,
    b,
    a,
    core_attn_out,
    z=None,
    norm_scatter_out=None,
    norm_scatter_idx=None,
    norm_scatter_mask=None,
):
    """Instance override for unquantized, single-engine Qwen4 prefill only."""
    context = gdn.get_forward_context().attn_metadata
    metadata = context.get(self.prefix) if isinstance(context, dict) else None
    if metadata is None or not metadata.num_prefills or metadata.num_spec_decodes:
        return type(self)._forward_core(
            self,
            mixed_qkv,
            b,
            a,
            core_attn_out,
            z=z,
            norm_scatter_out=norm_scatter_out,
            norm_scatter_idx=norm_scatter_idx,
            norm_scatter_mask=norm_scatter_mask,
        )
    gdn.wait_for_kv_layer_from_connector(self.prefix)
    rows = metadata.num_actual_tokens
    split = metadata.num_decode_tokens
    weights = gdn._get_packed_conv_weights(self)
    bias = getattr(self, "_recurrent_dt_bias_fp32", self.dt_bias)
    fusion = {}
    if (
        mixed_qkv.dtype == torch.bfloat16
        and self.head_k_dim == self.head_v_dim == 128
        and self.A_log.dtype == torch.float32
        and bias is not None
        and bias.dtype == torch.float32
        and gdn._supports_fused_recurrent_gdn()
    ):
        fusion = dict(
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=self.A_log,
            dt_bias=bias,
        )
    if split:
        prefix = _decode_prefix(self, metadata, mixed_qkv[:split], a[:split], b[:split], weights, fusion)
    result = _prefill_suffix(self, metadata, mixed_qkv[split:rows], a[split:rows], b[split:rows], weights, fusion)
    if split:
        result = torch.cat((prefix, result))
    if z is None:
        core_attn_out[:rows].copy_(result)
    elif norm_scatter_out is None:
        self.norm.forward_oot(result, z[:rows], out=core_attn_out[:rows])
    else:
        if norm_scatter_idx is None or norm_scatter_mask is None:
            raise ValueError("GDN norm-scatter output requires scatter indices and validity")
        gdn.gdn_layer_norm_scatter_npu(
            result,
            z[:rows],
            self.norm.weight.contiguous(),
            self.norm.eps,
            norm_scatter_idx,
            norm_scatter_mask,
            activation=self.norm.activation,
            out=norm_scatter_out,
        )
    gdn.maybe_save_kv_layer_to_connector(self.prefix, [])
