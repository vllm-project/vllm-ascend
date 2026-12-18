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


def _convolve(layer, mixed, metadata):
    """Keep the decode prefix on the one-token update kernel in mixed batches."""
    weights = gdn._get_packed_conv_weights(layer)
    activation = "silu" if layer.activation else None
    split = metadata.num_decode_tokens
    n = metadata.num_decodes
    conv = metadata.non_spec_prefill_metadata.causal_conv1d
    conv_state = layer.kv_cache[0]
    prefill = gdn.causal_conv1d_fn(
        mixed[split:],
        weights,
        layer.conv1d.bias,
        conv_states=conv_state,
        query_start_loc=metadata.prefill_query_start_loc,
        cache_indices=gdn._normalize_causal_cache_indices(conv.cache_indices[n:]),
        has_initial_state=conv.initial_state_mode[n:],
        activation=activation,
        pad_slot_id=gdn.PAD_SLOT_ID,
        null_block_id=0,
        head_num=(2 * layer.num_k_heads + layer.num_v_heads) // layer.tp_size,
    )
    qkv = gdn._split_head_first_conv_output(
        prefill, layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
    )
    if not split:
        return qkv

    decode = metadata.non_spec_decode_metadata.causal_conv1d
    result = gdn.causal_conv1d_update(
        mixed[:split],
        conv_state,
        weights,
        bias=layer.conv1d.bias,
        activation=activation,
        conv_state_indices=gdn._normalize_causal_cache_indices(decode.cache_indices[:n]),
        query_start_loc=decode.query_start_loc[: n + 1],
        max_query_len=1,
        null_block_id=0,
        out=torch.empty_like(mixed[:split]),
    )
    prefix = gdn._rearrange_decode_qkv(
        result,
        layer.key_dim // layer.tp_size,
        layer.value_dim // layer.tp_size,
        layer.head_k_dim,
        layer.head_v_dim,
        allow_strided=True,
    )
    return tuple(torch.cat((first, tail), dim=1) for first, tail in zip(prefix, qkv))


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
    """Run packed recurrence for prefill. Preserve the native decode and profiling paths."""
    context = gdn.get_forward_context().attn_metadata
    metadata = context[self.prefix] if context is not None else None
    if metadata is None or not metadata.num_prefills:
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
    query, key, value = _convolve(self, mixed_qkv[:rows], metadata)
    a, b = a[:rows], b[:rows]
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
        gate, beta = a.unsqueeze(0), b.unsqueeze(0)
    else:
        gate, beta = gdn.DeviceOperator.fused_gdn_gating(self.A_log, a.contiguous(), b.contiguous(), self.dt_bias)
        query = gdn.l2norm_fwd(query.contiguous())
        key = gdn.l2norm_fwd(key.contiguous())

    # The combined convolution output includes the decode prefix. Use the full
    # non-speculative offsets, validity flags and slots in the same row order.
    result = recurrent_prefill(
        query,
        key,
        value,
        gate,
        beta,
        metadata.non_spec_query_start_loc,
        metadata.non_spec_state_indices_tensor,
        metadata.has_initial_state,
        self.kv_cache[1],
        **fusion,
    ).squeeze(0)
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
