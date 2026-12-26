# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the GDN prefill path to eligible sequence-parallel decoder instances."""

from types import MethodType

from vllm_ascend.attention import gdn_agmm
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter


def install_gdn_agmm(decoder, config) -> None:
    """Preserve class methods and any existing per-instance override."""
    if (
        decoder.use_attn_reduce_scatter_for_moe
        and getattr(decoder.mlp, "is_sequence_parallel", False)
        and not decoder.layer_scale
        and "forward" not in vars(decoder)
        and gdn_agmm.supports_layer(getattr(decoder, "linear_attn", None), config)
    ):
        decoder.forward = MethodType(_forward_sp_gdn, decoder)


def _forward_sp_gdn(self, hidden_states, residual, positions=None, **kwargs):
    group = gdn_agmm.select_group(self.linear_attn, hidden_states, positions)
    if group is None:
        return type(self).forward(self, hidden_states, residual, positions, **kwargs)

    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

    hidden_states = sp_reduce_scatter(gdn_agmm.project_and_attend(self.linear_attn, hidden_states, group))
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    return self.mlp(hidden_states, already_sequence_parallel=True), residual
