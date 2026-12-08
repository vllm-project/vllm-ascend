# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep local HC and MoE states in logical PCP shards between recurrent layers."""

import torch


def configure_pcp_block_layout(layers) -> None:
    """Mark runs inside one PP stage; PLE and non-GDN layers are barriers.

    Single-layer runs retain the baseline to avoid extra layout conversions.
    This does not change the layer hierarchy or its checkpoint weight names.
    """
    run = []
    for layer in [*layers, None]:
        if layer is not None and hasattr(layer, "linear_attn") and layer.ple is None:
            run.append(layer)
            continue
        if len(run) > 1:
            run[0].pcp_block_start = True
            run[-1].pcp_block_end = True
            for recurrent_layer in run:
                recurrent_layer.linear_attn.pcp_block_layout = True
        run = []


class PCPBlockLayoutMixin:
    """Wrap upstream decoder execution without duplicating its HC/MoE logic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pcp_block_start = False
        self.pcp_block_end = False

    def forward(
        self,
        hidden_states,
        prev_block_output,
        prev_injection,
        positions,
        *,
        input_ids,
        query_start_loc,
        ngram_context,
    ):
        if self.pcp_block_start:
            # Materialize the delayed HC tuple before changing token ownership.
            # Transport only the residual, preserving each tensor's dtype and
            # preventing the next combine from mixing different token rows.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None
            hidden_states = torch.ops.vllm.pcp_relayout_tokens(hidden_states, self.linear_attn.prefix, True)

        hidden_states, block_output, injection = super().forward(
            hidden_states,
            prev_block_output,
            prev_injection,
            positions,
            input_ids=input_ids,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )

        if self.pcp_block_end:
            # PP transport, the final mixer, and full attention all expect the
            # original PCP layout rather than the block's logical shards.
            hidden_states = self.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            hidden_states = torch.ops.vllm.pcp_relayout_tokens(hidden_states, self.linear_attn.prefix, False)
            block_output = injection = None
        return hidden_states, block_output, injection
