# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep complete token replicas through consecutive recurrent decoder layers."""

from contextlib import contextmanager, nullcontext

import torch
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.recurrent_pcp_context import PCP_BLOCK_CONTEXT_KEY


@contextmanager
def replicated_pcp_block_context():
    """Scope MoE routing and token ownership to this eager decoder call.

    All-Gather MoE partitions experts across PCP, so replicas are not dispatched
    as independent source tokens. Restore both the route and its mutable method
    handle even if a decoder raises. No model-global request state is retained.
    """
    extras = get_forward_context().additional_kwargs
    keys = (PCP_BLOCK_CONTEXT_KEY, "moe_comm_type", "moe_comm_method", "draft_moe_comm_types")
    previous = {key: extras[key] for key in keys if key in extras}
    previous_routes = extras.get("draft_moe_comm_types")
    extras[PCP_BLOCK_CONTEXT_KEY] = True
    extras["moe_comm_type"] = MoECommType.ALLGATHER
    if previous_routes:
        # Per-layer draft routes take precedence over the batch route in V2.
        extras["draft_moe_comm_types"] = dict.fromkeys(previous_routes, MoECommType.ALLGATHER)
    try:
        yield
    finally:
        for key in keys:
            if key in previous:
                extras[key] = previous[key]
            else:
                extras.pop(key, None)


def configure_pcp_block_layout(layers, *, is_last_stage: bool = True) -> None:
    """Mark runs inside one PP stage; PLE and non-GDN layers are barriers.

    Single-layer runs retain the baseline to avoid extra layout conversions.
    A trailing run on the last PP stage also retains the baseline: the final
    HC mixer requires the last decoder's unmaterialized output and injection.
    This does not change the layer hierarchy or its checkpoint weight names.
    """
    run = []
    for layer in [*layers, None]:
        if layer is not None and hasattr(layer, "linear_attn") and layer.ple is None:
            run.append(layer)
            continue
        if len(run) > 1 and not (layer is None and is_last_stage):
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
        replicated = getattr(getattr(self, "linear_attn", None), "pcp_block_layout", False)
        metadata = (get_forward_context().attn_metadata or {}).get(self.linear_attn.prefix) if replicated else None
        if self.pcp_block_start:
            # Materialize the delayed HC tuple before changing token ownership.
            # Transport only the residual, preserving each tensor's dtype and
            # preventing the next combine from mixing different token rows.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None
            hidden_states = torch.ops.vllm.pcp_block_gather_tokens(
                hidden_states, get_pcp_group().world_size, self.linear_attn.prefix
            )
            if metadata is not None:
                # Only live rows reside inside the block. HC/MoE cannot create
                # padding that would require a per-layer index/mask operation.
                hidden_states = hidden_states[: metadata.num_actual_tokens]

        with replicated_pcp_block_context() if replicated else nullcontext():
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
            # original PCP layout rather than the block's complete token replicas.
            hidden_states = self.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            local_tokens = (
                metadata.pcp_local_idx.numel()
                if metadata is not None
                else hidden_states.shape[0] // get_pcp_group().world_size
            )
            hidden_states = torch.ops.vllm.pcp_block_scatter_tokens(
                hidden_states, local_tokens, self.linear_attn.prefix
            )
            block_output = injection = None
        return hidden_states, block_output, injection
