# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep complete token replicas through consecutive recurrent decoder layers."""

from contextlib import contextmanager, nullcontext

import torch
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm_ascend.ops.recurrent_pcp_context import PCP_BLOCK_CONTEXT_KEY


@contextmanager
def replicated_pcp_block_context(num_tokens: int | None = None):
    """Scope MoE routing and token ownership to this eager decoder call.

    All-Gather MoE partitions experts across PCP; MegaMoE instead partitions
    source tokens in prepare and gathers their results in finalize. Restore the
    route and its mutable method handle even if a decoder raises. No model-global
    request state is retained.
    """
    extras = get_forward_context().additional_kwargs
    keys = (PCP_BLOCK_CONTEXT_KEY, "moe_comm_type", "moe_comm_method", "draft_moe_comm_types", "num_tokens")
    previous = {key: extras[key] for key in keys if key in extras}
    previous_routes = extras.get("draft_moe_comm_types")
    extras[PCP_BLOCK_CONTEXT_KEY] = True
    route = MoECommType.FUSED_MC2 if extras.get("use_mega_moe", False) else MoECommType.ALLGATHER
    extras["moe_comm_type"] = route
    if num_tokens is not None:
        # Shared-expert SP gathers must trim against the block's logical axis,
        # rather than this PCP rank's physical input extent.
        extras["num_tokens"] = num_tokens
    if previous_routes:
        # Per-layer draft routes take precedence over the batch route in V2.
        extras["draft_moe_comm_types"] = dict.fromkeys(previous_routes, route)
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
        hc_sp = replicated and getattr(self, "use_hc_sequence_parallel", False)
        logical_tokens = None
        if replicated and metadata is not None:
            logical_tokens = metadata.num_actual_tokens
        elif hc_sp:
            logical_tokens = positions.shape[-1] * get_pcp_group().world_size
        if self.pcp_block_start:
            # Materialize the delayed HC tuple before changing token ownership.
            # Transport only the residual, preserving each tensor's dtype and
            # preventing the next combine from mixing different token rows.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None
            if hc_sp:
                # Recover this PCP owner's physical HC rows before the one
                # PCP gather. SP padding is not part of the PCP permutation.
                local_tokens = metadata.pcp_local_idx.numel() if metadata is not None else positions.shape[-1]
                hidden_states = sp_all_gather(hidden_states)[:local_tokens]
            hidden_states = torch.ops.vllm.pcp_block_gather_tokens(
                hidden_states, get_pcp_group().world_size, self.linear_attn.prefix
            )
            if metadata is not None:
                # Remove PCP padding. TP gathers trim their separate SP padding
                # before GDN or routing, without another PCP index/mask.
                hidden_states = hidden_states[: metadata.num_actual_tokens]
            if hc_sp:
                hidden_states = sp_shard(hidden_states)

        if hc_sp:
            # GDN has no positional embedding. Upstream only uses this extent
            # to trim its TP gather, which now covers the complete PCP batch.
            positions = positions[..., :1].expand(*positions.shape[:-1], logical_tokens)

        with replicated_pcp_block_context(logical_tokens) if replicated else nullcontext():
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
            if hc_sp:
                hidden_states = sp_all_gather(hidden_states)[:logical_tokens]
            local_tokens = (
                metadata.pcp_local_idx.numel()
                if metadata is not None
                else hidden_states.shape[0] // get_pcp_group().world_size
            )
            hidden_states = torch.ops.vllm.pcp_block_scatter_tokens(
                hidden_states, local_tokens, self.linear_attn.prefix
            )
            if hc_sp:
                hidden_states = sp_shard(hidden_states)
            block_output = injection = None
        return hidden_states, block_output, injection
