# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep complete token replicas through consecutive recurrent decoder layers."""

from contextlib import contextmanager, nullcontext

import torch
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard
from vllm_ascend.ops.recurrent_pcp import _is_profile_run
from vllm_ascend.ops.recurrent_pcp_context import PCP_BLOCK_CONTEXT_KEY
from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask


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


def configure_pcp_block_layout(layers) -> None:
    """Mark runs inside one PP stage; PLE and non-GDN layers are barriers.

    Single-layer runs retain the baseline to avoid extra layout conversions.
    The exit returns the same local HC tuple as the upstream decoder.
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
                recurrent_layer.use_pcp_block_layout = True
        run = []


class PCPBlockLayoutMixin:
    """Switch token ownership between the GDN projection and HC at block exit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_pcp_block_layout = False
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
        if not self.use_pcp_block_layout:
            return super().forward(
                hidden_states,
                prev_block_output,
                prev_injection,
                positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )

        context = get_forward_context()
        prefix = self.linear_attn.prefix
        metadata = (context.attn_metadata or {}).get(prefix)
        hc_sp = self.use_hc_sequence_parallel
        pcp_size = get_pcp_group().world_size
        local_tokens = positions.shape[-1]
        logical_tokens = metadata.num_actual_tokens if metadata is not None else local_tokens * pcp_size
        attn_hc = self.attn_hyper_connection
        if self.pcp_block_start:
            # Materialize the preceding layer's HC update on its local rows.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None
            if hc_sp:
                hidden_states = sp_all_gather(hidden_states)[:local_tokens]
            hidden_states = torch.ops.vllm.pcp_block_gather_tokens(hidden_states, pcp_size, prefix)[:logical_tokens]
            if hc_sp:
                hidden_states = sp_shard(hidden_states)

        if metadata is None and not _is_profile_run(context):
            raise ValueError("PCP block layout requires recurrent metadata outside profile runs")

        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
        if hc_sp:
            block_input = sp_all_gather(block_input)[:logical_tokens]
        attn_out = self.linear_attn(block_input, pcp_block_exit=self.pcp_block_end)
        if self.pcp_block_end:
            # The projection has already reduced and scattered the GDN output.
            # Select the matching HC rows before mixing or routing the tail MoE.
            hidden_states, injection = self._restore_local_hc(hidden_states, injection, metadata, local_tokens)
            if hc_sp and metadata is None:
                attn_out = sp_shard(attn_out)
        elif hc_sp:
            attn_out = sp_shard(attn_out)

        mlp_tokens = local_tokens if self.pcp_block_end else logical_tokens
        with nullcontext() if self.pcp_block_end else replicated_pcp_block_context(logical_tokens):
            hidden_states, block_input, injection = self.mlp_hyper_connection.combine_and_mix(
                hidden_states, attn_out, injection
            )
            if self.use_sequence_parallel:
                block_output = self.mlp(block_input, already_sequence_parallel=True)
            else:
                if hc_sp:
                    block_input = sp_all_gather(block_input)[:mlp_tokens]
                block_output = self.mlp(block_input)
                if hc_sp:
                    reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                    block_output = sp_reduce_scatter(block_output) if reduce_output else sp_shard(block_output)
        return hidden_states, block_output, injection

    def _restore_local_hc(self, hidden_states, injection, metadata, local_tokens):
        hc_sp = self.use_hc_sequence_parallel
        if metadata is not None:
            if hc_sp:
                group = self.linear_attn.out_proj.head_parallel_group
                rows_per_rank = metadata.pcp_scatter_idx.numel() // group.world_size
                start = group.rank_in_group * rows_per_rank
                rows = slice(start, start + rows_per_rank)
                indices, valid = metadata.pcp_scatter_idx[rows], metadata.pcp_scatter_mask[rows]
            else:
                indices, valid = metadata.pcp_local_idx, metadata.pcp_local_mask

        def select_rows(value):
            if hc_sp:
                value = sp_all_gather(value)
            if metadata is not None:
                return pcp_index_mask(value, indices, valid)
            # Profile runs without permutations only need the local shape.
            value = value[:local_tokens].contiguous()
            return sp_shard(value) if hc_sp else value

        if hc_sp and hidden_states.dtype == injection.dtype:
            # Transport both parts of the HC state with one TP all-gather.
            packed = select_rows(torch.cat((hidden_states, injection), dim=-1))
            hidden_states, injection = packed.split((hidden_states.shape[-1], injection.shape[-1]), dim=-1)
            return hidden_states.contiguous(), injection.contiguous()
        return select_rows(hidden_states), select_rows(injection)
