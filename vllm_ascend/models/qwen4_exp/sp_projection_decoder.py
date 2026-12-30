# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in decoder boundary keeping SP inputs local until the GDN projection."""

import torch
from vllm.models.qwen4_exp.amd import model as upstream_model

from vllm_ascend.ascend_config import get_ascend_config


def with_sp_projection(base):
    """Preserve the selected upstream/version adapter when the feature is off."""

    class SPProjectionDecoder(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._use_sp_projection = get_ascend_config().enable_gdn_sp_projection

        def forward(
            self,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
            return_aux_hidden_state: bool = False,
        ) -> (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ):
            if not self._use_sp_projection:
                arguments = dict(input_ids=input_ids, query_start_loc=query_start_loc, ngram_context=ngram_context)
                if return_aux_hidden_state:
                    arguments["return_aux_hidden_state"] = True
                return super().forward(hidden_states, prev_block_output, prev_injection, positions, **arguments)
            attn_hc = self.attn_hyper_connection
            if self.ple is not None:
                # PLE adds directly to the multi-stream state, so pending HC
                # state must be materialized before the addition.
                if prev_block_output is not None and prev_injection is not None:
                    hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                    prev_block_output = prev_injection = None

                if input_ids is None or query_start_loc is None or ngram_context is None:
                    raise RuntimeError("PLE inputs were not prepared")
                hidden_states = self.ple(
                    hidden_states,
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )

            # Fuse a pending combine with this HC module's mix when possible.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)

            # Capture before the SP gather: the tap is the local HC-mixed input.
            captured_aux = block_input if return_aux_hidden_state else None
            use_sp_projection = (
                self.layer_type == "linear_attention"
                and self.use_hc_sequence_parallel
                and getattr(self.linear_attn, "packed_input_projection", None) is not None
                and getattr(self.linear_attn.out_proj, "pcp_group", None) is None
                and not getattr(self.linear_attn, "gqa_interleaved_layout", False)
                and not hasattr(self.linear_attn, "in_proj_qkv")
            )
            if self.use_hc_sequence_parallel and not use_sp_projection:
                block_input = upstream_model.sp_all_gather(block_input)[: positions.shape[-1]]
            if self.layer_type == "linear_attention":
                if use_sp_projection:
                    attn_out = self.linear_attn(hidden_states=block_input, sp_positions=positions)
                else:
                    attn_out = self.linear_attn(hidden_states=block_input)
            elif self.layer_type == "indexed_attention":
                attn_out = self.self_attn(
                    hidden_states=block_input,
                    positions=positions,
                )
            else:
                raise ValueError("Invalid layer_type")

            mlp_hc = self.mlp_hyper_connection
            if self.use_hc_sequence_parallel:
                attn_out = upstream_model.sp_reduce_scatter(attn_out)
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
            if self.use_sequence_parallel:
                # MoE consumes local tokens and returns complete local outputs.
                mlp_out = self.mlp(block_input, already_sequence_parallel=True)
            else:
                if self.use_hc_sequence_parallel:
                    block_input = upstream_model.sp_all_gather(block_input)[: positions.shape[-1]]
                mlp_out = self.mlp(block_input)
                if self.use_hc_sequence_parallel:
                    assert isinstance(self.mlp, upstream_model.Qwen4ExpSparseMoeBlock)
                    reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                    # Only sum partial outputs. Reduced outputs already include all ranks.
                    if reduce_output:
                        mlp_out = upstream_model.sp_reduce_scatter(mlp_out)
                    else:
                        mlp_out = upstream_model.sp_shard(mlp_out)
            if captured_aux is not None:
                return hidden_states, mlp_out, injection, captured_aux
            return hidden_states, mlp_out, injection

    return SPProjectionDecoder
