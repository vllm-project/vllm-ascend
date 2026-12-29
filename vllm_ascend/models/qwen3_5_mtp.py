# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the same Ascend decoder layout in Qwen3.5 target and draft layers."""

import torch
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MoeMTP, Qwen3_5MTP
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.sequence import IntermediateTensors

from vllm_ascend.models.qwen3_5 import _adapt_decoder_layers


class AscendQwen3_5MTP(Qwen3_5MTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _adapt_decoder_layers(self.model.layers, vllm_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ):
        # vLLM runs the local drafter on the last PP stage. Retain its
        # embedding, step selection, normalization and SP gather there.
        if get_pp_group().is_last_rank:
            return super().forward(
                input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds, spec_step_idx
            )

        # Preserve the intermediate output contract for callers running
        # draft layers on a non-final PP stage. Upstream always normalizes.
        model = self.model
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
        inputs_embeds = model.pre_fc_norm_embedding(inputs_embeds)
        hidden_states = model.pre_fc_norm_hidden(hidden_states)
        hidden_states = model.fc(torch.cat([inputs_embeds, hidden_states], dim=-1))
        layer = model.layers[spec_step_idx % model.num_mtp_layers]
        if layer.use_attn_reduce_scatter_for_moe:
            assert hidden_states.shape[0] == positions.shape[-1]
            hidden_states = sequence_parallel_chunk(hidden_states)
        hidden_states, residual = layer(positions=positions, hidden_states=hidden_states, residual=None)
        return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})


class AscendQwen3_5MoeMTP(AscendQwen3_5MTP, Qwen3_5MoeMTP):
    """Use the same decoder adaptation after upstream initializes the MoE experts."""
