# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 DSpark draft must be discoverable as a MoE model by EPLB."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_ascend.models.deepseek_v41 import dspark as dspark_module
from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel, DSparkDeepseekV41ForCausalLM


@pytest.fixture
def draft_factory(monkeypatch):
    class MoE(torch.nn.Module):
        def __init__(self, logical, redundant, local):
            super().__init__()
            self.n_logical_experts = logical
            self.n_physical_experts = logical + redundant
            self.n_local_physical_experts = local
            self.n_routed_experts = logical
            self.n_shared_experts = 0
            self.n_redundant_experts = redundant
            self.experts = torch.nn.Module()

    class Decoder(torch.nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

    # Only layer allocation is replaced; MoE discovery and metadata extraction
    # use the production methods.
    monkeypatch.setattr(dspark_module, "DeepseekV41MoE", MoE)
    monkeypatch.setattr(dspark_module, "DeepseekV41DecoderLayer", Decoder)

    def create(logical=128, redundant=0, ep_size=8, layers=1):
        draft = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
        torch.nn.Module.__init__(draft)
        draft.config = SimpleNamespace(n_routed_experts=logical, num_hidden_layers=40, num_attention_heads=8)
        draft.model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
        torch.nn.Module.__init__(draft.model)
        draft.model.config = draft.config
        draft.model.layers = torch.nn.ModuleDict(
            {str(37 + i): Decoder(MoE(logical, redundant, (logical + redundant) // ep_size)) for i in range(layers)}
        )
        draft.set_moe_parameters()
        return draft

    return create


@pytest.mark.parametrize("num_moe_layers", [0, 1, 3])
def test_moe_discovery_counts_only_local_moe_layers(draft_factory, num_moe_layers):
    draft = draft_factory(layers=num_moe_layers)
    # Dense and pipeline-missing layers must not contribute to the count.
    draft.model.layers["dense"] = dspark_module.DeepseekV41DecoderLayer(torch.nn.Identity())
    draft.model.layers["missing"] = PPMissingLayer()
    draft.set_moe_parameters()

    assert draft.num_moe_layers == num_moe_layers
    assert len(draft.moe_layers) == len(draft.moe_mlp_layers) == num_moe_layers
    # vLLM registers a draft model with EPLB only when it is recognized as a MoE model.
    assert is_mixture_of_experts(draft) is (num_moe_layers > 0)
