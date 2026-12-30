# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB must allocate one mapping row per local MoE layer on each PP stage."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM, DeepseekV4DecoderLayer, DeepseekV4MoE
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41DecoderLayer,
    DeepseekV41MoE,
)


def _empty_module(cls):
    # Bypass weight allocation and distributed initialization.
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


def _make_layer(decoder_cls, moe_cls):
    layer = _empty_module(decoder_cls)
    moe = _empty_module(moe_cls)
    moe.n_logical_experts = moe.n_physical_experts = moe.n_routed_experts = 4
    moe.n_local_physical_experts = 2
    moe.n_shared_experts = moe.n_redundant_experts = 0
    moe.experts = Mock()
    moe.experts.get_expert_weights.return_value = [torch.empty(2, 1)]
    layer.mlp = moe
    return layer


class TestDeepseekV4PPEplb(unittest.TestCase):
    def test_eplb_rows_match_local_expert_weights(self):
        models = [
            (AscendDeepseekV4ForCausalLM, DeepseekV4DecoderLayer, DeepseekV4MoE),
            (AscendDeepseekV41LLMForCausalLM, DeepseekV41DecoderLayer, DeepseekV41MoE),
        ]
        # PP1, both halves of PP2, uneven stages, a middle stage and an empty stage.
        for model_cls, decoder_cls, moe_cls in models:
            for start, end in [(0, 4), (0, 2), (2, 4), (0, 1), (1, 4), (1, 3), (0, 0)]:
                with self.subTest(model=model_cls.__name__, start=start, end=end):
                    model = _empty_module(model_cls)
                    model.config = SimpleNamespace(num_hidden_layers=4)
                    # Start with the global count used by the original constructors.
                    model.num_moe_layers = model.config.num_hidden_layers
                    layers = [
                        _make_layer(decoder_cls, moe_cls) if start <= i < end else PPMissingLayer()
                        for i in range(model.config.num_hidden_layers)
                    ]
                    model.model = SimpleNamespace(layers=layers)
                    model.set_moe_parameters()

                    local = end - start
                    self.assertEqual(is_mixture_of_experts(model), local > 0)
                    self.assertEqual(len(model.moe_layers), local)
                    if not local:
                        self.assertEqual(model.num_moe_layers, 0)
                        continue

                    rows = model.num_moe_layers
                    model.set_eplb_state(torch.zeros(rows, 4), torch.zeros(rows, 4, 1), torch.ones(rows, 4))
                    self.assertEqual(len(model.expert_weights), local)
                    self.assertEqual(rows, len(model.expert_weights))
                    for idx, layer in enumerate(model.moe_layers):
                        self.assertEqual(layer.set_eplb_state.call_args.kwargs["moe_layer_idx"], idx)
