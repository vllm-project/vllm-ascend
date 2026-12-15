# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import torch
import torch.nn as nn

from vllm_ascend.models.kimi_k3 import kimi_k3


def test_collect_derived_conv1d_params_requires_loaded_source():
    params = {
        "layers.0.self_attn.conv1d.weight": nn.Parameter(torch.empty(4, 1, 4), requires_grad=False),
        "layers.0.self_attn.ascend_conv1d_weight": nn.Parameter(torch.empty(4, 4), requires_grad=False),
        "layers.1.self_attn.conv1d.weight": nn.Parameter(torch.empty(4, 1, 4), requires_grad=False),
        "layers.1.self_attn.ascend_conv1d_weight": nn.Parameter(torch.empty(4, 4), requires_grad=False),
    }

    # Only layer 0 source conv1d.weight is loaded -> only layer 0 derived weight should be marked.
    derived = kimi_k3._collect_derived_conv1d_params(
        params,
        loaded_params={"layers.0.self_attn.conv1d.weight"},
    )
    assert derived == {"layers.0.self_attn.ascend_conv1d_weight"}


def test_ascend_kimi_linear_model_load_weights_marks_derived_conv1d():
    """Directly exercise AscendKimiLinearModel.load_weights on a minimal instance."""
    model = kimi_k3.AscendKimiLinearModel.__new__(kimi_k3.AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.n_redundant_experts = 0

    layer0 = nn.Module()
    layer0.self_attn = nn.Module()
    layer0.self_attn.conv1d = nn.Module()
    layer0.self_attn.conv1d.register_parameter("weight", nn.Parameter(torch.empty(4, 1, 4), requires_grad=False))
    layer0.self_attn.register_parameter("ascend_conv1d_weight", nn.Parameter(torch.empty(4, 4), requires_grad=False))

    layer1 = nn.Module()
    layer1.self_attn = nn.Module()
    layer1.self_attn.conv1d = nn.Module()
    layer1.self_attn.conv1d.register_parameter("weight", nn.Parameter(torch.empty(4, 1, 4), requires_grad=False))
    layer1.self_attn.register_parameter("ascend_conv1d_weight", nn.Parameter(torch.empty(4, 4), requires_grad=False))

    model.layers = nn.ModuleList([layer0, layer1])

    def fake_super_load_weights(self, weights):
        return {w[0] for w in weights}

    with (
        patch.object(kimi_k3.AscendKimiLinearModel.__mro__[1], "load_weights", fake_super_load_weights),
        patch.object(kimi_k3, "load_eplb_expert_weights", side_effect=lambda m, ws, n: list(ws)),
    ):
        loaded = model.load_weights([("layers.0.self_attn.conv1d.weight", torch.zeros(4, 1, 4))])

    assert "layers.0.self_attn.conv1d.weight" in loaded
    assert "layers.0.self_attn.ascend_conv1d_weight" in loaded
    # Layer 1 source conv1d.weight was NOT in checkpoint, so its derived weight must NOT be marked loaded.
    assert "layers.1.self_attn.ascend_conv1d_weight" not in loaded
