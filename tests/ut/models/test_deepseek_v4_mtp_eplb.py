# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

from torch import nn

from vllm_ascend.models.deepseek_v4 import mtp as mtp_module


def test_mtp_eplb_layer_count_follows_local_pp_layers(monkeypatch):
    class FakeMoE:
        n_logical_experts = n_physical_experts = n_routed_experts = 4
        n_local_physical_experts = 2
        n_shared_experts = n_redundant_experts = 0
        experts = object()

    class FakeDecoder:
        mlp = FakeMoE()

    class FakePredictorLayer:
        mtp_block = FakeDecoder()

    monkeypatch.setattr(mtp_module, "DeepSeekMultiTokenPredictorLayer", FakePredictorLayer)
    monkeypatch.setattr(mtp_module, "DeepseekV4DecoderLayer", FakeDecoder)
    monkeypatch.setattr(mtp_module, "DeepseekV4MoE", FakeMoE)
    model = mtp_module.DeepSeekV4MTP.__new__(mtp_module.DeepSeekV4MTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_nextn_predict_layers=4)
    model.model = SimpleNamespace(layers={"0": FakePredictorLayer(), "1": FakePredictorLayer()})

    model.set_moe_parameters()

    assert model.num_moe_layers == 2
    assert len(model.moe_layers) == 2
