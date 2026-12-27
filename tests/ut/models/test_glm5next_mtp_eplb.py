# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The MTP draft loader must populate EPLB redundant expert slots."""

from types import SimpleNamespace

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping as _real_mapping,
)

from vllm_ascend.models.glm5next import mtp as mtp_module

_MTP_LAYER = 45
_NUM_LOGICAL = 4
_NUM_REDUNDANT = 2
_EP_SIZE = 2
_EP_RANK = 1

_NUM_PHYSICAL = _NUM_LOGICAL + _NUM_REDUNDANT
_LOCAL_SLOTS = _NUM_PHYSICAL // _EP_SIZE
_LOCAL_PHYSICAL_START = _EP_RANK * _LOCAL_SLOTS

# Initial EPLB layout: physical 0..3 are primaries, physical 4..5 are
# redundant copies of logical 0..1. Rank 1 owns global physical slots 3..5.
_REDUNDANT_PHYSICAL = _NUM_LOGICAL
_LOCAL_REDUNDANT_INDEX = _REDUNDANT_PHYSICAL - _LOCAL_PHYSICAL_START


def _draft_with_expert_weight() -> nn.Module:
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        num_hidden_layers=_MTP_LAYER,
        num_nextn_predict_layers=1,
        n_routed_experts=_NUM_LOGICAL,
    )
    model.is_rot_weight_used = False
    model.num_redundant_experts = _NUM_REDUNDANT

    moe = mtp_module.Glm5NextMoE.__new__(mtp_module.Glm5NextMoE)
    nn.Module.__init__(moe)
    moe.n_redundant_experts = _NUM_REDUNDANT

    routed = nn.Module()
    routed.w13_weight = nn.Parameter(torch.full((_LOCAL_SLOTS, 2), -1.0))
    experts = nn.Module()
    experts.routed_experts = routed
    moe.experts = experts

    mtp_block = nn.Module()
    mtp_block.mlp = moe
    layer = nn.Module()
    layer.mtp_block = mtp_block

    model.model = nn.Module()
    model.model.mtp_start_layer_idx = _MTP_LAYER
    model.model.num_mtp_layers = 1
    model.model.layers = nn.ModuleDict({str(_MTP_LAYER): layer})
    return model


def test_mtp_loader_populates_local_redundant_slot(monkeypatch):
    model = _draft_with_expert_weight()
    param = model.model.layers[str(_MTP_LAYER)].mtp_block.mlp.experts.routed_experts.w13_weight
    calls = []
    captured = []

    def mapping_spy(*args, **kwargs):
        mapping = _real_mapping(*args, **kwargs)
        captured.append((kwargs, mapping))
        return mapping

    def weight_loader(
        param,
        loaded_weight,
        weight_name,
        *,
        expert_id,
        shard_id,
        return_success,
    ):
        calls.append(expert_id)
        if expert_id == _REDUNDANT_PHYSICAL:
            param.data[_LOCAL_REDUNDANT_INDEX].copy_(loaded_weight)
            return True
        return False

    monkeypatch.setattr(mtp_module, "fused_moe_make_expert_params_mapping", mapping_spy)
    param.weight_loader = weight_loader
    loaded_weight = torch.tensor([3.0, 4.0])

    loaded = model.load_weights([(f"model.layers.{_MTP_LAYER}.mlp.experts.0.gate_proj.weight", loaded_weight)])

    kwargs, mapping = captured[0]
    assert kwargs["num_redundant_experts"] == _NUM_REDUNDANT
    assert {expert_id for _, _, expert_id, _ in mapping} == set(range(_NUM_PHYSICAL))
    assert calls == [0, _REDUNDANT_PHYSICAL]
    torch.testing.assert_close(param.data[_LOCAL_REDUNDANT_INDEX], loaded_weight)
    torch.testing.assert_close(param.data[0], torch.full((2,), -1.0))
    assert loaded == {"model.layers.45.mtp_block.mlp.experts.routed_experts.w13_weight"}
