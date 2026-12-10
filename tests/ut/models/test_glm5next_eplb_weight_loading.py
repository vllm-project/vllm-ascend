# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The GLM-5.3-Flash target loader must populate EPLB redundant experts."""

from types import SimpleNamespace

import torch
from torch import nn

from vllm_ascend.models.glm5next import model as glm_model

_NUM_LOGICAL = 4
_NUM_REDUNDANT = 2
_EXPERT_SUFFIX = "experts.routed_experts.w13_weight"


def _target_model(num_redundant_experts: int) -> glm_model.Glm5NextModel:
    model = glm_model.Glm5NextModel.__new__(glm_model.Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(n_routed_experts=_NUM_LOGICAL)

    layer = glm_model.Glm5NextDecoderLayer.__new__(glm_model.Glm5NextDecoderLayer)
    nn.Module.__init__(layer)

    moe = glm_model.Glm5NextMoE.__new__(glm_model.Glm5NextMoE)
    nn.Module.__init__(moe)
    moe.n_redundant_experts = num_redundant_experts

    routed = nn.Module()
    routed.w13_weight = nn.Parameter(torch.full((_NUM_LOGICAL + num_redundant_experts, 2), -1.0))
    experts = nn.Module()
    experts.routed_experts = routed
    moe.experts = experts
    layer.mlp = moe
    model.layers = nn.ModuleList([layer])
    return model


def _checkpoint_name(logical_expert: int) -> str:
    return f"layers.0.mlp.experts.{logical_expert}.gate_proj.weight"


def _weight_name(logical_expert: int) -> str:
    return f"experts.{logical_expert}.gate_proj.weight"


def _install_mapping(monkeypatch, mapping):
    captured = []

    def spy(
        model,
        *,
        ckpt_gate_proj_name,
        ckpt_down_proj_name,
        ckpt_up_proj_name,
        num_experts,
        num_redundant_experts,
        routed_experts_prefix="routed_experts",
    ):
        captured.append(num_redundant_experts)
        return mapping

    monkeypatch.setattr(glm_model, "fused_moe_make_expert_params_mapping", spy)
    return captured


def test_target_loader_uses_local_redundant_slot(monkeypatch):
    model = _target_model(_NUM_REDUNDANT)
    param = model.layers[0].mlp.experts.routed_experts.w13_weight
    calls = []

    def weight_loader(
        param,
        loaded_weight,
        weight_name,
        *,
        expert_id,
        shard_id,
        return_success,
    ):
        calls.append((expert_id, shard_id))
        if expert_id == _NUM_LOGICAL:
            param.data[expert_id].copy_(loaded_weight)
            return True
        return False

    param.weight_loader = weight_loader
    mapping = [
        (_EXPERT_SUFFIX, _weight_name(0), 0, "w1"),
        (_EXPERT_SUFFIX, _weight_name(0), _NUM_LOGICAL, "w1"),
    ]
    captured = _install_mapping(monkeypatch, mapping)
    loaded_weight = torch.tensor([3.0, 4.0])

    loaded = model.load_weights([(_checkpoint_name(0), loaded_weight)])

    assert captured == [_NUM_REDUNDANT]
    assert calls == [(0, "w1"), (_NUM_LOGICAL, "w1")]
    torch.testing.assert_close(param.data[_NUM_LOGICAL], loaded_weight)
    torch.testing.assert_close(param.data[0], torch.full((2,), -1.0))
    assert loaded == {"layers.0.mlp.experts.routed_experts.w13_weight"}


def test_target_loader_skips_expert_weight_with_no_local_slot(monkeypatch):
    model = _target_model(_NUM_REDUNDANT)
    param = model.layers[0].mlp.experts.routed_experts.w13_weight
    calls = []

    def weight_loader(
        param,
        loaded_weight,
        weight_name,
        *,
        expert_id,
        shard_id,
        return_success,
    ):
        calls.append((expert_id, shard_id))
        return False

    param.weight_loader = weight_loader
    mapping = [
        (_EXPERT_SUFFIX, _weight_name(1), 1, "w1"),
        (_EXPERT_SUFFIX, _weight_name(1), _NUM_LOGICAL + 1, "w1"),
    ]
    captured = _install_mapping(monkeypatch, mapping)
    loaded_weight = torch.tensor([5.0, 6.0])

    loaded = model.load_weights([(_checkpoint_name(1), loaded_weight)])

    assert captured == [_NUM_REDUNDANT]
    assert calls == [(1, "w1"), (_NUM_LOGICAL + 1, "w1")]
    assert loaded == set()
    torch.testing.assert_close(param.data, torch.full_like(param.data, -1.0))
