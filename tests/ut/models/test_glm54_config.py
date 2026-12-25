# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import multimodal
from vllm_ascend.models.glm54.config import (
    Glm54Config,
    Glm54ModelConfig,
)
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.model import Glm54ForCausalLM


@pytest.fixture
def checkpoint_language_model():
    model = Glm54ForCausalLM.__new__(Glm54ForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=3)
    model.model = nn.Module()
    model.model.loop_layout = Glm54Layout(1, 1, 2, 3)
    model.model.damp_gates = nn.ModuleList(nn.Module() for _ in range(2))
    for gate in model.model.damp_gates:
        gate.proj = nn.Linear(4, 1)
    model.model.layers = nn.ModuleList(nn.Linear(4, 4, bias=False) for _ in range(4))
    model.make_empty_intermediate_tensors = Mock()
    return model


def test_checkpoint_loader_maps_cycle_gates_and_coda_without_loading_mtp_as_target(checkpoint_language_model):
    model = checkpoint_language_model
    weights = [
        ("model.language_model.layers.2.weight", torch.full((4, 4), 7.0)),
        ("model.language_model.layers.3.enorm.weight", torch.ones(4)),
    ]
    for cycle in range(2):
        weights += [
            (f"loop_region_gate_1_{cycle}.weight", torch.full((1, 4), cycle + 2.0)),
            (f"loop_region_gate_1_{cycle}.bias", torch.tensor([cycle + 0.25])),
        ]
    loaded = model.load_weights(iter(weights))
    assert loaded == {
        "model.layers.3.weight",
        *(f"model.damp_gates.{cycle}.proj.{param}" for cycle in range(2) for param in ("weight", "bias")),
    }
    assert torch.all(model.model.layers[3].weight == 7)
    for cycle in range(2):
        assert torch.all(model.model.damp_gates[cycle].proj.weight == cycle + 2)
        assert model.model.damp_gates[cycle].proj.bias[0] == cycle + 0.25
    with pytest.raises(ValueError, match="missing cycle gate tensors"):
        model.load_weights(iter(weights[:-1]))


@pytest.fixture
def checkpoint_multimodal_model(monkeypatch, checkpoint_language_model):
    config = Glm54Config(
        text_config={"hidden_size": 6144}, vision_config={"depth": 24, "hidden_size": 1024, "rms_norm_eps": 1e-5}
    )
    cls = multimodal.Glm54ForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "set_moe_parameters", lambda self: None)
    tower = Mock(return_value=nn.Linear(4, 1, bias=False))
    monkeypatch.setattr(multimodal, "Glm5NextVisionTransformer", tower)
    monkeypatch.setattr(multimodal, "build_mm_input_norm", lambda _: nn.Identity())
    monkeypatch.setattr(multimodal, "init_vllm_registered_model", lambda **kwargs: checkpoint_language_model)
    value = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=config,
            multimodal_config=SimpleNamespace(
                mm_encoder_tp_mode="weights",
                is_multimodal_pruning_enabled=lambda: False,
            ),
        )
    )
    return cls(vllm_config=value), tower, config


def test_multimodal_wrapper_keeps_vision_dimensions_and_disables_clamping(checkpoint_multimodal_model):
    _, tower, config = checkpoint_multimodal_model
    assert tower.call_args.args == (config.text_config, config.vision_config)
    assert tower.call_args.kwargs["apply_swiglu_limit"] is False
    assert tower.call_args.kwargs["norm_eps"] == 1e-5
    assert config.vision_config.depth == 24


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_target_loader_filters_only_standalone_rotation_weight(monkeypatch, checkpoint_multimodal_model, device):
    model, _, _ = checkpoint_multimodal_model
    monkeypatch.setattr(multimodal, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    names = ["model.visual.weight", "rot.weight", "model.rot.weight", "rot.weight_scale", "rot.weight.bias"]
    seen = []
    gates = {
        f"language_model.model.damp_gates.{cycle}.proj.{parameter}"
        for cycle in range(2)
        for parameter in ("weight", "bias")
    }

    def collect(self, weights):
        seen.extend(name for name, _ in weights)
        return gates

    monkeypatch.setattr(multimodal.Glm4vForConditionalGeneration, "load_weights", collect)
    assert model.load_weights((name, torch.ones(1)) for name in names) is gates
    assert seen == (names[:1] + names[2:] if device == AscendDeviceType.A3 else names)


def test_multimodal_loader_checks_cycle_gates_after_interleaved_weight_groups(checkpoint_multimodal_model, monkeypatch):
    monkeypatch.setattr(multimodal, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    model, _, _ = checkpoint_multimodal_model
    weights = [
        ("loop_region_gate_1_0.weight", torch.full((1, 4), 2.0)),
        ("loop_region_gate_1_0.bias", torch.tensor([0.25])),
        ("model.visual.weight", torch.full((1, 4), 4.0)),
        ("rot.weight", torch.ones(1)),
        ("loop_region_gate_1_1.weight", torch.full((1, 4), 3.0)),
        ("loop_region_gate_1_1.bias", torch.tensor([1.25])),
    ]
    loaded = model.load_weights(iter(weights))
    assert loaded == {
        "visual.weight",
        *(
            f"language_model.model.damp_gates.{cycle}.proj.{parameter}"
            for cycle in range(2)
            for parameter in ("weight", "bias")
        ),
    }
    assert torch.all(model.visual.weight == 4)
    for cycle, gate in enumerate(model.language_model.model.damp_gates):
        assert torch.all(gate.proj.weight == cycle + 2)
        assert gate.proj.bias[0] == cycle + 0.25
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.1\.proj\.bias"):
        model.load_weights(iter(weights[:-1]))


def test_config_registration_loads_nested_checkpoint_types(tmp_path):
    from transformers import AutoConfig

    from vllm_ascend.patch.platform import patch_glm54_config

    config = Glm54Config(
        text_config={"num_hidden_layers": 3, "indexer_types": ["full", "shared", "full"]},
        vision_config={"depth": 24, "hidden_size": 1024},
    )
    config.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, Glm54Config)
    assert loaded.text_config.index_topk_pattern == "FSF"
    assert loaded.text_config.num_hidden_layers == 3
    assert loaded.vision_config.depth == 24
    assert patch_glm54_config.MODELS_CONFIG_MAP["GlmLoopForConditionalGeneration"] is Glm54ModelConfig
