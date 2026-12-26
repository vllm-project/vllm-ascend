# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError
from torch import nn
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_ascend.models.glm54 import multimodal
from vllm_ascend.models.glm54.config import (
    Glm54ModelConfig,
    GlmLoopConfig,
    GlmLoopTextConfig,
)
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.model import Glm54ForCausalLM
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config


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
    finalize_model_weights(model)
    assert loaded == {
        "model.layers.3.weight",
        *(f"model.damp_gates.{cycle}.proj.{param}" for cycle in range(2) for param in ("weight", "bias")),
    }
    assert torch.all(model.model.layers[3].weight == 7)
    for cycle in range(2):
        assert torch.all(model.model.damp_gates[cycle].proj.weight == cycle + 2)
        assert model.model.damp_gates[cycle].proj.bias[0] == cycle + 0.25
    model.load_weights(iter(weights[:-1]))
    with pytest.raises(ValueError, match="missing cycle gate tensors"):
        finalize_model_weights(model)


@pytest.mark.parametrize("split", [1, 3], ids=["gates-last", "gates-split"])
def test_cycle_gates_are_checked_once_per_weight_update(checkpoint_language_model, split):
    model = checkpoint_language_model
    weights = [
        ("model.layers.0.weight", torch.ones(4, 4)),
        ("loop_region_gate_1_0.weight", torch.ones(1, 4)),
        ("loop_region_gate_1_0.bias", torch.ones(1)),
        ("loop_region_gate_1_1.weight", torch.ones(1, 4)),
        ("loop_region_gate_1_1.bias", torch.ones(1)),
    ]
    finalize_model_weights(model)
    model.load_weights(iter(weights[:split]))
    model.load_weights(iter(weights[split:]))
    finalize_model_weights(model)

    model.load_weights(iter(weights[:split]))
    model.load_weights(iter(weights[split:-1]))
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.1\.proj\.bias"):
        finalize_model_weights(model)
    model.load_weights(iter(weights[-1:]))
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.0\.proj\.weight"):
        finalize_model_weights(model)


def test_failed_bucket_does_not_supply_gates_to_the_next_update(checkpoint_language_model):
    model = checkpoint_language_model
    model.load_weights([("loop_region_gate_1_0.weight", torch.ones(1, 4))])

    def interrupted():
        yield "loop_region_gate_1_0.bias", torch.ones(1)
        raise RuntimeError("interrupted transfer")

    with pytest.raises(RuntimeError, match="interrupted transfer"):
        model.load_weights(interrupted())
    model.load_weights([("model.layers.0.weight", torch.ones(4, 4))])
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.0\.proj\.weight"):
        finalize_model_weights(model)


@pytest.fixture
def checkpoint_multimodal_model(monkeypatch, checkpoint_language_model):
    config = GlmLoopConfig(
        text_config={"hidden_size": 6144}, vision_config={"depth": 24, "hidden_size": 1024, "rms_norm_eps": 1e-5}
    )
    cls = multimodal.Glm54ForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "set_moe_parameters", lambda self: None)
    tower = Mock(return_value=nn.Linear(4, 1, bias=False))
    monkeypatch.setattr(multimodal, "Glm54VisionTransformer", tower)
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


def test_multimodal_wrapper_keeps_vision_dimensions_and_norm_epsilon(checkpoint_multimodal_model):
    _, tower, config = checkpoint_multimodal_model
    assert tower.call_args.args == (config.text_config, config.vision_config)
    assert tower.call_args.kwargs["norm_eps"] == 1e-5
    assert config.vision_config.depth == 24


def test_target_loader_filters_only_standalone_rotation_weight(monkeypatch, checkpoint_multimodal_model):
    model, _, _ = checkpoint_multimodal_model
    names = ["model.visual.weight", "rot.weight", "model.rot.weight", "rot.weight_scale", "rot.weight.bias"]
    seen: list[str] = []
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
    assert seen == ["model.visual.weight", "model.rot.weight", "rot.weight_scale", "rot.weight.bias"]


def test_multimodal_loader_checks_cycle_gates_after_interleaved_weight_groups(checkpoint_multimodal_model):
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
    finalize_model_weights(model)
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
    model.load_weights(iter(weights[:3]))
    model.load_weights(iter(weights[3:]))
    finalize_model_weights(model)
    model.load_weights(iter(weights[:-1]))
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.1\.proj\.bias"):
        finalize_model_weights(model)


@pytest.mark.parametrize("multimodal", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_mxfp8_exclusions_are_normalized_before_modelopt(multimodal, explicit):
    quant = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "modules_to_not_convert": ["model.language_model.layers.2.self_attn.o_proj"],
    }
    if explicit:
        quant["ignored_layers"] = ["lm_head"]
    text = GlmLoopTextConfig(
        first_k_dense_replace=1,
        num_hidden_layers=3,
        loop_prelude_layers=1,
        loop_layers=1,
        loop_cycles=2,
        loop_coda_layers=1,
        loop_swa_window=128,
    )
    outer = SimpleNamespace(text_config=text) if multimodal else text
    outer.quantization_config = quant
    config = SimpleNamespace(hf_config=outer, hf_text_config=text, get_model_arch_config=Mock())
    Glm54ModelConfig.verify_and_update_model_config(config)
    Glm54ModelConfig.verify_and_update_model_config(config)
    parser = AscendModelOptMxFp8Config.from_config(outer.quantization_config)
    prefix = "language_model.model." if multimodal else "model."
    expected = ["lm_head"] if explicit else [prefix + "layers.3.self_attn.o_proj", "lm_head", "*.head"]
    assert parser.exclude_modules == expected
    assert quant["modules_to_not_convert"] == ["model.language_model.layers.2.self_attn.o_proj"]


@pytest.mark.parametrize("multimodal", [False, True])
def test_modelslim_maps_physical_layers_before_indexer_selection(multimodal):
    text = GlmLoopTextConfig(num_hidden_layers=78, loop_prelude_layers=26, loop_layers=28, loop_cycles=2)
    config = GlmLoopConfig(text_config=text) if multimodal else text
    description = {
        "model.language_model.layers.54.self_attn.kv_b_proj.weight": "FLOAT",
        "model.layers.26.self_attn.indexer.quant_type": "FLOAT",
        "language_model.model.layers.54.self_attn.indexer.quant_type": "C8",
        "model.layers.78.self_attn.indexer.quant_type": "C8",
        "indexer_quant_type": "C8",
        "optional": {"version": 1},
    }
    quant = modelslim_config.AscendModelSlimConfig(description.copy())
    quant.maybe_update_config("unused", config)
    quant.maybe_update_config("unused", config)
    assert quant.quant_description == {
        "model.layers.82.self_attn.kv_b_proj.weight": "FLOAT",
        "model.layers.26.self_attn.indexer.quant_type": "FLOAT",
        "model.layers.82.self_attn.indexer.quant_type": "C8",
        "indexer_quant_type": "C8",
        "optional": {"version": 1},
    }
    assert set(quant.indexer_quant_layers) == {26, 82}


@pytest.mark.parametrize("use_vision", [False, True])
def test_modelslim_packed_projections_follow_the_model_namespace(use_vision):
    text = GlmLoopTextConfig(
        num_hidden_layers=6, loop_prelude_layers=2, loop_layers=2, loop_coda_layers=2, first_k_dense_replace=2
    )
    config = GlmLoopConfig(text_config=text) if use_vision else text
    model_cls = multimodal.Glm54ForConditionalGeneration if use_vision else Glm54ForCausalLM
    quant_description = {
        "model.language_model.layers.0.self_attn.q_a_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.0.self_attn.kv_b_proj.weight": "FLOAT",
        "model.language_model.layers.0.mlp.gate_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.0.mlp.up_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.3.mlp.experts.0.up_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.3.mlp.experts.0.down_proj.weight": "W8A8_DYNAMIC",
        "lm_head.weight": "FLOAT",
    }
    quant = modelslim_config.AscendModelSlimConfig(quant_description)
    quant.maybe_update_config("unused", config)
    configure_quant_config(quant, model_cls)
    prefix = "language_model." if use_vision else ""
    for name, expected in (
        ("model.layers.0.self_attn.fused_qkv_a_proj", "W8A8_DYNAMIC"),
        ("model.layers.0.self_attn.kv_b_proj", None),
        ("model.layers.0.mlp.gate_up_proj", "W8A8_DYNAMIC"),
        ("model.layers.3.mlp.experts", "W8A8_DYNAMIC"),
        ("lm_head", None),
    ):
        assert (
            modelslim_config.get_quant_type_for_layer(
                quant.quant_description, prefix + name, quant.packed_modules_mapping
            )
            == expected
        )


def test_default_loop_config_expands_once_and_preserves_physical_layers():
    outer = GlmLoopConfig()
    text = outer.text_config
    assert text.num_hidden_layers == 78
    assert (text.loop_prelude_layers, text.loop_layers, text.loop_cycles, text.loop_coda_layers) == (26, 28, 2, 24)
    assert text.loop_swa_window == 128
    assert outer.index_topk == text.index_topk == 2048
    assert text.n_group == text.topk_group == 1 and text.norm_topk_prob
    assert text.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 75
    assert text.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text.qk_head_dim == 256 and text.head_dim == text.qk_rope_head_dim == 64
    assert outer.vision_config.depth == 24
    assert outer.vision_config.patch_size == 14
    assert (outer.image_token_id, outer.video_token_id) == (154854, 154855)
    model = SimpleNamespace(hf_config=outer, hf_text_config=text, get_model_arch_config=Mock())
    for _ in range(2):
        Glm54ModelConfig.verify_and_update_model_config(model)
        assert text.num_hidden_layers == 106
        assert text.loop_physical_num_hidden_layers == len(text.indexer_types) == 78
        assert text.index_topk_pattern == "F" * 54 + "S" * 28 + "F" * 24


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"index_topk": 1024}, "index_topk=2048"),
        ({"n_group": 2}, "single expert group"),
        ({"topk_group": 2}, "single expert group"),
        ({"norm_topk_prob": False}, "normalized Top-K"),
        ({"qk_rope_head_dim": 63}, "qk_rope_head_dim"),
        ({"q_lora_rank": 0}, "Q-LoRA"),
        ({"rope_interleave": False}, "interleaved MRoPE"),
        ({"indexer_rope_interleave": False}, "interleaved MRoPE"),
        ({"num_hidden_layers": 77}, "physical layers"),
        ({"first_k_dense_replace": 27}, "dense prefix"),
        ({"indexer_types": ["shared"] * 78}, "starting with full"),
    ],
)
def test_loop_rejects_unsupported_architecture(overrides, message):
    with pytest.raises(ValueError, match=message):
        GlmLoopTextConfig(**overrides)


def test_loop_requires_an_integer_q_lora_rank():
    with pytest.raises(StrictDataclassFieldValidationError, match="q_lora_rank"):
        GlmLoopTextConfig(q_lora_rank=None)


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"mrope_section": [0, 16, 16]},
        {"mrope_section": [16, 16]},
        {"mrope_section": [8, 12, 11]},
        {"mrope_section": [8, 12, 12], "partial_rotary_factor": 0.5},
        {"mrope_section": [8, 12, 12], "rope_type": "linear", "factor": 2.0},
    ],
)
def test_loop_requires_full_interleaved_mrope(parameters):
    with pytest.raises(ValueError, match="mrope_section|default RoPE"):
        GlmLoopTextConfig(rope_parameters={"rope_type": "default", "rope_theta": 1_000_000, **parameters})


def test_config_registration_loads_nested_checkpoint_types(tmp_path):
    from transformers import AutoConfig

    from vllm_ascend.patch.platform import patch_glm54_config

    config = GlmLoopConfig(
        text_config={
            "num_hidden_layers": 3,
            "loop_prelude_layers": 1,
            "loop_layers": 1,
            "loop_coda_layers": 1,
            "first_k_dense_replace": 1,
            "indexer_types": ["full", "shared", "full"],
        },
        vision_config={"depth": 24, "hidden_size": 1024},
    )
    config.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, GlmLoopConfig)
    assert loaded.text_config.index_topk_pattern == "FSF"
    assert loaded.text_config.num_hidden_layers == 3
    assert loaded.vision_config.depth == 24
    assert patch_glm54_config.MODELS_CONFIG_MAP["GlmLoopForConditionalGeneration"] is Glm54ModelConfig
