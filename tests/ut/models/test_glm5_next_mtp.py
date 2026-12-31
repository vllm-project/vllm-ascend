# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from transformers import Glm5NextTextConfig
from vllm.config.speculative import SpeculativeConfig

from vllm_ascend.models.glm5next.model import (
    Glm5NextForConditionalGeneration,
    get_spec_layer_idx_from_weight_name,
)
from vllm_ascend.models.glm5next.mtp import Glm5NextMTP


def test_get_spec_layer_idx_accepts_checkpoint_prefixes():
    config = SimpleNamespace(
        num_hidden_layers=45,
        num_nextn_predict_layers=2,
    )

    assert get_spec_layer_idx_from_weight_name(config, "model.layers.45.enorm.weight") == 45
    assert get_spec_layer_idx_from_weight_name(config, "layers.46.self_attn.q_a_proj.weight") == 46
    assert get_spec_layer_idx_from_weight_name(config, "model.layers.44.mlp.weight") is None
    assert get_spec_layer_idx_from_weight_name(config, "rot.weight") is None


def test_mtp_rewrites_layer_and_shared_weight_names():
    mtp = object.__new__(Glm5NextMTP)

    assert (
        mtp._rewrite_spec_layer_name(
            45,
            "model.layers.45.self_attn.q_a_proj.weight",
        )
        == "model.layers.45.mtp_block.self_attn.q_a_proj.weight"
    )
    assert (
        mtp._rewrite_spec_layer_name(
            45,
            "model.layers.45.shared_head.norm.weight",
        )
        == "model.layers.45.shared_head.norm.weight"
    )


def test_multimodal_mapper_flattens_modelslim_forget_gate_prefix():
    weight_name = "model.language_model.layers.0.self_attn.forget_gate.f_b_proj.weight"

    assert (
        Glm5NextForConditionalGeneration.hf_to_vllm_mapper._map_name(weight_name)
        == "language_model.model.layers.0.self_attn.f_b_proj.weight"
    )

    assert (
        Glm5NextForConditionalGeneration.hf_to_vllm_mapper._map_name("model.language_model.layers.1.attn_hc.fn")
        == "language_model.model.layers.1.hc_attn_fn"
    )
    assert (
        Glm5NextForConditionalGeneration.hf_to_vllm_mapper._map_name("model.language_model.layers.1.ffn_hc.scale")
        == "language_model.model.layers.1.hc_ffn_scale"
    )


def test_glm5_speculative_config_selects_mtp_architecture():
    config = Glm5NextTextConfig(
        architectures=["Glm5NextForCausalLM"],
        num_nextn_predict_layers=2,
    )

    result = SpeculativeConfig.hf_config_override(config)

    assert result.model_type == "glm5_next_mtp"
    assert result.n_predict == 2
    assert result.architectures == ["Glm5NextMTPModel"]
