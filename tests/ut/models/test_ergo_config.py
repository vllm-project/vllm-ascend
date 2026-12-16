# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.models.ergo.config import ErgoConfig


def test_ergo_config_preserves_hybrid_layers_and_checkpoint_format():
    config = ErgoConfig(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=5,
        global_attention_every_n_layers=4,
        max_position_embeddings=1048576,
        quantization_config={"quant_method": "mxfp4"},
    )

    assert config.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    assert config.quantization_config is None
    config.quantization_config = {"quant_method": "mxfp4"}
    assert config.quantization_config is None
    restored = ErgoConfig.from_dict(config.to_dict())
    assert restored.checkpoint_quantization == {"quant_method": "mxfp4"}
    assert restored.layer_types == config.layer_types
    assert restored.max_position_embeddings == 1048576
