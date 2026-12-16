# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig
from vllm.config import LoadConfig

from vllm_ascend.quantization.configs.modelslim_config import get_quant_type_for_layer
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm_ascend.worker.v2.spec_decode.dfly.speculator import _get_draft_quant_config


def _draft_config(path, hf, quantization):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(path),
            revision=None,
            quantization=quantization,
            quantization_config=None,
            hf_config=hf,
            hf_text_config=hf,
            hf_overrides={},
            dtype=torch.bfloat16,
        ),
        load_config=LoadConfig(),
    )


def test_draft_loads_modelslim_file_before_mapping_float_layers(tmp_path):
    description = {
        "model_quant_type": "W4A8_MXFP",
        "group_size": 32,
        "model.layers.1.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
        "model.dfly_layers.0.mlp.gate_proj.weight": "FLOAT",
        "model.dfly_layers.0.mlp.up_proj.weight": "FLOAT",
        "model.dfly_layers.0.mlp.down_proj.weight": "FLOAT",
    }
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    config = _draft_config(tmp_path, PretrainedConfig(num_hidden_layers=1), "ascend")
    quant = _get_draft_quant_config(config)
    assert quant.quant_description["dfly.layers.0.mlp.gate_proj.weight"] == "FLOAT"
    assert quant.quant_description["model.layers.1.mlp.experts.0.gate_proj.weight"] == "W4A8_MXFP"
    assert (
        get_quant_type_for_layer(
            quant.quant_description, "dfly.layers.0.mlp.gate_up_proj", quant.packed_modules_mapping
        )
        is None
    )


def test_draft_preserves_native_fp8_exclusions(tmp_path):
    hf = PretrainedConfig(
        num_hidden_layers=1,
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.dfly_layers.0.mlp"],
        },
    )
    quant = _get_draft_quant_config(_draft_config(tmp_path, hf, "fp8"))
    assert tuple(quant.weight_block_size) == (128, 128)
    assert "dfly.layers.0.mlp" in quant.ignored_layers
