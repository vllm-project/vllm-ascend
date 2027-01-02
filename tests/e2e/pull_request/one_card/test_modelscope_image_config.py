# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import json

from transformers import Qwen2_5_VLConfig
from vllm import envs
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fusion.mm_input_norm import _load_norm_params


def test_modelscope_vision_normalization(tmp_path, monkeypatch):
    """Exercise platform registration and the split processor config used by Qwen4-VL."""
    monkeypatch.setattr(envs, "VLLM_USE_MODELSCOPE", True)
    Qwen2_5_VLConfig(architectures=["Qwen2_5_VLForConditionalGeneration"]).save_pretrained(tmp_path)
    (tmp_path / "processor_config.json").write_text('{"processor_class": "Qwen2_5_VLProcessor"}')
    settings = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3, "rescale_factor": 1 / 255}
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(settings))

    engine = EngineArgs(model=str(tmp_path), skip_tokenizer_init=True, max_model_len=4096).create_engine_config()
    params = _load_norm_params(engine.model_config)
    assert not params.is_identity
    assert params._asdict() == settings
