# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Load the official Qwen4 checkpoint through the pinned Qwen4Exp config."""

import transformers
from vllm.config.engram import _NGRAM_LAYER_FIELDS
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY


def _register_qwen4_moe_config() -> None:
    config_cls = getattr(transformers, "Qwen4ExpConfig", None)
    verify_config = MODELS_CONFIG_MAP.get("Qwen4ExpForConditionalGeneration")
    if config_cls is None or verify_config is None:
        return

    class Qwen4MoeConfigAdapter(config_cls):
        model_type = "qwen4_moe"

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            config = {**config_dict, "model_type": "qwen4_exp"}
            for name in ("text_config", "vision_config"):
                if isinstance(config.get(name), dict):
                    config[name] = {**config[name], "model_type": f"qwen4_exp_{name.removesuffix('_config')}"}
            return config_cls.from_dict(config, **kwargs)


    if "qwen4_moe" not in CONFIG_MAPPING and "qwen4_moe" not in _CONFIG_REGISTRY:
        _CONFIG_REGISTRY["qwen4_moe"] = Qwen4MoeConfigAdapter

    MODELS_CONFIG_MAP.setdefault(
        "Qwen4MoeForConditionalGeneration",
        verify_config,
    )

    _NGRAM_LAYER_FIELDS.setdefault("Qwen4MoeForConditionalGeneration", "ple_layer_ids")


_register_qwen4_moe_config()
