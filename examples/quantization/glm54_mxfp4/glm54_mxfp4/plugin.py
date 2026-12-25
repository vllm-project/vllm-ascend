# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader

from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

from .format import FORMAT, adapt_weights, modelslim_description


class GlmMXFP4Config(AscendModelSlimConfig):
    """Select the Ascend ModelSlim backend only for mixed GLM Loop checkpoints."""

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            getattr(hf_config, "model_type", None) in ("glm_loop", "glm_loop_text", "glm_loop_mtp")
            and isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") == "mxfp4"
            and hf_quant_cfg.get("fp8_channelwise_layers")
        ):
            if user_quant not in (None, "mxfp4", FORMAT):
                raise ValueError(f"Incompatible quantization override: {user_quant}")
            return FORMAT
        return None

    @classmethod
    def from_config(cls, config):
        return cls(modelslim_description(config))


class GlmMXFP4Loader(DefaultModelLoader):
    """Reuse the vLLM safetensors reader, including expert-parallel filtering."""

    def __init__(self, load_config):
        super().__init__(replace(load_config, load_format="safetensors"))

    def get_all_weights(self, model_config, model):
        if model_config.quantization != FORMAT:
            raise ValueError(f"Expected {FORMAT} quantization, got {model_config.quantization}")
        yield from adapt_weights(super().get_all_weights(model_config, model))


def register_backend():
    register_quantization_config(FORMAT)(GlmMXFP4Config)
    register_model_loader(FORMAT)(GlmMXFP4Loader)
