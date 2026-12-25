# SPDX-License-Identifier: Apache-2.0
"""Recognize GLM Loop checkpoints with MXFP4 experts and FP8 linears."""

from vllm.model_executor.layers.quantization import register_quantization_config

from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.glm_mxfp4 import GLM_MXFP4, modelslim_description


@register_quantization_config(GLM_MXFP4)
class GlmMXFP4Config(AscendModelSlimConfig):
    """Select the Ascend ModelSlim backend only for mixed GLM Loop checkpoints."""

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            getattr(hf_config, "model_type", None) in ("glm_loop", "glm_loop_text")
            and isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") == "mxfp4"
            and hf_quant_cfg.get("fp8_channelwise_layers")
        ):
            if user_quant not in (None, "mxfp4", GLM_MXFP4):
                raise ValueError(f"Incompatible quantization override: {user_quant}")
            return GLM_MXFP4
        return None

    # Keep the inherited backend name "ascend" for GLM Loop validation.
    @classmethod
    def from_config(cls, config):
        return cls(modelslim_description(config))
