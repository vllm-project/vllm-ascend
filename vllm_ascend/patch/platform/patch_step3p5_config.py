# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declare Step3.5/Step3.7's CANN FA v1 capability on the model config."""

# TODO: This is a temporary Ascend-side compatibility adapter that registers a
# Step3 model-config capability in MODELS_CONFIG_MAP. Sunset this patch if:
#   1. vLLM exposes a platform-agnostic extension point for platform plugins to
#      declare model attention-backend eligibility without patching
#      MODELS_CONFIG_MAP, or
#   2. Step3.5/Step3.7 support is retired in vllm-ascend.
# Otherwise this patch remains until one of these conditions is met.

from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig


class AscendStep3p5ModelConfig(VerifyAndUpdateConfig):
    """Declare FA v1 capability for Step3.5/Step3.7 targets and MTP drafts."""

    @staticmethod
    def verify_and_update_model_config(model_config) -> None:
        hf_config = model_config.hf_config
        hf_config.supports_step3p5_flash_attn = True
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            text_config.supports_step3p5_flash_attn = True


for _architecture in (
    "Step3p5ForCausalLM",
    "Step3p7ForConditionalGeneration",
    "Step3p5MTP",
):
    MODELS_CONFIG_MAP[_architecture] = AscendStep3p5ModelConfig
