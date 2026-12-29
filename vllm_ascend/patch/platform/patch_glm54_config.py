# SPDX-License-Identifier: Apache-2.0

from transformers import AutoConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.model_arch_config_convertor import MODEL_ARCH_CONFIG_CONVERTORS

from vllm_ascend.models.glm54.config import (
    GLM54_MTP_TYPE,
    GLM54_TARGET_TYPES,
    Glm54Architecture,
    Glm54ModelConfig,
    Glm54MTPArchitecture,
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)

for config in (GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig):
    AutoConfig.register(config.model_type, config, exist_ok=True)
    _CONFIG_REGISTRY[config.model_type] = config
for model_type in GLM54_TARGET_TYPES:
    MODEL_ARCH_CONFIG_CONVERTORS[model_type] = Glm54Architecture
MODEL_ARCH_CONFIG_CONVERTORS.setdefault(GLM54_MTP_TYPE, Glm54MTPArchitecture)
for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
    MODELS_CONFIG_MAP[architecture] = Glm54ModelConfig
