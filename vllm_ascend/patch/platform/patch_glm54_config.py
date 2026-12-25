# SPDX-License-Identifier: Apache-2.0

from transformers import AutoConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.model_arch_config_convertor import MODEL_ARCH_CONFIG_CONVERTORS

from vllm_ascend.models.glm54.config import (
    Glm54Architecture,
    Glm54Config,
    Glm54ModelConfig,
    Glm54TextConfig,
    Glm54VisionConfig,
)

for config in (Glm54Config, Glm54TextConfig, Glm54VisionConfig):
    AutoConfig.register(config.model_type, config, exist_ok=True)
    _CONFIG_REGISTRY[config.model_type] = config
for model_type in (Glm54Config.model_type, Glm54TextConfig.model_type):
    MODEL_ARCH_CONFIG_CONVERTORS[model_type] = Glm54Architecture
for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
    MODELS_CONFIG_MAP[architecture] = Glm54ModelConfig
