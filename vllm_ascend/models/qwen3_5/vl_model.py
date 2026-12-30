# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 multimodal entry points for dense and MoE backbones."""

from typing import TYPE_CHECKING

from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessingInfo,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY

from .model import QwenGDNStateMixin, adapt_decoder_layers
from .vision import AscendQwen3_5VLProcessor, _AscendProcessorMixin, _AscendVLPreprocessMixin

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase


class AscendQwen3_5ProcessingInfo(_AscendProcessorMixin, Qwen3_5ProcessingInfo):
    pass


class AscendQwen3_5MoeProcessingInfo(_AscendProcessorMixin, Qwen3_5MoeProcessingInfo):
    pass


class Qwen3_5VLMixin(_AscendVLPreprocessMixin):
    """Adapt Qwen3.5 backbones, including the D3 and Clef Flash pooling models."""

    if TYPE_CHECKING:
        language_model: Qwen3_5ForCausalLMBase

    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_decoder_layers(self.language_model.model.layers, vllm_config)


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3_5ForConditionalGeneration(QwenGDNStateMixin, Qwen3_5VLMixin, Qwen3_5ForConditionalGeneration):
    pass


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3_5MoeForConditionalGeneration(QwenGDNStateMixin, Qwen3_5VLMixin, Qwen3_5MoeForConditionalGeneration):
    def process_weights_after_loading(self) -> None:
        # vLLM finalizes the model after W4A8 packing and before the first profile.
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if callable(parent_hook):
            parent_hook()

        from vllm_ascend.ops.fused_moe.qwen_add_rms_norm_moe import initialize_qwen_moe_adapters

        initialize_qwen_moe_adapters(self, getattr(self.language_model, "vllm_config", None))
