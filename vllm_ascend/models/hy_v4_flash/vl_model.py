# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash text/vision composition using HYV4 processing and checkpoint layouts."""

import torch
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.nvidia.mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
)
from vllm.models.hy_v4.nvidia.vl_model import HYV4VLForConditionalGeneration
from vllm.models.hy_v4_flash.nvidia.vl_model import (
    HYV4FlashVLForConditionalGeneration as UpstreamFlashVL,
)
from vllm.models.hy_v4_flash.nvidia.vl_model import (
    HYV4FlashVLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec

from .model import AscendHYV4FlashForCausalLM, validate_runtime


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=HYV4FlashVLProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class HYV4FlashVLForConditionalGeneration(UpstreamFlashVL):
    language_model_architecture = "HYV4FlashForCausalLM"
    requires_raw_input_tokens = True
    supports_pp = True
    packed_modules_mapping = {
        **AscendHYV4FlashForCausalLM.packed_modules_mapping,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }
    # Apply the same indexer rename to checkpoint tensors and the FP8 exclusions.
    hf_to_vllm_mapper = HYV4VLForConditionalGeneration.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".compressed_indexer.": ".indexer."},
        orig_to_new_prefix={
            "language_model.model.model.": "language_model.model.",
            "language_model.model.lm_head": "language_model.lm_head",
        },
    )

    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        HYV4VLForConditionalGeneration.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.language_model.token_lookback_depth
        engram_hash = self.language_model.model.engram_hash
        if engram_hash is not None:
            engram_hash.visual_token_ids = (
                self.config.image_token_id,
                self.config.video_token_id,
            )
        for name, value in vars(self.config).items():
            if name.startswith("dfly_"):
                setattr(self.language_model.config, name, value)

    @staticmethod
    def get_model_state_cls():
        return AscendHYV4FlashForCausalLM.get_model_state_cls()

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        if not input_tokens or not mm_features:
            # Text positions depend only on length in both PD roles.
            return torch.arange(len(input_tokens)).repeat(3, 1), 0
        return super().get_mrope_input_positions(input_tokens, mm_features)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
        defer_hc_head=False,
        first_ihc_vocab=False,
        **kwargs,
    ):
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            prepared_engram=prepared_engram,
            defer_hc_head=defer_hc_head,
            first_ihc_vocab=first_ihc_vocab,
        )
