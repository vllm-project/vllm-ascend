# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from copy import copy

from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig


class AscendFlashDFlyConfig(HYV4FlashDFlySpeculatorConfig):
    """Use the upstream draft policy with an embedded ModelSlim draft."""

    speculator_class = "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator"

    kv_cache_config_builder_class = "vllm_ascend.worker.v2.spec_decode.dfly.cache_config.DFlyKVCacheConfigBuilder"

    @classmethod
    def adapt_draft_model_config(cls, spec):
        target, draft = spec.target_model_config, spec.draft_model_config
        if target.quantization != "ascend":
            return super().adapt_draft_model_config(spec)
        if draft.quantization not in (None, "ascend") or spec.quantization not in (None, "ascend"):
            raise ValueError("HY4 DFly must use the target ModelSlim checkpoint")

        # The Ascend loader resolves the quantization of each embedded tensor
        # from ModelSlim. Run the upstream shape, topology and RoPE checks on
        # local copies without entering its CUDA quantizer validation.
        validation = copy(spec)
        validation.target_model_config = copy(target)
        validation.draft_model_config = copy(draft)
        validation.target_model_config.quantization = None
        validation.draft_model_config.quantization = None
        validation.quantization = None
        super().adapt_draft_model_config(validation)
        draft.model_weights = target.model_weights
        draft.quantization = "ascend"
