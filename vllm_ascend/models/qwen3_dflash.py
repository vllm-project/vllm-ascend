# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

from vllm_ascend.models.glm5next.adaptive import glm_verification_method
from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def post_process(self, vllm_config: VllmConfig) -> None:
        if glm_verification_method(vllm_config) != "dflash" or get_rotation_path(vllm_config) is None:
            return
        fc = getattr(self.model, "fc", None)
        if fc is None or not isinstance(fc.quant_method, UnquantizedLinearMethod):
            raise ValueError("GLM QuaRot DFlash requires an unquantized auxiliary hidden-state projection")
        align_draft_weights(self, fc, vllm_config)
