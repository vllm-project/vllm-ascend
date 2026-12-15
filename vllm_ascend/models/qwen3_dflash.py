# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def post_process(self, vllm_config: VllmConfig) -> None:
        """Align the auxiliary projection after vLLM resolves vocabulary sharing."""
        if not (getattr(self, "has_own_embed_tokens", False) and getattr(self, "has_own_lm_head", False)):
            return

        fc = getattr(self.model, "fc", None)
        weight = getattr(fc, "weight", None)
        if weight is None or not weight.is_floating_point():
            return
        if getattr(fc, "_quarot_aligned", False) or get_rotation_path(vllm_config) is None:
            return

        align_draft_weights(self, fc, vllm_config)
        fc._quarot_aligned = True
