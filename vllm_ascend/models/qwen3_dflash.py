# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def post_process(self, vllm_config: VllmConfig) -> None:
        """Pass resolved masks to attention and align the auxiliary projection for QuaRot."""
        for layer in getattr(self.model, "layers", ()):
            attn = layer.self_attn
            if hasattr(attn.attn.impl, "layer_causal"):
                attn.attn.impl.layer_causal = attn.causal

        if get_rotation_path(vllm_config) is None:
            return

        fc = getattr(self.model, "fc", None)
        if fc is None:
            return
        if not isinstance(fc.quant_method, UnquantizedLinearMethod):
            raise ValueError("QuaRot alignment requires an unquantized DFlash FC.")

        align_draft_weights(self, fc, vllm_config)
