# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._bind_draft_layer_causality()

    def _bind_draft_layer_causality(self) -> None:
        """Expose each layer's resolved mask on the inner Attention before FA3 builds group metadata."""
        for layer in self.model.layers:
            self_attn = layer.self_attn
            self_attn.attn.layer_causal = self_attn.causal

    def post_process(self, vllm_config: VllmConfig) -> None:
        """Align the auxiliary projection and rebuild any shared vocabulary layers."""
        if get_rotation_path(vllm_config) is None:
            return

        fc = getattr(self.model, "fc", None)
        if fc is None:
            return
        if not isinstance(fc.quant_method, UnquantizedLinearMethod):
            raise ValueError("QuaRot alignment requires an unquantized DFlash FC.")

        align_draft_weights(self, fc, vllm_config)
