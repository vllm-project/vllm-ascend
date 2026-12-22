# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.models.qwen4_dmtp import (
    Qwen4DMTPDecoderLayer,
    Qwen4DMTPForCausalLM,
    Qwen4DMTPModel,
)

from vllm_ascend.models.qwen3_dflash2 import CandidateSelector, DFlash2Qwen3ForCausalLM, DFlashGroupedConv
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights


class AscendQwen4DMTPDecoderLayer(Qwen4DMTPDecoderLayer):
    grouped_conv_cls = DFlashGroupedConv
    make_hc = staticmethod(AscendTextGatedResidual)


class AscendQwen4DMTPModel(Qwen4DMTPModel):
    decoder_layer_cls = AscendQwen4DMTPDecoderLayer
    candidate_selector_cls = CandidateSelector
    make_hc = staticmethod(AscendTextGatedResidual)


class AscendQwen4DMTPForCausalLM(DFlash2Qwen3ForCausalLM, Qwen4DMTPForCausalLM):
    model_cls = AscendQwen4DMTPModel
    speculator_config_class = Qwen4DMTPForCausalLM.speculator_config_class

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)
