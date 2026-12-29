# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from vllm.model_executor.models.d3 import D3ForSequenceClassification, D3ProcessingInfo
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_ascend.models.qwen3_5.vision import AscendQwen3_5VLProcessor, _AscendProcessorMixin
from vllm_ascend.models.qwen3_5.vl_model import Qwen3_5VLMixin


class AscendD3ProcessingInfo(_AscendProcessorMixin, D3ProcessingInfo):
    pass


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendD3ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendD3ForSequenceClassification(Qwen3_5VLMixin, D3ForSequenceClassification):
    """D3 on the Ascend device-side Qwen3.5-VL preprocessing path.

    Keep the upstream classification wrapper and readout weights. The
    Qwen3.5 backbone shares the device preprocessing and decoder adaptation
    used by the generative model.
    """

    # `is_unused_checkpoint_weight` must stay directly callable on the class (see
    # `tests/ut/models/test_d3_registration.py`); upstream defines it as a plain
    # instance method, so redeclare it as `staticmethod` here rather than
    # reusing `super()`'s version, which needs a bound instance.
    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return name == "weight"
