# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Quantize staged BF16 layers into Ascend MXFP8 weights and E8M0 scales."""

import torch
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.quantization.method_adapters import AscendOnlineFusedMoEMethod, AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
    quantize_mxfp8_weight,
)


def _convert_weight(layer: torch.nn.Module, name: str, scale_alg: int) -> None:
    weight, scale = quantize_mxfp8_weight(getattr(layer, name).contiguous(), scale_alg)
    replace_parameter(layer, name, weight)
    replace_parameter(layer, f"{name}_scale", scale)


@register_weight_loader_v2_supported_method
class AscendMxfp8OnlineLinearMethod(AscendOnlineLinearMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicLinearMethod
    quant_method: AscendW8A8MXFP8DynamicLinearMethod

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        # DummyModelLoader initializes tensors directly, bypassing the shard loaders.
        if get_layerwise_info(layer).loaded_weights:
            error = self.get_linear_load_error(layer)
            if error:
                raise ValueError(error)
        _convert_weight(layer, "weight", self.quant_method.dynamic_mx_quant_scale_alg)


class AscendMxfp8OnlineMoEMethod(AscendOnlineFusedMoEMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicFusedMoEMethod
    quant_method: AscendW8A8MXFP8DynamicFusedMoEMethod

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        if get_layerwise_info(layer).loaded_weights:
            error = self.get_expert_load_error(layer)
            if error:
                raise ValueError(error)
        self._zero_padding(layer)
        for name in ("w13_weight", "w2_weight"):
            _convert_weight(layer, name, self.quant_method._dynamic_mx_quant_scale_alg)
