# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Layerwise online quantization methods for Ascend.

Use the online bases to create high-precision meta parameters and install
layerwise loaders. The Ascend adapters own layout conversion and inference.
"""

import torch
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.utils import replace_parameter

from .method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from .methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
    quantize_mxfp8_weight,
)


class AscendMxfp8OnlineLinearMethod(AscendLinearMethod, OnlineLinearBase):
    """Quantize a complete linear shard before the Ascend layout conversion."""

    activation_quant_key = None
    quant_method: AscendW8A8MXFP8DynamicLinearMethod
    create_weights = OnlineLinearBase.create_weights

    def __init__(self) -> None:
        super().__init__(AscendW8A8MXFP8DynamicLinearMethod())

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight, scale = quantize_mxfp8_weight(
            self.get_weight_for_quantization(layer).contiguous(), self.quant_method.dynamic_mx_quant_scale_alg
        )
        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", scale)
        super().process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)


class AscendMxfp8OnlineMoEMethod(AscendFusedMoEMethod, OnlineMoEMethodBase):
    """Quantize routed experts after the layerwise loader assembles their shards."""

    quant_method: AscendW8A8MXFP8DynamicFusedMoEMethod
    create_weights = OnlineMoEMethodBase.create_weights

    def __init__(self, *, moe: FusedMoEConfig) -> None:
        super().__init__(AscendW8A8MXFP8DynamicFusedMoEMethod(), moe)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        def quantize(w13: torch.Tensor, w2: torch.Tensor):
            scale_alg = self.quant_method._dynamic_mx_quant_scale_alg
            return (
                *quantize_mxfp8_weight(w13.contiguous(), scale_alg),
                *quantize_mxfp8_weight(w2.contiguous(), scale_alg),
            )

        w13, w13_scale, w2, w2_scale = self.quantize_weights(layer, quantize)
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w2_weight_scale", w2_scale)
        super().process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)
