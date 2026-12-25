# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend checkpoint loaders for direct online quantization."""

from functools import partial

import torch
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.config.quantization import QuantSpec
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.loading import quantize_on_load
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kMxfp8Static

from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Use upstream spec and target matching with native Ascend MXFP8 methods."""

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if envs.VLLM_RELOAD_MODE != "direct":
            raise NotImplementedError("Ascend online quantization requires VLLM_RELOAD_MODE=direct")
        return super().get_quant_method(layer, prefix)

    def get_checkpoint_method(
        self, layer: torch.nn.Module, spec: QuantSpec, default: QuantKey | None
    ) -> QuantizeMethodBase | None:
        if spec.weight != kMxfp8Static or spec.activation != default or spec.hadamard_size is not None:
            return None

        from ..method_adapters import AscendFusedMoEMethod, AscendLinearMethod
        from ..methods.w8a8.w8a8_mxfp8 import (
            AscendW8A8MXFP8DynamicFusedMoEMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
            quantize_mxfp8_weight,
        )

        if isinstance(layer, RoutedExperts):
            method = AscendFusedMoEMethod(AscendW8A8MXFP8DynamicFusedMoEMethod(), layer.moe_config)
            names = ("w13_weight", "w2_weight")
        elif isinstance(layer, LinearBase):
            method = AscendLinearMethod(AscendW8A8MXFP8DynamicLinearMethod())
            names = ("weight",)
        else:
            return None

        # The transfer thread need not have the model construction context.
        quantize = partial(quantize_mxfp8_weight, scale_alg=get_dynamic_mx_quant_scale_alg(get_current_vllm_config()))
        create_weights = method.create_weights

        def create_weights_quantized_on_load(layer, *args, **kwargs):
            create_weights(layer, *args, **kwargs)
            for name in names:
                quantize_on_load(layer, name, quantize, f"{name}_scale")

        method.create_weights = create_weights_quantized_on_load
        return method
