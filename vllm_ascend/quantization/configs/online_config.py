# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend online quantization for layerwise and direct weight loading."""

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

    def _get_method_cls(
        self, spec: QuantSpec | None, table: dict[QuantKey, type], layer_cls: type[torch.nn.Module]
    ) -> type | None:
        cls = super()._get_method_cls(spec, table, layer_cls)
        # Direct uses the upstream class for spec validation only. The hook
        # below constructs the actual checkpoint method.
        if cls is None or envs.VLLM_RELOAD_MODE == "direct":
            return cls
        if spec is None or spec.weight != kMxfp8Static:
            raise NotImplementedError("Ascend online quantization only supports MXFP8")

        from ..methods.w8a8.online_mxfp8 import AscendMxfp8OnlineLinearMethod, AscendMxfp8OnlineMoEMethod

        if issubclass(layer_cls, RoutedExperts):
            return AscendMxfp8OnlineMoEMethod
        return AscendMxfp8OnlineLinearMethod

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
