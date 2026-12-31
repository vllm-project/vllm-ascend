# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Quantize staged BF16 layers into Ascend MXFP8 weights and E8M0 scales."""

from functools import partial

import torch
import torch_npu
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv

from vllm_ascend.quantization.method_adapters import (
    AscendFusedMoEMethod,
    AscendLinearMethod,
    AscendOnlineFusedMoEMethod,
    AscendOnlineLinearMethod,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg


def quantize_mxfp8_weight(weight: torch.Tensor, scale_alg: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce the checkpoint layout expected by both Ascend MXFP8 loaders."""
    values, scales = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)
    # CANN packs E8M0 scales in pairs, padding the last pair for odd group counts.
    return values, scales.flatten(-2)[..., : cdiv(weight.shape[-1], 32)].contiguous()


def _convert_weight(layer: torch.nn.Module, name: str, scale_alg: int) -> None:
    weight, scale = quantize_mxfp8_weight(getattr(layer, name).contiguous(), scale_alg)
    replace_parameter(layer, name, weight)
    replace_parameter(layer, f"{name}_scale", scale)


def _is_dummy_init(layer: torch.nn.Module) -> bool:
    # DummyModelLoader fills tensors directly. Subsequent updates use the real
    # shard loaders even when the server was started with --load-format dummy.
    info = get_layerwise_info(layer)
    if info.kernel_tensors is not None or info.loaded_weights:
        return False
    config = get_current_vllm_config_or_none()
    return config is not None and config.load_config.load_format == "dummy"


@register_weight_loader_v2_supported_method
class AscendMxfp8OnlineLinearMethod(AscendOnlineLinearMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicLinearMethod
    quant_method: AscendW8A8MXFP8DynamicLinearMethod

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        if not _is_dummy_init(layer):
            error = self.get_linear_load_error(layer)
            if error:
                raise ValueError(error)
        _convert_weight(layer, "weight", self.quant_method.dynamic_mx_quant_scale_alg)


class AscendMxfp8OnlineMoEMethod(AscendOnlineFusedMoEMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicFusedMoEMethod
    quant_method: AscendW8A8MXFP8DynamicFusedMoEMethod

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        if not _is_dummy_init(layer):
            error = self.get_expert_load_error(layer)
            if error:
                raise ValueError(error)
        self._zero_padding(layer)
        for name in ("w13_weight", "w2_weight"):
            _convert_weight(layer, name, self.quant_method._dynamic_mx_quant_scale_alg)


def get_mxfp8_checkpoint_method(layer: torch.nn.Module) -> QuantizeMethodBase | None:
    """Quantize incoming tensors before the native Ascend checkpoint loaders run."""
    # This API is only available on vLLM versions supporting direct online reload.
    from vllm.model_executor.layers.quantization.online.loading import quantize_on_load

    method: AscendFusedMoEMethod | AscendLinearMethod
    names: tuple[str, ...]
    if isinstance(layer, RoutedExperts):
        if layer.moe_config.has_bias or layer.moe_config.w13_num_shards != 2:
            raise NotImplementedError("Online Ascend MoE requires gated experts without bias.")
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
