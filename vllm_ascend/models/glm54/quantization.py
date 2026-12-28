# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from vllm.model_executor.layers.quantization.dequant_linear import DequantLinearMethod
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.utils import replace_parameter, retire_parameter

from vllm_ascend.models.glm54.layout import Glm54Layout, normalize_glm54_weight_name, remap_glm54_weight_name
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import resolve_block_scales
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

GLM54_MTP_PREFIX = "mtp"


class Glm54MXFP8IndexerProjection(DequantLinearMethod):
    """Decode the Indexer wk scale before Core dequantizes the weight on device."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.dtype != torch.float8_e4m3fn:
            return super().process_weights_after_loading(layer)
        # Ascend cannot cast E8M0 to FP32 directly. Preserve the checkpoint bytes for reloads.
        scale = layer.weight_scale
        encoded = scale.data
        scale.data = encoded.cpu().view(torch.float8_e8m0fnu).float().to(encoded.device)
        try:
            super().process_weights_after_loading(layer)
        finally:
            scale.data = encoded


class _Glm54MXFP8Projection(AscendLinearMethod):
    """Restore a BF16 projection before the MXFP8 matmul path packs the checkpoint."""

    quant_method: AscendW8A8MXFP8DynamicLinearMethod

    def dequantize_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        # TODO: Use Core's conversion once the NPU supports E8M0 -> FP32.
        # Decode the exponent bytes on device. UE8M0 reserves 0xff for NaN.
        exponents = layer.weight_scale.view(torch.uint8)
        scales = torch.exp2(exponents.float() - 127)
        scales.masked_fill_(exponents == 255, torch.nan)
        return resolve_block_scales(layer.weight, scales, 1, self.quant_method.group_size, torch.bfloat16)


def configure_indexer_wk(indexer: torch.nn.Module) -> None:
    """Keep Core's BF16 wk/weights_proj storage and reload hooks intact."""
    method = getattr(getattr(indexer, "wk", None), "quant_method", None)
    if not isinstance(method, DequantLinearMethod) or type(method.base) is not AscendLinearMethod:
        return
    scheme = method.base.quant_method
    if isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
        method.base = _Glm54MXFP8Projection(scheme)


class Glm54MXFP8KVProjection(_Glm54MXFP8Projection):
    """Restore the local kv_b_proj shard before SFA absorbs it into W_UK and W_UV."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.dtype == torch.bfloat16:
            return
        replace_parameter(layer, "weight", self.dequantize_weight(layer))
        retire_parameter(layer, "weight_scale")


@dataclass(kw_only=True)
class Glm54QuantConfigMapper(WeightsMapper):
    """Align the indexer cache policy and weight recipes before AscendConfig reads them."""

    layout: Glm54Layout

    def apply_dict(self, values):
        mapped = {}
        for name, value in values.items():
            runtime_name = remap_glm54_weight_name(normalize_glm54_weight_name(name), self.layout)
            if runtime_name is not None:
                mapped[runtime_name] = value
        return mapped


def get_mtp_weights_mapper() -> WeightsMapper:
    """Keep physical layer numbers, including the predictor layers beyond the backbone."""
    return WeightsMapper(
        orig_to_new_prefix={
            prefix: f"{GLM54_MTP_PREFIX}.model."
            for prefix in ("model.language_model.", "language_model.model.", "model.")
        },
        orig_to_new_substr={".self_attn.indexers_proj.": ".self_attn.indexer.weights_proj."},
    )
