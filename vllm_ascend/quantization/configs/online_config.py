# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Ascend NPU online weight quantization (zero-calibration, streaming load)."""

from typing import Optional

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.config.quantization import QuantSpec
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8StaticChannelSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.utils import is_rl_weight_update_enabled, maybe_trans_nz


def _register_or_replace_parameter(
    module: torch.nn.Module,
    name: str,
    param: torch.nn.Parameter,
) -> None:
    """Register a new parameter or replace an existing one (vLLM v0.35+ compatible)."""
    if name in module._parameters and module._parameters[name] is not None:
        replace_parameter(module, name, param.data)
    else:
        module.register_parameter(name, param)


# Keep the temporary fp32 quantize buffer bounded to ~64 MiB per chunk.
_QUANT_CHUNK_ELEMS = 16 * 1024 * 1024
_INT8_MAX = 127


def quantize_int8_per_channel_sym(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization of ``weight`` [N, K].

    Quantizes in row chunks to bound FP32 peak memory and rounds against the
    stored BF16/FP16 scale so ``codes * scale`` matches NPU dequantization.
    """
    n, k = weight.shape
    codes = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    scales = torch.empty((n,), dtype=weight.dtype, device=weight.device)
    tiny = torch.finfo(weight.dtype).tiny
    chunk_rows = max(1, _QUANT_CHUNK_ELEMS // max(k, 1))

    for start in range(0, n, chunk_rows):
        rows = slice(start, min(start + chunk_rows, n))
        chunk = weight[rows].float()
        scale = (chunk.abs().amax(dim=-1) / _INT8_MAX).clamp(min=tiny).to(weight.dtype)
        q = (chunk / scale.float().unsqueeze(-1)).round().clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)
        codes[rows] = q
        scales[rows] = scale

    return codes, scales


class AscendOnlineW8A16LinearMethod(OnlineLinearBase):
    """Online symmetric per-channel W8A16-NZ linear quantization for Ascend NPU.

    Streams FP16/BF16 weights onto the device layer by layer via
    ``OnlineLinearBase`` (meta-device loading), quantizes weights to INT8 with
    per-output-channel BF16/FP16 scales, converts them to FRACTAL_NZ when
    allowed, and runs ``torch_npu.npu_weight_quant_batchmatmul`` with full
    16-bit activations.
    """

    weight_quant_key = kInt8StaticChannelSym
    activation_quant_key: QuantKey | None = None
    accepts_activation_override = True
    supports_lm_head = True

    def __init__(self, activation_quant_key: QuantKey | None = None) -> None:
        super().__init__()
        self.activation_quant_key = self.resolve_activation_quant_key(activation_quant_key, explicit=True)

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey | None:
        if not explicit or activation_quant_key is not None:
            raise NotImplementedError(
                f"online {cls.__name__} is weight-only (W8A16); specify `activation: null` "
                f"explicitly, got activation={activation_quant_key}"
            )
        return None

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        weight = self.get_weight_for_quantization(layer)
        codes, scales = quantize_int8_per_channel_sym(weight)
        weight_t = codes.transpose(0, 1).contiguous()
        if not getattr(layer, "skip_weight_nz_conversion", False):
            weight_t = maybe_trans_nz(weight_t)

        scales = scales.contiguous()
        offsets = torch.zeros_like(scales)

        replace_parameter(layer, "weight", weight_t)
        _register_or_replace_parameter(layer, "weight_scale", torch.nn.Parameter(scales, requires_grad=False))
        _register_or_replace_parameter(layer, "weight_offset", torch.nn.Parameter(offsets, requires_grad=False))
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or not is_rl_weight_update_enabled(vllm_config):
            self.release_requantization_source_weights(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch_npu.npu_weight_quant_batchmatmul(
            x=x,
            weight=layer.weight,
            antiquant_scale=layer.weight_scale,
            antiquant_offset=layer.weight_offset,
            bias=bias,
        )


# Sentinel distinguishing an omitted activation field (reserved for future
# default dynamic W8A8 online quantization) from an explicit `"activation": null`
# (weight-only W8A16).
_OMITTED_ACTIVATION = object()

# Keyed by `(weight_key, explicit_activation)` where `explicit_activation` is:
# - `None` when `"activation": null` is explicitly specified (weight-only),
# - a `QuantKey` when an activation quantization format is explicitly specified,
# - `_OMITTED_ACTIVATION` when `"activation"` is omitted.
_ASCEND_ONLINE_LINEAR_METHODS: dict[tuple[QuantKey, object], type] = {
    (kInt8StaticChannelSym, None): AscendOnlineW8A16LinearMethod,
}


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Ascend NPU online quantization config.

    Extends upstream vLLM's ``OnlineQuantizationConfig`` to dispatch online
    per-channel INT8 weight-only quantization (``int8_per_channel_static`` with
    explicit ``activation: null``) to ``AscendOnlineW8A16LinearMethod`` using
    ``npu_weight_quant_batchmatmul`` and FRACTAL_NZ weight layout.
    """

    @classmethod
    def get_min_capability(cls) -> int:
        raise NotImplementedError('Ascend hardware does not support "get_min_capability" feature.')

    def _get_method_cls(
        self,
        spec: QuantSpec | None,
        table: dict[QuantKey, type],
        layer_cls: type[torch.nn.Module],
    ) -> type | None:
        if spec is not None and spec.weight is not None and issubclass(layer_cls, (LinearBase, ParallelLMHead)):
            explicit_activation: object = spec.activation if "activation" in spec.fields_set else _OMITTED_ACTIVATION
            method_cls = _ASCEND_ONLINE_LINEAR_METHODS.get((spec.weight, explicit_activation))
            if method_cls is not None:
                if spec.hadamard_size is not None:
                    raise NotImplementedError(
                        "hadamard_size is not yet supported for Ascend online W8A16 quantization."
                    )
                return method_cls
            if spec.weight == kInt8StaticChannelSym:
                raise NotImplementedError(
                    "Ascend online INT8 linear quantization currently supports weight-only W8A16 "
                    'only; specify `"activation": null` explicitly (omitting `activation` is '
                    "reserved for future dynamic W8A8 online quantization)."
                )
        return super()._get_method_cls(spec, table, layer_cls)

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional["QuantizeMethodBase"]:
        resolved = self.resolve_quant_method_cls(type(layer), prefix)
        if resolved is not None:
            return super().get_quant_method(layer, prefix)

        from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()
        if isinstance(layer, LinearBase):
            return AscendUnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            return AscendUnquantizedFusedMoEMethod(layer.moe_config)
        return None
