# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Online formats for Ascend draft LM head copies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8StaticChannelSym, kMxfp8Static

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile

if TYPE_CHECKING:
    from torch.nn import Module

    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod


class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Select the online draft-head method supported by the Ascend device."""

    @classmethod
    def for_draft_lm_head(cls, spec: QuantSpec) -> OnlineQuantizationConfig:
        return _AscendDraftLMHeadConfig(QuantizationConfigArgs(lm_head=spec))


class _AscendDraftLMHeadConfig(AscendOnlineQuantizationConfig):
    """Only used for the drafter. Verifier layers retain normal online dispatch."""

    def get_quant_method(self, layer: Module, prefix: str) -> AscendEmbeddingMethod:
        from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLmHeadMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLmHeadMethod

        spec = self.args.lm_head
        assert spec is not None
        scheme_cls = {
            kInt8StaticChannelSym: AscendW8A8DynamicLmHeadMethod,
            kMxfp8Static: AscendW8A8MXFP8DynamicLmHeadMethod,
        }.get(spec.weight)
        if scheme_cls is None:
            available = ["int8"]
            if get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8):
                available.append("mxfp8")
            raise ValueError(
                f"Unsupported draft_lm_head_quantization {str(spec)!r}; supported formats on this platform: {available}"
            )
        scheme = scheme_cls()
        if spec.hadamard_size is not None or (
            "activation" in spec.fields_set and spec.activation != scheme.input_quant_key()
        ):
            raise ValueError(f"Unsupported Ascend draft LM head recipe: {spec}")
        return AscendEmbeddingMethod(scheme)
