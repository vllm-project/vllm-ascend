# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Online formats for Ascend draft LM head copies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
    kInt8StaticChannelSym,
    kMxfp8Static,
    kNvfp4Static,
)

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if TYPE_CHECKING:
    from torch.nn import Module

    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod


class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Select the online draft-head method supported by the Ascend device."""

    @classmethod
    def for_draft_lm_head(cls, spec: QuantSpec) -> OnlineQuantizationConfig:
        return _AscendDraftLMHeadConfig(QuantizationConfigArgs(lm_head=spec))


class _AscendDraftLMHeadConfig(OnlineQuantizationConfig):
    """Only used for the drafter. Verifier layers retain normal online dispatch."""

    def get_quant_method(self, layer: Module, prefix: str) -> AscendEmbeddingMethod:
        spec = self.args.lm_head
        assert spec is not None
        family = get_current_hardware_profile().device_adaptor_family
        formats = {
            DeviceAdaptorFamily.FP8_OPTIMIZED: {kMxfp8Static: create_mxfp8_lm_head_method},
            DeviceAdaptorFamily.STANDARD: {kInt8StaticChannelSym: create_int8_lm_head_method},
        }.get(family, {})
        factory = formats.get(spec.weight)
        if factory is None:
            aliases = {
                kFp8StaticChannelSym: "fp8",
                kNvfp4Static: "nvfp4",
                kInt8StaticChannelSym: "int8",
                kMxfp8Static: "mxfp8",
            }
            name = aliases.get(spec.weight, str(spec))
            available = sorted(aliases[key] for key in formats) or "none"
            raise ValueError(
                f"Unsupported draft_lm_head_quantization {name!r}; supported formats on this platform: {available}"
            )
        method = factory()
        if spec.hadamard_size is not None or (
            "activation" in spec.fields_set and spec.activation != method.quant_method.input_quant_key()
        ):
            raise ValueError(f"Unsupported Ascend draft LM head recipe: {spec}")
        return method


def create_mxfp8_lm_head_method() -> AscendEmbeddingMethod:
    """Quantize the draft copy into per-group MXFP8 (A5-class devices)."""
    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLmHeadMethod

    return AscendEmbeddingMethod(AscendW8A8MXFP8DynamicLmHeadMethod())


def create_int8_lm_head_method() -> AscendEmbeddingMethod:
    """Quantize the draft copy into per-channel INT8 (A2/A3-class devices)."""
    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLmHeadMethod

    return AscendEmbeddingMethod(AscendW8A8DynamicLmHeadMethod())
