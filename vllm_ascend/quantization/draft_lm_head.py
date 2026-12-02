# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Online formats for Ascend draft LM head copies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod


class AscendDraftLMHeadQuantizationMixin:
    """Select the online draft-head method supported by the Ascend device."""

    @classmethod
    def get_draft_lm_head_quantization_method(cls, quantization: str) -> AscendEmbeddingMethod:
        family = get_current_hardware_profile().device_adaptor_family
        methods = {
            DeviceAdaptorFamily.FP8_OPTIMIZED: {"mxfp8": create_mxfp8_lm_head_method},
            DeviceAdaptorFamily.STANDARD: {"int8": create_int8_lm_head_method},
        }.get(family, {})
        factory = methods.get(quantization)
        if factory is not None:
            return factory()
        formats = str(sorted(methods)) if methods else "none"
        raise ValueError(
            f"Unsupported draft_lm_head_quantization {quantization!r}; supported formats on this platform: {formats}"
        )


class AscendOnlineQuantizationConfig(AscendDraftLMHeadQuantizationMixin, OnlineQuantizationConfig):
    """Use the Ascend draft-head methods with floating-point checkpoints."""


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
