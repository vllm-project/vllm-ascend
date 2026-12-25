# SPDX-License-Identifier: Apache-2.0
"""DeepSeek cache-layout provider and its explicitly supported conversion."""

from __future__ import annotations

from typing import Any

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schema import (
    CacheLayoutPlugin,
    generic_physical_encoding,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.common import (
    model_configs,
    normalized_model_types,
    primary_model_type,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.layout_compatibility import CacheLayoutRegistry

LEGACY_DSA_INT8_BF16 = "DSA_INT8_BF16"
LEGACY_DSA_FP8_PACKED = "DSA_FP8_PACKED"
DEEPSEEK_V4_FLASH_INT8_BF16 = "deepseek_v4_flash.dsa.int8_bf16.v1"
DEEPSEEK_V4_FLASH_FP8_PACKED = "deepseek_v4_flash.dsa.fp8_packed.v1"
DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8 = "deepseek_v4_flash.dsa.int8_bf16-to-fp8_packed.v1"


class DeepSeekV4LayoutPlugin(CacheLayoutPlugin):
    def matches(self, vllm_config: Any) -> bool:
        deepseek_v41_aliases = {
            "deepseek_v4_1",
            "deepseek_v4_1_text",
            "deepseek_v41",
            "deepseek_v41_text",
        }
        return any(
            model_type.startswith("deepseek_v4") or model_type in deepseek_v41_aliases
            for model_type in normalized_model_types(vllm_config)
        )

    def model_family(self, vllm_config: Any) -> str:
        model_type = primary_model_type(vllm_config)
        model_types = normalized_model_types(vllm_config)
        if model_types & {"deepseek_v4_1", "deepseek_v4_1_text", "deepseek_v41", "deepseek_v41_text"}:
            return "deepseek_v41"
        if model_type.startswith("deepseek_v4_flash"):
            return "deepseek_v4_flash"
        if model_type.startswith("deepseek_v4_pro"):
            return "deepseek_v4_pro"
        if model_type.startswith("deepseek_v4"):
            hf_config, hf_text_config = model_configs(vllm_config)
            text_config = hf_text_config if getattr(hf_text_config, "model_type", None) == "deepseek_v4" else hf_config
            num_experts = getattr(text_config, "n_routed_experts", None)
            if num_experts == 256:
                return "deepseek_v4_flash"
            if num_experts == 384:
                return "deepseek_v4_pro"
        return model_type

    def cache_schema(self, vllm_config: Any, model_family: str) -> str:
        hf_config, _ = model_configs(vllm_config)
        return "dsa" if model_family.startswith("deepseek_v4") or hasattr(hf_config, "compress_ratios") else "generic"

    def physical_encoding(self, tensor_layouts: list[Any], model_family: str) -> str:
        dtypes = {str(getattr(layout, "dtype", "")) for layout in tensor_layouts}
        if model_family == "deepseek_v4_flash":
            if "torch.int8" in dtypes and "torch.bfloat16" in dtypes:
                return "int8_bf16"
            if "torch.float8_e4m3fn" in dtypes:
                return "fp8_packed"
        return generic_physical_encoding(tensor_layouts)


def register_deepseek_layout_routes(registry: CacheLayoutRegistry) -> None:
    registry.register_converter_route(
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
    )
    registry.register_legacy_layout_alias(
        LEGACY_DSA_INT8_BF16,
        target_prefix="deepseek_v4_flash.dsa",
        physical_encoding="int8_bf16",
    )
    registry.register_legacy_layout_alias(
        LEGACY_DSA_FP8_PACKED,
        target_prefix="deepseek_v4_flash.dsa",
        physical_encoding="fp8_packed",
    )
