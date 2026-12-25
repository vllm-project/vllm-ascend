# SPDX-License-Identifier: Apache-2.0
"""GLM next-generation cache-layout provider."""

from __future__ import annotations

from typing import Any

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schema import CacheLayoutPlugin
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.common import normalized_model_types


class GLMNextLayoutPlugin(CacheLayoutPlugin):
    def matches(self, vllm_config: Any) -> bool:
        return any(model_type.startswith("glm5_next") for model_type in normalized_model_types(vllm_config))

    def model_family(self, vllm_config: Any) -> str:
        return "glm5_next"

    def cache_schema(self, vllm_config: Any, model_family: str) -> str:
        return "kda"
