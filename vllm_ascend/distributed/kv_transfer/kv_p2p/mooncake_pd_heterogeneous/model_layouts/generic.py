# SPDX-License-Identifier: Apache-2.0
"""Fallback provider for models without a dedicated cache-layout plugin."""

from __future__ import annotations

from typing import Any

from ..cache_layout_adapter import CacheLayoutPlugin
from .common import normalize_model_family, primary_model_type


class GenericCacheLayoutPlugin(CacheLayoutPlugin):
    is_fallback = True

    def matches(self, vllm_config: Any) -> bool:
        return True

    def model_family(self, vllm_config: Any) -> str:
        return normalize_model_family(primary_model_type(vllm_config))

    def cache_schema(self, vllm_config: Any, model_family: str) -> str:
        return "generic"
