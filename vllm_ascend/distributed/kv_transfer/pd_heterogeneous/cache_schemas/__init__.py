# SPDX-License-Identifier: Apache-2.0
"""Built-in cache-layout plugins and immutable conversion registry."""

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schema import (
    CacheGroupLayout,
    CacheLayoutDescriptor,
    CacheLayoutPlugin,
    CacheLayoutProviderConflictError,
    resolve_cache_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.deepseek_v4 import (
    DeepSeekV4LayoutPlugin,
    register_deepseek_layout_routes,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.generic import GenericCacheLayoutPlugin
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.glm_next import GLMNextLayoutPlugin
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.layout_compatibility import CacheLayoutRegistry

CACHE_LAYOUT_PLUGINS: tuple[CacheLayoutPlugin, ...] = (
    DeepSeekV4LayoutPlugin(),
    GLMNextLayoutPlugin(),
    GenericCacheLayoutPlugin(),
)


def _build_builtin_cache_layout_registry() -> CacheLayoutRegistry:
    registry = CacheLayoutRegistry()
    register_deepseek_layout_routes(registry)
    return registry.freeze()


BUILTIN_CACHE_LAYOUT_REGISTRY = _build_builtin_cache_layout_registry()

__all__ = [
    "BUILTIN_CACHE_LAYOUT_REGISTRY",
    "CACHE_LAYOUT_PLUGINS",
    "CacheGroupLayout",
    "CacheLayoutDescriptor",
    "CacheLayoutPlugin",
    "CacheLayoutProviderConflictError",
    "DeepSeekV4LayoutPlugin",
    "GenericCacheLayoutPlugin",
    "GLMNextLayoutPlugin",
    "resolve_cache_layout",
]
