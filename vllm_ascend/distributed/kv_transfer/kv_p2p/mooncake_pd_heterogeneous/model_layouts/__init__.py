# SPDX-License-Identifier: Apache-2.0
"""Built-in cache-layout plugins and immutable conversion registry."""

from ..cache_layout_adapter import (
    CacheGroupLayout,
    CacheLayoutDescriptor,
    CacheLayoutPlugin,
    CacheLayoutProviderConflictError,
    resolve_cache_layout,
)
from ..mooncake_layout import CacheLayoutRegistry
from .deepseek_v4 import DeepSeekV4LayoutPlugin, register_deepseek_layout_routes
from .generic import GenericCacheLayoutPlugin
from .glm_next import GLMNextLayoutPlugin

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
