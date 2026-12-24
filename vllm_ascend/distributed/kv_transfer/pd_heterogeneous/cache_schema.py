# SPDX-License-Identifier: Apache-2.0
"""Template-method contract for model-provided cache layout descriptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .layout_compatibility import LAYOUT_VERSION


@dataclass(frozen=True)
class CacheGroupLayout:
    group_id: str
    schema_id: str
    physical_layout_id: str
    compatibility_signature: tuple[tuple[str, str | int | bool], ...]


@dataclass(frozen=True)
class CacheLayoutDescriptor:
    model_family: str
    cache_schema: str
    physical_encoding: str
    groups: tuple[CacheGroupLayout, ...] = ()
    layout_version: int = LAYOUT_VERSION


_DTYPE_ALIASES = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float64": "fp64",
    "float8_e4m3fn": "fp8_e4m3fn",
    "float8_e5m2": "fp8_e5m2",
}


def generic_physical_encoding(tensor_layouts: list[Any]) -> str:
    dtypes = {
        str(getattr(layout, "dtype", ""))
        for layout in tensor_layouts
        if str(getattr(layout, "dtype", "")).startswith("torch.")
    }
    names = sorted(_DTYPE_ALIASES.get(dtype.removeprefix("torch."), dtype.removeprefix("torch.")) for dtype in dtypes)
    return "_".join(names) if names else "unknown"


def _group_compatibility_signature(layouts: list[Any]) -> tuple[tuple[str, str | int | bool], ...]:
    values: list[tuple[str, str | int | bool]] = []
    for layout in layouts:
        values.extend(
            (
                ("name", str(getattr(layout, "name", ""))),
                ("dtype", str(getattr(layout, "dtype", ""))),
                ("shape", ",".join(str(value) for value in getattr(layout, "shape", ()))),
                ("stride", ",".join(str(value) for value in getattr(layout, "stride", ()))),
            )
        )
    return tuple(sorted(values))


class CacheLayoutPlugin:
    """Template method shared by model-specific and fallback providers."""

    is_fallback = False

    def matches(self, vllm_config: Any) -> bool:
        raise NotImplementedError

    def validate_context(self, vllm_config: Any, tensor_layouts: list[Any]) -> None:
        if vllm_config is None:
            raise ValueError("Cache layout resolution requires a vLLM config.")

    def model_family(self, vllm_config: Any) -> str:
        raise NotImplementedError

    def cache_schema(self, vllm_config: Any, model_family: str) -> str:
        raise NotImplementedError

    def physical_encoding(self, tensor_layouts: list[Any], model_family: str) -> str:
        return generic_physical_encoding(tensor_layouts)

    def group_schema(self, model_family: str, cache_schema: str) -> str:
        return cache_schema

    def group_physical_layout(
        self, group_layouts: list[Any], model_family: str
    ) -> str:
        return self.physical_encoding(group_layouts, model_family)

    def describe_groups(
        self, tensor_layouts: list[Any], model_family: str, cache_schema: str
    ) -> tuple[CacheGroupLayout, ...]:
        group_ids = sorted(
            {
                str(group_id)
                for layout in tensor_layouts
                for group_id in getattr(layout, "group_ids", ())
            }
        )
        groups = []
        for group_id in group_ids:
            group_layouts = [
                layout
                for layout in tensor_layouts
                if group_id in {str(value) for value in getattr(layout, "group_ids", ())}
            ]
            groups.append(
                CacheGroupLayout(
                    group_id=group_id,
                    schema_id=self.group_schema(model_family, cache_schema),
                    physical_layout_id=self.group_physical_layout(group_layouts, model_family),
                    compatibility_signature=_group_compatibility_signature(group_layouts),
                )
            )
        return tuple(groups)

    def validate_descriptor(self, descriptor: CacheLayoutDescriptor) -> None:
        if not descriptor.model_family or not descriptor.cache_schema or not descriptor.physical_encoding:
            raise ValueError("Cache layout provider returned an incomplete descriptor.")

    def describe(
        self, vllm_config: Any, tensor_layouts: list[Any]
    ) -> CacheLayoutDescriptor:
        self.validate_context(vllm_config, tensor_layouts)
        model_family = self.model_family(vllm_config)
        cache_schema = self.cache_schema(vllm_config, model_family)
        descriptor = CacheLayoutDescriptor(
            model_family=model_family,
            cache_schema=cache_schema,
            physical_encoding=self.physical_encoding(tensor_layouts, model_family),
            groups=self.describe_groups(tensor_layouts, model_family, cache_schema),
        )
        self.validate_descriptor(descriptor)
        return descriptor


class CacheLayoutProviderConflictError(RuntimeError):
    """Raised when more than one model provider claims a configuration."""


def resolve_cache_layout(
    vllm_config: Any,
    tensor_layouts: list[Any],
    providers: tuple[CacheLayoutPlugin, ...],
) -> CacheLayoutDescriptor:
    matches = [provider for provider in providers if not provider.is_fallback and provider.matches(vllm_config)]
    if len(matches) > 1:
        names = ", ".join(type(provider).__name__ for provider in matches)
        raise CacheLayoutProviderConflictError(f"Multiple cache layout providers match: {names}.")
    if matches:
        return matches[0].describe(vllm_config, tensor_layouts)
    fallbacks = [provider for provider in providers if provider.is_fallback]
    if len(fallbacks) != 1:
        raise RuntimeError("Cache layout resolution requires exactly one fallback provider.")
    return fallbacks[0].describe(vllm_config, tensor_layouts)
