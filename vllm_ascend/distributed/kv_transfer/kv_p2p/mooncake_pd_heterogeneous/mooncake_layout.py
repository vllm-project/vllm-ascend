# SPDX-License-Identifier: Apache-2.0
"""Model-neutral cache layout wire contract and transfer-route selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

LAYOUT_METADATA_VERSION = 3
LAYOUT_VERSION = 1

RouteMode = Literal["homogeneous", "heterogeneous", "unsupported"]


class KVCacheConverter(Protocol):
    """Converter interface selected by an explicitly registered layout pair."""

    def transfer(self, req_meta: dict[str, Any], peer: Any) -> None: ...


@dataclass(frozen=True)
class KVTransferRoute:
    """The complete decision made before any remote DMA is submitted."""

    mode: RouteMode
    source_layout_kind: str
    target_layout_kind: str
    converter_key: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class _LegacyLayoutAlias:
    target_prefix: str
    physical_encoding: str
    layout_version: int


class CacheLayoutRegistry:
    """Explicit registry for directional converters and scoped legacy labels."""

    def __init__(self) -> None:
        self._converter_routes: Mapping[tuple[str, str], str] = {}
        self._legacy_aliases: Mapping[str, _LegacyLayoutAlias] = {}
        self._frozen = False

    def _check_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("Cache layout registry is frozen.")

    def register_converter_route(
        self, source_layout_kind: str, target_layout_kind: str, converter_key: str
    ) -> None:
        self._check_mutable()
        route = (source_layout_kind, target_layout_kind)
        if route in self._converter_routes:
            raise ValueError(f"Duplicate cache layout converter route: {route!r}.")
        self._converter_routes = {**self._converter_routes, route: converter_key}

    def register_legacy_layout_alias(
        self,
        alias: str,
        *,
        target_prefix: str,
        physical_encoding: str,
        layout_version: int = LAYOUT_VERSION,
    ) -> None:
        self._check_mutable()
        if alias in self._legacy_aliases:
            raise ValueError(f"Duplicate legacy cache layout alias: {alias!r}.")
        self._legacy_aliases = {
            **self._legacy_aliases,
            alias: _LegacyLayoutAlias(target_prefix, physical_encoding, layout_version),
        }

    def freeze(self) -> "CacheLayoutRegistry":
        self._converter_routes = MappingProxyType(dict(self._converter_routes))
        self._legacy_aliases = MappingProxyType(dict(self._legacy_aliases))
        self._frozen = True
        return self

    def normalize_legacy_layout(
        self, layout_kind: str, target_layout_kind: str
    ) -> str:
        alias = self._legacy_aliases.get(layout_kind)
        if alias is None or not target_layout_kind:
            return layout_kind
        target_prefix = target_layout_kind.rsplit(".", 2)[0]
        if target_prefix != alias.target_prefix:
            return layout_kind
        return (
            f"{alias.target_prefix}.{alias.physical_encoding}."
            f"v{alias.layout_version}"
        )

    def get_converter_key(
        self, source_layout_kind: str, target_layout_kind: str
    ) -> str | None:
        return self._converter_routes.get((source_layout_kind, target_layout_kind))


def build_layout_kind(descriptor: Any) -> str:
    """Format the versioned aggregate wire identifier from a provider result."""
    return (
        f"{descriptor.model_family}.{descriptor.cache_schema}."
        f"{descriptor.physical_encoding}.v{descriptor.layout_version}"
    )


def resolve_transfer_route(
    source_layout_kind: str,
    target_layout_kind: str,
    *,
    source_heterogeneous_enabled: bool,
    target_heterogeneous_enabled: bool,
    registry: CacheLayoutRegistry,
) -> KVTransferRoute:
    """Resolve a route before any transfer-engine operation is submitted."""
    source = registry.normalize_legacy_layout(source_layout_kind, target_layout_kind)
    target = target_layout_kind

    if not source or not target:
        if not source_heterogeneous_enabled and not target_heterogeneous_enabled:
            return KVTransferRoute("homogeneous", source, target, reason="legacy peer metadata")
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="layout metadata is required when heterogeneous transfer is enabled",
        )
    if source == target:
        return KVTransferRoute("homogeneous", source, target)

    if not source_heterogeneous_enabled or not target_heterogeneous_enabled:
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="heterogeneous KV transfer is disabled on one side",
        )

    converter_key = registry.get_converter_key(source, target)
    if converter_key is None:
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="no registered KV layout converter exists for this pair",
        )
    return KVTransferRoute("heterogeneous", source, target, converter_key=converter_key)


def resolve_metadata_route(
    source_layout_kind: str,
    target_layout_kind: str,
    *,
    source_heterogeneous_enabled: bool,
    target_heterogeneous_enabled: bool,
    source_metadata_version: int,
    target_metadata_version: int,
    registry: CacheLayoutRegistry,
) -> KVTransferRoute:
    """Resolve declarations and reject incomplete conversion metadata."""
    route = resolve_transfer_route(
        source_layout_kind,
        target_layout_kind,
        source_heterogeneous_enabled=source_heterogeneous_enabled,
        target_heterogeneous_enabled=target_heterogeneous_enabled,
        registry=registry,
    )
    minimum_metadata_version = min(source_metadata_version, target_metadata_version)
    if route.mode == "heterogeneous" and minimum_metadata_version < LAYOUT_METADATA_VERSION:
        return KVTransferRoute(
            "unsupported",
            route.source_layout_kind,
            route.target_layout_kind,
            reason=f"heterogeneous conversion requires metadata version {LAYOUT_METADATA_VERSION}",
        )
    return route
