# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared loader and public-facade foundations for managed third-party ops."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, Protocol, TypeVar

from .base import LazyLibrary, ThirdPartyOpsUnavailableError
from .registry import BaseOpSpec, BaseRegistry

SpecT = TypeVar("SpecT", bound=BaseOpSpec)


class RegistryLoader(Generic[SpecT]):
    """Resolve registered entries through a package-specific import strategy.

    Shared logic covers registry lookup, preloading, error classification, and
    module-symbol extraction. Subclasses only implement how an external module
    is imported or resolved.
    """

    def __init__(
        self,
        registry: BaseRegistry[SpecT],
        *,
        error_cls: type[ThirdPartyOpsUnavailableError],
        is_available: Callable[[], bool],
        unknown_kind: str,
        entry_kind: str,
    ) -> None:
        self.registry = registry
        self.error_cls = error_cls
        self._is_package_available = is_available
        self.unknown_kind = unknown_kind
        self.entry_kind = entry_kind

    def is_available(self) -> bool:
        """Return whether the external package is installed."""
        return self._is_package_available()

    def resolve(self, name: str) -> Any:
        """Resolve one registered entry point lazily."""
        spec = self.registry.get_spec(name)
        if spec is None:
            raise KeyError(f"unknown {self.unknown_kind} '{name}'")
        return self._resolve_spec(spec)

    def preload(self, name: str) -> Any:
        """Resolve a registered entry point without calling it."""
        return self.resolve(name)

    def _resolve_spec(self, spec: SpecT) -> Any:
        module_name = getattr(spec, "module", None)
        if module_name is None:
            raise TypeError(f"{self.entry_kind} '{spec.name}' does not declare a module")
        module = self._import_entry_module(spec, module_name)
        return self._resolve_symbol(spec, module, module_name)

    def _import_module(self, module_name: str) -> Any:
        raise NotImplementedError

    def _import_entry_module(self, spec: SpecT, module_name: str) -> Any:
        try:
            return self._import_module(module_name)
        except self.error_cls as exc:
            raise self._missing_package(spec, exc) from exc

    def _missing_package(
        self,
        op: SpecT | str,
        exc: BaseException | None = None,
        *,
        message: str | None = None,
    ) -> ThirdPartyOpsUnavailableError:
        op_name = op if isinstance(op, str) else op.name
        if message is None:
            suffix = f": {exc}" if exc is not None else ""
            message = f"{self.entry_kind} '{op_name}' is unavailable{suffix}"
        return self.error_cls(message, op=op_name, reason="missing_package")

    def _missing_operator(self, spec: SpecT, module_name: str) -> ThirdPartyOpsUnavailableError:
        attr = getattr(spec, "attr", None)
        return self.error_cls(
            f"module '{module_name}' does not provide symbol '{attr}' for {self.entry_kind} '{spec.name}'.",
            op=spec.name,
            reason="missing_operator",
        )

    def _resolve_symbol(self, spec: SpecT, module: Any, module_name: str) -> Any:
        attr = getattr(spec, "attr", None)
        if attr is None:
            return module
        try:
            return getattr(module, attr)
        except AttributeError as exc:
            raise self._missing_operator(spec, module_name) from exc


class LazyLibraryLoader(RegistryLoader[SpecT]):
    """Registry loader backed by the shared :class:`LazyLibrary` helper."""

    def __init__(
        self,
        registry: BaseRegistry[SpecT],
        library: LazyLibrary,
        *,
        error_cls: type[ThirdPartyOpsUnavailableError],
        unknown_kind: str,
        entry_kind: str,
    ) -> None:
        super().__init__(
            registry,
            error_cls=error_cls,
            is_available=library.is_available,
            unknown_kind=unknown_kind,
            entry_kind=entry_kind,
        )
        self.library = library

    def is_available(self) -> bool:
        """Return whether the external package is installed."""
        return self.library.is_available()

    def _import_module(self, module_name: str) -> Any:
        return self.library.import_module(module_name)


class LoaderProtocol(Protocol):
    """Module-level loader surface consumed by :class:`ManagedOps`."""

    def is_available(self) -> bool: ...

    def resolve(self, name: str) -> Any: ...

    def preload(self, name: str) -> Any: ...


class ManagedOps(Generic[SpecT]):
    """Common public facade over one registry and its lazy loader."""

    def __init__(
        self,
        registry: BaseRegistry[SpecT],
        loader: LoaderProtocol,
        *,
        error_cls: type[ThirdPartyOpsUnavailableError],
        spec_kind: str,
    ) -> None:
        self.registry = registry
        self.loader = loader
        self.error_cls = error_cls
        self.spec_kind = spec_kind

    def is_available(self, name: str | None = None) -> bool:
        """Return whether the package, or one registered entry, is available."""
        if name is None:
            return self.loader.is_available()
        return self.get(name) is not None

    def get(self, name: str) -> Any | None:
        """Resolve ``name`` or return ``None`` when the optional entry is absent."""
        try:
            return self.loader.resolve(name)
        except self.error_cls:
            return None

    def require(self, name: str) -> Any:
        """Resolve ``name`` or raise the package's unavailable error."""
        return self.loader.resolve(name)

    def preload(self, name: str) -> Any:
        """Resolve a registered entry without calling it."""
        return self.loader.preload(name)

    def describe(self) -> tuple[SpecT, ...]:
        """Return the registry in declaration order for docs and tooling."""
        return self.registry.specs

    def operator_names(self) -> frozenset[str]:
        """Return all managed entry names."""
        return self.registry.operator_names()

    def pair(self, name: str) -> tuple[Any, Any]:
        """Resolve a registered operator together with its metadata partner."""
        spec = self.registry.get_spec(name)
        if spec is None:
            raise KeyError(f"unknown {self.spec_kind} '{name}'")
        companion = getattr(spec, "companion", None)
        if companion is None:
            raise ValueError(f"{self.spec_kind} '{name}' has no metadata companion")
        return self.require(name), self.require(companion)

    def resolve_attribute(self, module_name: str, name: str) -> Any:
        """Resolve a registered entry used as a module attribute."""
        if self.registry.get_spec(name) is None:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        return self.require(name)
