# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared CANN ops-transformer entry points."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

import torch

from ..common.base import LazyLibrary
from ..common.managed import LazyLibraryLoader
from .errors import CannOpsUnavailableError
from .registry import OpSpec, _registry

CANN_OPS_PACKAGE = "cann_ops_transformer"
CANN_OPS_MODULE = "cann_ops_transformer.ops"

_library = LazyLibrary(
    CANN_OPS_PACKAGE,
    ops_module=CANN_OPS_MODULE,
    error_cls=CannOpsUnavailableError,
    importer=lambda name: import_module(name),
)

# Submodule wrappers defer expensive extension work until first use. Preparing
# each resolved module once mirrors the old cached-import behaviour.
_prepared_modules: list[Any] = []


def is_available() -> bool:
    """Return whether the ``cann_ops_transformer`` package is installed."""
    return _library.is_available()


def _missing_package(spec: OpSpec, exc: BaseException) -> CannOpsUnavailableError:
    return CannOpsUnavailableError(
        f"operator '{spec.name}' is unavailable: {exc}",
        op=spec.name,
        reason="missing_package",
    )


def _prepare_module(module: Any) -> None:
    """Finish deferred loading required by an imported CANN wrapper submodule."""
    if any(module is prepared for prepared in _prepared_modules):
        return
    for name, value in vars(module).items():
        if name.endswith("_op_builder") and callable(getattr(value, "load", None)):
            value.load()
        elif name == "CommContextManager" and callable(getattr(value, "_ensure_loaded", None)):
            value._ensure_loaded()
    _prepared_modules.append(module)


def _import_preload_module(spec: OpSpec, relative: str) -> ModuleType:
    target = f"{CANN_OPS_MODULE}.{relative}"
    try:
        module = _library.import_module(target)
    except CannOpsUnavailableError as exc:
        raise _missing_package(spec, exc) from exc
    _prepare_module(module)
    return module


def _resolve_python(spec: OpSpec) -> Any:
    try:
        module = _library.import_module(CANN_OPS_MODULE)
    except CannOpsUnavailableError as exc:
        raise _missing_package(spec, exc) from exc
    try:
        return getattr(module, spec.name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(
            f"{CANN_OPS_MODULE} does not provide operator '{spec.name}'.",
            op=spec.name,
            reason="missing_operator",
        ) from exc


def _resolve_torch(spec: OpSpec) -> Any:
    if spec.module is not None:
        _import_preload_module(spec, spec.module)
    try:
        _library.import_module(CANN_OPS_PACKAGE)
    except CannOpsUnavailableError as exc:
        raise _missing_package(spec, exc) from exc
    torch_ops = getattr(torch.ops, CANN_OPS_PACKAGE, None)
    if torch_ops is None:
        raise CannOpsUnavailableError(
            f"operator '{spec.name}' is unavailable: torch.ops.{CANN_OPS_PACKAGE} is not registered; "
            f"install a matching {CANN_OPS_PACKAGE} package.",
            op=spec.name,
            reason="missing_package",
        )
    try:
        return getattr(torch_ops, spec.name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(
            f"torch.ops.{CANN_OPS_PACKAGE} does not provide operator '{spec.name}'.",
            op=spec.name,
            reason="missing_operator",
        ) from exc


def _resolve_submodule(spec: OpSpec) -> Any:
    candidates = tuple(path for path in (spec.module, *spec.legacy_modules) if path is not None)
    module: ModuleType | None = None
    last_error: BaseException | None = None
    for relative in candidates:
        target = f"{CANN_OPS_MODULE}.{relative}"
        try:
            module = _library.import_module(target)
        except CannOpsUnavailableError as exc:
            last_error = exc
            continue
        break
    if module is None:
        assert last_error is not None
        raise _missing_package(spec, last_error) from last_error

    _prepare_module(module)
    if spec.attr is None:
        return module
    try:
        return getattr(module, spec.attr)
    except AttributeError as exc:
        raise CannOpsUnavailableError(
            f"module '{module.__name__}' does not provide symbol '{spec.attr}' for operator '{spec.name}'.",
            op=spec.name,
            reason="missing_operator",
        ) from exc


class OpsTransformerLoader(LazyLibraryLoader[OpSpec]):
    """Resolve ops-transformer entries across Python, torch, and submodule bindings."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            _library,
            error_cls=CannOpsUnavailableError,
            unknown_kind="ops-transformer operator",
            entry_kind="operator",
        )

    def _resolve_spec(self, spec: OpSpec) -> Any:
        if spec.source == "python":
            return _resolve_python(spec)
        if spec.source == "torch":
            return _resolve_torch(spec)
        if spec.source == "dual":
            try:
                return _resolve_python(spec)
            except CannOpsUnavailableError:
                return _resolve_torch(spec)
        return _resolve_submodule(spec)

    def preload(self, name: str) -> Any:
        """Import and prepare a registered entry point before its first use."""
        spec = self.registry.get_spec(name)
        if spec is None:
            raise KeyError(f"unknown {self.unknown_kind} '{name}'")
        if spec.source == "submodule":
            return _resolve_submodule(spec)
        if spec.module is not None:
            return _import_preload_module(spec, spec.module)
        return self.resolve(name)


_loader = OpsTransformerLoader()
resolve = _loader.resolve
preload = _loader.preload
