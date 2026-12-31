# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared FlashInfer entry points."""

from __future__ import annotations

import builtins
import sys
from importlib import import_module
from typing import Any

from ..common.base import is_module_available
from ..common.managed import RegistryLoader
from . import policies
from .errors import FlashInferUnavailableError
from .registry import PACKAGE, FlashInferOpSpec, _registry


def is_available() -> bool:
    """Return whether the ``flashinfer`` package is installed."""
    return is_module_available(PACKAGE)


def _is_own_module(name: str | None) -> bool:
    return name == PACKAGE or (name is not None and name.startswith(f"{PACKAGE}."))


def _missing_package(op: str) -> FlashInferUnavailableError:
    return FlashInferUnavailableError(
        f"operator '{op}' is unavailable: {PACKAGE} is not installed.",
        op=op,
        reason="missing_package",
    )


def _import_root(op: str) -> Any:
    try:
        return builtins.__import__(PACKAGE)
    except ModuleNotFoundError as exc:
        if exc.name == PACKAGE:
            raise _missing_package(op) from exc
        raise


def _import_candidate(module_name: str, op: str) -> Any | None:
    if module_name == PACKAGE:
        return _import_root(op)

    # An exact submodule in sys.modules is enough for standalone tests whose
    # collaborator fixture does not also install a parent package object.
    if PACKAGE not in sys.modules:
        cached = sys.modules.get(module_name)
        if cached is not None:
            return cached

    parent = _import_root(op)
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == PACKAGE:
            raise _missing_package(op) from exc
        if not _is_own_module(exc.name):
            raise

        # flashinfer.<model> namespaces are synthesized into sys.modules when
        # the package is imported. Some test doubles and older wheels expose
        # the namespace only as an attribute of the parent package.
        parent_name, separator, child = module_name.rpartition(".")
        if not separator:
            return None
        parent = sys.modules.get(parent_name) if parent_name != PACKAGE else parent
        if parent is None:
            try:
                parent = import_module(parent_name)
            except ModuleNotFoundError as parent_exc:
                if parent_exc.name == PACKAGE:
                    raise _missing_package(op) from parent_exc
                if not _is_own_module(parent_exc.name):
                    raise
                return None
        candidate = getattr(parent, child, None)
        return candidate if candidate is not None else None


def _resolve_path(spec: FlashInferOpSpec, module_name: str, attr: str) -> Any | None:
    module = _import_candidate(module_name, spec.name)
    if module is None:
        return None
    try:
        return getattr(module, attr)
    except AttributeError:
        return None


def _resolve_paths(spec: FlashInferOpSpec) -> Any:
    for module_name, attr in spec.paths:
        value = _resolve_path(spec, module_name, attr)
        if value is not None:
            return value
    locations = ", ".join(f"{module}.{attr}" for module, attr in spec.paths)
    raise FlashInferUnavailableError(
        f"FlashInfer does not provide operator '{spec.name}' at any of: {locations}.",
        op=spec.name,
        reason="missing_operator",
    )


class FlashInferLoader(RegistryLoader[FlashInferOpSpec]):
    """Resolve FlashInfer candidates and then apply registered policies."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            error_cls=FlashInferUnavailableError,
            is_available=is_available,
            unknown_kind="FlashInfer operator",
            entry_kind="operator",
        )

    def is_available(self) -> bool:
        """Return whether the `flashinfer` package is installed."""
        return is_available()

    def _resolve_spec(self, spec: FlashInferOpSpec) -> Any:
        public_op = _resolve_paths(spec)
        op = policies.resolve(spec, public_op)
        if not callable(op):
            raise FlashInferUnavailableError(
                f"FlashInfer operator '{spec.name}' resolved a non-callable entry point.",
                op=spec.name,
                reason="missing_operator",
            )
        return op


def resolve_namespace(namespace: str) -> Any:
    """Resolve a synthesized ``flashinfer.<namespace>`` compatibility object."""
    target = f"{PACKAGE}.{namespace}"
    module = _import_candidate(target, namespace)
    if module is None:
        raise FlashInferUnavailableError(
            f"{target} is unavailable.",
            op=namespace,
            reason="missing_operator",
        )
    return module


_loader = FlashInferLoader()
resolve = _loader.resolve
preload = _loader.preload
