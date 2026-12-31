# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared lazy-import and validation helpers for third-party operator libraries."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from collections.abc import Callable
from importlib import import_module
from types import ModuleType
from typing import Any


class ThirdPartyOpsUnavailableError(RuntimeError):
    """A third-party operator package or one of its operators is unavailable."""

    def __init__(
        self,
        message: str,
        *,
        op: str | None = None,
        reason: str = "unavailable",
    ) -> None:
        super().__init__(message)
        self.op = op
        self.reason = reason


class LazyCallable:
    """Module-level proxy that resolves a third-party operator on first call.

    Keeping a module attribute lets existing call sites and tests patch the
    operator by name, while the external package is imported only when the
    operator is actually invoked.
    """

    def __init__(self, getter: Callable[[], Any]) -> None:
        self._getter = getter

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._getter()(*args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        return inspect.signature(self._getter())

    def __repr__(self) -> str:
        return f"<LazyCallable {self._getter!r}>"


def is_module_available(name: str) -> bool:
    """Return whether ``name`` is importable without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        # A partially initialized or mocked module in sys.modules has no __spec__.
        return sys.modules.get(name) is not None


class LazyLibrary:
    """Resolve modules and operators of one optional third-party package on demand."""

    def __init__(
        self,
        package: str,
        *,
        ops_module: str | None = None,
        error_cls: type[ThirdPartyOpsUnavailableError] = ThirdPartyOpsUnavailableError,
        importer: Callable[[str], ModuleType] | None = None,
    ) -> None:
        self.package = package
        self.ops_module = ops_module or package
        self.error_cls = error_cls
        self._importer = importer

    def _is_own_module(self, name: str | None) -> bool:
        return name == self.package or (name is not None and name.startswith(f"{self.package}."))

    def is_available(self) -> bool:
        """Return whether the external package is installed."""
        return is_module_available(self.package)

    def import_module(self, module_name: str | None = None) -> ModuleType:
        """Import one of the library's modules lazily.

        Missing modules inside the library namespace raise the library's
        unavailable error. Missing third-party dependencies of an installed
        package and other import failures propagate unchanged.
        """
        target = module_name or self.ops_module
        loader = self._importer or import_module
        try:
            return loader(target)
        except ModuleNotFoundError as exc:
            if self._is_own_module(exc.name):
                raise self.error_cls(f"{target} is unavailable; install a matching {self.package} package.") from exc
            raise
