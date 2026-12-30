# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared lazy-import and validation helpers for third-party operator libraries."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from collections.abc import Callable
from importlib import import_module
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)


class ThirdPartyOpsUnavailableError(RuntimeError):
    """A third-party operator package or one of its operators is unavailable."""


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
        torch_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.package = package
        self.ops_module = ops_module or package
        self.error_cls = error_cls
        self._importer = importer
        self._torch_provider = torch_provider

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
                raise self.error_cls(
                    f"{target} is unavailable; install a matching {self.package} package."
                ) from exc
            raise

    def get_op(self, name: str, module_name: str | None = None) -> Any:
        """Return ``name`` from ``module_name`` (or the library's ops module)."""
        module = self.import_module(module_name or self.ops_module)
        try:
            return getattr(module, name)
        except AttributeError as exc:
            raise self.error_cls(
                f"{module_name or self.ops_module} does not provide operator '{name}'."
            ) from exc

    def find_op(self, name: str, module_name: str | None = None) -> Any | None:
        """Like :meth:`get_op`, but return ``None`` when the operator is unavailable."""
        try:
            return self.get_op(name, module_name)
        except self.error_cls as exc:
            logger.debug("Third-party operator '%s' is unavailable: %s", name, exc)
            return None

    def get_op_module(self, dotted_path: str = "", *, base: str | None = None) -> ModuleType:
        """Import a submodule lazily, e.g. ``<ops_module>.<dotted_path>``."""
        root = base or self.ops_module
        target = f"{root}.{dotted_path}" if dotted_path else root
        return self.import_module(target)

    def find_op_module(self, dotted_path: str = "", *, base: str | None = None) -> ModuleType | None:
        """Like :meth:`get_op_module`, but return ``None`` when it is unavailable."""
        try:
            return self.get_op_module(dotted_path, base=base)
        except self.error_cls as exc:
            logger.debug("Third-party module '%s' is unavailable: %s", dotted_path, exc)
            return None

    def get_torch_op(
        self,
        name: str,
        *,
        namespace: str | None = None,
        register_module: str | None = None,
    ) -> Any:
        """Return ``torch.ops.<namespace>.<name>`` after lazy registration."""
        if self._torch_provider is not None:
            torch = self._torch_provider()
        else:
            import torch

        ns = namespace or self.package
        self.import_module(register_module or self.package)
        torch_ops = getattr(torch.ops, ns, None)
        if torch_ops is None:
            raise self.error_cls(f"torch.ops.{ns} is unavailable; install a matching {self.package} package.")
        try:
            return getattr(torch_ops, name)
        except AttributeError as exc:
            raise self.error_cls(f"torch.ops.{ns} does not provide operator '{name}'.") from exc

    def find_torch_op(
        self,
        name: str,
        *,
        namespace: str | None = None,
        register_module: str | None = None,
    ) -> Any | None:
        """Like :meth:`get_torch_op`, but return ``None`` when the operator is unavailable."""
        try:
            return self.get_torch_op(name, namespace=namespace, register_module=register_module)
        except self.error_cls as exc:
            logger.debug("Third-party torch operator '%s' is unavailable: %s", name, exc)
            return None
