# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility import bridge for legacy ops-transformer submodule paths."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from . import loader
from .errors import CannOpsUnavailableError
from .loader import CANN_OPS_MODULE

_PACKAGE_NAME = __package__ or __name__.rsplit(".", 1)[0]
_SUBMODULE_PREFIX = f"{_PACKAGE_NAME}."
_LEGACY_SUBMODULE_PATHS = {"mc2.common.comm_context": "comm_context"}
_PACKAGE_DIR = Path(__file__).resolve().parent


def _has_loaded_descendant(fullname: str, relative: str) -> bool:
    prefixes = (f"{fullname}.", f"{CANN_OPS_MODULE}.{relative}.")
    return any(name.startswith(prefixes) for name in sys.modules)


def _has_legacy_descendant(relative: str) -> bool:
    prefix = f"{relative}."
    return any(path.startswith(prefix) for path in _LEGACY_SUBMODULE_PATHS)


def _is_local_submodule(relative: str) -> bool:
    root = relative.split(".", 1)[0]
    return (_PACKAGE_DIR / f"{root}.py").is_file() or (_PACKAGE_DIR / root / "__init__.py").is_file()


class _OpsTransformerModuleLoader(importlib.abc.Loader):
    def __init__(self, fullname: str) -> None:
        self._fullname = fullname
        self._relative = fullname[len(_SUBMODULE_PREFIX) :]

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        external_name = f"{CANN_OPS_MODULE}.{self._relative}"
        module = sys.modules.get(external_name)
        if module is not None:
            if not hasattr(module, "__path__"):
                loader._prepare_module(module)
            return module
        try:
            module = loader._library.import_module(external_name)
        except CannOpsUnavailableError:
            legacy_path = _LEGACY_SUBMODULE_PATHS.get(self._relative)
            if legacy_path is not None:
                module = loader._library.import_module(f"{CANN_OPS_MODULE}.{legacy_path}")
            elif _has_legacy_descendant(self._relative) or _has_loaded_descendant(self._fullname, self._relative):
                module = ModuleType(spec.name)
                module.__path__ = []
                module.__package__ = spec.name
                return module
            else:
                raise
        if not hasattr(module, "__path__"):
            loader._prepare_module(module)
        return module

    def exec_module(self, module: ModuleType) -> None:
        return None


class _OpsTransformerModuleFinder(importlib.abc.MetaPathFinder):
    _ops_transformer_package = _PACKAGE_NAME

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(_SUBMODULE_PREFIX):
            return None
        relative = fullname[len(_SUBMODULE_PREFIX) :]
        if _is_local_submodule(relative):
            return None
        return importlib.util.spec_from_loader(fullname, _OpsTransformerModuleLoader(fullname), is_package=True)


def install() -> None:
    """Install the compatibility finder once for this package."""
    if not any(getattr(finder, "_ops_transformer_package", None) == _PACKAGE_NAME for finder in sys.meta_path):
        sys.meta_path.insert(0, _OpsTransformerModuleFinder())
