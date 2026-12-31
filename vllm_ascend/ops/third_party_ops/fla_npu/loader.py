# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared ``fla_npu`` AscendC operators."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from ..common.base import LazyLibrary
from ..common.managed import LazyLibraryLoader
from .errors import FlaNpuUnavailableError
from .registry import ASCENDC_MODULE, PACKAGE, FlaNpuOpSpec, _registry

_library = LazyLibrary(PACKAGE, ops_module=ASCENDC_MODULE, error_cls=FlaNpuUnavailableError)


class FlaNpuLoader(LazyLibraryLoader[FlaNpuOpSpec]):
    """Resolve operators while honoring a runtime-attached AscendC module."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            _library,
            error_cls=FlaNpuUnavailableError,
            unknown_kind="fla_npu operator",
            entry_kind="operator",
        )

    def _missing_ascendc_module(self, exc: BaseException) -> FlaNpuUnavailableError:
        return self._missing_package(
            "ascendc",
            exc,
            message=f"operator 'ascendc' is unavailable: {PACKAGE} is not installed: {exc}.",
        )

    def get_ascendc_module(self) -> ModuleType:
        """Import ``fla_npu.ops.ascendc`` and honor runtime parent attachment."""
        ops_module_name = f"{PACKAGE}.ops"
        try:
            ops_module = self._import_module(ops_module_name)
        except self.error_cls as exc:
            raise self._missing_ascendc_module(exc) from exc

        attached = getattr(ops_module, "ascendc", None)
        if attached is not None:
            return attached

        try:
            return self._import_module(ASCENDC_MODULE)
        except self.error_cls as exc:
            raise self._missing_ascendc_module(exc) from exc

    def _missing_operator(self, spec: FlaNpuOpSpec, module_name: str) -> FlaNpuUnavailableError:
        return FlaNpuUnavailableError(
            f"{ASCENDC_MODULE} does not provide operator '{spec.name}'.",
            op=spec.name,
            reason="missing_operator",
        )

    def _resolve_spec(self, spec: FlaNpuOpSpec) -> Any:
        module = self.get_ascendc_module()
        return self._resolve_symbol(spec, module, ASCENDC_MODULE)


_loader = FlaNpuLoader()
resolve = _loader.resolve
preload = _loader.preload
is_available = _loader.is_available
get_ascendc_module = _loader.get_ascendc_module
