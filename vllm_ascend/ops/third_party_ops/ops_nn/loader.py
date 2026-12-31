# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared CANN ops-nn entry points."""

from __future__ import annotations

from typing import Any

import torch

from ..common.base import LazyLibrary
from ..common.managed import LazyLibraryLoader
from .errors import CannOpsNNUnavailableError
from .registry import PACKAGE, CannOpsNNEntry, _registry

_library = LazyLibrary(PACKAGE, error_cls=CannOpsNNUnavailableError)


class OpsNNLoader(LazyLibraryLoader[CannOpsNNEntry]):
    """Resolve Python, submodule, and torch-bound ops-nn entries."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            _library,
            error_cls=CannOpsNNUnavailableError,
            unknown_kind="cann_ops_nn entry",
            entry_kind="operator",
        )

    def _resolve_spec(self, spec: CannOpsNNEntry) -> Any:
        if spec.source == "torch":
            return self._resolve_torch(spec)
        return super()._resolve_spec(spec)

    def _resolve_torch(self, spec: CannOpsNNEntry) -> Any:
        self._import_entry_module(spec, PACKAGE)
        torch_ops = getattr(torch.ops, PACKAGE, None)
        if torch_ops is None:
            raise self._missing_package(
                spec,
                message=(
                    f"operator '{spec.name}' is unavailable: torch.ops.{PACKAGE} is not registered; "
                    f"install a matching {PACKAGE} package."
                ),
            )
        try:
            return getattr(torch_ops, spec.attr)
        except AttributeError as exc:
            raise self._missing_operator(spec, f"torch.ops.{PACKAGE}") from exc


_loader = OpsNNLoader()
is_available = _loader.is_available
resolve = _loader.resolve
preload = _loader.preload
