# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared CATLASS modules."""

from __future__ import annotations

from ..common.base import LazyLibrary
from ..common.managed import LazyLibraryLoader
from .errors import CatlassUnavailableError
from .registry import PACKAGE, TLA_MODULE, CatlassEntry, _registry

_library = LazyLibrary(PACKAGE, ops_module=TLA_MODULE, error_cls=CatlassUnavailableError)


class CatlassLoader(LazyLibraryLoader[CatlassEntry]):
    """Resolve registered CATLASS modules through the shared lazy library."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            _library,
            error_cls=CatlassUnavailableError,
            unknown_kind="CATLASS entry",
            entry_kind="CATLASS entry",
        )


_loader = CatlassLoader()
is_available = _loader.is_available
resolve = _loader.resolve
preload = _loader.preload
