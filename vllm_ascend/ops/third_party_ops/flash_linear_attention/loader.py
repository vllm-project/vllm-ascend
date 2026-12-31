# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy resolution of registry-declared vendored FLA entries."""

from __future__ import annotations

from ..common.base import LazyLibrary
from ..common.managed import LazyLibraryLoader
from .errors import FlashLinearAttentionUnavailableError
from .registry import OPS_MODULE, PACKAGE, FlashLinearAttentionEntry, _registry

_library = LazyLibrary(PACKAGE, ops_module=OPS_MODULE, error_cls=FlashLinearAttentionUnavailableError)


class FlashLinearAttentionLoader(LazyLibraryLoader[FlashLinearAttentionEntry]):
    """Resolve registered vendored FLA entries through the shared lazy library."""

    def __init__(self) -> None:
        super().__init__(
            _registry,
            _library,
            error_cls=FlashLinearAttentionUnavailableError,
            unknown_kind="FLA entry",
            entry_kind="FLA entry",
        )


_loader = FlashLinearAttentionLoader()
is_available = _loader.is_available
resolve = _loader.resolve
preload = _loader.preload
