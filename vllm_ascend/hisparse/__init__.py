# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""

from collections.abc import Iterable, Iterator
from typing import Any


def iter_hisparse_backends(layers: Iterable[Any]) -> Iterator[type]:
    """Visit each attention backend once, in layer order, for pool-wide hooks."""
    seen: set[type] = set()
    for layer in layers:
        backend = getattr(layer, "attn_backend", None)
        if backend is not None and backend not in seen:
            seen.add(backend)
            yield backend
