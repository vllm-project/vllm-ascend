# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-specific wrappers for vendored FLA utilities."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any


def lazy_tensor_cache(
    get_tensor_cache: Callable[[], Callable[..., Any]],
    fn: Callable[..., Any],
) -> Callable[..., Any]:
    """Decorate ``fn`` with FLA's ``tensor_cache``, resolved on first call."""
    cached: Callable[..., Any] | None = None

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cached
        if cached is None:
            cached = get_tensor_cache()(fn)
        return cached(*args, **kwargs)

    return wrapper
