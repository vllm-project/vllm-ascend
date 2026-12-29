# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock, current_thread
from typing import Any

# Both piecewise and private attention captures use this process-wide lock.
# Hold it through restoration and allow nested captures by the same thread.
_CAPTURE_LOCK = RLock()


@contextmanager
def allow_triton_block_batching_during_capture() -> Iterator[None]:
    """Keep the warmed-up kernel selection for a fixed-shape capture."""
    # Load the optional backend only in the worker that performs capture.
    try:
        from triton.backends.ascend import block_batching
    except ImportError:
        yield
        return

    with _CAPTURE_LOCK:
        # TODO: Triton Ascend rejects warmed-up candidates during capture.
        # Remove this temporary override when it supports capture-safe dispatch.
        original = getattr(block_batching, "_capture_state", None)
        if callable(original):
            owner = current_thread()

            def capture_state(*args: Any, **kwargs: Any) -> bool | None:
                if current_thread() is owner:
                    return False
                return original(*args, **kwargs)

            block_batching._capture_state = capture_state
        elif isinstance(original, bool):
            # A boolean backend requires exclusive access by all capture callers.
            block_batching._capture_state = False
        else:
            yield
            return
        try:
            yield
        finally:
            block_batching._capture_state = original
