# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-specific validation policies for CANN ops-nn entry points."""

from __future__ import annotations

from typing import Any


def builder_ready(builder: Any) -> bool:
    """Return whether a CANN operator builder can load its native backend."""
    load = getattr(builder, "load", None)
    if not callable(load):
        return False
    try:
        load()
    except (ImportError, OSError, RuntimeError):
        return False
    return True
