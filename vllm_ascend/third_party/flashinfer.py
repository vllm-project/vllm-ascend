# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load optional FlashInfer-Ascend entry points."""

from collections.abc import Callable
from functools import cache
from importlib import import_module


@cache
def load_flashinfer_mega_mhc() -> Callable:
    try:
        op = import_module("flashinfer.deepseek_v4_1").mega_mhc
    except (AttributeError, ImportError, OSError) as exc:
        raise RuntimeError(f"FlashInfer MegaMHC requires flashinfer.deepseek_v4_1.mega_mhc: {exc}") from exc
    if not callable(op):
        raise RuntimeError("flashinfer.deepseek_v4_1.mega_mhc is not callable")
    return op
