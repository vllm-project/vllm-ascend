# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover optional FlashInfer-Ascend entry points."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from importlib.util import find_spec

from vllm.logger import logger


@cache
def _get_flashinfer_mega_mhc() -> Callable | None:
    if find_spec("flashinfer") is None:
        return None
    try:
        module = import_module("flashinfer.deepseek_v4_1")
    except (ImportError, OSError) as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "flashinfer.deepseek_v4_1":
            logger.warning("Could not import flashinfer.deepseek_v4_1: %s", exc)
        return None
    mega_mhc = getattr(module, "mega_mhc", None)
    return mega_mhc if callable(mega_mhc) else None


def has_flashinfer_mega_mhc() -> bool:
    return _get_flashinfer_mega_mhc() is not None


def load_flashinfer_mega_mhc() -> Callable:
    mega_mhc = _get_flashinfer_mega_mhc()
    if mega_mhc is None:
        raise RuntimeError("FlashInfer MegaMHC requires flashinfer.deepseek_v4_1.mega_mhc")
    return mega_mhc
