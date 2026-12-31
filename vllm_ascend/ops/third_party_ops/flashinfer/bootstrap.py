# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup bootstrap required by the FlashInfer Ascend wheel."""

from __future__ import annotations

from importlib import import_module

from vllm_ascend.logger import init_logger_ascend

from ..common.base import is_module_available
from .registry import PACKAGE

logger = init_logger_ascend(__name__)


def bootstrap_env() -> None:
    """Import flashinfer before CANN snapshots ``ASCEND_CUSTOM_OPP_PATH``.

    The wheel registers its vendor directories at import time, but CANN reads
    the variable once at the first NPU call. No-op when the wheel is absent.
    """
    try:
        if not is_module_available(PACKAGE):
            return
        import_module(PACKAGE)
    except Exception:
        logger.warning(
            "flashinfer package found but failed to import; "
            "the INT8 KV cache (C8) path will not be available. "
            "Fix or uninstall the flashinfer package if this is unexpected."
        )
