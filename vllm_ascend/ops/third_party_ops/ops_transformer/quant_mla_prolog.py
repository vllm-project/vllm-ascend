# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for CANN quantized MLA prolog modules."""

from __future__ import annotations

import logging
from typing import Any

from . import CANN_OPS_MODULE, CannOpsUnavailableError, _library

logger = logging.getLogger(__name__)


def find_quant_mla_prolog() -> Any | None:
    """Return the quantized MLA prolog operator, or ``None`` when unavailable."""
    try:
        module = _library.import_module(
            f"{CANN_OPS_MODULE}.attention.quant_mla_prolog.quant_mla_prolog"
        )
    except CannOpsUnavailableError as exc:
        logger.debug("CANN quant_mla_prolog module is unavailable: %s", exc)
        return None
    return module.quant_mla_prolog
