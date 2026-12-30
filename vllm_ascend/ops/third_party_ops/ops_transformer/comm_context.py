# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility and warmup helpers for CANN MC2 communication contexts."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from . import CANN_OPS_MODULE, CannOpsUnavailableError, _library


def ensure_comm_context_loaded() -> ModuleType:
    """Import the installed comm-context module and finish its lazy loading."""
    try:
        comm_context = _library.import_module(f"{CANN_OPS_MODULE}.mc2.common.comm_context")
    except CannOpsUnavailableError:
        comm_context = _library.import_module(f"{CANN_OPS_MODULE}.comm_context")
        comm_context.CommContextManager._ensure_loaded()
        return comm_context
    comm_context.comm_context_op_builder.load()
    return comm_context


def get_comm_channel_builder_manager() -> Any:
    """Return the MC2 comm-channel builder manager for the installed package."""
    module = _library.import_module(f"{CANN_OPS_MODULE}.mc2.common")
    return module.CommChannelBuilderManager
