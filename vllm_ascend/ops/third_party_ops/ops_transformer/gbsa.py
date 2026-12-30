# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Availability helpers for CANN generic block-sparse attention."""

from __future__ import annotations

from . import CANN_OPS_MODULE, _library


def generic_block_sparse_attention_ready() -> bool:
    """Return whether the GBSA wrapper and its native backend can be loaded."""
    try:
        module = _library.import_module(
            f"{CANN_OPS_MODULE}.attention.generic_block_sparse_attention.generic_block_sparse_attention"
        )
        builder = module.generic_block_sparse_attention_op_builder
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    try:
        builder.load()
    except (ImportError, OSError, RuntimeError):
        return False
    return True
