# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to CANN ops-nn operators and their availability checks."""

from __future__ import annotations

from typing import Any

import torch

from ._base import LazyLibrary

PACKAGE = "cann_ops_nn"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``cann_ops_nn`` package is installed."""
    return _library.is_available()


def get_union_sparse_gen() -> Any:
    return _library.import_module().union_sparse_gen


def get_union_sparse_gen_launch() -> Any:
    return _library.import_module().union_sparse_gen_launch


def has_union_sparse_gen_launch() -> bool:
    """Return whether the installed package exports ``union_sparse_gen_launch``."""
    try:
        return callable(get_union_sparse_gen_launch())
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False


def get_union_sparse_gen_builder() -> Any:
    """Return the builder used to validate the union sparse attention path."""
    module = _library.import_module(f"{PACKAGE}.ops.index.union_sparse_gen.union_sparse_gen")
    return module.union_sparse_gen_builder


def union_sparse_gen_ready() -> bool:
    """Return whether the union sparse generator builder can be loaded."""
    try:
        builder = get_union_sparse_gen_builder()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    try:
        builder.load()
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def get_situ_mx_quant() -> Any:
    return _library.import_module().situ_mx_quant


def get_turbo_quant() -> Any:
    """Return ``torch.ops.cann_ops_nn.turbo_quant``."""
    _library.import_module()
    return torch.ops.cann_ops_nn.turbo_quant
