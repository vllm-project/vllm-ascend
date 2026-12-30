# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to CANN ops-nn operators and their availability checks."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from vllm.logger import logger

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "cann_ops_nn"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``cann_ops_nn`` package is installed."""
    return _library.is_available()


def get_op(name: str) -> Any:
    """Return a top-level operator exported by ``cann_ops_nn``."""
    return _library.get_op(name, PACKAGE)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    try:
        return get_op(name)
    except ThirdPartyOpsUnavailableError as exc:
        logger.debug("CANN ops-nn operator '%s' is unavailable: %s", name, exc)
        return None


def get_op_module(dotted_path: str) -> ModuleType:
    """Import ``cann_ops_nn.<dotted_path>`` lazily."""
    return _library.get_op_module(dotted_path, base=PACKAGE)


def find_op_module(dotted_path: str) -> ModuleType | None:
    """Like :func:`get_op_module`, but return ``None`` when it is unavailable."""
    try:
        return get_op_module(dotted_path)
    except ThirdPartyOpsUnavailableError as exc:
        logger.debug("CANN ops-nn module '%s' is unavailable: %s", dotted_path, exc)
        return None


def get_torch_op(name: str) -> Any:
    """Return ``torch.ops.cann_ops_nn.<name>`` after lazy registration."""
    return _library.get_torch_op(name, namespace=PACKAGE, register_module=PACKAGE)


def find_torch_op(name: str) -> Any | None:
    """Like :func:`get_torch_op`, but return ``None`` when it is unavailable."""
    try:
        return get_torch_op(name)
    except ThirdPartyOpsUnavailableError as exc:
        logger.debug("CANN ops-nn torch operator '%s' is unavailable: %s", name, exc)
        return None


def get_union_sparse_gen() -> Any:
    return get_op("union_sparse_gen")


def get_union_sparse_gen_launch() -> Any:
    return get_op("union_sparse_gen_launch")


def find_union_sparse_gen_launch() -> Any | None:
    return find_op("union_sparse_gen_launch")


def has_union_sparse_gen_launch() -> bool:
    """Return whether the installed package exports ``union_sparse_gen_launch``."""
    try:
        return callable(get_union_sparse_gen_launch())
    except (ImportError, OSError, RuntimeError):
        return False


def get_union_sparse_gen_builder() -> Any:
    """Return the builder used to validate the union sparse attention path."""
    module = get_op_module("ops.index.union_sparse_gen.union_sparse_gen")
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
    return get_op("situ_mx_quant")


def get_turbo_quant() -> Any:
    """Return ``torch.ops.cann_ops_nn.turbo_quant``."""
    return get_torch_op("turbo_quant")


def find_turbo_quant() -> Any | None:
    return find_torch_op("turbo_quant")
