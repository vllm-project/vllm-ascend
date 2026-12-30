# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to ``tile_kernels`` device queries and quantization ops."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "tile_kernels"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``tile_kernels`` package is installed."""
    try:
        return find_spec(PACKAGE) is not None
    except (ImportError, ValueError):
        return _library.is_available()


def _get_op(name: str) -> Any:
    """Return an operator exported by ``tile_kernels``."""
    return _library.get_op(name)


def find_op(name: str) -> Any | None:
    """Return the named operator, or ``None`` when it is unavailable."""
    return _library.find_op(name)


def get_num_vec_cores() -> int:
    return _get_op("get_num_vec_cores")()


def get_max_ub_per_vector_core(use_simt: bool = False) -> int:
    return _get_op("get_max_ub_per_vector_core")(use_simt=use_simt)


def get_quant_op(name: str) -> Any:
    """Return an operator from ``tile_kernels.quant``."""
    module = _library.import_module(f"{PACKAGE}.quant")
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(f"tile_kernels.quant does not provide '{name}'.") from exc


def get_per_token_cast() -> Any:
    return get_quant_op("per_token_cast")


def get_norm_forward_and_per_token_cast() -> Any:
    return get_quant_op("norm_forward_and_per_token_cast")


def get_engram_op(name: str) -> Any:
    """Return an operator from ``tile_kernels.engram``."""
    module = _library.import_module(f"{PACKAGE}.engram")
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(f"tile_kernels.engram does not provide '{name}'.") from exc


def get_engram_gate_fwd() -> Any:
    return get_engram_op("engram_gate_fwd")


def get_fused_weight() -> Any:
    return get_engram_op("fused_weight")


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_max_ub_per_vector_core",
    "get_num_vec_cores",
    "is_available",
]
