# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to the CANN ``ops`` operator package."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "ops"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``ops`` package is installed."""
    return _library.is_available()


def get_op_module(dotted_path: str) -> ModuleType:
    """Import ``ops.<dotted_path>`` lazily."""
    return _library.get_op_module(dotted_path, base=PACKAGE)


def get_op(dotted_path: str, name: str) -> Any:
    """Return an operator from an ``ops`` submodule."""
    module = get_op_module(dotted_path)
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(
            f"ops.{dotted_path} does not provide operator '{name}'."
        ) from exc


def find_op(dotted_path: str, name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    try:
        return get_op(dotted_path, name)
    except ThirdPartyOpsUnavailableError:
        return None


def get_indexer_prologue_qw() -> Any:
    """Return the fused DeepSeek V4.1 indexer prologue kernel."""
    return get_op("indexer_prologue_qw_vllm", "indexer_prologue_qw")


def get_packaged_attention_ops(name: str) -> tuple[Any, Any]:
    """Resolve the compute and metadata entry points for a packaged attention op."""
    # The quantized sparse lightning indexer ships a DSL-only package layout.
    suffix = "_dsl" if name == "quant_sparse_lightning_indexer" else ""
    compute = get_op_module(f"{name}{suffix}")
    metadata = get_op_module(f"{name}_metadata{suffix}")
    try:
        compute_op = getattr(compute, name)
        metadata_op = getattr(metadata, f"{name}_metadata")
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(
            f"ops does not provide packaged attention operator '{name}'."
        ) from exc
    return compute_op, metadata_op


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_indexer_prologue_qw",
    "get_op",
    "get_op_module",
    "get_packaged_attention_ops",
    "is_available",
]
