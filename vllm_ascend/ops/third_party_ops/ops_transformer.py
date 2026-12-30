# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to CANN ops-transformer operators.

Importing ``cann_ops_transformer`` eagerly loads every operator shipped by the
package. Importing it only for one operator (or at module import time) pulls in
unrelated operators, so a missing or incompatible unused operator can break the
import. All vllm-ascend call sites therefore resolve operators through this
module:

* ``cann_ops_transformer`` is imported only when an operator is requested;
* operators can be used directly as module attributes (for example
  ``ops_transformer.mla_prolog``), resolved lazily on access;
* missing packages/operators raise :class:`CannOpsUnavailableError` with a
  consistent message, while failures inside an installed package stay visible;
* callers that only probe availability use the ``find_*`` helpers, which
  return ``None`` instead of raising.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib import import_module
from types import ModuleType
from typing import Any

import torch
from vllm.logger import logger

CANN_OPS_PACKAGE = "cann_ops_transformer"
CANN_OPS_MODULE = "cann_ops_transformer.ops"

_OPS_ONLY_OPERATORS = frozenset(
    {
        "all_gather_quant_matmul",
        "flash_attn",
        "flash_attn_metadata",
        "flash_mla",
        "flash_mla_metadata",
        "generic_block_sparse_attention",
        "generic_block_sparse_attention_metadata",
        "get_symm_buffer_for_mega_moe",
        "indexer_quant_cache",
        "kv_quant_sparse_flash_attention",
        "mega_mhc",
        "mega_moe",
        "mla_prolog",
        "msa_index_score",
        "msa_index_score_v2",
        "quant_flash_attn",
        "quant_flash_attn_metadata",
        "quant_flash_mla",
        "quant_flash_mla_metadata",
    }
)
_TORCH_ONLY_OPERATORS = frozenset(
    {
        "key_pool",
        "kv_compress_epilog",
        "mixed_quant_sparse_flash_mla",
        "mixed_quant_sparse_flash_mla_metadata",
        "pool_key_indexer",
        "quant_sparse_flash_mla",
        "quant_sparse_flash_mla_metadata",
        "sparse_flash_mla",
        "sparse_flash_mla_metadata",
        "text_gated_residual",
    }
)
_DUAL_OPERATORS = frozenset(
    {
        "lightning_indexer",
        "lightning_indexer_metadata",
        "quant_lightning_indexer",
        "quant_lightning_indexer_metadata",
    }
)


class CannOpsUnavailableError(RuntimeError):
    """The CANN ops-transformer package or a requested operator is unavailable."""


def _is_cann_ops_module(name: str | None) -> bool:
    return name == CANN_OPS_PACKAGE or (name is not None and name.startswith(f"{CANN_OPS_PACKAGE}."))


def _import_module(module_name: str) -> ModuleType:
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if _is_cann_ops_module(exc.name):
            raise CannOpsUnavailableError(
                f"{module_name} is unavailable; install a matching CANN ops-transformer package."
            ) from exc
        # A missing dependency inside an installed package must stay visible.
        raise


def is_available() -> bool:
    """Return whether the ``cann_ops_transformer`` package is installed."""
    try:
        return importlib.util.find_spec(CANN_OPS_PACKAGE) is not None
    except (ImportError, ValueError):
        # A partially initialized or mocked module in sys.modules has no __spec__.
        return sys.modules.get(CANN_OPS_PACKAGE) is not None


def get_op(name: str) -> Any:
    """Return the operator ``name`` exported by ``cann_ops_transformer.ops``."""
    ops = _import_module(CANN_OPS_MODULE)
    try:
        return getattr(ops, name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(f"{CANN_OPS_MODULE} does not provide operator '{name}'.") from exc


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    try:
        return get_op(name)
    except CannOpsUnavailableError as exc:
        logger.debug("CANN operator '%s' is unavailable: %s", name, exc)
        return None


def get_op_module(dotted_path: str) -> ModuleType:
    """Import ``cann_ops_transformer.ops.<dotted_path>`` lazily."""
    module_name = f"{CANN_OPS_MODULE}.{dotted_path}" if dotted_path else CANN_OPS_MODULE
    return _import_module(module_name)


def find_op_module(dotted_path: str) -> ModuleType | None:
    """Like :func:`get_op_module`, but return ``None`` when it is unavailable."""
    try:
        return get_op_module(dotted_path)
    except CannOpsUnavailableError as exc:
        logger.debug("CANN module '%s' is unavailable: %s", dotted_path, exc)
        return None


def get_torch_op(name: str) -> Any:
    """Return ``torch.ops.cann_ops_transformer.<name>`` after lazy registration."""
    _import_module(CANN_OPS_PACKAGE)
    torch_ops = getattr(torch.ops, "cann_ops_transformer", None)
    if torch_ops is None:
        raise CannOpsUnavailableError(
            "torch.ops.cann_ops_transformer is unavailable; install a matching CANN ops-transformer package."
        )
    try:
        return getattr(torch_ops, name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(
            f"torch.ops.cann_ops_transformer does not provide operator '{name}'."
        ) from exc


def find_torch_op(name: str) -> Any | None:
    """Like :func:`get_torch_op`, but return ``None`` when it is unavailable."""
    try:
        return get_torch_op(name)
    except CannOpsUnavailableError as exc:
        logger.debug("CANN torch operator '%s' is unavailable: %s", name, exc)
        return None


def __getattr__(name: str) -> Any:
    """Resolve a CANN operator lazily as a module attribute."""
    if name in _OPS_ONLY_OPERATORS:
        return get_op(name)
    if name in _TORCH_ONLY_OPERATORS:
        return get_torch_op(name)
    if name in _DUAL_OPERATORS:
        try:
            return get_op(name)
        except CannOpsUnavailableError:
            return get_torch_op(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def generic_block_sparse_attention_ready() -> bool:
    """Return whether the GBSA wrapper and its native backend can be loaded."""
    try:
        module = get_op_module("attention.generic_block_sparse_attention.generic_block_sparse_attention")
        builder = module.generic_block_sparse_attention_op_builder
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    try:
        builder.load()
    except (ImportError, OSError, RuntimeError):
        return False
    return True
