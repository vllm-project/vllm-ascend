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
  return ``None`` instead of raising;
* complex submodules with package-layout compatibility or warmup requirements
  have dedicated helpers under this package instead of exposing raw paths.
"""

from __future__ import annotations

import importlib
from importlib import import_module
from typing import Any

import torch

from .._base import LazyLibrary, ThirdPartyOpsUnavailableError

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
_COMPLEX_HELPERS = {
    "ensure_comm_context_loaded": "comm_context",
    "get_comm_channel_builder_manager": "comm_context",
    "generic_block_sparse_attention_ready": "gbsa",
    "find_quant_mla_prolog": "quant_mla_prolog",
    "load_text_gated_residual": "text_gated_residual",
}


class CannOpsUnavailableError(ThirdPartyOpsUnavailableError):
    """The CANN ops-transformer package or a requested operator is unavailable."""


_library = LazyLibrary(
    CANN_OPS_PACKAGE,
    ops_module=CANN_OPS_MODULE,
    error_cls=CannOpsUnavailableError,
    importer=lambda name: import_module(name),
    torch_provider=lambda: torch,
)


def is_available() -> bool:
    """Return whether the ``cann_ops_transformer`` package is installed."""
    return _library.is_available()


def get_op(name: str) -> Any:
    """Return the operator ``name`` exported by ``cann_ops_transformer.ops``."""
    return _library.get_op(name)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    return _library.find_op(name)


def get_torch_op(name: str) -> Any:
    """Return ``torch.ops.cann_ops_transformer.<name>`` after lazy registration."""
    return _library.get_torch_op(name)


def find_torch_op(name: str) -> Any | None:
    """Like :func:`get_torch_op`, but return ``None`` when it is unavailable."""
    return _library.find_torch_op(name)


def __getattr__(name: str) -> Any:
    """Resolve a CANN operator or complex helper lazily as a module attribute."""
    if name in _OPS_ONLY_OPERATORS:
        return get_op(name)
    if name in _TORCH_ONLY_OPERATORS:
        return get_torch_op(name)
    if name in _DUAL_OPERATORS:
        try:
            return get_op(name)
        except CannOpsUnavailableError:
            return get_torch_op(name)
    submodule = _COMPLEX_HELPERS.get(name)
    if submodule is not None:
        module = importlib.import_module(f"{__name__}.{submodule}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
