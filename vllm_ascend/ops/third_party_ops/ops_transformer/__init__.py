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

import logging
from importlib import import_module
from types import ModuleType
from typing import Any

import torch

from .._base import LazyLibrary, ThirdPartyOpsUnavailableError

logger = logging.getLogger(__name__)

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


def load_text_gated_residual() -> Any:
    """Register and return the text-gated residual torch operator."""
    _library.import_module(f"{CANN_OPS_MODULE}.mhc.text_gated_residual.text_gated_residual")
    return get_torch_op("text_gated_residual")
