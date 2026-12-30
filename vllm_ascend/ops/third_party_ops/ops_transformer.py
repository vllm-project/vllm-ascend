# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to CANN ops-transformer operators.

Importing ``cann_ops_transformer`` eagerly loads every operator shipped by the
package. Importing it only for one operator (or at module import time) pulls in
unrelated operators, so a missing or incompatible unused operator can break the
import. All vllm-ascend call sites therefore resolve operators through this
module:

* ``cann_ops_transformer`` is imported only when an operator is requested;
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


# --- Named operator accessors -------------------------------------------------


def get_flash_mla() -> Any:
    return get_op("flash_mla")


def find_flash_mla() -> Any | None:
    return find_op("flash_mla")


def get_flash_mla_metadata() -> Any:
    return get_op("flash_mla_metadata")


def find_flash_mla_metadata() -> Any | None:
    return find_op("flash_mla_metadata")


def get_quant_flash_mla() -> Any:
    return get_op("quant_flash_mla")


def find_quant_flash_mla() -> Any | None:
    return find_op("quant_flash_mla")


def get_quant_flash_mla_metadata() -> Any:
    return get_op("quant_flash_mla_metadata")


def find_quant_flash_mla_metadata() -> Any | None:
    return find_op("quant_flash_mla_metadata")


def get_flash_attn() -> Any:
    return get_op("flash_attn")


def get_flash_attn_metadata() -> Any:
    return get_op("flash_attn_metadata")


def get_quant_flash_attn() -> Any:
    return get_op("quant_flash_attn")


def get_quant_flash_attn_metadata() -> Any:
    return get_op("quant_flash_attn_metadata")


def get_mla_prolog() -> Any:
    return get_op("mla_prolog")


def get_kv_compress_epilog() -> Any:
    return get_torch_op("kv_compress_epilog")


def get_indexer_quant_cache() -> Any:
    return get_op("indexer_quant_cache")


def find_indexer_quant_cache() -> Any | None:
    return find_op("indexer_quant_cache")


def get_pool_key_indexer() -> Any:
    return get_torch_op("pool_key_indexer")


def get_key_pool() -> Any:
    return get_torch_op("key_pool")


def get_mixed_quant_sparse_flash_mla() -> Any:
    return get_torch_op("mixed_quant_sparse_flash_mla")


def get_mixed_quant_sparse_flash_mla_metadata() -> Any:
    return get_torch_op("mixed_quant_sparse_flash_mla_metadata")


def get_sparse_flash_mla() -> Any:
    return get_torch_op("sparse_flash_mla")


def get_sparse_flash_mla_metadata() -> Any:
    return get_torch_op("sparse_flash_mla_metadata")


def get_quant_sparse_flash_mla() -> Any:
    return get_torch_op("quant_sparse_flash_mla")


def get_quant_sparse_flash_mla_metadata() -> Any:
    return get_torch_op("quant_sparse_flash_mla_metadata")


def get_lightning_indexer() -> Any:
    return get_torch_op("lightning_indexer")


def get_lightning_indexer_metadata() -> Any:
    return get_torch_op("lightning_indexer_metadata")


def get_quant_lightning_indexer() -> Any:
    return get_op("quant_lightning_indexer")


def get_quant_lightning_indexer_metadata() -> Any:
    return get_op("quant_lightning_indexer_metadata")


def get_mega_mhc() -> Any:
    return get_op("mega_mhc")


def get_msa_index_score() -> Any:
    return get_op("msa_index_score")


def get_msa_index_score_v2() -> Any:
    return get_op("msa_index_score_v2")


def get_generic_block_sparse_attention() -> Any:
    return get_op("generic_block_sparse_attention")


def get_generic_block_sparse_attention_metadata() -> Any:
    return get_op("generic_block_sparse_attention_metadata")


def get_text_gated_residual() -> Any:
    return get_torch_op("text_gated_residual")


def get_all_gather_quant_matmul() -> Any:
    return get_op("all_gather_quant_matmul")


def get_mega_moe() -> Any:
    return get_op("mega_moe")


def find_mega_moe() -> Any | None:
    return find_op("mega_moe")


def get_symm_buffer_for_mega_moe() -> Any:
    return get_op("get_symm_buffer_for_mega_moe")


def get_kv_quant_sparse_flash_attention() -> Any:
    return get_op("kv_quant_sparse_flash_attention")


def get_quant_mla_prolog_module() -> ModuleType:
    return get_op_module("attention.quant_mla_prolog.quant_mla_prolog")


def find_quant_mla_prolog_module() -> ModuleType | None:
    return find_op_module("attention.quant_mla_prolog.quant_mla_prolog")


def get_generic_block_sparse_attention_module() -> ModuleType:
    return get_op_module("attention.generic_block_sparse_attention.generic_block_sparse_attention")


def generic_block_sparse_attention_ready() -> bool:
    """Return whether the GBSA wrapper and its native backend can be loaded."""
    try:
        module = get_generic_block_sparse_attention_module()
        builder = module.generic_block_sparse_attention_op_builder
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    try:
        builder.load()
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def get_text_gated_residual_module() -> ModuleType:
    return get_op_module("mhc.text_gated_residual.text_gated_residual")


def get_mc2_common_module() -> ModuleType:
    return get_op_module("mc2.common")


def get_comm_context_module() -> ModuleType:
    return get_op_module("comm_context")


def find_comm_context_module() -> ModuleType | None:
    return find_op_module("mc2.common.comm_context")
