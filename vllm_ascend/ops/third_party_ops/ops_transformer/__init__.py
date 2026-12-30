# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to CANN ops-transformer operators and submodules.

Importing ``cann_ops_transformer`` eagerly loads every operator shipped by the
package. Importing it only for one operator (or at module import time) pulls in
unrelated operators, so a missing or incompatible unused operator can break the
import. All vllm-ascend call sites therefore resolve operators through this
package:

* ``cann_ops_transformer`` is imported only when an operator is requested;
* operators can be used directly as module attributes (for example
  ``ops_transformer.mla_prolog``), resolved lazily on access;
* any submodule can be imported through the same package layout, for example
  ``vllm_ascend.ops.third_party_ops.ops_transformer.attention.quant_mla_prolog``;
  imports are validated and warmed up automatically on import;
* missing packages/operators/submodules raise :class:`CannOpsUnavailableError`
  at import/access time, while failures inside an installed package stay
  visible.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from importlib import import_module
from types import ModuleType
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


class CannOpsUnavailableError(ThirdPartyOpsUnavailableError):
    """The CANN ops-transformer package or a requested operator is unavailable."""


_library = LazyLibrary(
    CANN_OPS_PACKAGE,
    ops_module=CANN_OPS_MODULE,
    error_cls=CannOpsUnavailableError,
    importer=lambda name: import_module(name),
)


def is_available() -> bool:
    """Return whether the ``cann_ops_transformer`` package is installed."""
    return _library.is_available()


def _resolve_op(name: str) -> Any:
    module = _library.import_module()
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(f"{CANN_OPS_MODULE} does not provide operator '{name}'.") from exc


def _resolve_torch_op(name: str) -> Any:
    _library.import_module(CANN_OPS_PACKAGE)
    torch_ops = getattr(torch.ops, CANN_OPS_PACKAGE, None)
    if torch_ops is None:
        raise CannOpsUnavailableError(
            f"torch.ops.{CANN_OPS_PACKAGE} is unavailable; install a matching {CANN_OPS_PACKAGE} package."
        )
    try:
        return getattr(torch_ops, name)
    except AttributeError as exc:
        raise CannOpsUnavailableError(
            f"torch.ops.{CANN_OPS_PACKAGE} does not provide operator '{name}'."
        ) from exc


def __getattr__(name: str) -> Any:
    """Resolve a CANN operator lazily as a module attribute."""
    if name in _OPS_ONLY_OPERATORS:
        return _resolve_op(name)
    if name in _TORCH_ONLY_OPERATORS:
        return _resolve_torch_op(name)
    if name in _DUAL_OPERATORS:
        try:
            return _resolve_op(name)
        except CannOpsUnavailableError:
            return _resolve_torch_op(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_SUBMODULE_PREFIX = f"{__name__}."
_LEGACY_SUBMODULE_PATHS = {
    "mc2.common.comm_context": "comm_context",
}


def _prepare_submodule(module: ModuleType) -> None:
    """Finish deferred loading required by an imported wrapper module."""
    for name, value in vars(module).items():
        if name.endswith("_op_builder") and callable(getattr(value, "load", None)):
            value.load()
        elif name == "CommContextManager" and callable(getattr(value, "_ensure_loaded", None)):
            value._ensure_loaded()


def _has_loaded_descendant(fullname: str, relative: str) -> bool:
    prefixes = (f"{fullname}.", f"{CANN_OPS_MODULE}.{relative}.")
    return any(name.startswith(prefixes) for name in sys.modules)


def _has_legacy_descendant(relative: str) -> bool:
    prefix = f"{relative}."
    return any(path.startswith(prefix) for path in _LEGACY_SUBMODULE_PATHS)


class _OpsTransformerModuleLoader(importlib.abc.Loader):
    def __init__(self, fullname: str) -> None:
        self._fullname = fullname
        self._relative = fullname[len(_SUBMODULE_PREFIX) :]

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        external_name = f"{CANN_OPS_MODULE}.{self._relative}"
        module = sys.modules.get(external_name)
        if module is not None:
            if not hasattr(module, "__path__"):
                _prepare_submodule(module)
            return module
        try:
            module = _library.import_module(external_name)
        except CannOpsUnavailableError:
            legacy_path = _LEGACY_SUBMODULE_PATHS.get(self._relative)
            if legacy_path is not None:
                module = _library.import_module(f"{CANN_OPS_MODULE}.{legacy_path}")
            elif _has_legacy_descendant(self._relative) or _has_loaded_descendant(
                self._fullname, self._relative
            ):
                # The real package may only expose a leaf module in tests or
                # namespace layouts; keep the import path usable.
                module = ModuleType(spec.name)
                module.__path__ = []
                module.__package__ = spec.name
                return module
            else:
                raise
        if not hasattr(module, "__path__"):
            _prepare_submodule(module)
        return module

    def exec_module(self, module: ModuleType) -> None:
        return None


class _OpsTransformerModuleFinder(importlib.abc.MetaPathFinder):
    _ops_transformer_package = __name__

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(_SUBMODULE_PREFIX):
            return None
        return importlib.util.spec_from_loader(fullname, _OpsTransformerModuleLoader(fullname), is_package=True)


if not any(getattr(finder, "_ops_transformer_package", None) == __name__ for finder in sys.meta_path):
    sys.meta_path.insert(0, _OpsTransformerModuleFinder())
