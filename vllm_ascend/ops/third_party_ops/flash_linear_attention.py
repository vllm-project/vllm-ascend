# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to the vLLM-vendored flash-linear-attention operators."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from types import ModuleType
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "vllm.third_party.flash_linear_attention"
OPS_MODULE = f"{PACKAGE}.ops"

_library = LazyLibrary(PACKAGE, ops_module=OPS_MODULE)


def is_available() -> bool:
    """Return whether the flash-linear-attention package is installed."""
    return _library.is_available()


def _import_module(dotted_path: str) -> ModuleType:
    """Import ``vllm.third_party.flash_linear_attention.ops.<dotted_path>`` lazily."""
    return _library.import_module(f"{OPS_MODULE}.{dotted_path}")


def get_fused_recurrent_gated_delta_rule() -> Any:
    return _import_module("fused_recurrent").fused_recurrent_gated_delta_rule


def get_l2norm_fwd() -> Any:
    return _import_module("l2norm").l2norm_fwd


def get_fused_rms_norm_gated() -> Any:
    return _import_module("kda").FusedRMSNormGated


def get_layernorm_fn() -> Any:
    return _import_module("layernorm_guard").layernorm_fn


def get_suppress_level() -> int:
    return _import_module("utils").SUPPRESS_LEVEL


def get_prepare_lens() -> Any:
    return _import_module("index").prepare_lens


def get_tensor_cache() -> Any:
    return _import_module("utils").tensor_cache


def lazy_tensor_cache(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate ``fn`` with FLA's ``tensor_cache``, resolved on first call."""
    cached: Callable[..., Any] | None = None

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cached
        if cached is None:
            cached = get_tensor_cache()(fn)
        return cached(*args, **kwargs)

    return wrapper


def get_index_module() -> ModuleType:
    return _import_module("index")


__all__ = [
    "OPS_MODULE",
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "get_fused_recurrent_gated_delta_rule",
    "get_fused_rms_norm_gated",
    "get_index_module",
    "get_l2norm_fwd",
    "get_layernorm_fn",
    "get_prepare_lens",
    "get_suppress_level",
    "get_tensor_cache",
    "is_available",
    "lazy_tensor_cache",
]
