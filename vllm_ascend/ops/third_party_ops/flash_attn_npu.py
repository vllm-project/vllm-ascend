# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy access and capability validation for flash-attention-npu wheels."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from types import ModuleType
from typing import Any

from packaging.version import Version

OPERATOR_MODULE_3 = "flash_attn_npu_3"
OPERATOR_MODULE_V3 = "flash_attn_npu_v3"
TREE_MASK_ERROR = "MegaTree requires a callable flash_attn_npu_3.custom_mask.fa3_custom_mask"


def is_available_3(find_spec_fn: Callable[[str], Any] = find_spec) -> bool:
    """Return whether ``flash_attn_npu_3`` is installed."""
    return find_spec_fn(OPERATOR_MODULE_3) is not None


def is_available_v3(find_spec_fn: Callable[[str], Any] = find_spec) -> bool:
    """Return whether ``flash_attn_npu_v3`` is installed."""
    return find_spec_fn(OPERATOR_MODULE_V3) is not None


def get_flash_attn_with_kvcache_3(
    import_module_fn: Callable[[str], ModuleType] = import_module,
) -> Any:
    return import_module_fn(OPERATOR_MODULE_3).flash_attn_with_kvcache


def get_scheduler_metadata_3(
    import_module_fn: Callable[[str], ModuleType] = import_module,
) -> Any:
    return import_module_fn(OPERATOR_MODULE_3).get_scheduler_metadata


def get_flash_attn_with_kvcache_v3(
    import_module_fn: Callable[[str], ModuleType] = import_module,
) -> Any:
    return import_module_fn(OPERATOR_MODULE_V3).flash_attn_with_kvcache


def get_custom_mask(
    *,
    import_module_fn: Callable[[str], ModuleType] = import_module,
    find_spec_fn: Callable[[str], Any] = find_spec,
) -> Any:
    """Return the MegaTree custom mask context, raising when unavailable."""
    if find_spec_fn(OPERATOR_MODULE_3) is None:
        raise ValueError(TREE_MASK_ERROR)
    try:
        module = import_module_fn(f"{OPERATOR_MODULE_3}.custom_mask")
    except ImportError as exc:
        raise ValueError(TREE_MASK_ERROR) from exc
    mask = getattr(module, "fa3_custom_mask", None)
    if not callable(mask):
        raise ValueError(TREE_MASK_ERROR)
    return mask


def validate_v3(
    *,
    import_module_fn: Callable[[str], ModuleType] = import_module,
    find_spec_fn: Callable[[str], Any] = find_spec,
) -> ModuleType:
    """Validate the RL consistency FA3 package and return its module."""
    if find_spec_fn(OPERATOR_MODULE_V3) is None:
        raise ValueError(
            "flash_attn_npu_v3 is not installed but FA3 backend is requested. "
            "Please install flash_attn_npu_v3 to enable FA3."
        )
    module = import_module_fn(OPERATOR_MODULE_V3)
    if not hasattr(module, "flash_attn_with_kvcache"):
        raise ValueError(
            "flash_attn_npu_v3 is installed but does not provide "
            "flash_attn_with_kvcache. Please check flash_attn_npu_v3 "
            "whether it supports flash_attn_with_kvcache."
        )
    return module


def get_a3_mla_ops(
    *,
    import_module_fn: Callable[[str], ModuleType] = import_module,
    operator_module: str = OPERATOR_MODULE_3,
    logger_factory: Callable[[str], Any] | None = None,
) -> tuple[Any, Any] | None:
    """Return the validated A3 split-Q MLA ops, or ``None`` to fall back."""
    try:
        module = import_module_fn(operator_module)
    except ModuleNotFoundError as exc:
        if exc.name == operator_module:
            return None
        raise
    except ImportError as exc:
        if logger_factory is None:
            from vllm_ascend.logger import init_logger_ascend

            logger_factory = init_logger_ascend
        logger_factory(__name__).warning_once(
            "flash-attn-npu is installed but its native module failed to "
            "import (%s); falling back to the default MLA attention path. "
            "Rebuild flash-attn-npu against the installed torch-npu to "
            "restore the A3 split-Q MLA fast path.",
            exc,
        )
        return None
    attention = getattr(module, "flash_attn_with_kvcache", None)
    metadata = getattr(module, "get_scheduler_metadata", None)
    if callable(attention) and callable(metadata):
        return attention, metadata
    return None


def supports_a3_mla_window(version_fn: Callable[[str], str] = version) -> bool:
    """Return whether the installed flash-attn-npu wheel supports split Q/Qv."""
    # Older 910 wheels export the same Python APIs but cannot execute split Q/Qv.
    try:
        return Version(version_fn("flash-attn-npu")) >= Version("0.5.1.post1")
    except PackageNotFoundError:
        return False


__all__ = [
    "OPERATOR_MODULE_3",
    "OPERATOR_MODULE_V3",
    "TREE_MASK_ERROR",
    "get_a3_mla_ops",
    "get_custom_mask",
    "get_flash_attn_with_kvcache_3",
    "get_flash_attn_with_kvcache_v3",
    "get_scheduler_metadata_3",
    "is_available_3",
    "is_available_v3",
    "supports_a3_mla_window",
    "validate_v3",
]
