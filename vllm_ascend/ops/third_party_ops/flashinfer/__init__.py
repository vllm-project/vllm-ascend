# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to the FlashInfer APIs used by vllm-ascend.

Call sites resolve operators through this package; they never import the
optional ``flashinfer`` package directly. The local inventory contains only
the FlashInfer entry points consumed by vLLM, while FlashInfer itself remains
the source of truth for its full implementation catalog.
"""

from __future__ import annotations

from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import bootstrap, errors, loader, policies, registry
from .errors import FlashInferUnavailableError
from .registry import OP_SPECS, PACKAGE, FlashInferOpSpec, get_spec

__all__ = [
    "OP_SPECS",
    "PACKAGE",
    "FlashInferOpSpec",
    "FlashInferUnavailableError",
    "ThirdPartyOpsUnavailableError",
    "bootstrap",
    "bootstrap_env",
    "describe",
    "errors",
    "get",
    "get_glm_v5_op",
    "get_hy_v4_namespace",
    "get_hy_v4_op",
    "get_quant_flash_attn",
    "get_quant_flash_attn_metadata",
    "get_spec",
    "has_hy_v4_ops",
    "is_available",
    "load_add_rms_norm_moe_backend",
    "loader",
    "operator_names",
    "pair",
    "pin_capture_safe_kernel",
    "policies",
    "preload",
    "registry",
    "require",
]

_ops = ManagedOps(
    registry._registry,
    loader,
    error_cls=FlashInferUnavailableError,
    spec_kind="FlashInfer operator",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
pair = _ops.pair
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


def pin_capture_safe_kernel(name: str) -> Any:
    """Pin the unique capture-safe Ascend C implementation for ``name``."""
    return policies.pin_capture_safe_kernel(require, name)


def bootstrap_env() -> None:
    """Import flashinfer during vLLM startup before the first NPU call."""
    bootstrap.bootstrap_env()


# Compatibility helpers for callers written against the pre-registry wrapper.
# They delegate to the same registry and loader; new code should use the
# generic API above.
def has_hy_v4_ops(*operators: str) -> bool:
    """Return whether all requested ``flashinfer.hy_v4`` operators are callable."""
    if not is_available():
        bootstrap.logger.warning_once("FlashInfer is not installed; HY4 uses the existing KeyPool and indexer paths.")
        return False
    try:
        namespace = get_hy_v4_namespace()
    except FlashInferUnavailableError:
        namespace = None
    missing = [name for name in operators if not callable(getattr(namespace, name, None))]
    if missing:
        bootstrap.logger.warning_once(
            "FlashInfer HY4 operators %s are unavailable; using the existing path for this component.",
            ", ".join(missing),
        )
        return False
    return True


def get_hy_v4_namespace() -> Any:
    """Return the ``flashinfer.hy_v4`` namespace for compatibility callers."""
    return loader.resolve_namespace("hy_v4")


def get_hy_v4_op(name: str) -> Any:
    """Return a ``flashinfer.hy_v4`` operator for compatibility callers."""
    try:
        return getattr(get_hy_v4_namespace(), name)
    except AttributeError as exc:
        raise FlashInferUnavailableError(
            f"flashinfer.hy_v4 does not provide operator '{name}'.",
            op=f"hy_v4.{name}",
            reason="missing_operator",
        ) from exc


def get_glm_v5_op(name: str) -> Any | None:
    """Resolve an optional ``flashinfer.glm_v5`` operator, or ``None``."""
    registered_name = f"glm_v5.{name}"
    try:
        if get_spec(registered_name) is not None:
            return require(registered_name)
        return getattr(loader.resolve_namespace("glm_v5"), name)
    except (FlashInferUnavailableError, KeyError, ImportError, OSError, AttributeError) as error:
        bootstrap.logger.warning_once(
            "FlashInfer Ascend glm_v5.%s unavailable (%s). Using native HiSparse attention.",
            name,
            error,
        )
        return None


def get_quant_flash_attn_metadata() -> Any:
    """Return ``flashinfer.quant_flash_attn_metadata``."""
    return require("attention.quant_flash_attn_metadata")


def get_quant_flash_attn() -> Any:
    """Return ``flashinfer.quant_flash_attn``."""
    return require("attention.quant_flash_attn")


def load_add_rms_norm_moe_backend() -> Any:
    """Validate and pin the capture-safe FlashInfer AddRmsNormMoe backend."""
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A3:
        raise ValueError("unsupported_soc")
    return pin_capture_safe_kernel("fused_moe.add_rms_norm_moe")


def __getattr__(name: str) -> Any:
    """Resolve a registered FlashInfer entry point lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)
