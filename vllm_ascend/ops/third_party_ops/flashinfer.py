# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to FlashInfer operators and their availability checks."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib import import_module
from types import ModuleType
from typing import Any

from vllm_ascend.logger import init_logger_ascend

from ._base import ThirdPartyOpsUnavailableError, is_module_available

PACKAGE = "flashinfer"

logger = init_logger_ascend(__name__)


def is_available() -> bool:
    """Return whether the ``flashinfer`` package is installed."""
    return is_module_available(PACKAGE)


def _import_flashinfer() -> ModuleType | None:
    """Import FlashInfer lazily.

    Missing FlashInfer is reported as unavailable; import failures of other
    modules or failures inside an installed package propagate unchanged.
    """
    try:
        import flashinfer
    except ModuleNotFoundError as exc:
        if exc.name != PACKAGE:
            raise
        return None
    return flashinfer


def bootstrap_env() -> None:
    """Import flashinfer before CANN snapshots ``ASCEND_CUSTOM_OPP_PATH``.

    The wheel registers its vendor directories at import time, but CANN
    reads the variable once at the first NPU call -- the attention path's
    lazy import is too late. No-op when the wheel is absent.
    """
    try:
        if not is_available():
            return
        import flashinfer  # noqa: F401
    except Exception:
        logger.warning(
            "flashinfer package found but failed to import; "
            "the INT8 KV cache (C8) path will not be available. "
            "Fix or uninstall the flashinfer package if this is unexpected."
        )


def get_op(name: str, module_name: str | None = None) -> Any:
    """Return a FlashInfer operator or attribute."""
    module = _import_flashinfer() if module_name is None else _import_module(module_name)
    if module is None:
        raise ThirdPartyOpsUnavailableError(
            f"{PACKAGE} is unavailable; install a matching FlashInfer package."
        )
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(
            f"{module_name or PACKAGE} does not provide operator '{name}'."
        ) from exc


def find_op(name: str, module_name: str | None = None) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    try:
        return get_op(name, module_name)
    except ThirdPartyOpsUnavailableError as exc:
        logger.debug("FlashInfer operator '%s' is unavailable: %s", name, exc)
        return None


def _import_module(module_name: str) -> ModuleType:
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == PACKAGE or (exc.name is not None and exc.name.startswith(f"{PACKAGE}.")):
            raise ThirdPartyOpsUnavailableError(
                f"{module_name} is unavailable; install a matching FlashInfer package."
            ) from exc
        raise


def get_op_module(dotted_path: str) -> ModuleType:
    """Import ``flashinfer.<dotted_path>`` lazily."""
    module_name = f"{PACKAGE}.{dotted_path}" if dotted_path else PACKAGE
    return _import_module(module_name)


def find_op_module(dotted_path: str) -> ModuleType | None:
    """Like :func:`get_op_module`, but return ``None`` when it is unavailable."""
    try:
        return get_op_module(dotted_path)
    except ThirdPartyOpsUnavailableError as exc:
        logger.debug("FlashInfer module '%s' is unavailable: %s", dotted_path, exc)
        return None


# --- HY4 KeyPool / indexer ----------------------------------------------------


def has_hy_v4_ops(*operators: str) -> bool:
    """Return whether all requested ``flashinfer.hy_v4`` operators are callable."""
    flashinfer = _import_flashinfer()
    if flashinfer is None:
        logger.warning_once("FlashInfer is not installed; HY4 uses the existing KeyPool and indexer paths.")
        return False

    namespace = getattr(flashinfer, "hy_v4", None)
    missing = [name for name in operators if not callable(getattr(namespace, name, None))]
    if missing:
        logger.warning_once(
            "FlashInfer HY4 operators %s are unavailable; using the existing path for this component.",
            ", ".join(missing),
        )
        return False
    return True


def get_hy_v4_namespace() -> Any:
    """Return the ``flashinfer.hy_v4`` namespace."""
    flashinfer = _import_flashinfer()
    if flashinfer is None:
        raise ThirdPartyOpsUnavailableError(
            f"{PACKAGE} is unavailable; install a matching FlashInfer package."
        )
    namespace = getattr(flashinfer, "hy_v4", None)
    if namespace is None:
        raise ThirdPartyOpsUnavailableError("flashinfer.hy_v4 is unavailable.")
    return namespace


def get_hy_v4_op(name: str) -> Any:
    """Return a ``flashinfer.hy_v4`` operator."""
    namespace = get_hy_v4_namespace()
    try:
        return getattr(namespace, name)
    except AttributeError as exc:
        raise ThirdPartyOpsUnavailableError(f"flashinfer.hy_v4 does not provide operator '{name}'.") from exc


# --- GLM-5.4 HiSparse (glm_v5) ------------------------------------------------


def get_glm_v5_op(name: str) -> Callable | None:
    """Resolve an optional ``flashinfer.glm_v5`` operator, or ``None``."""
    try:
        from flashinfer import glm_v5

        # FlashInfer also exposes the Python entry without its optional DSL.
        # Resolve both before a launch can advance HiSparse residency.
        import_module("catlass.tla")
        if name == "mixed_qsfa_gather":
            # The generic dispatcher marks this op NOT_CAPTURABLE. Use the same
            # exported launch as capture_full_miss_graph, without nesting graphs.
            if import_module("flashinfer.config").jit_disabled():
                return None
            kernels = import_module("flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernels")
            return kernels.run_full_miss_fused
        return getattr(glm_v5, name)
    except (ImportError, AttributeError, OSError) as error:
        logger.warning_once(
            "FlashInfer Ascend glm_v5.%s unavailable (%s). Using native HiSparse attention.", name, error
        )
        return None


# --- QFA INT8 paged attention -------------------------------------------------


def get_quant_flash_attn_metadata() -> Callable:
    """Return ``flashinfer.quant_flash_attn_metadata``."""
    return get_op("quant_flash_attn_metadata")


def get_quant_flash_attn() -> Callable:
    """Return ``flashinfer.quant_flash_attn``."""
    return get_op("quant_flash_attn")


# --- Qwen fused AddRmsNormMoe -------------------------------------------------


def load_add_rms_norm_moe_backend() -> Callable:
    """Validate and pin the capture-safe FlashInfer AddRmsNormMoe backend."""
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A3:
        raise ValueError("unsupported_soc")
    from flashinfer.fused_moe import add_rms_norm_moe
    from flashinfer.runtime import Backend, GraphCapability, current_hardware, get_global_registry

    try:
        soc = current_hardware().soc_model
        kernel_ids = [
            desc.kernel_id
            for desc in get_global_registry().descriptors("fused_moe.add_rms_norm_moe")
            if desc.backend == Backend.ASCENDC
            and desc.target_soc == soc
            and desc.graph_capability == GraphCapability.CAPTURE_SAFE
            and not desc.graph_param_updates
        ]
    except (AttributeError, KeyError) as exc:
        raise ValueError("Missing FlashInfer kernel metadata") from exc
    if len(kernel_ids) != 1:
        raise ValueError(f"Expected one capture-safe AddRmsNormMoe kernel for {soc}, found {len(kernel_ids)}")
    # Pin the checked implementation so capture cannot select a different one.
    return partial(add_rms_norm_moe, kernel_id=kernel_ids[0])
