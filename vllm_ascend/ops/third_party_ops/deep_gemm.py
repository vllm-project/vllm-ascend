# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover and load the optional DeepGEMM-Ascend runtimes."""

from __future__ import annotations

import os
import sys
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_OPERATOR_PACKAGE = "vllm_ascend_kernels"
_PACKAGED_DEEPGEMM = f"{_OPERATOR_PACKAGE}.deep_gemm"
_DEEPGEMM_EXTRA_OPS = ("mega_mhc", "bf16_mega_gate", "fp8_fp4_mega_moe")


def is_available() -> bool:
    """Return whether a compatible DeepGEMM-Ascend runtime is installed."""
    return _deepgemm_module_name() is not None


def _deepgemm_module_name() -> str | None:
    if find_spec(_OPERATOR_PACKAGE) is not None and find_spec(_PACKAGED_DEEPGEMM) is not None:
        return _PACKAGED_DEEPGEMM
    try:
        package = distribution("deep-gemm-ascend")
    except PackageNotFoundError:
        return None
    spec = find_spec("deep_gemm")
    if spec is not None and spec.origin is not None:
        if Path(spec.origin).resolve() == Path(str(package.locate_file("deep_gemm/__init__.py"))).resolve():
            return "deep_gemm"
    return None


def _import_deepgemm(name: str) -> ModuleType:
    # The two distributions register the same global pybind11 types.
    other = _PACKAGED_DEEPGEMM if name == "deep_gemm" else "deep_gemm"
    if other in sys.modules:
        raise RuntimeError("A second DeepGEMM extension cannot be loaded in the same worker.")
    return import_module(name)


@cache
def _get_deepgemm() -> ModuleType | None:
    """Resolve the external package once per worker."""
    name = _deepgemm_module_name() or "deep_gemm"
    try:
        module = _import_deepgemm(name)
    except (ImportError, OSError, RuntimeError) as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != name:
            logger.warning("Could not import DeepGEMM-Ascend. Using the standard hyper-connection path. %s", exc)
        return None
    if not callable(getattr(module, "mega_mhc", None)):
        return None
    return module


def supports_deepgemm_mega_mhc() -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MHC):
        return False
    properties = torch.npu.get_device_properties(torch.npu.current_device())
    return getattr(properties, "cube_core_num", None) in (32, 36) and _get_deepgemm() is not None


def load_deepgemm() -> ModuleType:
    module = _get_deepgemm()
    if module is None:
        raise RuntimeError("MegaMHC requires an installed DeepGEMM-Ascend package exporting deep_gemm.mega_mhc")
    return module


def load_deepgemm_mega_moe() -> ModuleType:
    """Load the shared DeepGEMM runtime and validate the MegaMoE operator surface."""
    module = load_deepgemm()
    for name in _DEEPGEMM_EXTRA_OPS:
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"DeepGEMM-Ascend must export {name} to use the MegaMoE backend.")
    return module


@cache
def load_deep_gemm_pod() -> ModuleType:
    """Import the optimized ``deep_gemm_pod`` runtime lazily."""
    try:
        return import_module("deep_gemm_pod")
    except ModuleNotFoundError as exc:
        if exc.name == "deep_gemm_pod":
            raise RuntimeError("deep_gemm_mega_moe_opt requires a compatible deep_gemm_pod wheel") from exc
        raise


def get_op(name: str) -> Any:
    """Return an operator exported by the loaded DeepGEMM runtime."""
    module = load_deepgemm()
    op = getattr(module, name, None)
    if not callable(op):
        raise RuntimeError(f"DeepGEMM-Ascend does not export operator '{name}'.")
    return op


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    try:
        return get_op(name)
    except (ImportError, OSError, RuntimeError):
        return None


def load_bf16_gemm_nt() -> Any | None:
    """Return ``deep_gemm.bf16_gemm_nt`` when the BF16 vocabulary GEMM is available."""
    try:
        module = import_module("deep_gemm")
    except (ImportError, OSError, RuntimeError):
        return None
    kernel = getattr(module, "bf16_gemm_nt", None)
    return kernel if callable(kernel) else None


@cache
def load_deepgemm_for_flashmla() -> ModuleType:
    """Load once per worker from the installed Ascend operator distribution."""
    import torch_npu  # noqa: F401 -- load NPU shared libraries before the extension
    from vllm import envs as vllm_envs

    name = _deepgemm_module_name()
    if name is None:
        raise RuntimeError("Install the external DeepGEMM-Ascend wheel for this image's Torch and CANN.")
    cache_paths = os.environ.get("DG_JIT_CACHE_DIR") or os.environ.get("DJ_JIT_CACHE_DIR")
    if not cache_paths:
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_paths = str(cache_dir)
    from vllm_ascend.ops.third_party_ops.flash_mla import external_flashmla_root

    flashmla_root = external_flashmla_root()
    if flashmla_root is not None:
        projection_cache = flashmla_root / "flashmla_projection_cache"
        if projection_cache.is_dir():
            cache_paths = f"{cache_paths}{os.pathsep}{projection_cache}"
    os.environ["DG_JIT_CACHE_DIR"] = cache_paths
    try:
        module = _import_deepgemm(name)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install the TileLang runtime required by the external DeepGEMM-Ascend wheel.") from exc
        raise
    logger.info("Loaded external NPU DeepGEMM %s from %s", module.__version__, module.__file__)
    return module


__all__ = [
    "find_op",
    "get_op",
    "is_available",
    "load_bf16_gemm_nt",
    "load_deep_gemm_pod",
    "load_deepgemm",
    "load_deepgemm_for_flashmla",
    "load_deepgemm_mega_moe",
    "supports_deepgemm_mega_mhc",
]
