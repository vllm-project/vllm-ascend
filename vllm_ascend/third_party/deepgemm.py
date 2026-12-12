# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover the optional DeepGEMM-Ascend runtime."""

import inspect
import os
import sys
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_OPERATOR_PACKAGE = "vllm_ascend_kernels"
_PACKAGED_DEEPGEMM = f"{_OPERATOR_PACKAGE}.deep_gemm"


@cache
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
    from vllm_ascend.third_party.flashmla._load import external_flashmla_root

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


@cache
def load_deepgemm_for_megamoe() -> ModuleType:
    """Load an external DeepGEMM wheel with Python and native W8A8 support."""
    import torch_npu  # noqa: F401 -- load NPU shared libraries before the extension
    from vllm import envs as vllm_envs

    name = _deepgemm_module_name()
    if name is None and find_spec("deep_gemm") is not None:
        name = "deep_gemm"
    if name is None:
        raise RuntimeError(
            "DeepInfer MegaMoE requires an external DeepGEMM-Ascend installation with W8A8 support; "
            "install the matching DeepGEMM-Ascend wheel or unset kernel_config.moe_backend (default 'auto')."
        )
    cache_paths = os.environ.get("DG_JIT_CACHE_DIR") or os.environ.get("DJ_JIT_CACHE_DIR")
    if not cache_paths:
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_paths = str(cache_dir)
    try:
        from deep_jit_cache_a5 import DG_JIT_DIR
    except ModuleNotFoundError as exc:
        if exc.name != "deep_jit_cache_a5":
            raise
    else:
        # Keep the first path writable; the installed wheel supplies a read-only fallback.
        if Path(DG_JIT_DIR).is_dir() and str(DG_JIT_DIR) not in cache_paths.split(os.pathsep):
            cache_paths = f"{cache_paths}{os.pathsep}{DG_JIT_DIR}"
    os.environ["DG_JIT_CACHE_DIR"] = cache_paths
    try:
        module = _import_deepgemm(name)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install the TileLang runtime required by DeepGEMM-Ascend.") from exc
        raise
    fn = getattr(module, "fp8_fp4_mega_moe", None)
    c_fn = getattr(getattr(module, "_C", None), "fp8_fp4_mega_moe", None)
    if (
        not callable(fn)
        or "cann_compatible" not in inspect.signature(fn).parameters
        or "cann_compatible" not in (getattr(c_fn, "__doc__", None) or "")
    ):
        raise RuntimeError(
            "Loaded DeepGEMM-Ascend lacks the W8A8 MegaMoE extension (cann_compatible); "
            "install deep-gemm-ascend 0.1.6.post1 or newer and its matching deep-jit-cache-a5 "
            "wheel for this image's Torch/CANN, or unset kernel_config.moe_backend (default 'auto')."
        )
    logger.info(
        "Loaded NPU DeepGEMM %s for MegaMoE from %s",
        getattr(module, "__version__", "unknown"),
        module.__file__,
    )
    return module
