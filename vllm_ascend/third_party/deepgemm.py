# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover the optional DeepGEMM-Ascend runtime."""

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
_SUPPORTED_MEGA_MHC_CUBE_COUNTS = (28, 32, 36)


def get_npu_cube_core_num() -> int | None:
    """Return the current NPU device's Cube core count, or None when unavailable."""
    try:
        properties = torch.npu.get_device_properties(torch.npu.current_device())
    except (AttributeError, RuntimeError):
        return None
    cube_cores = getattr(properties, "cube_core_num", None)
    if isinstance(cube_cores, int) and not isinstance(cube_cores, bool):
        return cube_cores
    return None


@cache
def supports_flashinfer_mega_mhc() -> bool:
    """Return True when FlashInfer Ascend's DeepSeek V4.1 MegaMHC extension is available."""
    try:
        if find_spec("flashinfer") is None:
            return False
        return find_spec("flashinfer.ascendc.models.deepseek_v4_1.mega_mhc.shape_jit") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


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


def is_deepgemm_mega_mhc_supported_for_device(cube_core_num: int | None = None) -> bool:
    """Return True when the installed DeepGEMM extension supports MegaMHC on this NPU."""
    if cube_core_num is None:
        cube_core_num = get_npu_cube_core_num()
    if cube_core_num not in _SUPPORTED_MEGA_MHC_CUBE_COUNTS:
        return False
    module = _get_deepgemm()
    if module is None:
        return False
    supported = getattr(getattr(module, "_C", None), "_mega_mhc_supported_ai_cores", _SUPPORTED_MEGA_MHC_CUBE_COUNTS)
    return cube_core_num in supported


def supports_deepgemm_mega_mhc() -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MHC):
        return False
    cube_core_num = get_npu_cube_core_num()
    if cube_core_num not in _SUPPORTED_MEGA_MHC_CUBE_COUNTS:
        return False
    return is_deepgemm_mega_mhc_supported_for_device(cube_core_num) or supports_flashinfer_mega_mhc()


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
