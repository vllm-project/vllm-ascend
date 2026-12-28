# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover the optional DeepGEMM-Ascend runtime."""

import os
import sys
from collections.abc import Callable
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

from vllm.logger import logger

from vllm_ascend.device.device_config import get_npu_cube_core_num, is_28_cube_core_device
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.third_party.flashinfer import load_flashinfer_mega_mhc

_OPERATOR_PACKAGE = "vllm_ascend_kernels"
_PACKAGED_DEEPGEMM = f"{_OPERATOR_PACKAGE}.deep_gemm"


@cache
def _deepgemm_module_name(*, allow_ascend_alias: bool = False) -> str | None:
    if find_spec(_OPERATOR_PACKAGE) is not None and find_spec(_PACKAGED_DEEPGEMM) is not None:
        return _PACKAGED_DEEPGEMM
    try:
        package = distribution("deep-gemm-ascend")
    except PackageNotFoundError:
        # 28-core images ship the Ascend projection kernels as deep_gemm.
        if not allow_ascend_alias:
            return None
        try:
            package = distribution("deep-gemm")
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
    cube_cores = get_npu_cube_core_num()
    if cube_cores is not None and is_28_cube_core_device(cube_cores):
        load_flashinfer_mega_mhc()
        return True
    return cube_cores in (32, 36) and _get_deepgemm() is not None


def load_deepgemm() -> ModuleType:
    module = _get_deepgemm()
    if module is None:
        raise RuntimeError("MegaMHC requires an installed DeepGEMM-Ascend package exporting deep_gemm.mega_mhc")
    return module


@cache
def _load_external_deepgemm(*, allow_ascend_alias: bool) -> ModuleType:
    """Load once per worker from the installed Ascend operator distribution."""
    import torch_npu  # noqa: F401 -- load NPU shared libraries before the extension
    from vllm import envs as vllm_envs

    name = _deepgemm_module_name(allow_ascend_alias=allow_ascend_alias)
    if name is None:
        raise RuntimeError("Install the external DeepGEMM-Ascend wheel for this image's Torch and CANN.")
    cache_paths = os.environ.get("DG_JIT_CACHE_DIR") or os.environ.get("DJ_JIT_CACHE_DIR")
    if not cache_paths:
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_paths = str(cache_dir)
    from vllm_ascend.third_party.flashmla_assets import find_flashmla_asset

    projection_cache = find_flashmla_asset("flashmla_projection_cache")
    if projection_cache is not None and projection_cache.is_dir():
        if str(projection_cache) not in cache_paths.split(os.pathsep):
            cache_paths = f"{cache_paths}{os.pathsep}{projection_cache}"
    os.environ["DG_JIT_CACHE_DIR"] = cache_paths
    try:
        module = _import_deepgemm(name)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install the TileLang runtime required by the external DeepGEMM-Ascend wheel.") from exc
        raise
    logger.info(
        "Loaded external NPU DeepGEMM %s from %s",
        getattr(module, "__version__", "unknown"),
        getattr(module, "__file__", "unknown"),
    )
    return module


@cache
def load_deepgemm_for_flashmla() -> ModuleType:
    """Load once per worker from the installed Ascend operator distribution."""
    is_28_core = is_28_cube_core_device()
    module = _load_external_deepgemm(allow_ascend_alias=is_28_core)
    if is_28_core and not all(callable(getattr(module, op, None)) for op in ("get_npu_arch", "bf16_gemm_nt")):
        raise RuntimeError("28-core C2 projection requires the Ascend build of deep_gemm with bf16_gemm_nt")
    return module


@cache
def load_deepgemm_mega_gate() -> Callable:
    """Load Ascend DeepGEMM's bf16_mega_gate without requiring 32/36-core MegaMoE ops."""
    is_28_core = is_28_cube_core_device()
    module = _load_external_deepgemm(allow_ascend_alias=is_28_core)
    mega_gate = getattr(module, "bf16_mega_gate", None)
    if not callable(mega_gate) or (is_28_core and not callable(getattr(module, "get_npu_arch", None))):
        raise RuntimeError("28-core MegaGate requires the Ascend build of deep_gemm with bf16_mega_gate")
    logger.info(
        "Loaded Ascend DeepGEMM MegaGate %s from %s",
        getattr(module, "__version__", "unknown"),
        getattr(module, "__file__", "unknown"),
    )
    return mega_gate
