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
from typing import Literal

from vllm.logger import logger

from vllm_ascend.device.device_config import get_npu_cube_core_num
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.third_party.flashinfer import load_flashinfer_mega_mhc

_OPERATOR_PACKAGE = "vllm_ascend_kernels"
_PACKAGED_DEEPGEMM = f"{_OPERATOR_PACKAGE}.deep_gemm"


@cache
def _deepgemm_module_name(*, allow_ascend_alias: bool = False) -> str | None:
    if find_spec(_OPERATOR_PACKAGE) is not None and find_spec(_PACKAGED_DEEPGEMM) is not None:
        return _PACKAGED_DEEPGEMM
    dist_names = ("deep-gemm-ascend", "deep-gemm") if allow_ascend_alias else ("deep-gemm-ascend",)
    package = None
    for dist_name in dist_names:
        try:
            package = distribution(dist_name)
            break
        except PackageNotFoundError:
            continue
    if package is None:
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


def _has_flashinfer_mega_mhc() -> bool:
    try:
        load_flashinfer_mega_mhc()
    except RuntimeError:
        return False
    return True


def resolve_mega_mhc_backend() -> Literal["flashinfer", "deepgemm"] | None:
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MHC):
        return None
    cube_cores = get_npu_cube_core_num()
    if cube_cores == 28:
        return "flashinfer" if _has_flashinfer_mega_mhc() else None
    if cube_cores not in (32, 36):
        return None
    from vllm_ascend.ascend_config import is_deepep_mega_moe_requested

    order: tuple[Literal["flashinfer", "deepgemm"], ...] = (
        ("flashinfer", "deepgemm") if is_deepep_mega_moe_requested() else ("deepgemm", "flashinfer")
    )
    for backend in order:
        if (backend == "flashinfer" and _has_flashinfer_mega_mhc()) or (
            backend == "deepgemm" and _get_deepgemm() is not None
        ):
            return backend
    return None


def supports_deepgemm_mega_mhc() -> bool:
    return resolve_mega_mhc_backend() is not None


def use_flashinfer_mega_mhc() -> bool:
    return resolve_mega_mhc_backend() == "flashinfer"


def load_deepgemm() -> ModuleType:
    module = _get_deepgemm()
    if module is None:
        raise RuntimeError("MegaMHC requires an installed DeepGEMM-Ascend package exporting deep_gemm.mega_mhc")
    return module


@cache
def _load_external_deepgemm(*, allow_ascend_alias: bool, include_flashmla_cache: bool = False) -> ModuleType:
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
    if include_flashmla_cache:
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
    logger.info(
        "Loaded external NPU DeepGEMM %s from %s",
        getattr(module, "__version__", "unknown"),
        getattr(module, "__file__", "unknown"),
    )
    return module


@cache
def load_deepgemm_for_flashmla() -> ModuleType:
    """Load once per worker from the installed Ascend operator distribution."""
    return _load_external_deepgemm(allow_ascend_alias=False, include_flashmla_cache=True)


@cache
def load_deepgemm_mega_gate() -> Callable:
    """Load Ascend DeepGEMM's bf16_mega_gate without requiring native DeepGEMM MegaMoE ops."""
    module = _load_external_deepgemm(allow_ascend_alias=True, include_flashmla_cache=False)
    mega_gate = getattr(module, "bf16_mega_gate", None)
    if not callable(mega_gate):
        raise RuntimeError("Ascend MegaGate requires deep_gemm exporting bf16_mega_gate")
    return mega_gate
