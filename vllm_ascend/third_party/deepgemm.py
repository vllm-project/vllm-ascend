# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Discover the optional DeepGEMM-Ascend runtime."""

from functools import cache
from importlib import import_module
from types import ModuleType

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


@cache
def _get_deepgemm() -> ModuleType | None:
    """Resolve the external package once per worker."""
    try:
        module = import_module("deep_gemm")
    except (ImportError, OSError, RuntimeError) as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "deep_gemm":
            logger.warning("Could not import DeepGEMM-Ascend. Using the standard hyper-connection path. %s", exc)
        return None
    if not callable(getattr(module, "mega_mhc", None)):
        return None
    return module


def supports_deepgemm_mega_mhc() -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MHC):
        return False
    properties = torch.npu.get_device_properties(torch.npu.current_device())
    return getattr(properties, "cube_core_num", None) == 32 and _get_deepgemm() is not None


def load_deepgemm() -> ModuleType:
    module = _get_deepgemm()
    if module is None:
        raise RuntimeError("MegaMHC requires an installed DeepGEMM-Ascend package exporting deep_gemm.mega_mhc")
    return module
