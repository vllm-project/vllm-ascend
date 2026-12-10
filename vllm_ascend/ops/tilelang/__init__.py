# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Ascend TileLang kernels and worker-side integration."""

from importlib.util import find_spec

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

HAS_TILELANG = find_spec("tilelang") is not None


def supports_tilelang() -> bool:
    """Return whether TileLang is installed and supported by the device."""
    return HAS_TILELANG and get_current_hardware_profile().supports(HardwareCapability.TILELANG)
