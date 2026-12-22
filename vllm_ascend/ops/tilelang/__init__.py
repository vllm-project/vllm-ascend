# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Ascend 950 TileLang kernels and worker-side integration."""

from importlib.util import find_spec

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

HAS_TILELANG = find_spec("tilelang") is not None


def is_ascend_tilelang_available() -> bool:
    """Probe the optional Ascend extension only on a supported worker."""
    if not HAS_TILELANG or not get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG):
        return False
    try:
        return find_spec("tilelang.ascend") is not None
    except (ImportError, OSError):
        return False
