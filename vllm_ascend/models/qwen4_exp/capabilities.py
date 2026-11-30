# SPDX-License-Identifier: Apache-2.0
"""Hardware capability gates shared by Qwen4Exp model components."""

from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)


def use_qsa_hotpath() -> bool:
    """Return whether the A3/A5 QSA optimization bundle is available."""
    return get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_QSA_HOTPATH)
