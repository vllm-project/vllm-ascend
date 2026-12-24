# SPDX-License-Identifier: Apache-2.0
"""Hardware capability gates shared by Qwen4Exp model components."""

from functools import lru_cache
from importlib.util import find_spec

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_QSA_KERNEL_BUNDLE_AVAILABLE = (
    find_spec("vllm_ascend.models.qwen4_exp.qsa_projection_quant") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope") is not None
)


def use_qwen4_compatibility_backend() -> bool:
    return get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_COMPATIBILITY)


@lru_cache(maxsize=1)
def use_qsa_hotpath() -> bool:
    """Return whether the A2/A3/A5 QSA optimization bundle is available."""
    if get_ascend_device_type() not in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}:
        return False
    return _QSA_KERNEL_BUNDLE_AVAILABLE
