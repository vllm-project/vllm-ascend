# SPDX-License-Identifier: Apache-2.0
"""Hardware capability gates shared by Qwen4Exp model components."""

from functools import lru_cache
from importlib.util import find_spec

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@lru_cache(maxsize=1)
def use_qsa_hotpath() -> bool:
    """Return whether the A3/A5 QSA optimization bundle is available."""
    if get_ascend_device_type() not in {AscendDeviceType.A3, AscendDeviceType.A5}:
        return False
    return all(
        find_spec(module) is not None
        for module in (
            "vllm_ascend.models.qwen4_exp.qsa_projection_quant",
            "vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache",
            "vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope",
        )
    )
