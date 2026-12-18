# SPDX-License-Identifier: Apache-2.0
"""Hardware and feature capability gates shared by Qwen4Exp model components."""

from functools import lru_cache
from importlib.util import find_spec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

_QSA_KERNEL_BUNDLE_AVAILABLE = (
    find_spec("vllm_ascend.models.qwen4_exp.qsa_projection_quant") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope") is not None
)


@lru_cache(maxsize=1)
def use_qsa_hotpath() -> bool:
    """Return whether the A2/A3/A5 QSA optimization bundle is available."""
    if get_ascend_device_type() not in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}:
        return False
    return _QSA_KERNEL_BUNDLE_AVAILABLE


def use_fast_mtp_hidden_buffer() -> bool:
    return get_ascend_config().qwen4_exp.fast_mtp_hidden_buffer


def use_mtp_local_argmax() -> bool:
    return get_ascend_config().qwen4_exp.mtp_local_argmax


def use_qwen4exp_lmhead_nz() -> bool:
    return get_ascend_config().qwen4_exp.lm_head_nz


def use_fused_step_metadata() -> bool:
    return get_ascend_config().qwen4_exp.fused_step_metadata


def use_fused_mtp_entry() -> bool:
    return get_ascend_config().qwen4_exp.fused_mtp_entry
