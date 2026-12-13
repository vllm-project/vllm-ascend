# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly rounded add rms norm."""

import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.step5.fused_add_rms_norm import rounded_add_rms_norm as shared_rounded_add_rms_norm


def rounded_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and updated residual [T, H] without modifying inputs.

    The sum is rounded to hidden.dtype before the FP32 RMS reduction. This
    preserves the separate addition/norm's rounding and residual ownership.
    """
    return shared_rounded_add_rms_norm(hidden, residual, norm.weight, norm.variance_epsilon)


def draft_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm)
