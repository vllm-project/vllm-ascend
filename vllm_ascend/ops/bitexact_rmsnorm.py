#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bit-exact RMSNorm epilogue for Ascend A3 (dav-2201).

The public helper computes the fp32 variance with the same PyTorch operations
as the native chain, then delegates rsqrt/scale/cast to the Ascend C kernel.
Unsupported inputs (shape, dtype, empty activations, out-of-range or
non-finite ``eps``, non-A3 devices) fall back to that native chain unchanged.
Bit-exactness is guaranteed for finite input values; non-finite inputs (or
inputs whose fp32 variance is not finite) are outside the bit-exact contract.
"""

from __future__ import annotations

import math
from functools import cache

import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

SUPPORTED_HIDDEN = 5120
LUT_ENTRIES = 1 << 23
EVEN_EXPONENT = 127
ODD_EXPONENT = 128
# Smallest normal fp32 (2**-126): the rsqrt LUT index decode assumes a
# normal biased value, so smaller eps must stay on the native chain.
EPS_MIN = 1.1754943508222875e-38


@cache
def _rsqrt_lut(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture NPU rsqrt for the two mantissa parity classes.

    The cache holds two immutable uint32 tensors (64 MiB total per device) for
    the lifetime of the process; it is keyed only by device index and is safe
    to share across streams because the kernel reads the tables read-only.
    """
    device = torch.device("npu", device_index)
    mantissa = torch.arange(LUT_ENTRIES, dtype=torch.int32, device=device)
    even = ((EVEN_EXPONENT << 23) | mantissa).view(torch.float32)
    odd = ((ODD_EXPONENT << 23) | mantissa).view(torch.float32)
    te = torch.rsqrt(even).view(torch.uint32)
    to = torch.rsqrt(odd).view(torch.uint32)
    return te, to


def _native_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    variance = (x_f32 * x_f32).mean(-1, keepdim=True)
    inv = torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * (x_f32 * inv)).to(x.dtype)


def bit_exact_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return RMSNorm(x, weight, eps) bit-identically on supported inputs.

    Supported: 2-D bfloat16 ``[rows, 5120]`` with rows > 0, bfloat16
    ``weight``, a finite ``eps`` at or above the smallest normal fp32
    (2**-126), and an Ascend A3 device (the LUT capture and kernel are only
    validated there). Every other input, including any non-A3 device, uses
    the native fp32 chain.
    """
    supported = (
        x.dim() == 2
        and x.size(-1) == SUPPORTED_HIDDEN
        and x.size(0) > 0
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape == (SUPPORTED_HIDDEN,)
        and x.device.type == "npu"
        and get_ascend_device_type() == AscendDeviceType.A3
        and isinstance(eps, float)
        and math.isfinite(eps)
        and eps >= EPS_MIN
    )
    if not supported:
        return _native_rms_norm(x, weight, eps)

    x_contig = x.contiguous()
    weight_contig = weight.contiguous()
    x_f32 = x_contig.to(torch.float32)
    variance = (x_f32 * x_f32).mean(-1, keepdim=True).contiguous()
    te, to = _rsqrt_lut(x_contig.device.index or 0)
    return torch.ops._C_ascend.npu_bitexact_rmsnorm(x_contig, weight_contig, variance, te, to, eps)
