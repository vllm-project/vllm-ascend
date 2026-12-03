#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

"""Make dummy weight initialization safe for Ascend NPU sub-16-bit dtypes and
pre-initialized / shared Engram tables."""

import torch
from vllm.model_executor.model_loader import dummy_loader, weight_utils

_SKIP_DUMMY_INIT_ATTR = "_ascend_skip_dummy_init"
_FP4_X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
_SUB_16BIT_FLOAT_DTYPES = tuple(
    dtype
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    )
    if (dtype := getattr(torch, name, None)) is not None
)
_FP8_DTYPES = tuple(dtype for dtype in _SUB_16BIT_FLOAT_DTYPES if dtype not in (torch.float8_e8m0fnu, _FP4_X2_DTYPE))

_orig_initialize_single_dummy_weight = weight_utils.initialize_single_dummy_weight


def _fill_scalar_bytes(param: torch.Tensor, value: int | float) -> None:
    """Fill `param` with a scalar, using byte views for NPU-unsupported dtypes."""
    if param.device.type == "npu" and param.dtype in _SUB_16BIT_FLOAT_DTYPES:
        if param.dtype == _FP4_X2_DTYPE:
            byte_val = int(value)
        else:
            byte_val = int(
                torch.tensor(value, dtype=torch.float32, device="cpu").to(param.dtype).view(torch.uint8).item()
            )
        param.view(torch.uint8).fill_(byte_val)
        return
    param.fill_(value)


def _fill_random_fp8_codes(param: torch.Tensor, generator: torch.Generator) -> None:
    """Fill an 8-bit float tensor in place with finite codes across its range.

    Uses an ``int8`` view instead of ``uint8`` because ``aclnnInplaceMaskedFillScalar``
    does not implement ``DT_UINT8`` on Ascend NPU.
    """
    raw = param.view(torch.int8)
    raw.random_(-128, 128, generator=generator)
    all_int8 = torch.arange(-128, 128, dtype=torch.int8, device="cpu")
    codes = all_int8.view(param.dtype).float()
    for code in all_int8[~codes.isfinite()].tolist():
        raw.masked_fill_(raw == code, 0)


@torch.no_grad()
def ascend_initialize_single_dummy_weight(
    param: torch.Tensor,
    low: float | None = None,
    high: float | None = None,
    seed: int = 1234,
    name: str = "",
) -> None:
    """Ascend-safe wrapper for ``initialize_single_dummy_weight``."""
    if param.device.type == "meta" or getattr(param, _SKIP_DUMMY_INIT_ATTR, False):
        return

    if param.device.type != "npu":
        _orig_initialize_single_dummy_weight(param, low=low, high=high, seed=seed, name=name)
        return

    if (dummy_weight_value := getattr(param, "dummy_weight_value", None)) is not None:
        if param.dtype in _SUB_16BIT_FLOAT_DTYPES:
            _fill_scalar_bytes(param, dummy_weight_value)
        else:
            _orig_initialize_single_dummy_weight(param, low=low, high=high, seed=seed, name=name)
        return

    if param.dtype in _FP8_DTYPES:
        if low is None and high is None:
            generator = torch.Generator(device=param.device)
            generator.manual_seed(seed)
            _fill_random_fp8_codes(param, generator)
            return
        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(seed)
        lo = -1.0 if low is None else low
        hi = 1.0 if high is None else high
        tmp_cpu = torch.empty(param.shape, dtype=torch.float16, device="cpu")
        tmp_cpu.uniform_(lo, hi, generator=cpu_gen)
        param.view(torch.uint8).copy_(tmp_cpu.to(param.dtype).view(torch.uint8))
        return

    _orig_initialize_single_dummy_weight(param, low=low, high=high, seed=seed, name=name)


weight_utils.initialize_single_dummy_weight = ascend_initialize_single_dummy_weight
dummy_loader.initialize_single_dummy_weight = ascend_initialize_single_dummy_weight
