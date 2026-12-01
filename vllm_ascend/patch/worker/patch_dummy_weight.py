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

import inspect

import torch
from vllm.model_executor.model_loader import dummy_loader, weight_utils
from vllm.platforms import current_platform

# E8M0 byte 120 encodes 2**-7, matching upstream vLLM #61134/#67693.
_DUMMY_E8M0_SCALE_BYTE = 120
_SKIP_DUMMY_INIT_ATTR = "_ascend_skip_dummy_init"
_FP8_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)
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
_PACKED_8BIT_DTYPES = tuple(dtype for dtype in (torch.uint8, torch.int8, _FP4_X2_DTYPE) if dtype is not None)

_orig_initialize_single_dummy_weight = weight_utils.initialize_single_dummy_weight
_ORIG_TAKES_NAME = "name" in inspect.signature(_orig_initialize_single_dummy_weight).parameters


def _fill_scalar_bytes(param: torch.Tensor, value: int | float) -> None:
    """Fill `param` with a scalar, using byte views for NPU-unsupported dtypes."""
    if param.device.type != "cpu" and param.dtype in _SUB_16BIT_FLOAT_DTYPES:
        if param.dtype == _FP4_X2_DTYPE:
            byte_val = int(value)
        else:
            byte_val = int(torch.tensor(value, dtype=param.dtype, device="cpu").view(torch.uint8).item())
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

    if (dummy_weight_value := getattr(param, "dummy_weight_value", None)) is not None:
        _fill_scalar_bytes(param, dummy_weight_value)
        return

    is_e8m0 = (_FP8_E8M0_DTYPE is not None and param.dtype == _FP8_E8M0_DTYPE) or (
        param.dtype == torch.uint8 and "scale" in name
    )
    if is_e8m0:
        param.view(torch.uint8).fill_(_DUMMY_E8M0_SCALE_BYTE)
        return

    if param.dtype in _PACKED_8BIT_DTYPES and not current_platform.is_tpu():
        generator = torch.Generator(device=param.device)
        generator.manual_seed(seed)
        if param.dtype == torch.int8:
            param.random_(-128, 128, generator=generator)
        else:
            param.view(torch.uint8).random_(0, 256, generator=generator)
        return

    if torch.is_floating_point(param) and torch.finfo(param.dtype).bits == 8 and not current_platform.is_tpu():
        if low is None and high is None:
            generator = torch.Generator(device=param.device)
            generator.manual_seed(seed)
            _fill_random_fp8_codes(param, generator)
            return
        if param.device.type != "cpu":
            cpu_gen = torch.Generator(device="cpu")
            cpu_gen.manual_seed(seed)
            lo = -1.0 if low is None else low
            hi = 1.0 if high is None else high
            tmp_cpu = torch.empty(param.shape, dtype=torch.float16, device="cpu")
            tmp_cpu.uniform_(lo, hi, generator=cpu_gen)
            param.view(torch.uint8).copy_(tmp_cpu.to(param.dtype).view(torch.uint8))
            return

    if _ORIG_TAKES_NAME:
        _orig_initialize_single_dummy_weight(param, low=low, high=high, seed=seed, name=name)
    else:
        _orig_initialize_single_dummy_weight(
            param,
            low=-1e-3 if low is None else low,
            high=1e-3 if high is None else high,
            seed=seed,
        )


def _load_weights_with_name(self, model: torch.nn.Module, model_config) -> None:
    """Forward parameter names into ``initialize_single_dummy_weight`` on vLLM < #61134."""
    for layer in model.modules():
        info = dummy_loader.get_layerwise_info(layer)
        if info.can_load():
            self._process_online_quant_layer(layer, info)
        else:
            for name, tensor in dummy_loader.get_layer_tensors(layer).items():
                if name not in layer._non_persistent_buffers_set:
                    dummy_loader.initialize_single_dummy_weight(tensor, name=name)


def _process_online_quant_layer_with_name(self, layer: torch.nn.Module, info) -> None:
    """Materialize and dummy-initialize an online-quant layer while passing tensor names."""
    dummy_loader.materialize_layer(layer, info)

    for name, tensor in dummy_loader.get_layer_tensors(layer).items():
        dummy_loader.initialize_single_dummy_weight(tensor, name=name)

    for param in dummy_loader.get_layer_tensors(layer).values():
        param.weight_loader = dummy_loader._get_original_loader(param)

    quant_method = getattr(layer, "quant_method", None)
    if isinstance(quant_method, dummy_loader.QuantizeMethodBase):
        quant_method.process_weights_after_loading(layer)

    info.reset()


weight_utils.initialize_single_dummy_weight = ascend_initialize_single_dummy_weight
dummy_loader.initialize_single_dummy_weight = ascend_initialize_single_dummy_weight
if not _ORIG_TAKES_NAME:
    dummy_loader.DummyModelLoader.load_weights = _load_weights_with_name  # type: ignore[method-assign]
    dummy_loader.DummyModelLoader._process_online_quant_layer = (  # type: ignore[method-assign]
        _process_online_quant_layer_with_name
    )
